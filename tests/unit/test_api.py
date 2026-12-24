"""HTTP tests — upload, idempotency, health, metrics, and the residency refusal.

Everything runs through Starlette's ``TestClient``, which drives the real ASGI
application including its lifespan, so the startup ordering these tests care
about is the ordering that actually runs: the residency gate first, the
PII-redacting filter installed at application creation, the provider and the
store built in the lifespan.

The provider is the deterministic contract-suite mock and the database is
in-memory SQLite, so the file needs no network, no weights and no Redis.  What
is **not** mocked is the gate: a violating configuration must be refused even
when a provider was injected, because otherwise the one check this service
cannot afford to get wrong would be the one thing the suite never exercises.
"""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.api.app import create_app
from app.api.logging_filter import PIIRedactionFilter, install_redaction, redact
from app.contracts.errors import ResidencyViolation
from app.settings import ProviderProfile, Settings
from app.storage.models import Job, JobStatus
from app.storage.repository import JobStore

_CONTRACT_DIR = Path(__file__).resolve().parents[1] / "contract"
if str(_CONTRACT_DIR) not in sys.path:
    sys.path.insert(0, str(_CONTRACT_DIR))

from mock_provider import MockProvider

CORPUS = Path(__file__).resolve().parents[2] / "corpus"
CLEAN_DOC = CORPUS / "complaint_form_en" / "complaint_form_en_v0_clean.jpg"
OTHER_DOC = CORPUS / "complaint_form_en" / "complaint_form_en_v1_clean.jpg"
BOUNCE_DOC = CORPUS / "complaint_form_en" / "complaint_form_en_v0_bounce.jpg"
TRUNCATED_PDF = CORPUS / "adversarial" / "truncated.pdf"


@pytest.fixture
def api_settings(make_settings: Callable[..., Settings]) -> Settings:
    """Laptop profile, in-memory database, delivery off, no shadow sampling."""
    return make_settings(
        DATABASE_URL="sqlite+pysqlite:///:memory:",
        WEBHOOK_DELIVERY_MODE="disabled",
        ESCALATION_SHADOW_RATE=0.0,
    )


@pytest.fixture
def store(api_settings: Settings) -> Iterator[JobStore]:
    instance = JobStore(api_settings)
    yield instance
    instance.close()


@pytest.fixture
def provider() -> MockProvider:
    return MockProvider(field_values={"complainant_name": "4. Name of bank"})


@pytest.fixture
def client(
    api_settings: Settings, store: JobStore, provider: MockProvider
) -> Iterator[TestClient]:
    application = create_app(api_settings, provider=provider, store=store)
    with TestClient(application) as test_client:
        yield test_client


def upload(
    client: TestClient,
    path: Path = CLEAN_DOC,
    *,
    synthetic: bool = True,
    **form: str,
) -> object:
    """POST one corpus file as multipart."""
    return client.post(
        "/v1/documents",
        files={"file": (path.name, path.read_bytes(), "image/jpeg")},
        data={"synthetic": str(synthetic).lower(), "requested_fields": "complainant name", **form},
    )


def stored_job(store: JobStore, path: Path = CLEAN_DOC) -> Job:
    from app.stages.s1_ingest import idempotency_key

    with store.sessions() as session:
        return session.scalars(
            select(Job).where(Job.document_id == idempotency_key(path.read_bytes()))
        ).one()


# --------------------------------------------------------------------------- #
# Upload
# --------------------------------------------------------------------------- #


class TestUpload:
    def test_returns_only_status_and_native_values(self, client: TestClient) -> None:
        response = upload(client)
        assert response.status_code == 200
        assert response.json() == {
            "status": "completed",
            "fields": {"complainant_name": "4. Name of bank"},
        }

    def test_the_job_reaches_completed(
        self, client: TestClient, store: JobStore
    ) -> None:
        assert upload(client).status_code == 200
        assert stored_job(store).status == JobStatus.COMPLETED.value

    def test_every_published_version_is_stored(
        self, client: TestClient, store: JobStore
    ) -> None:
        assert upload(client).status_code == 200
        versions = [r.result_version for r in store.results_for(stored_job(store).id)]
        assert versions == list(range(1, len(versions) + 1))
        assert versions

    def test_a_bounced_document_returns_null_fields(
        self, client: TestClient, store: JobStore
    ) -> None:
        response = upload(client, BOUNCE_DOC)
        assert response.status_code == 200
        assert response.json() == {"status": "bounced", "fields": {"complainant_name": None}}
        job = stored_job(store, BOUNCE_DOC)
        assert job.status == JobStatus.BOUNCED.value
        assert store.latest_envelope(job.id).status == "bounced"

    def test_an_unreadable_pdf_bounces_rather_than_500s(
        self, client: TestClient
    ) -> None:
        response = client.post(
            "/v1/documents",
            files={"file": ("t.pdf", TRUNCATED_PDF.read_bytes(), "application/pdf")},
            data={"synthetic": "true", "requested_fields": "complainant name"},
        )
        assert response.status_code == 200
        assert response.json() == {"status": "bounced", "fields": {"complainant_name": None}}

    def test_an_upload_over_the_cap_is_refused(
        self, api_settings: Settings, store: JobStore, provider: MockProvider
    ) -> None:
        small = api_settings.model_copy(update={"API_MAX_UPLOAD_BYTES": 1024})
        application = create_app(small, provider=provider, store=store)
        with TestClient(application) as tiny_client:
            response = upload(tiny_client)
        assert response.status_code == 413
        assert response.json()["code"] == "UPLOAD_TOO_LARGE"

    def test_the_sender_and_subject_are_recorded(
        self, client: TestClient, store: JobStore
    ) -> None:
        assert upload(
            client, sender="complainant@example.in", subject="Re: Debit CMS/2026/1"
        ).status_code == 200
        job = stored_job(store)
        assert job.sender == "complainant@example.in"
        assert job.normalized_subject == "debit cms/2026/1"


class TestIdempotency:
    def test_a_resubmission_reuses_the_stored_result(
        self, client: TestClient, store: JobStore
    ) -> None:
        first = upload(client).json()
        job = stored_job(store)
        assert upload(client).json() == first
        cached = stored_job(store)
        assert (cached.id, cached.latest_result_version) == (job.id, job.latest_result_version)

    def test_a_resubmission_runs_nothing(
        self, client: TestClient, provider: MockProvider
    ) -> None:
        upload(client)
        calls = len(provider.calls)
        upload(client)
        assert len(provider.calls) == calls

    def test_a_soft_duplicate_is_recorded(
        self, client: TestClient, store: JobStore
    ) -> None:
        form = {"sender": "a@b.in", "subject": "Unauthorised debit"}
        assert upload(client, CLEAN_DOC, **form).status_code == 200
        assert upload(client, OTHER_DOC, **form).status_code == 200
        second = stored_job(store, OTHER_DOC)
        assert second.soft_duplicate_of == stored_job(store).id
        assert second.soft_duplicate_reason == "same_sender_subject_day"


# --------------------------------------------------------------------------- #
# GET /v1/jobs/{id}
# --------------------------------------------------------------------------- #


class TestJobEndpoint:
    def test_returns_the_job_and_its_latest_values(
        self, client: TestClient, store: JobStore
    ) -> None:
        assert upload(client).status_code == 200
        job_id = stored_job(store).id
        response = client.get(f"/v1/jobs/{job_id}")
        assert response.status_code == 200
        body = response.json()
        assert body["job_id"] == job_id
        assert body["is_final"] is True
        assert body["result"] == {
            "status": "completed", "fields": {"complainant_name": "4. Name of bank"},
        }

    def test_lists_every_published_version(self, client: TestClient, store: JobStore) -> None:
        assert upload(client).status_code == 200
        job_id = stored_job(store).id
        versions = client.get(f"/v1/jobs/{job_id}").json()["versions"]
        assert versions == list(range(1, len(versions) + 1))

    def test_an_unknown_job_is_404(self, client: TestClient) -> None:
        response = client.get("/v1/jobs/not-a-job")
        assert response.status_code == 404
        assert response.json()["code"] == "JOB_NOT_FOUND"


# --------------------------------------------------------------------------- #
# Health and metrics
# --------------------------------------------------------------------------- #


class TestHealth:
    def test_reports_the_profile_banner(self, client: TestClient) -> None:
        body = client.get("/healthz").json()
        assert body["profile"] == "laptop"
        assert body["synthetic_only"] is True
        assert "profile=laptop" in body["banner"]

    def test_reports_every_model_artifact(self, client: TestClient) -> None:
        names = {entry["name"] for entry in client.get("/healthz").json()["models"]}
        assert names == {"ocr_detection", "ocr_rec_latin", "ocr_rec_devanagari"}

    def test_missing_weights_are_degraded_not_unhealthy(
        self, api_settings: Settings, store: JobStore, provider: MockProvider, tmp_path: Path
    ) -> None:
        """A missing volume mount must not become a container restart loop."""
        empty = api_settings.model_copy(update={"MODELS_DIR": tmp_path})
        application = create_app(empty, provider=provider, store=store)
        with TestClient(application) as empty_client:
            body = empty_client.get("/healthz").json()
        assert body["status"] == "degraded"
        assert all(entry["present"] is False for entry in body["models"])

    def test_reports_the_provider_gauge(self, client: TestClient) -> None:
        gauge = client.get("/healthz").json()["provider_profile_gauge"]
        assert gauge["laptop"] == 1.0
        assert gauge["cpu_node"] == 0.0

    def test_reports_the_database_state(self, client: TestClient) -> None:
        assert client.get("/healthz").json()["database"] == "ok"

    def test_carries_no_secret(self, client: TestClient) -> None:
        body = client.get("/healthz").text
        assert "hf_" not in body.lower() or "hf_token=unset" in body.lower()


class TestMetrics:
    def test_exposes_the_prometheus_registry(self, client: TestClient) -> None:
        response = client.get("/metrics")
        assert response.status_code == 200
        assert "text/plain" in response.headers["content-type"]

    def test_includes_the_provider_gauge_and_pipeline_counters(
        self, client: TestClient
    ) -> None:
        upload(client)
        text = client.get("/metrics").text
        assert "provider_profile" in text
        assert "pipeline_documents_total" in text
        assert "pipeline_stage_seconds" in text


# --------------------------------------------------------------------------- #
# Residency
# --------------------------------------------------------------------------- #


def test_upload_skips_review_metadata(
    client: TestClient, provider: MockProvider, store: JobStore,
) -> None:
    from app.webhooks import serialise_envelope

    response = upload(client)
    assert response.status_code == 200
    job = stored_job(store)
    compact = store.latest_envelope(job.id)
    assert set(store.results_for(job.id)[-1].envelope) == {
        "status", "fields", "schema_version", "document_id", "job_id", "result_version",
        "is_final", "requested_fields", "extraction_revision",
    }
    assert not {"classify_page", "identify_language", "translate"}.intersection(
        name for name, _ in provider.calls
    )
    assert json.loads(serialise_envelope(compact)) == {
        **response.json(), "job_id": job.id, "result_version": compact.result_version, "is_final": True,
    }


class TestResidencyGate:
    def test_the_app_refuses_to_build_with_synthetic_only_false(
        self, make_settings: Callable[..., Settings]
    ) -> None:
        """BUILD-BRIEF M2's acceptance test: the app refuses to start."""
        violating = make_settings(
            SYNTHETIC_ONLY=False, DATABASE_URL="sqlite+pysqlite:///:memory:"
        )
        with pytest.raises(ResidencyViolation) as raised:
            create_app(violating)
        assert "SYNTHETIC_ONLY=true" in str(raised.value)

    def test_the_refusal_holds_even_with_an_injected_provider(
        self,
        make_settings: Callable[..., Settings],
        provider: MockProvider,
    ) -> None:
        """Otherwise the one check we cannot get wrong is never exercised."""
        violating = make_settings(
            SYNTHETIC_ONLY=False, DATABASE_URL="sqlite+pysqlite:///:memory:"
        )
        with pytest.raises(ResidencyViolation):
            create_app(violating, provider=provider)

    def test_a_cpu_node_may_run_with_synthetic_only_false(
        self, make_settings: Callable[..., Settings], provider: MockProvider
    ) -> None:
        settings = make_settings(
            PROVIDER_PROFILE=ProviderProfile.CPU_NODE,
            SYNTHETIC_ONLY=False,
            DATABASE_URL="sqlite+pysqlite:///:memory:",
            WEBHOOK_DELIVERY_MODE="disabled",
        )
        store = JobStore(settings)
        try:
            application = create_app(settings, provider=provider, store=store)
            with TestClient(application) as node_client:
                assert node_client.get("/healthz").json()["profile"] == "cpu_node"
        finally:
            store.close()

    def test_an_undeclared_upload_is_refused_under_the_laptop_profile(
        self, client: TestClient
    ) -> None:
        response = upload(client, synthetic=False)
        assert response.status_code == 422
        assert response.json()["code"] == "RESIDENCY_VIOLATION"

    def test_an_undeclared_upload_marks_the_job_failed(
        self, client: TestClient, store: JobStore
    ) -> None:
        upload(client, synthetic=False)
        from app.stages.s1_ingest import idempotency_key

        job = store.find_by_document_id(idempotency_key(CLEAN_DOC.read_bytes()))
        assert job is not None
        assert job.status == JobStatus.FAILED.value
        assert job.error_code == "RESIDENCY_VIOLATION"


# --------------------------------------------------------------------------- #
# PII redaction at the logging filter
# --------------------------------------------------------------------------- #


class TestRedaction:
    def test_is_installed_at_application_creation(
        self, api_settings: Settings, store: JobStore, provider: MockProvider
    ) -> None:
        create_app(api_settings, provider=provider, store=store)
        root = logging.getLogger()
        assert any(isinstance(f, PIIRedactionFilter) for f in root.filters)

    def test_installation_is_idempotent(self) -> None:
        first = install_redaction()
        second = install_redaction()
        assert first is second

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("account 30294817465021 debited", "[CARD_OR_ACCOUNT]"),
            ("IFSC BARB0417293 branch", "[IFSC]"),
            ("write to complainant@example.in", "[EMAIL]"),
            ("amount ₹45,000 was", "[AMOUNT]"),
            ("बैंक ऑफ बड़ौदा", "[INDIC_TEXT]"),
        ],
    )
    def test_masks_recognised_identifiers(self, text: str, expected: str) -> None:
        masked, fired = redact(text)
        assert expected in masked
        assert fired

    def test_leaves_ordinary_text_alone(self) -> None:
        masked, fired = redact("pipeline start document=job-17 pages=3")
        assert fired == ()
        assert masked == "pipeline start document=job-17 pages=3"

    def test_drops_an_info_record_carrying_ocr_text(self) -> None:
        """"Never log raw OCR text at INFO" is a rule about the record."""
        redactor = PIIRedactionFilter()
        record = logging.LogRecord(
            "app.stages.s4_ocr",
            logging.INFO,
            "s4_ocr.py",
            1,
            "read line: %s",
            ("बैंक ऑफ बड़ौदा",),
            None,
        )
        assert redactor.filter(record) is False
        assert redactor.dropped == 1

    def test_keeps_and_masks_a_warning(self) -> None:
        """Losing an error is worse than storing a masked identifier."""
        redactor = PIIRedactionFilter()
        record = logging.LogRecord(
            "app.stages.s5_validators",
            logging.WARNING,
            "s5.py",
            1,
            "checksum failed for %s",
            ("30294817465021",),
            None,
        )
        assert redactor.filter(record) is True
        assert "[CARD_OR_ACCOUNT]" in record.getMessage()
        assert "30294817465021" not in record.getMessage()

    def test_a_malformed_format_string_does_not_break_logging(self) -> None:
        redactor = PIIRedactionFilter()
        record = logging.LogRecord(
            "x", logging.INFO, "x.py", 1, "%d items", ("not-an-int",), None
        )
        assert redactor.filter(record) is True

    def test_attaches_to_handlers_not_only_to_the_logger(self) -> None:
        """A logger filter never sees a propagated record; a handler filter does."""
        logger = logging.getLogger("test_redaction_target")
        handler = logging.NullHandler()
        logger.addHandler(handler)
        try:
            redactor = install_redaction(logger)
            assert any(f is redactor for f in handler.filters)
        finally:
            logger.removeHandler(handler)
            logger.filters.clear()


# --------------------------------------------------------------------------- #
# Stats — the readable companion to /metrics
# --------------------------------------------------------------------------- #


class TestStats:
    """``GET /v1/stats``: error rates, in memory, reset by a restart."""

    def test_counts_requests_and_computes_an_error_rate(
        self, client: TestClient
    ) -> None:
        client.get("/healthz")
        client.get("/healthz")
        client.get("/v1/jobs/no-such-job")  # 404

        payload = client.get("/v1/stats").json()
        assert payload["requests"] >= 3
        assert payload["client_errors"] >= 1
        assert payload["server_errors"] == 0
        assert 0.0 < payload["error_rate"] <= 1.0
        assert payload["uptime_seconds"] >= 0.0

    def test_routes_are_labelled_by_template_never_by_identifier(
        self, client: TestClient
    ) -> None:
        """A job id in a label would put a document identifier in the metrics.

        It would also grow one time series per document, which is the other
        reason the template is the only acceptable label.
        """
        client.get("/v1/jobs/a-very-identifying-job-id")

        routes = {entry["route"] for entry in client.get("/v1/stats").json()["routes"]}
        assert "/v1/jobs/{job_id}" in routes
        assert not any("a-very-identifying-job-id" in route for route in routes)

    def test_a_bounced_document_is_a_document_outcome_not_an_http_error(
        self, client: TestClient
    ) -> None:
        """The two numbers answer different questions, so both are reported.

        A refused document is a *product* outcome delivered as 200 with a
        bounce envelope, so it must not inflate the HTTP error rate — but it
        must still be visible, which is what ``documents`` is for.
        """
        upload(client, BOUNCE_DOC)

        payload = client.get("/v1/stats").json()
        assert payload["server_errors"] == 0
        assert sum(payload["documents"].values()) >= 1

    def test_the_document_id_never_appears_anywhere_in_the_payload(
        self, client: TestClient, store: JobStore
    ) -> None:
        assert upload(client).status_code == 200
        document_id = stored_job(store).document_id

        assert document_id not in client.get("/v1/stats").text

    def test_static_assets_are_labelled_by_mount_not_lumped_with_404s(
        self, client: TestClient
    ) -> None:
        """A favicon must not look like a caller hammering a wrong URL.

        Static mounts do not populate ``scope["route"]``, so before they were
        matched by prefix every page asset landed in ``<unmatched>`` next to
        genuine 404s and the headline error rate read as 0.64 on an idle
        service.
        """
        page = client.get("/ui/test_page.html")
        assert page.headers["cache-control"] == "no-cache"
        assert "fields-only-response" in page.text
        client.get("/definitely-not-a-route")

        routes = {
            entry["route"]: entry
            for entry in client.get("/v1/stats").json()["routes"]
        }
        assert routes["/ui"]["client_errors"] == 0
        assert routes["<unmatched>"]["client_errors"] == 1


class TestRequestedFields:
    def test_returns_repeated_copy_to_values_in_document_order(
        self, client: TestClient, provider: MockProvider
    ) -> None:
        for index, (text, confidence) in enumerate(
            [("Copy to: Regional Office", 0.81), ("Copy to: Head Office", 0.99)]
        ):
            provider.lines.append(
                provider.lines[0].model_copy(update={
                    "text": text,
                    "line_index": len(provider.lines),
                    "confidence": confidence,
                    "bbox": [20, 500 + index * 25, 300, 500 + index * 25,
                             300, 520 + index * 25, 20, 520 + index * 25],
                })
            )
        response = upload(client, requested_fields="copy to")
        assert response.status_code == 200
        assert response.json() == {
            "status": "completed",
            "fields": {"copy_to": ["Regional Office", "Head Office"]},
        }

    def test_returns_only_requested_values_and_marks_missing_null(self, client: TestClient) -> None:
        response = upload(client, requested_fields="complainant name, missing custom field")
        assert response.status_code == 200
        assert response.json() == {
            "status": "completed",
            "fields": {"complainant_name": "4. Name of bank", "missing_custom_field": None},
        }

    def test_normalized_same_list_reuses_result(self, client: TestClient, provider: MockProvider) -> None:
        first = upload(client, requested_fields="mobile, account number").json()
        calls = len(provider.calls)
        again = upload(client, requested_fields="ACCOUNT_NUMBER, mobile, MOBILE, ").json()
        assert again == first
        assert len(provider.calls) == calls

    def test_changed_list_reextracts_and_preserves_prior_versions(
        self, client: TestClient, store: JobStore
    ) -> None:
        assert upload(client, requested_fields="mobile").status_code == 200
        job = stored_job(store)
        original = store.latest_envelope(job.id).model_dump(mode="json")
        changed = upload(client, requested_fields="complainant name").json()
        assert changed == {"status": "completed", "fields": {"complainant_name": "4. Name of bank"}}
        history = store.results_for(job.id)
        assert history[-1].result_version > job.latest_result_version
        assert [row.result_version for row in history] == list(range(1, len(history) + 1))
        assert history[job.latest_result_version - 1].envelope == original
        fetched = client.get(f"/v1/jobs/{job.id}").json()["result"]
        assert fetched == changed

    def test_requested_list_on_bounce_is_stored_but_no_content_is_returned(
        self, client: TestClient, store: JobStore
    ) -> None:
        first = upload(client, BOUNCE_DOC, requested_fields="mobile").json()
        job = stored_job(store, BOUNCE_DOC)
        assert store.latest_envelope(job.id).requested_fields == ("mobile",)
        changed = upload(client, BOUNCE_DOC, requested_fields="email").json()
        latest = store.latest_envelope(job.id)
        assert latest.result_version > job.latest_result_version
        assert latest.requested_fields == ("email",)
        assert first == {"status": "bounced", "fields": {"mobile": None}}
        assert changed == {"status": "bounced", "fields": {"email": None}}

    @pytest.mark.parametrize("fields", [None, "", " , , "])
    def test_missing_or_empty_list_is_rejected_before_extraction(
        self, client: TestClient, provider: MockProvider, fields: str | None
    ) -> None:
        calls = len(provider.calls)
        form = {"synthetic": "true"}
        if fields is not None:
            form["requested_fields"] = fields
        response = client.post(
            "/v1/documents",
            files={"file": (CLEAN_DOC.name, CLEAN_DOC.read_bytes(), "image/jpeg")},
            data=form,
        )
        assert response.status_code == 422
        assert len(provider.calls) == calls

    def test_invalid_field_list_is_422(self, client: TestClient) -> None:
        assert upload(client, requested_fields='???').status_code == 422

    def test_request_list_has_a_length_limit(self, client: TestClient) -> None:
        assert upload(client, requested_fields='x' * 4097).status_code == 422


def test_extractor_revision_reruns_old_results_without_deleting_history(
    client: TestClient, store: JobStore, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import app.field_selection as selection

    assert upload(client, requested_fields="address, addressee").status_code == 200
    job = stored_job(store)
    monkeypatch.setattr(selection, "EXTRACTION_REVISION", "letter-next-revision")
    fresh = upload(client, requested_fields="address, addressee").json()
    latest = store.latest_envelope(job.id)
    assert latest.result_version > job.latest_result_version
    assert latest.extraction_revision == "letter-next-revision"
    assert upload(client, requested_fields="address, addressee").json() == fresh
    assert store.latest_envelope(job.id).result_version == latest.result_version


def test_extracts_requested_receipt_and_letter_fields(
    client: TestClient, provider: MockProvider, store: JobStore,
) -> None:
    texts = (
        "Date:2026-12-14",
        "Date & Time",
        "14/12/2026 18:09:04 IST",
        "NEFT UTR No. HDFC123456789012 confirmation",
        "RRN: 123456789012",
        "Letter dated 13-Dec-2026 sent by email",
        "Sub - Transfer reversal",
        "Amount:4500/- was debited",
        "Your sincerely,",
        "Riya Shah",
        "For M.D. & Co.",
    )
    template = provider.lines[0]
    provider.lines = [
        template.model_copy(update={
            "text": text, "line_index": index, "confidence": 0.99,
            "bbox": [20, 25 * index, 300, 25 * index, 300, 25 * index + 20, 20, 25 * index + 20],
        })
        for index, text in enumerate(texts)
    ]

    response = upload(
        client,
        requested_fields="date, timestamp, neft utr no, dated, subject, amount, your sincerely, md and co",
    )
    assert response.status_code == 200
    assert response.json()["fields"] == {
        "date": "2026-12-14",
        "timestamp": "14/12/2026 18:09:04 IST",
        "neft_utr_no": "HDFC123456789012",
        "dated": "13-Dec-2026",
        "subject": "Transfer reversal",
        "amount": "4500",
        "your_sincerely": "Riya Shah",
        "md_and_co": "M.D. & Co.",
    }

    assert store.latest_envelope(stored_job(store).id).fields == response.json()["fields"]


@pytest.mark.parametrize("account", [None, "0001 2345 6789"])
def test_bank_identifiers_exclude_dates_and_surrounding_text(
    client: TestClient, provider: MockProvider, store: JobStore, account: str | None,
) -> None:
    noisy_ifsc = "- IDFB0042326 ON"
    texts = [
        "Account Number:",
        noisy_ifsc,
        "20-02-2025",
        f"IFSC Code: {noisy_ifsc} 20-02-2025",
        "Date: 20-02-2025",
    ]
    if account is not None:
        texts.append(f"A/C No. {account} 20-02-2025")
    template = provider.lines[0]
    provider.lines = [
        template.model_copy(update={
            "text": text, "line_index": index, "confidence": 0.99,
            "bbox": [20, 25 * index, 300, 25 * index, 300, 25 * index + 20, 20, 25 * index + 20],
        })
        for index, text in enumerate(texts)
    ]

    response = upload(client, requested_fields="account number, ifsc code, date")
    assert response.status_code == 200
    expected = {"ifsc_code": "IDFB0042326", "date": "20-02-2025", "account_number": account}
    assert response.json()["fields"] == expected

    result = store.latest_envelope(stored_job(store).id)
    assert result.fields == expected


def test_legacy_result_reuses_its_job_and_publishes_a_compact_version(
    client: TestClient, store: JobStore, provider: MockProvider, api_settings: Settings,
) -> None:
    from app.pipeline import run_document
    from app.stages.s1_ingest import idempotency_key

    contents = CLEAN_DOC.read_bytes()
    job = store.create_or_get_job(
        document_id=idempotency_key(contents), filename=CLEAN_DOC.name,
        byte_size=len(contents), content_type="image/jpeg", provider_profile="laptop",
    ).job
    prior = run_document(
        contents, provider=provider, settings=api_settings,
        filename=CLEAN_DOC.name, job_id=job.id, synthetic_declared=True,
        requested_fields=["complainant_name"],
        on_envelope=lambda result: store.record_result(job.id, result),
    ).final
    previous_versions = [row.envelope for row in store.results_for(job.id)]
    assert "bbox" in json.dumps(previous_versions)

    fetched = client.get(f"/v1/jobs/{job.id}")
    assert fetched.json()["result"] == {
        "status": "completed", "fields": {"complainant_name": "4. Name of bank"},
    }
    assert upload(client).json() == fetched.json()["result"]
    versions = store.results_for(job.id)
    assert [row.envelope for row in versions[:prior.result_version]] == previous_versions
    assert versions[-1].result_version > prior.result_version
    assert "bbox" not in json.dumps(versions[-1].envelope)


def test_compact_upload_keeps_ocr_rereads_for_requested_fields(
    client: TestClient, provider: MockProvider, store: JobStore,
) -> None:
    noisy = provider.lines[0].model_copy(update={
        "text": "Case ID: 3110s2401330s0) whichlhad eponted Id Canara Bark",
        "confidence": 0.99,
    })
    provider.lines[0] = noisy
    provider.heavy_lines = [noisy.model_copy(update={"text": "Case ID: 31108240133089"})]

    assert upload(client, requested_fields="case id").json() == {
        "status": "completed", "fields": {"case_id": "31108240133089"},
    }
    versions = store.results_for(stored_job(store).id)
    assert [(row.envelope["status"], row.envelope["fields"]) for row in versions] == [
        ("running", {"case_id": None}), ("completed", {"case_id": "31108240133089"}),
    ]


def test_unsafe_values_are_withheld_on_upload_storage_cache_and_polling(
    client: TestClient, provider: MockProvider, store: JobStore,
) -> None:
    lines = [
        "PanCard: <script>alert(document.cookie)</script>",
        "PanCard: AAAAA1111AAAAA",
        r"PanCard: \u202Egpj.exe",
        "Name: OR1='1\"",
        "Amount: =cmd|' /c calc'!A1",
        'Field: {{7*7}}"',
        "Test: Good value",
        "Delivery Zone: West",
        "Delivery Zone: <script>alert(1)</script>",
        "Delivery Zone: East",
    ]
    template = provider.lines[0]
    provider.lines = [
        template.model_copy(update={
            "text": text, "line_index": i, "confidence": 0.99,
            "bbox": [20, 25 * i, 600, 25 * i, 600, 25 * i + 20, 20, 25 * i + 20],
        })
        for i, text in enumerate(lines)
    ]
    requested = "pancard, aadhar, Amount, Name, Field, Test, Delivery Zone"
    expected = {
        "status": "completed",
        "fields": {
            "pancard": "AAAAA1111AAAAA", "aadhar": None, "amount": None,
            "name": None, "field": None, "test": "Good value",
            "delivery_zone": ["West", "East"],
        },
    }
    assert upload(client, requested_fields=requested).json() == expected
    job = stored_job(store)
    for version in store.results_for(job.id):
        assert version.envelope["fields"] == expected["fields"]
    calls = len(provider.calls)
    assert upload(client, requested_fields=requested).json() == expected
    assert len(provider.calls) == calls
    assert client.get(f"/v1/jobs/{job.id}").json()["result"] == expected

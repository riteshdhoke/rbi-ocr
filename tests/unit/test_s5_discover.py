"""Open-field extraction must work with no remote model and keep evidence."""

import json

from app.contracts.envelope import QualityVerdict
from app.contracts.ocr import OCRLine, OCRPage, OCRTier, RawField, bbox_from_xyxy
from app.providers.hf_api import _parse_extraction, build_extraction_prompt
from app.settings import Settings
from app.stages.assemble import PageAssembly, assemble_envelope
from app.stages.s5_discover import discover_fields
from app.stages.s5_slm import apply_grounding_gate, build_extraction_context


def page(*texts):
    return OCRPage(
        page_no=1,
        width_px=1000,
        height_px=1000,
        tier=OCRTier.TIER1,
        lines=[
            OCRLine(
                text=text,
                bbox=bbox_from_xyxy(10, i * 30, 900, i * 30 + 20),
                confidence=0.99,
                script="Latn",
                language="eng",
                is_handwritten=False,
                line_index=i,
            )
            for i, text in enumerate(texts)
        ],
    )


def test_arbitrary_labels_multicell_unicode_and_repeated_values():
    p = page(
        "Customer ID: C-123  Email: a@example.in",
        "Policy number: P-42",
        "Email: b@example.in",
        "Email: a@example.in",
        "मोबाइल: 9876543210",
        "Website: https://example.in:8000/a",
        "Appointment: 10:30",
    )
    fields = discover_fields([p])
    assert fields["customer_id"].value == "C-123"
    assert fields["email_2"].value == "b@example.in"
    assert "email_3" not in fields
    assert fields["policy_number"].value == "P-42"
    assert fields["मोबाइल"].value == "9876543210"
    assert fields["website"].value == "https://example.in:8000/a"
    assert fields["appointment"].value == "10:30"
    for f in fields.values():
        span = f.evidence.span
        assert f.value == p.line_by_index(span.line_index).text[span.start : span.end]
        assert f.validator_passed is None
        assert f.source in {"ocr_label", "ocr_layout"}


def test_empty_labels_only_take_a_nearby_value_not_another_label():
    fields = discover_fields(
        [page("Customer ID:", "C-123", "Missing:", "Email: a@b.in")]
    )
    assert fields["customer_id"].value == "C-123"
    assert "missing" not in fields
    assert fields["email"].value == "a@b.in"


def test_default_assembly_discovers_fields_and_opt_out_keeps_legacy_behavior():
    p = page("Unregistered field: visible value")
    args = {
        "document_id": "test",
        "provider_profile": "cpu_node",
        "pages": [PageAssembly(page=p)],
    }
    result = assemble_envelope(**args, settings=Settings(EXTRACT_ALL_FIELDS=True))
    assert result.document.fields["unregistered_field"].value == "visible value"
    legacy = assemble_envelope(**args, settings=Settings(EXTRACT_ALL_FIELDS=False))
    assert not legacy.document.fields


def test_bounced_page_never_contributes_discovered_content():
    result = assemble_envelope(
        document_id="test",
        provider_profile="cpu_node",
        pages=[PageAssembly(page=page(), quality_verdict=QualityVerdict.BOUNCE)],
        settings=Settings(EXTRACT_ALL_FIELDS=True),
    )
    assert result.document is None or not result.document.fields


def test_model_can_discover_custom_and_previously_validator_only_fields():
    p = page("Policy: P-42", "Account: 1234567890")
    ctx = build_extraction_context(
        p,
        document_id="test",
        page_class="unknown",
        primary_script="Latn",
        settings=Settings(EXTRACT_ALL_FIELDS=True),
    )
    assert ctx.discover_fields
    assert "ALL identifiable fields" in build_extraction_prompt(ctx)
    raw = _parse_extraction(
        json.dumps(
            {
                "fields": [
                    {
                        "name": "policy_number",
                        "value": "P-42",
                        "confidence": 0.9,
                        "line_indices": [0],
                    },
                    {
                        "name": "account_number",
                        "value": "1234567890",
                        "confidence": 0.9,
                        "line_indices": [1],
                    },
                ]
            }
        ),
        ctx,
    )
    raw["invented"] = RawField(name="invented", value="does not exist", confidence=1)
    gated = apply_grounding_gate(raw, p, settings=Settings(EXTRACT_ALL_FIELDS=True))
    assert set(gated.fields) == {"policy_number", "account_number"}
    assert gated.fields["account_number"].validator_passed is None
    assert gated.rejected[0].reason == "ungrounded"


def test_numbered_form_labels_work_without_punctuation_or_a_field_registry():
    fields = discover_fields(
        [page("1. Loyalty membership", "M-123", "2. Mobile", "9876543210")]
    )
    assert fields["loyalty_membership"].value == "M-123"
    assert fields["mobile"].value == "9876543210"


def test_ocr_form_cells_on_same_row_have_no_field_allowlist():
    p = page("1. Name of complainant", "Rajesh Sharma", "Custom membership", "M-42")
    for index, line in enumerate(p.lines):
        row = index // 2
        x = 10 if index % 2 == 0 else 500
        line.bbox = bbox_from_xyxy(x, row * 50, x + 350, row * 50 + 25)
    fields = discover_fields([p])
    assert fields["name_of_complainant"].value == "Rajesh Sharma"
    assert fields["custom_membership"].value == "M-42"
    assert fields["custom_membership"].evidence.span.line_index == 3


def test_case_id_excludes_trailing_prose_and_damaged_token_prefixes():
    damaged = "Case ID: 3110s2401330s0) whichlhad eponted Id Canara Bark Fctehpur Bioch branch"
    result = assemble_envelope(
        document_id="case",
        provider_profile="cpu_node",
        pages=[PageAssembly(
            page=page(damaged),
            raw_fields={
                "case_id": RawField(
                    name="case_id", value="3110", confidence=0.9, line_indices=[0],
                    discovered=True,
                ),
            },
        )],
        requested_fields=["case_id"],
    )
    assert result.document.fields == {}
    assert result.document.missing_fields == ("case_id",)

    recognized = page("Case ID: 31108240133089) which I had reported to Canara Bank")
    field = discover_fields([recognized])["case_id"]
    assert field.value == "31108240133089"
    assert recognized.lines[0].text[field.evidence.span.start:field.evidence.span.end] == field.value
    alphanumeric = assemble_envelope(
        document_id="case", provider_profile="cpu_node",
        pages=[PageAssembly(page=page("Complaint Case Number: RBI/0042-A9. More text"))],
        requested_fields=["case_id"],
    )
    assert alphanumeric.document.fields["case_id"].value == "RBI/0042-A9"


def test_repeated_model_and_labeled_emails_round_trip_as_one_field():
    p = page("Email ID: a@example.in, b@example.in", "Email: c@example.in")
    ctx = build_extraction_context(
        p, document_id="email", page_class="unknown", primary_script="Latn",
        target_fields=["email"], requested_only=True,
    )
    raw = _parse_extraction(json.dumps({"fields": [
        {"name": "email", "value": address, "confidence": 0.9, "line_indices": [0]}
        for address in ("a@example.in", "b@example.in")
    ]}), ctx)
    assert len(raw) == 2
    result = assemble_envelope(
        document_id="email", provider_profile="cpu_node",
        pages=[PageAssembly(page=p, raw_fields=raw)], requested_fields=["email"],
    )
    for envelope in (result, type(result).model_validate_json(result.model_dump_json())):
        assert list(envelope.document.fields) == ["email"]
        entries = envelope.document.fields["email"]
        assert {entry.value for entry in entries} == {
            "a@example.in", "b@example.in", "c@example.in",
        }
        for entry in entries:
            span = entry.evidence.span
            assert p.lines[span.line_index].text[span.start:span.end] == entry.value


def test_extracts_timestamp_without_a_label_and_preserves_signatory_evidence():
    p = page(
        "2026-12-14T18:09:04+05:30",
        "Subject:",
        "Transfer reversal",
        "Yours sincerely, Riya Shah",
        "M.D. & Co.: Accounts department",
    )
    fields = discover_fields(
        [p], requested_fields=["timestamp", "subject", "your_sincerely", "md_and_co"],
    )
    expected = {
        "timestamp": "2026-12-14T18:09:04+05:30",
        "subject": "Transfer reversal",
        "sender_name": "Riya Shah",
        "m_d_co": "Accounts department",
    }
    assert {name: field.value for name, field in fields.items()} == expected
    for field in fields.values():
        span = field.evidence.span
        assert p.lines[span.line_index].text[span.start:span.end] == field.value


def test_date_and_time_are_kept_out_of_the_amount_field():
    fields = discover_fields(
        [page("Amount: 14/12/2026", "Timestamp: 26:45:08", "NEFT UTR No: unavailable")],
        requested_fields=["amount", "timestamp", "neft_utr_no"],
    )
    assert fields == {}


def test_firm_name_in_signature_does_not_consume_the_next_line():
    fields = discover_fields(
        [page("Yours sincerely,", "MD and Co", "Chartered Accountants")],
        requested_fields=["md_and_co", "your_sincerely"],
    )
    assert {name: field.value for name, field in fields.items()} == {
        "md_and_co": "MD and Co",
        "sender_name": "MD and Co",
    }


def test_extracts_typed_fields_that_share_one_ocr_line():
    fields = discover_fields(
        [page("Transaction Date: 14/12/2026 Time: 18:09:04 Amount: 500")],
        requested_fields=["date", "timestamp", "amount"],
    )
    assert {name: field.value for name, field in fields.items()} == {
        "transaction_date": "14/12/2026",
        "time": "18:09:04",
        "amount": "500",
    }


def test_banking_value_checks_apply_to_both_model_and_label_candidates():
    p = page(
        "Account Number: 20-02-2025",
        "IFSC: - IDFB0042326 ON",
        "Contact Number: 9372805183",
    )
    raw = {
        name: RawField(name=name, value=value, confidence=0.99, line_indices=[line], discovered=True)
        for name, value, line in (
            ("account_number", "20-02-2025", 0),
            ("account_number_2", "IDFB0042326", 1),
            ("account_number_3", "9372805183", 2),
            ("ifsc_code", "- IDFB0042326 ON", 1),
        )
    }
    result = assemble_envelope(
        document_id="identifiers", provider_profile="cpu_node",
        pages=[PageAssembly(page=p, raw_fields=raw)], requested_fields=["account_number", "ifsc"],
    )

    assert result.document.missing_fields == ("account_number",)
    assert result.document.fields["ifsc"].value == "IDFB0042326"
    span = result.document.fields["ifsc"].evidence.span
    assert p.lines[1].text[span.start:span.end] == "IDFB0042326"


def test_validator_keeps_the_account_list_and_ignores_the_adjacent_date():
    from app.stages.s5_validators import run_validators

    p = page(
        "Account Number: 0001-2345-6789, 004567891234 20-02-2025",
        "Reference Number: 1234567890123456",
        "IFSC: - IDFB0042326 ON CONFIRMATION",
    )
    report = run_validators([p], validators=["account_number", "ifsc_code"])
    assert [hit.value for hit in report.hits_for("account_number")] == [
        "0001-2345-6789", "004567891234",
    ]
    assert [hit.normalized for hit in report.hits_for("account_number")] == [
        "000123456789", "004567891234",
    ]
    assert [hit.value for hit in report.hits_for("ifsc_code")] == ["IDFB0042326"]

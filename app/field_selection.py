"""Normalize user field lists and partition evidence-bearing extraction results."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from app.output_safety import is_safe_text

if TYPE_CHECKING:
    from app.contracts.envelope import Field


def field_name(label: str) -> str:
    """Stable Unicode field key derived from a label, without a name registry."""
    label = unicodedata.normalize("NFKC", label).casefold().strip()
    label = re.sub(r"^\s*\d+[.)]\s*", "", label)
    chars = [
        c if c == "_" or unicodedata.category(c)[0] in "LNM" else "_" for c in label
    ]
    return re.sub("_+", "_", "".join(chars)).strip("_")


def parse_requested_fields(value: str | Sequence[str]) -> tuple[str, ...]:
    """Ignore empty CSV entries; case, spacing and ordering do not change a request."""
    items = value.split(",") if isinstance(value, str) else value
    names = set()
    for item in items:
        if not item.strip():
            continue
        name = field_name(item)
        if not name or not any(unicodedata.category(c)[0] in "LN" for c in name):
            raise ValueError("Each requested field must contain letters or digits.")
        names.add(name)
    return tuple(sorted(names))


def _tokens(name: str) -> set[str]:
    # These are grammatical connectors, not a field-name or synonym registry.
    return {
        word
        for word in field_name(name).split("_")
        if word and word not in {"of", "the", "and"}
    }


# Version stored with results so a changed extractor does not serve stale values.
EXTRACTION_REVISION = "requested-safe-values-v20"

# Semantic aliases identify a concept, not a list of allowed output fields.
# Unknown/custom labels continue through the normal label-word matcher.
_ALIASES = {
    "recipient_name": (
        "recipient_name",
        "recipient",
        "addressee",
        "addressee_name",
        "name_of_addressee",
    ),
    "sender_name": (
        "sender_name",
        "sender",
        "signatory",
        "signatory_name",
        "author",
        "signed_by",
        "your_sincerely",
        "yours_sincerely",
    ),
    "recipient_designation": (
        "recipient_designation",
        "addressee_designation",
        "designation_of_addressee",
        "recipient_title",
    ),
    "sender_designation": (
        "sender_designation",
        "signatory_designation",
        "designation_of_sender",
        "sender_title",
    ),
    "case_id": (
        "case_id", "case_identifier", "case_number", "case_no",
        "complaint_case_id", "complaint_case_number", "complaint_case_no", "rbi_case_id",
    ),
    "mobile": ("mobile", "mobile_number", "mobile_no", "phone_number", "phone_no"),
    "email": ("email", "email_id", "email_address", "e_mail", "e_mail_id"),
    "postal_address": (
        "address",
        "postal_address",
        "physical_address",
        "mailing_address",
        "street_address",
    ),
    "letter_content": (
        "letter_content",
        "letter_body",
        "body_of_letter",
        "content_of_this_letter",
        "content",
        "message",
    ),
    "account_number": (
        "account_number", "account", "account_no", "acct_no", "acct_number",
        "a_c_number", "a_c_no", "a_c", "bank_account_number", "bank_account_no",
    ),
    "ifsc_code": ("ifsc_code", "ifsc", "branch_ifsc", "branch_ifsc_code"),
    "transaction_reference": (
        "transaction_reference", "utr_rrn", "utr", "utr_no", "utr_number", "rrn",
    ),
    "neft_utr_no": (
        "neft_utr_no", "neft_utr_number", "neft_utr",
        "neft_reference_no", "neft_reference_number",
    ),
    "timestamp": (
        "timestamp", "time_stamp", "date_time", "transaction_timestamp",
        "transaction_date_time", "txn_date_time", "date_and_time_of_transaction",
        "time", "transaction_time", "txn_time",
    ),
    "subject": ("subject", "sub", "re", "letter_subject", "email_subject"),
    "amount": ("amount", "transaction_amount", "amount_in_dispute"),
    "complaint_date": ("complaint_date", "date_of_complaint"),
    "transaction_date": ("transaction_date", "date_of_transaction", "txn_date", "value_date"),
    "md_and_co": ("md_and_co", "md_co", "m_d_co", "m_d_and_co", "md_and_company", "m_d_and_company"),
}


_OCCURRENCE_SUFFIX = re.compile(r"_(?:[2-9]|[1-9][0-9]+)$")


def occurrence_base(name: str) -> str:
    return _OCCURRENCE_SUFFIX.sub("", name)


def canonical_field(name: str) -> str:
    label = field_name(name)
    # Natural questions are hints about a field, never executable instructions.
    label = re.sub(r"^(?:what_is|what_are|find|extract|give_me)_", "", label)
    tokens = _tokens(label)
    base = occurrence_base(label)
    for canonical, aliases in _ALIASES.items():
        if any(tokens == _tokens(alias) for alias in aliases):
            return canonical
        if base != label and any(_tokens(base) == _tokens(alias) for alias in aliases):
            return canonical
    return "_".join(sorted(tokens))


def matches_field(candidate: str, requested: str) -> bool:
    wanted = field_name(requested)
    candidate_family, requested_family = (
        canonical_field(candidate),
        canonical_field(wanted),
    )
    if candidate_family == requested_family:
        return True
    if candidate_family == "neft_utr_no" and requested_family == "transaction_reference":
        return True
    if candidate_family in _ALIASES and requested_family in _ALIASES:
        return False  # Email addresses and postal addresses are distinct concepts.
    tokens = _tokens(wanted)
    return bool(tokens and tokens <= _tokens(candidate))


def group_fields(
    fields: Mapping[str, Field | list[Field]],
    requested: Sequence[str],
) -> dict[str, list[Field]]:
    """Filter before resolving ambiguity or ranking duplicate discoveries."""
    groups: dict[str, dict[str | None, Field]] = {}
    family_names: dict[str, str] = {}
    for name, entries in fields.items():
        if not is_safe_text(name):
            continue
        family = canonical_field(name)
        base = occurrence_base(name)
        if name not in requested:
            if base != name and base in fields and int(name[len(base) + 1:]) <= len(fields):
                name = base
            if family in _ALIASES and name not in requested:
                name = family if family in fields else family_names.setdefault(family, name)
        for field in entries if isinstance(entries, list) else [entries]:
            if field.value is not None and not is_safe_text(field.value):
                continue
            # An unsafe advisory value must not suppress clean OCR evidence.
            if field.normalized is not None and not is_safe_text(field.normalized):
                field = field.model_copy(update={"normalized": None})
            if any(
                text is not None and not is_safe_text(text)
                for text in (field.value_en, field.mt_engine)
            ):
                field = field.model_copy(update={"value_en": None, "mt_engine": None})
            group = groups.setdefault(name, {})
            previous = group.get(field.value)
            if previous is None or (
                field.validator_passed is True,
                field.validator_passed is not None,
                field.confidence,
            ) > (
                previous.validator_passed is True,
                previous.validator_passed is not None,
                previous.confidence,
            ):
                group[field.value] = field
    return {name: list(values.values()) for name, values in groups.items()}


def partition_fields(
    fields: Mapping[str, Field | list[Field]],
    requested: Sequence[str],
) -> tuple[dict[str, list[Field]], dict[str, Field], tuple[str, ...]]:
    """Return requested matches, remaining discoveries and explicitly missing names.

    Match normalized labels by their words (e.g. 'complainant name' matches
    'name_of_complainant'). Keep distinct values; repeated aliases of the same
    value use the best validated/confident evidence. Do not guess synonyms.
    """
    extracted: dict[str, list[Field]] = {}
    matched = set()
    entries = [
        (name, field)
        for name, values in fields.items()
        for field in (values if isinstance(values, list) else [values])
    ]
    for wanted in requested:
        candidates = [
            (name, field)
            for name, field in entries
            if matches_field(name, wanted)
        ]
        if wanted in {"date", "dated"}:
            labeled = [
                field for name, field in candidates if occurrence_base(name) == wanted
            ]
            if labeled:
                explicit = {
                    (field.evidence.page_no, field.evidence.span)
                    for field in labeled if field.source == "ocr_label"
                } or {(field.evidence.page_no, field.evidence.span) for field in labeled}
                candidates = [
                    (name, field) for name, field in entries
                    if (field.evidence.page_no, field.evidence.span) in explicit
                    and canonical_field(occurrence_base(name)) in {
                        wanted, "complaint_date", "transaction_date",
                    }
                ]
        # A broad request such as 'name' must not arbitrarily select a bank,
        # recipient or sender. Distinct occurrences within one concept remain.
        if (
            _tokens(wanted) in ({"name"}, {"designation"}, {"title"}, {"reference"})
            and len({canonical_field(name) for name, _ in candidates}) > 1
            and len({field.value for _, field in candidates}) > 1
        ):
            extracted[wanted] = []
            continue
        candidates.sort(
            key=lambda item: (
                item[1].validator_passed is not True,
                item[1].validator_passed is None,
                -item[1].confidence,
                item[1].evidence.page_no,
                item[1].evidence.span.line_index,
                item[0],
            )
        )
        values: dict[str, Field] = {}
        for name, field in candidates:
            if field.value is None:
                continue
            matched.add(name)
            values.setdefault(field.value, field)
        extracted[wanted] = list(values.values())
    other: dict[str, Field] = {}
    seen_other = set()
    for name, field in sorted(
        entries,
        key=lambda item: (item[1].validator_passed is not True, -item[1].confidence),
    ):
        identity = (canonical_field(name), field.value)
        if name not in matched and identity not in seen_other:
            other.setdefault(name, field)
            seen_other.add(identity)
    missing = tuple(name for name, values in extracted.items() if not values)
    return extracted, other, missing

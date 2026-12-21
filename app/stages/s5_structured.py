"""Find structured values within OCR text while retaining exact source offsets."""

from __future__ import annotations

import re
from collections.abc import Iterator

from app.contracts.envelope import Field
from app.contracts.ocr import OCRPage
from app.field_selection import canonical_field, field_name, occurrence_base
from app.stages.s5_validators import (
    DATE_PATTERNS,
    account_digits,
    account_length_class,
    account_value_matches,
    amount_value_match,
    ifsc_token_matches,
    labeled_account_spans,
    parse_indian_date,
)

EMAIL = re.compile(r"(?<![\w.+-])[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+(?:\.[\w-]+)+")
_CASE_LABEL = re.compile(
    r"\bcase[\s_]*(?:identifier|number|id|no)\b\.?\s*(?:is\s+|[:：#-]\s*)?",
    re.IGNORECASE,
)
_CASE_TOKEN = re.compile(r"[^\s,;]+")
_CASE_ID = re.compile(r"[^\W_]+(?:[-/_][^\W_]+)*")
# Long, digit-led IDs containing only digits and confusable letters need a reread.
_AMBIGUOUS_NUMBER = re.compile(r"\d[\dOoIiLlZzSsGgBb]+")
_CASE_TRAILING = ".,;:!?)]}"

_CLOCK = re.compile(
    r"(?P<hour>[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d(?:[.,]\d+)?)?"
    r"(?:[ \t]*(?P<meridiem>AM|PM)\b)?"
    r"(?:[ \t]*(?:Z\b|UTC\b|GMT\b|IST\b|[+-](?:[01]\d|2[0-3]):?[0-5]\d))?"
    r"(?![\w:+-]|[.,]\d)",
    re.IGNORECASE,
)
_DATE_TIME_SEPARATOR = re.compile(r"(?:[Tt]|,?\s+(?:at\s+)?)", re.IGNORECASE)
_REFERENCE = re.compile(r"[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*")
_DATED = re.compile(r"\bdated\s*[:：]?\s*", re.IGNORECASE)
_DATE_FIELDS = {"date", "dated", "complaint_date", "transaction_date"}
_REFERENCE_FIELDS = {"neft_utr_no", "transaction_reference"}
_BANK_IDENTIFIERS = {"account_number", "ifsc_code"}
VALUE_PATTERNS = (
    {"case_id", "email", "timestamp", "amount", "currency"}
    | _DATE_FIELDS | _REFERENCE_FIELDS | _BANK_IDENTIFIERS
)
_CURRENCY_CODE = re.compile(r"[A-Za-z]{3}(?![A-Za-z])")


def structured_family(name: str) -> str:
    base = occurrence_base(name)
    if base in _DATE_FIELDS or base == "amount":
        return base
    family = canonical_field(base)
    if family in _BANK_IDENTIFIERS:
        return family
    tokens = set(field_name(base).split("_"))
    if "currency" in tokens:
        return "currency"
    # Custom labels such as ``date of birth`` and ``filing date`` still have a
    # recognizable value type even though their names are open vocabulary.
    if "date" in tokens or "dated" in tokens:
        return "timestamp" if tokens.intersection({"time", "timestamp"}) else "date"
    if "ifsc" in tokens and not tokens.intersection({"name", "address"}):
        return "ifsc_code"
    if tokens.intersection({"number", "no", "num"}) and (
        tokens.intersection({"account", "acct"}) or {"a", "c"} <= tokens
    ):
        return "account_number"
    return canonical_field(name) if name != base else family


def _valid_account(value: str) -> bool:
    return account_length_class(account_digits(value)) is not None


def _dates_at_start(text: str) -> Iterator[re.Match[str]]:
    for pattern in DATE_PATTERNS:
        match = pattern.match(text)
        if match and parse_indian_date(match[0]).reason != "month":
            yield match


def _clock_match(text: str, start: int = 0) -> re.Match[str] | None:
    match = _CLOCK.match(text, start)
    if match and match["meridiem"] and not 1 <= int(match["hour"]) <= 12:
        return None
    return match


def _clock_after_date(text: str, date_match: re.Match[str]) -> re.Match[str] | None:
    separator = _DATE_TIME_SEPARATOR.match(text, date_match.end())
    if separator is None or not parse_indian_date(date_match[0]).ok:
        return None
    return _clock_match(text, separator.end())


def _timestamp_end(text: str) -> int | None:
    for date_match in _dates_at_start(text):
        time = _clock_after_date(text, date_match)
        if time:
            return time.end()
    time = _clock_match(text)
    return time.end() if time else None


def timestamp_spans(text: str) -> Iterator[tuple[int, int]]:
    for pattern in DATE_PATTERNS:
        for date_match in pattern.finditer(text):
            time = _clock_after_date(text, date_match)
            if time:
                yield date_match.start(), time.end()


def structured_spans(name: str, text: str) -> Iterator[tuple[int, int]]:
    family = structured_family(name)
    if family in _DATE_FIELDS:
        # OCR may retain a wrapper around the value, e.g. ``(21/12/1999)``.
        # Skip only leading presentation characters and keep the original
        # offsets so evidence still points into the untouched OCR.
        leading = len(text) - len(text.lstrip(" \t([{\"'"))
        for match in _dates_at_start(text[leading:]):
            yield leading + match.start(), leading + match.end()
            break
    elif family == "timestamp":
        end = _timestamp_end(text)
        if end is not None:
            yield 0, end
    elif family == "amount":
        match = amount_value_match(text)
        if match:
            end = match.end("mult") if match.group("mult") else match.end("num")
            yield 0, end
    elif family == "currency":
        leading = len(text) - len(text.lstrip(" \t([{\"'"))
        match = _CURRENCY_CODE.match(text, leading)
        if match:
            yield match.span()
    elif family in _REFERENCE_FIELDS:
        match = _REFERENCE.match(text)
        if (
            match
            and any(char.isdecimal() for char in match[0])
            and (match.end() == len(text) or text[match.end()] in " \t.,;:)]}")
        ):
            yield match.span()
    elif family == "account_number":
        yield from (match.span() for match in account_value_matches(text) if _valid_account(match[0]))
    elif family == "ifsc_code":
        yield from (match.span() for match in ifsc_token_matches(text))
    elif family == "email":
        yield from (match.span() for match in EMAIL.finditer(text))
    elif family == "case_id":
        label = _CASE_LABEL.match(text.lstrip())
        offset = len(text) - len(text.lstrip()) + (label.end() if label else 0)
        token = _CASE_TOKEN.match(text, offset)
        if token:
            value = token[0].rstrip(_CASE_TRAILING)
            digits = sum(char.isdecimal() for char in value)
            looks_damaged = (
                8 <= digits < len(value) and _AMBIGUOUS_NUMBER.fullmatch(value)
            )
            if digits and not looks_damaged and _CASE_ID.fullmatch(value):
                yield token.start(), token.start() + len(value)
    elif text:
        yield 0, len(text)


def labeled_case_spans(text: str) -> Iterator[tuple[int, int]]:
    for label in _CASE_LABEL.finditer(text):
        for start, end in structured_spans("case_id", text[label.end():]):
            yield label.end() + start, label.end() + end


def dated_spans(text: str) -> Iterator[tuple[int, int]]:
    for label in _DATED.finditer(text):
        for start, end in structured_spans("dated", text[label.end():]):
            yield label.end() + start, label.end() + end


def unreadable_case_value(text: str) -> bool:
    """Recognize a digit-bearing candidate that needs a second OCR pass."""
    text = text.lstrip()
    token = _CASE_TOKEN.match(text)
    return bool(
        token
        and any(char.isdecimal() for char in token[0])
        and not any(structured_spans("case_id", text))
    )


def has_unreadable_case_id(text: str) -> bool:
    return any(
        unreadable_case_value(text[label.end():]) for label in _CASE_LABEL.finditer(text)
    )


def clean_grounded_field(name: str, field: Field, page: OCRPage) -> Iterator[Field]:
    family = structured_family(name)
    if family not in VALUE_PATTERNS:
        yield field
        return
    if field.value is None or field.evidence.spans:
        return

    span = field.evidence.span
    line = page.line_by_index(span.line_index).text
    if family in {"email", "ifsc_code"}:
        source_ranges = set(structured_spans(name, line))
    elif family == "account_number":
        position = next(i for i, item in enumerate(page.lines) if item.line_index == span.line_index)
        previous = page.lines[position - 1].text if position else ""
        source_ranges = {
            (start, end) for start, end in labeled_account_spans(line, previous)
            if _valid_account(line[start:end])
        }
    elif family == "case_id":
        source_ranges = set(labeled_case_spans(line))
        if not source_ranges and _CASE_LABEL.search(line) is None:
            candidates = {
                (span.start + start, span.start + end)
                for start, end in structured_spans(name, line[span.start:span.end])
            }
            source_ranges = {
                (token.start(), token.start() + end)
                for token in _CASE_TOKEN.finditer(line)
                for start, end in structured_spans(name, token[0])
                if start == 0
            } & candidates
    elif family == "timestamp" and any(
        start <= span.start < end for start, end in timestamp_spans(line)
    ):
        source_ranges = set(timestamp_spans(line))
    else:
        # The OCR slice can be narrowed only when the model found the start of
        # a value, and the whole parsed token is present in the source line.
        if span.start and (line[span.start - 1].isalnum() or line[span.start - 1] in "/+"):
            return
        source_ranges = {
            (span.start + start, span.start + end)
            for start, end in structured_spans(name, line[span.start:])
        }
    for start, end in sorted(source_ranges):
        if span.start <= start < end <= span.end:
            evidence = field.evidence.model_copy(update={
                "span": span.model_copy(update={"start": start, "end": end}),
            })
            yield field.model_copy(update={"value": line[start:end], "evidence": evidence})

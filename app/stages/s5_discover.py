"""Open-vocabulary field discovery from OCR labels, without a model or allowlist.

This complements semantic model extraction. It copies explicit ``Label: value``
pairs, including labels whose value occupies the next nearby OCR line. It does
not pretend that arbitrary narrative text can be understood without a model.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence

from app.contracts.envelope import Evidence, Field, FieldFlag
from app.contracts.ocr import OCRLine, OCRPage, TextSpan
from app.field_selection import (
    canonical_field,
    field_name,
    matches_field,
    occurrence_base,
)
from app.stages.s5_evidence import field_from_spans
from app.stages.s5_letter import discover_letter_fields
from app.stages.s5_structured import (
    VALUE_PATTERNS,
    dated_spans,
    labeled_case_spans,
    structured_family,
    structured_spans,
    timestamp_spans,
)

# Separate multiple form cells only at explicit layout separators. A lone colon
# inside a URL, time or value is not treated as a second label.
_NUMBERED_LABEL = re.compile(r"^\s*\d+[.)]\s+([^:：]+)$")
_CELL = re.compile(r"(?:^|[;\t]| {2,})([^:：\n;\t]{1,80})[:：]")

_TYPED_LABEL = (
    r"(?:(?:transaction|txn)\s+)?(?:time\s*stamp|date\s*(?:&|and|/)\s*time|time|date)"
    r"|(?:neft\s+)?utr(?:\s*(?:no\b|number\b|#))?"
    r"|(?:transaction\s+)?amount"
    r"|(?:bank\s+)?(?:account|acct|a\s*/\s*c)(?:\s*(?:number\b|no\b|#))?"
    r"|ifsc(?:\s+code)?"
    r"|dated"
)
_INLINE_LABEL = re.compile(
    rf"^\s*(?:\d+[.)]\s+)?({_TYPED_LABEL}|(?:subject|sub\.?|re)\s*(?=[:：–—-]))"
    r"(?=\s|[.:：#–—-]|$)\.?\s*(?:[:：#–—-]\s*)?",
    re.IGNORECASE,
)
_TYPED_CELL = re.compile(rf"(?<!\w)({_TYPED_LABEL})\.?\s*[:：]", re.IGNORECASE)


def _cell_matches(text: str) -> list[re.Match[str]]:
    matches = [
        match for match in _CELL.finditer(text)
        if any(char.isalpha() for char in match[1])
    ]
    for typed in _TYPED_CELL.finditer(text):
        if not any(match.start() <= typed.start() < match.end() for match in matches):
            matches.append(typed)
    return sorted(matches, key=lambda match: match.start())


def _same_row_value(label: OCRLine, value: OCRLine) -> bool:
    top, bottom = min(label.bbox[1::2]), max(label.bbox[1::2])
    other_top, other_bottom = min(value.bbox[1::2]), max(value.bbox[1::2])
    overlap = min(bottom, other_bottom) - max(top, other_top)
    return (
        abs(
            math.atan2(label.bbox[3] - label.bbox[1], label.bbox[2] - label.bbox[0])
            - math.atan2(value.bbox[3] - value.bbox[1], value.bbox[2] - value.bbox[0])
        )
        <= math.radians(10)
        and overlap > 0
        and overlap >= min(bottom - top, other_bottom - other_top) * 0.5
        and min(value.bbox[0::2]) >= max(label.bbox[0::2])
    )


def add_discovered(fields: dict[str, Field], name: str, candidate: Field) -> None:
    """Keep distinct occurrences rather than discarding all but the best value."""
    base = occurrence_base(name)
    if base != name and base in fields and int(name[len(base) + 1:]) <= len(fields) + 1:
        name = base
    key, occurrence = name, 2
    while key in fields:
        if fields[key].value == candidate.value:
            return
        key = f"{name}_{occurrence}"
        occurrence += 1
    fields[key] = candidate


def discover_fields(
    pages: Sequence[OCRPage],
    existing: Mapping[str, Field] | None = None,
    requested_fields: Sequence[str] = (),
) -> dict[str, Field]:
    """Copy labeled values, preserving OCR text, locations and repeated values.

    Existing validator/model fields retain their checks and preferred names.
    Additional occurrences get numeric suffixes. Unvalidated discoveries always
    have ``validator_passed=None`` and ``source='ocr_label'``.
    """
    fields = dict(existing or {})
    claimed = {
        (field.evidence.page_no, span.line_index)
        for field in fields.values()
        if field.source in {"lookup_table", "regex_validator"}
        for span in (field.evidence.spans or (field.evidence.span,))
    }
    inline_spans = {
        name: find_spans
        for name, find_spans in (
            ("case_id", labeled_case_spans), ("dated", dated_spans), ("timestamp", timestamp_spans)
        )
        if not requested_fields or any(matches_field(name, wanted) for wanted in requested_fields)
    }
    for page in sorted(pages, key=lambda p: p.page_no):
        for name, candidate in discover_letter_fields(page, requested_fields=requested_fields).items():
            add_discovered(fields, name, candidate)
        lines = page.lines
        for position, line in enumerate(lines):
            if line.confidence < 0.8:
                continue
            for name, find_spans in inline_spans.items():
                for start, end in find_spans(line.text):
                    add_discovered(fields, name, field_from_spans(
                        page, [TextSpan(line_index=line.line_index, start=start, end=end)],
                        source="ocr_label", confidence=0.85,
                    ))
            matches = _cell_matches(line.text)
            inline = _INLINE_LABEL.match(line.text)
            if inline and not any(match.end() == inline.end() for match in matches):
                name = field_name(inline[1])
                family = structured_family(name)
                if (
                    not matches
                    or family not in {"account_number", "ifsc_code"}
                    or (
                        family == structured_family(matches[0][1])
                        and any(structured_spans(name, line.text[inline.end():]))
                    )
                ):
                    matches = [inline, *(match for match in matches if match.start() >= inline.end())]
            if not matches:
                numbered = _NUMBERED_LABEL.fullmatch(line.text)
                if numbered:
                    matches = [numbered]
                elif (
                    (page.page_no, line.line_index) not in claimed
                    and sum(
                        1
                        for peer in lines
                        if peer is line
                        or _same_row_value(line, peer)
                        or _same_row_value(peer, line)
                    )
                    < 3
                    and len(line.text) <= 60
                    and len(line.text.split()) <= 6
                    and not any(c.isdigit() for c in line.text)
                    and not re.search(r"[.,!?;]", line.text)
                    and position + 1 < len(lines)
                    and (
                        _same_row_value(line, lines[position + 1])
                        or (
                            canonical_field(line.text) != "md_and_co"
                            and any(
                                matches_field(line.text, wanted)
                                and matches_field(wanted, line.text)
                                for wanted in requested_fields
                            )
                        )
                    )
                ):
                    plain_label = re.fullmatch(r"(.+)", line.text)
                    if plain_label:
                        matches = [plain_label]
            for number, match in enumerate(matches):
                label = match.group(1).strip()
                if not any(unicodedata.category(c).startswith("L") for c in label):
                    continue
                name = field_name(label)
                if not name or (requested_fields and not any(
                    matches_field(name, wanted) for wanted in requested_fields
                )):
                    continue
                end = (
                    matches[number + 1].start()
                    if number + 1 < len(matches)
                    else len(line.text)
                )
                start = match.end()
                while start < end and line.text[start].isspace():
                    start += 1
                while end > start and line.text[end - 1].isspace():
                    end -= 1
                source = line
                if start == end and len(matches) == 1 and position + 1 < len(lines):
                    # A label-only line may have a value directly below it. Avoid
                    # treating a distant line or the next label as its value.
                    following = lines[position + 1]
                    y_bottom = max(line.bbox[1::2])
                    y_top = min(following.bbox[1::2])
                    height = max(line.bbox[1::2]) - min(line.bbox[1::2])
                    aligned = abs(
                        min(line.bbox[0::2]) - min(following.bbox[0::2])
                    ) <= max(height * 2, 20)
                    if (
                        following.confidence >= 0.8
                        and (
                            not _cell_matches(following.text)
                            or (
                                structured_family(name) in VALUE_PATTERNS
                                and any(structured_spans(name, following.text.lstrip()))
                            )
                        )
                        and not _NUMBERED_LABEL.fullmatch(following.text)
                        and (
                            _same_row_value(line, following)
                            or (
                                aligned and 0 <= y_top - y_bottom <= max(height * 2, 20)
                            )
                        )
                    ):
                        source = following
                        start = len(source.text) - len(source.text.lstrip())
                        end = len(source.text.rstrip())
                if end <= start:
                    continue
                for left, right in structured_spans(name, source.text[start:end]):
                    candidate = Field(
                        value=source.text[start + left : start + right],
                        confidence=min(source.confidence, 0.85),
                        source="ocr_label",
                        validator_passed=None,
                        evidence=Evidence(
                            page_no=page.page_no,
                            bbox=list(source.bbox),
                            span=TextSpan(
                                line_index=source.line_index, start=start + left, end=start + right
                            ),
                        ),
                        flags=(FieldFlag.HANDWRITTEN_SOURCE,)
                        if source.is_handwritten
                        else (),
                    )
                    add_discovered(fields, name, candidate)
    return fields

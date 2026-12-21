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

from rapidfuzz.distance import Levenshtein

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

# Separate labels at explicit layout separators. A lone colon inside a URL,
# time or value is not treated as a second label.
_NUMBERED_LABEL = re.compile(r"^\s*\d+[.)]\s+([^:：]+)$")
# A label can be embedded in prose after a comma or inside a parenthetical, not
# only at the start of a line or after a wide cell gap. Recognising those
# boundaries lets a preceding value stop before nested fields such as
# ``(Branch Name: ...)`` without naming any particular field.
_CELL = re.compile(
    r"(?:^|[;,\t(\[{]| {2,})([^:：\n;,\t()\[\]{}]{1,80})[:：]"
)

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


def _requested_prefix(
    text: str, requested_fields: Sequence[str]
) -> re.Match[str] | None:
    """Find a requested label at the start of an unseparated label/value line.

    OCR sometimes emits ``Claimed Sum INR 97,365.00`` as one line instead of
    separate table cells or a colon pair. The requested name supplies the
    boundary; the extracted value still comes verbatim from the OCR line.
    """
    for requested in requested_fields:
        words = field_name(requested).split("_")
        if not words:
            continue
        label = r"[\W_]+?".join(re.escape(word) for word in words)
        pattern = re.compile(
            r"^\s*(" + label + r")(?=\s*[:：|–—-]|\s+)(?:\s*[:：|–—-]\s*|\s+)",
            re.IGNORECASE,
        )
        match = pattern.match(text)
        if match:
            return match
    return None


def _requested_inline_matches(
    text: str, requested_fields: Sequence[str]
) -> list[re.Match[str]]:
    """Find requested ``Label:`` pairs anywhere in an OCR line.

    Narrative OCR often places a requested field after prose such as
    ``denominated in Account Currency: INR``. The normal cell parser cannot
    infer that boundary without the caller's requested label.
    """
    matches: list[re.Match[str]] = []
    for requested in requested_fields:
        words = field_name(requested).split("_")
        if not words:
            continue
        label = r"[\W_]+?".join(re.escape(word) for word in words)
        pattern = re.compile(
            r"(?<![\w])(" + label + r")(?=\s*[:：=])\s*[:：=]\s*",
            re.IGNORECASE,
        )
        matches.extend(pattern.finditer(text))
    return matches


def _requested_label(label: str, requested_fields: Sequence[str]) -> bool:
    """Whether an OCR label names a requested field, allowing small OCR typos."""
    candidate = field_name(label)
    compact_candidate = candidate.replace("_", "")
    for requested in requested_fields:
        wanted = field_name(requested)
        if matches_field(candidate, wanted):
            return True
        compact_wanted = wanted.replace("_", "")
        # Fuzzy matching is only for reasonably long labels: allowing one edit
        # in a short identifier like PAN or IFSC would create false matches.
        if len(compact_wanted) >= 8 and Levenshtein.distance(
            compact_candidate, compact_wanted
        ) <= min(3, max(1, math.ceil(len(compact_wanted) * 0.18))):
            return True
    return False


def _requested_output_name(label: str, requested_fields: Sequence[str]) -> str:
    """Use the requested spelling as the key when OCR slightly misread a label."""
    candidate = field_name(label)
    for requested in requested_fields:
        wanted = field_name(requested)
        if not matches_field(candidate, wanted) and _requested_label(label, (wanted,)):
            return wanted
    return candidate


def _bounded_value_end(text: str, start: int, end: int) -> int:
    """Trim prose spillover and dangling layout punctuation from a value.

    Values inside prose often sit in parentheses and are followed by more
    narrative on the same OCR line. Stop at an unmatched closing delimiter;
    likewise, don't include an unmatched opening delimiter that belongs to a
    nested label beginning at the next value boundary.
    """
    value = text[start:end]
    stack: list[str] = []
    closing_for = {"(": ")", "[": "]", "{": "}"}
    for offset, char in enumerate(value):
        if char in closing_for:
            stack.append(char)
        elif char in ")]}":
            if stack and closing_for[stack[-1]] == char:
                stack.pop()
            else:
                value = value[:offset]
                break

    value = value.rstrip()
    while value and value[-1] in "([{":
        value = value[:-1].rstrip()
    while value and value[-1] in ",;:!?":
        value = value[:-1].rstrip()
    if value.endswith(".") and (len(value) == 1 or not value[-2].isdigit()):
        value = value[:-1].rstrip()
    return start + len(value)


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
            requested_value_line: OCRLine | None = None
            matches = _cell_matches(line.text)
            prefix = _requested_prefix(line.text, requested_fields)
            if prefix and not any(match.start() == prefix.start() for match in matches):
                matches.insert(0, prefix)
            for requested_match in _requested_inline_matches(line.text, requested_fields):
                label_start, label_end = requested_match.span(1)
                if not any(
                    match.start(1) < label_end and label_start < match.end(1)
                    for match in matches
                ):
                    matches.append(requested_match)
            matches.sort(key=lambda match: match.start())
            is_requested_line = _requested_label(line.text.strip(), requested_fields)
            if line.confidence < 0.8 and not (
                is_requested_line
                or any(
                    _requested_label(match.group(1), requested_fields)
                    for match in matches
                )
            ):
                continue
            for name, find_spans in inline_spans.items():
                for start, end in find_spans(line.text):
                    add_discovered(fields, name, field_from_spans(
                        page, [TextSpan(line_index=line.line_index, start=start, end=end)],
                        source="ocr_label", confidence=0.85,
                    ))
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
                elif (page.page_no, line.line_index) not in claimed and position + 1 < len(lines):
                    plain_label = re.fullmatch(r"(.+)", line.text)
                    row_values = [
                        peer for peer in lines
                        if peer is not line
                        and _same_row_value(line, peer)
                        and not _cell_matches(peer.text)
                        and not _NUMBERED_LABEL.fullmatch(peer.text)
                    ]
                    requested_value_line = min(
                        row_values,
                        key=lambda peer: min(peer.bbox[0::2]) - max(line.bbox[0::2]),
                        default=None,
                    )
                    following = requested_value_line or lines[position + 1]
                    peers = sum(
                        1
                        for peer in lines
                        if peer is line
                        or _same_row_value(line, peer)
                        or _same_row_value(peer, line)
                    )
                    requested_neighbor = (
                        plain_label is not None
                        and _requested_label(plain_label[1].strip(), requested_fields)
                        and requested_value_line is not None
                    )
                    conservative_neighbor = (
                        peers < 3
                        and len(line.text) <= 60
                        and len(line.text.split()) <= 6
                        and not any(c.isdigit() for c in line.text)
                        and not re.search(r"[.,!?;]", line.text)
                        and (
                            _same_row_value(line, following)
                            or (
                                canonical_field(line.text) != "md_and_co"
                                and any(
                                    matches_field(line.text, wanted)
                                    and matches_field(wanted, line.text)
                                    for wanted in requested_fields
                                )
                            )
                        )
                    )
                    if plain_label and (requested_neighbor or conservative_neighbor):
                        matches = [plain_label]
            for number, match in enumerate(matches):
                label = match.group(1).strip()
                if not any(unicodedata.category(c).startswith("L") for c in label):
                    continue
                name = _requested_output_name(label, requested_fields)
                if not name or (requested_fields and not _requested_label(label, requested_fields)):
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
                end = _bounded_value_end(line.text, start, end)
                source = line
                if start == end and len(matches) == 1 and position + 1 < len(lines):
                    # A label-only line may have a value directly below it. Avoid
                    # treating a distant line or the next label as its value.
                    following = requested_value_line or lines[position + 1]
                    y_bottom = max(line.bbox[1::2])
                    y_top = min(following.bbox[1::2])
                    height = max(line.bbox[1::2]) - min(line.bbox[1::2])
                    aligned = abs(
                        min(line.bbox[0::2]) - min(following.bbox[0::2])
                    ) <= max(height * 2, 20)
                    if (
                        (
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
                        end = _bounded_value_end(source.text, start, end)
                if end <= start:
                    continue
                for left, right in structured_spans(name, source.text[start:end]):
                    flags = []
                    if source.is_handwritten:
                        flags.append(FieldFlag.HANDWRITTEN_SOURCE)
                    if source.confidence < 0.85:
                        flags.append(FieldFlag.LOW_CONFIDENCE)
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
                        flags=tuple(flags),
                    )
                    add_discovered(fields, name, candidate)
    return fields

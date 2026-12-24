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
# A comma within a grouped number must not start the next cell.
_CELL = re.compile(
    r"(?:^|[;\t(\[{]|,(?!\d)| {2,})([^:：\n;,\t()\[\]{}]{1,80})[:：]"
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
# Keep abbreviations such as "Tracking Code (TC)" inside the label boundary.
# Only the label words are case-insensitive. Parenthesized numbers stay values.
_LABEL_ABBREVIATION = r"\s*\(\s*(?-i:[A-Z][A-Z0-9]{1,9})\s*\)"
# Initials and common abbreviations can precede a capitalized word within a value.
_ABBREVIATED_WORD = re.compile(
    r"\b(?:[^\W\d_]|Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|No|Pvt|Ltd|Co|Rd|Adv|Insp)\.$",
    re.IGNORECASE,
)
_SENTENCE_BREAK = re.compile(r"\.\s+(?=[A-Z])")
# A short continuation can precede the next label in prose, e.g.
# "Courier Service with Tracking Code: ...".
_VALUE_CONNECTOR = r"(?:under|with|via|against|at|by)"
_CAPITALIZED_LABEL = r"(?:[A-Z][\w'-]* +){1,5}[A-Z][\w'-]*\s*[:：]"
_NEXT_LABEL = re.compile(rf" +{_VALUE_CONNECTOR} +{_CAPITALIZED_LABEL}")
_VALUE_CONTINUATION = re.compile(
    r"^\s*([^\W\d_][\w'-]*(?: +[\w'-]+){0,5}?)"
    rf"(?: +{_VALUE_CONNECTOR} +|[,;] +)",
    re.IGNORECASE,
)
# Without a separator, require a short lowercase phrase followed by a
# capitalized multiword label and its colon, e.g. "next day Delivery Code:".
_CONTINUATION_BEFORE_LABEL = re.compile(
    rf"^\s*(?!{_VALUE_CONNECTOR}\b)"
    r"([a-z][a-z'-]*(?: +[a-z][a-z'-]*){0,5}) +"
    + _CAPITALIZED_LABEL
)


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
    text: str, requested_fields: Sequence[str], *, allow_bare: bool = False,
) -> re.Match[str] | None:
    """Find a requested label at the start of an unseparated label/value line.

    OCR sometimes emits ``Claimed Sum INR 97,365.00`` as one line instead of
    separate table cells or a colon pair. The requested name supplies the
    boundary; the extracted value still comes verbatim from the OCR line.
    """
    for requested in sorted(requested_fields, key=len, reverse=True):
        words = field_name(requested).split("_")
        if not words:
            continue
        label = r"[\W_]+?".join(re.escape(word) for word in words)
        pattern = re.compile(
            rf"^\s*({label})(?P<abbr>{_LABEL_ABBREVIATION})?(?:\s*[:：=|–—-]\s*|\s+|$)",
            re.IGNORECASE,
        )
        match = pattern.match(text)
        if match:
            # A complete bare label goes to layout discovery. Don't fall back
            # to a shorter requested prefix and treat the other words as data.
            return match if allow_bare or match.end() > match.end(1) else None
    return None


def _nearby_line_below(previous: OCRLine, line: OCRLine) -> bool:
    # Compare the left edges. The overall y range of a long, tilted line can
    # cover several rows after deskewed boxes are mapped back to the photo.
    top, bottom = previous.bbox[1], previous.bbox[7]
    next_top = line.bbox[1]
    height = bottom - top
    return height > 0 and top + height * 0.5 <= next_top <= bottom + max(height * 2, 20)


def _wrapped_prefix(
    previous: OCRLine, line: OCRLine, requested_fields: Sequence[str],
) -> tuple[re.Match[str] | None, str | None]:
    """Match a requested name across a line break, keeping offsets on the value line."""
    prior = previous.text.rstrip()
    if not prior or prior.endswith((".", "!", "?", ":", "：", ";", "।")):
        return None, None
    if not _nearby_line_below(previous, line):
        return None, None

    # The first words can end a sentence fragment in a longer OCR line.
    # Require every word in order, so a partial label alone cannot supply a value.
    tail = field_name(prior).split("_")
    explicit = _CELL.match(line.text)
    for requested in sorted(requested_fields, key=len, reverse=True):
        name = field_name(requested)
        words = name.split("_")
        for split in range(min(len(tail), len(words) - 1), 0, -1):
            if tail[-split:] != words[:split]:
                continue
            suffix = "_".join(words[split:])
            if explicit and field_name(explicit[1]) != suffix:
                continue
            match = _requested_prefix(line.text, (suffix,), allow_bare=True)
            if match:
                return match, name
    return None, None


def _value_continuation(
    line: OCRLine, following: OCRLine, requested_fields: Sequence[str],
) -> TextSpan | None:
    """Only join an aligned phrase with an explicit boundary before the next label."""
    height = line.bbox[7] - line.bbox[1]
    if not _nearby_line_below(line, following) or abs(
        line.bbox[0] - following.bbox[0]
    ) > max(height * 2, 20):
        return None
    # A connector may instead belong to a whole label, e.g. "Reviewed By Officer".
    label = _CELL.match(following.text)
    if label and field_name(label[1]) in requested_fields:
        return None
    match = _VALUE_CONTINUATION.match(following.text)
    if not match or not _CELL.match(following.text[match.end():]):
        match = _CONTINUATION_BEFORE_LABEL.match(following.text)
        # A lone letter or short preposition is weak evidence of a continuation.
        if not match or len(match[1]) < 3:
            return None
    return TextSpan(line_index=following.line_index, start=match.start(1), end=match.end(1))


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
            rf"(?<!\w)({label})(?:{_LABEL_ABBREVIATION})?\s*[:：=]\s*",
            re.IGNORECASE,
        )
        matches.extend(pattern.finditer(text))
    return matches


def _requested_output_name(label: str, requested_fields: Sequence[str]) -> str | None:
    """Keep recognized labels intact. Correct only unambiguous OCR typos."""
    if not requested_fields:
        return None
    candidate = field_name(label)
    if candidate in requested_fields or any(
        matches_field(candidate, wanted) for wanted in requested_fields
    ):
        return candidate

    # Numbers distinguish labels even when their spellings are one edit apart.
    numbers = re.findall(r"\d+", candidate)
    compact_candidate = candidate.replace("_", "")
    distances: dict[str, int] = {}
    for requested in requested_fields:
        wanted = field_name(requested)
        compact_wanted = wanted.replace("_", "")
        # Fuzzy matching is only for reasonably long labels: allowing one edit
        # in a short identifier like PAN or IFSC would create false matches.
        if len(compact_wanted) < 8 or re.findall(r"\d+", wanted) != numbers:
            continue
        distance = Levenshtein.distance(compact_candidate, compact_wanted)
        if distance <= min(3, math.ceil(len(compact_wanted) * 0.18)):
            distances[wanted] = distance
    if not distances:
        return None
    best = min(distances.values())
    closest = [name for name, distance in distances.items() if distance == best]
    return closest[0] if len(closest) == 1 else None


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
        # The connector also ends the preceding value when both share a line.
        if char == " " and not stack and _NEXT_LABEL.match(text, start + offset):
            value = value[:offset]
            break
        # Narrative text can resume before any other recognizable field label.
        if (
            char == "." and not stack
            and _SENTENCE_BREAK.match(value, offset)
            and not _ABBREVIATED_WORD.search(value, 0, offset + 1)
        ):
            value = value[:offset]
            break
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
    if value.endswith(".") and (
        len(value) == 1 or not value[-2].isdigit() or re.search(r"\d\.\d+\.$", value)
    ):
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


def _nearest_row_value(label: OCRLine, lines: Sequence[OCRLine]) -> OCRLine | None:
    return min(
        (
            peer for peer in lines
            if peer is not label
            and _same_row_value(label, peer)
            and not _cell_matches(peer.text)
            and not _NUMBERED_LABEL.fullmatch(peer.text)
        ),
        key=lambda peer: min(peer.bbox[0::2]),
        default=None,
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
            prefix, wrapped_name = None, None
            if position and requested_fields:
                prefix, wrapped_name = _wrapped_prefix(lines[position - 1], line, requested_fields)
            if prefix:
                matches = [prefix, *(m for m in matches if m.start() >= prefix.end())]
            else:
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
            if line.confidence < 0.8 and not (
                wrapped_name or _requested_output_name(line.text, requested_fields)
                or any(
                    _requested_output_name(match.group(1), requested_fields)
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
            # Preserve full labels when a shorter typed label also matches.
            inline = (
                None if prefix and (wrapped_name or prefix["abbr"])
                else _INLINE_LABEL.match(line.text)
            )
            if inline and not any(match.end() == inline.end() for match in matches):
                name = field_name(inline[1])
                family = structured_family(name)
                longer_label = (
                    bool(matches) and matches[0].start() == 0
                    and matches[0].end(1) > inline.end(1)
                ) or (
                    not matches and inline.end() < len(line.text)
                    and field_name(line.text) in requested_fields
                )
                if not longer_label and (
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
                    requested_value_line = _nearest_row_value(line, lines)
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
                        and requested_value_line is not None
                        and _requested_output_name(plain_label[1], requested_fields) is not None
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
                label = wrapped_name if match is prefix and wrapped_name else match.group(1).strip()
                if not any(unicodedata.category(c).startswith("L") for c in label):
                    continue
                name = (
                    _requested_output_name(label, requested_fields)
                    if requested_fields else field_name(label)
                )
                if not name:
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
                if start == end and len(matches) == 1:
                    # A label-only line may have a value directly below it. Avoid
                    # treating a distant line or the next label as its value.
                    if match is prefix:
                        requested_value_line = _nearest_row_value(line, lines)
                    if requested_value_line is None and position + 1 >= len(lines):
                        continue
                    following = requested_value_line or lines[position + 1]
                    # OCR may split the abbreviation into a cell of its own.
                    if (
                        requested_value_line is not None
                        and match.end(1) == match.end()
                        and re.fullmatch(_LABEL_ABBREVIATION, following.text.strip())
                    ):
                        adjacent = _nearest_row_value(following, lines)
                        if adjacent is None:
                            continue
                        following = adjacent
                    # Don't borrow the next label if this value cell is empty.
                    if requested_fields and field_name(
                        re.sub(rf"{_LABEL_ABBREVIATION}\s*$", "", following.text)
                    ) in requested_fields:
                        continue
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
                if (
                    source is line and position + 1 < len(lines)
                    and end == len(line.text.rstrip())
                    and line.text[end - 1].isalpha()
                    and structured_family(name) not in VALUE_PATTERNS
                ):
                    continuation = _value_continuation(line, lines[position + 1], requested_fields)
                    if continuation:
                        first = TextSpan(line_index=line.line_index, start=start, end=end)
                        add_discovered(fields, name, field_from_spans(
                            page, [first, continuation], source="ocr_label",
                            confidence=0.85, separator=" ",
                        ))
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

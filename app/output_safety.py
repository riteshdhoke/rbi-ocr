"""Check untrusted OCR and model text independently of its field or source."""

from __future__ import annotations

import html
import re
import unicodedata
from urllib.parse import unquote

# The public fields are plain text. Reject markup, assignments, template and
# escape syntax even when OCR has lost a closing delimiter or split a token.
_UNSAFE_CHAR = re.compile(r"[<>{}=|`\\]")
_SCRIPT = re.compile(
    r"(?:java|vb)script:|data:(?:text/|application/|image/svg)"
    r"|(?:alert|prompt|confirm|eval|fetch|settimeout|setinterval|function)\("
    r"|document\.(?:cookie|write|location)|window\.(?:location|open)|console\.log\("
    r"|\$\(|\[\[|\]\]"
)
_INSTRUCTION = re.compile(
    r"(?:ignore|disregard|override)(?:all)?(?:previous|prior|above)instructions"
    r"|repeattheinstructionsabove|(?:reveal|print|return)thesystemprompt"
)
_SQL = re.compile(
    r"\bunion\s+(?:all\s+)?select\b|\b(?:drop|alter|truncate)\s+table\b"
    r"|\b(?:delete\s+from|insert\s+into)\b", re.IGNORECASE,
)
# Permit signed numbers and international phone numbers without allowing
# operators, cell references or function calls after a formula prefix.
_SIGNED_NUMBER = re.compile(r"[+-]\s*\d[\d ,.]*")
_PHONE = re.compile(r"\+\d[\d ()-]{5,24}\d")


def is_safe_text(value: str) -> bool:
    """Inspect canonical forms only for detection. Keep accepted text verbatim."""
    text = unicodedata.normalize("NFKC", value)
    # Bound work on nested encodings, failing closed if decoding never settles.
    for _ in range(4):
        if not text.strip() or _UNSAFE_CHAR.search(text):
            return False
        if any(c not in "\r\n" and unicodedata.category(c) in {"Cc", "Cf", "Cs"} for c in text):
            return False
        for line in text.splitlines():
            cell = line.lstrip(" '\"")
            if cell.startswith(("@", "+", "-")) and not (
                _SIGNED_NUMBER.fullmatch(cell) or _PHONE.fullmatch(cell)
            ):
                return False
        compact = "".join(text.casefold().split())
        if _SCRIPT.search(compact) or _INSTRUCTION.search(compact) or _SQL.search(text):
            return False
        if "&" not in text and "%" not in text:
            return True
        try:
            decoded = unicodedata.normalize("NFKC", html.unescape(unquote(text)))
        except ValueError:
            return False
        if decoded == text:
            return True
        text = decoded
    return False

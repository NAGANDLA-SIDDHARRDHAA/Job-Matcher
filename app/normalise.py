"""Text normalisation and content hashing.

normalise_text() is the ONE place that cleans description text. Its output is used for
  (1) the stored `description` column (search_tsv is generated from it),
  (2) the content hash, and
  (3) the text that is embedded.
collapse_ws() is the whitespace-only step used for title, company and location. It is also
the first and last step of normalise_text(), so it is a subset of it, not a second normaliser.
camelCase terms (PostgreSQL, JavaScript) are never split. Lowercasing happens only in the hash.
"""
import hashlib
import html
import re

_CONTROL = re.compile(r"[\x00-\x1f\x7f]")  # includes \n, \r, \t, and the \x1f hash separator
_ODD_SPACES = str.maketrans({"\u2028": " ", "\u2029": " ", "\xa0": " "})
_WS = re.compile(r"\s+")
_TAG = re.compile(r"<[A-Za-z/!][^>]*>")
# Only entities that end with ";" (so "R&D" or "&copy" without a semicolon are left alone).
_ENTITY = re.compile(r"&(?:#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[A-Za-z][A-Za-z0-9]{1,31});")
_LEADING_JD = re.compile(r"^\s*job description(?![a-z])\s*[:\-]?\s*", re.IGNORECASE)

# Dotted tech names that must not be split after a dot: Node.Js, React.Js, ASP.NET, ...
SAFE_AFTER = {"Js", "Net", "Io", "Ai", "Py", "Ts", "Sh", "Rb", "Cs", "Php"}
_URL = re.compile(r"(?:https?://|www\.)\S+")
# Rule 1: 2+ lowercase letters, then [.!?:], then a Capitalised word ("firm.Job" -> "firm. Job").
_AFTER_WORD = re.compile(r"(?<=[a-z]{2})([.!?:])(?=([A-Z][a-z]+)\b)")
# Rule 2: a closing bracket after a lowercase word ("etc).Experience").
_AFTER_BRACKET = re.compile(r"(?<=[a-z]{2}[)\]])([.!?:])(?=([A-Z][a-z]+)\b)")
# Rule 3: a lowercase word of 4+ letters, then [.!?] and a lone A or I ("skills.A candidate").
_LONE_LETTER = re.compile(r"(?<=[a-z]{4})([.!?])(?=[AI]\s)")


def collapse_ws(text) -> str:
    """Replace control characters, U+2028, U+2029 and NBSP with spaces, collapse whitespace."""
    if text is None:
        return ""
    text = _CONTROL.sub(" ", str(text)).translate(_ODD_SPACES)
    return _WS.sub(" ", text).strip()


def _add_spaces(text: str) -> str:
    urls = []

    def keep(m):
        urls.append(m.group(0))
        return f"\x00{len(urls) - 1}\x00"

    text = _URL.sub(keep, text)  # mask URLs so dots inside them are never touched

    def word_rule(m):
        return m.group(1) if m.group(2) in SAFE_AFTER else m.group(1) + " "

    text = _AFTER_WORD.sub(word_rule, text)
    text = _AFTER_BRACKET.sub(word_rule, text)
    text = _LONE_LETTER.sub(lambda m: m.group(1) + " ", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: urls[int(m.group(1))], text)


def normalise_text(text) -> str:
    """Full description pipeline. Safe to apply twice (idempotent)."""
    if text is None:
        return ""
    text = _TAG.sub(" ", str(text))  # strip tags FIRST, so escaped text cannot become a tag
    text = _ENTITY.sub(lambda m: html.unescape(m.group(0)), text)
    text = _TAG.sub(" ", text)  # escaped tags (&lt;b&gt;) become real tags after unescaping; strip those too
    text = collapse_ws(text)  # control chars, U+2028/2029, NBSP, whitespace
    text = _LEADING_JD.sub("", text)
    text = _add_spaces(text)
    return collapse_ws(text)


def _digest(title: str, company: str, location: str, description: str) -> str:
    # \x1f (unit separator) cannot appear in normalised text, so the field boundaries are
    # unambiguous. None is treated as "". Lowercase only here.
    parts = [(p or "").lower() for p in (title, company, location, description)]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()


def content_hash(title, company, location, description) -> str:
    """sha256 of the normalised title, company, location and description (raw input is fine)."""
    return _digest(
        collapse_ws(title), collapse_ws(company), collapse_ws(location), normalise_text(description)
    )

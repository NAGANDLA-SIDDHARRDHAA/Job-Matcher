"""Normaliser and hash tests. Cases come from real description patterns seen in the data."""
import pytest

from app.normalise import collapse_ws, content_hash, normalise_text
from app.ingestion import prepare_row

# (before, after)
CASES = [
    ("Join our firm.Job duties include", "Join our firm. Job duties include"),
    ("Strong Node.Js skills", "Strong Node.Js skills"),
    ("Build ASP.NET apps", "Build ASP.NET apps"),
    ("Experience with .NET and C#", "Experience with .NET and C#"),
    ("Work with the U.S. Department", "Work with the U.S. Department"),
    ("Ph.D. in physics preferred", "Ph.D. in physics preferred"),
    ("See https://example.com/a.B/c.Docs now", "See https://example.com/a.B/c.Docs now"),
    ("Visit www.example.com.Apply there", "Visit www.example.com.Apply there"),
    ("tools, e.g. Docker, i.e. containers", "tools, e.g. Docker, i.e. containers"),
    ("We use PostgreSQL and JavaScript", "We use PostgreSQL and JavaScript"),
    ("line one\u2028line two\u2029line three", "line one line two line three"),
    ("a\xa0b", "a b"),
    ("<p>Hello <b>world</b></p>", "Hello world"),
    ("R&amp;D team &amp; more", "R&D team & more"),
    ("R&D team", "R&D team"),
    ("&lt;b&gt;bold&lt;/b&gt; text", "bold text"),
    ("Job description Build things", "Build things"),
    ("Job descriptionBuild things", "Job descriptionBuild things"),
    # the two gaps the user asked about
    ("tools (Python, Docker, etc).Experience with SQL", "tools (Python, Docker, etc). Experience with SQL"),
    ("Strong skills.A candidate will lead", "Strong skills. A candidate will lead"),
]


@pytest.mark.parametrize("before,after", CASES)
def test_normalise_cases(before, after):
    assert normalise_text(before) == after


@pytest.mark.parametrize("before,after", CASES)
def test_idempotent(before, after):
    once = normalise_text(before)
    assert normalise_text(once) == once


def test_none_and_empty():
    assert normalise_text(None) == ""
    assert normalise_text("   ") == ""
    assert collapse_ws(None) == ""


def test_collapse_ws_handles_tabs_newlines_and_odd_spaces():
    assert collapse_ws("  a\t\nb\u2028c  ") == "a b c"


def test_hash_ignores_whitespace_and_case():
    a = content_hash("Data Engineer", "Acme", "Austin, TX", "Build pipelines. Use Python.")
    b = content_hash("  data   engineer ", "ACME", "austin,  tx", "Build  pipelines.\nUSE python.")
    assert a == b


def test_hash_changes_on_real_edits():
    base = content_hash("Data Engineer", "Acme", "Austin, TX", "Build pipelines.")
    assert base != content_hash("Data Engineer", "Acme", "Austin, TX", "Build pipelines and APIs.")
    assert base != content_hash("Data Engineer", "Acme Corp", "Austin, TX", "Build pipelines.")
    assert base != content_hash("Data Engineer", "Acme", "Dallas, TX", "Build pipelines.")
    assert base != content_hash("Senior Data Engineer", "Acme", "Austin, TX", "Build pipelines.")


def test_hash_field_boundaries_matter():
    # Same letters, different split between fields: must not collide.
    assert content_hash("ab", "c", "", "d") != content_hash("a", "bc", "", "d")
    assert content_hash("a", "", "b", "d") != content_hash("a", "b", "", "d")


def test_hash_is_null_safe():
    assert content_hash("t", None, None, "d") == content_hash("t", "", "", "d")


def test_hash_agrees_with_prepare_row():
    raw = {"external_id": "1", "title": " Data  Engineer", "company": "Acme", "location": "",
           "description": "<p>Build pipelines.Use Python</p>", "posted_at": ""}
    row = prepare_row(raw)
    assert row.content_hash == content_hash(raw["title"], "Acme", None, raw["description"])


def test_prepare_row_empty_strings_become_null_and_skips():
    ok = prepare_row({"external_id": "1", "title": "T", "company": "  ", "location": "",
                      "description": "D", "posted_at": ""})
    assert ok.company is None and ok.location is None
    assert prepare_row({"external_id": "1", "title": "", "description": "D"}) is None
    assert prepare_row({"external_id": "1", "title": "T", "description": " <p> </p> "}) is None
    assert prepare_row({"external_id": "", "title": "T", "description": "D"}) is None

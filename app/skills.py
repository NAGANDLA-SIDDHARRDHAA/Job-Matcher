"""Keyword skill extraction from a curated list (no LLM).

extract_skills(text) -> sorted list of canonical skill names found in the text.

Two kinds of matching:
* Generic terms (most skills): case-insensitive, and the match must not touch letters, digits,
  "+", "#" or "." on either side where that would change the word. So "javascript" is not "java",
  "c++" and "c#" work, and ".net" does not match inside "asp.net".
* Context rules (SPECIAL_RULES) for ambiguous words ("go", "c", "r", "rest", "spring", ...).
  These are CASE-SENSITIVE patterns that only match in a clear technical context, such as
  "Go programming", "Python, Go" or "SAP ERP". We accept some missed mentions in return for
  precision, because /match compares skill sets with Jaccard overlap.
"""
import re
from pathlib import Path

SKILLS_FILE = Path(__file__).with_name("skills.txt")

_LANGS = r"(?:Python|Java|JavaScript|TypeScript|C\+\+|C#|Rust|Go|Ruby|Scala|Kotlin|Swift|Node\.js|PHP|Perl)"
_SEP = r"\s*(?:,|/|&|and|or)\s*"
_EXP = r"(?i:(?:experience|proficiency|proficient|knowledge|skills?|expertise|familiarity|working|work)\s+(?:with|in|of|using))\s+"
_END = r"(?![A-Za-z0-9+#\-])"  # not followed by a letter, digit, +, # or hyphen

SPECIAL_RULES = {
    # "REST" in capitals, or RESTful in any case. Not "rest of the team".
    "rest": r"(?<![A-Za-z0-9])REST(?![A-Za-z0-9])|(?i:\brestful\b)",
    # Spring + a framework word. Not "in the spring" or "Spring 2025 internship".
    "spring": r"(?<![A-Za-z])Spring\s+(?:Boot|Framework|MVC|Cloud|Data|Security|Batch|JPA|Core)\b",
    # AWS Lambda or Lambda function(s). Not "lambda calculus" or "Lambda Theta".
    "lambda": r"AWS\s+Lambda\b|\bLambda\s+functions?\b",
    # Unity as a game engine. Not "Unity Health" or "unity of purpose".
    "unity": r"\bUnity\s*(?:3D|Engine|Editor|game)|\bUnity\s*(?:,|/|and|&)\s*Unreal\b|\bUnreal\s*(?:,|/|and|&)\s*Unity\b",
    # SAP + a module or a "experience with SAP" phrase. Not "SAP America" the employer.
    "sap": (
        r"\bSAP\s+(?:ERP|S/?4|HANA|ABAP|FICO|MM|SD|PP|HCM|Basis|BW|BI|BPC|Fiori|SuccessFactors"
        r"|Ariba|Concur|CRM|FI|CO|modules?|consultant|certified|implementation)\b"
        r"|" + _EXP + r"SAP\b"
    ),
    # Uppercase IAM only. Not "I am".
    "iam": r"(?<![A-Za-z0-9])IAM(?![A-Za-z0-9])",
    # Workday the software. Not "a typical workday".
    "workday": (
        r"\bWorkday\s+(?:HCM|FIN|Financials?|Prism|Studio|Integrations?|Reports?|Recruiting|Payroll"
        r"|Adaptive|Extend|Benefits|Talent|Learning|Analytics|certified|implementation|consultant)\b"
        r"|" + _EXP + r"Workday\b"
    ),
    # Express.js and Node/Express. Not "Express Scripts" or "express interest".
    "express.js": r"\bExpress(?:\.js|JS|js)\b|\bNode(?:\.js)?\s*/\s*Express\b",
    # Go the language. Not "Go to market" or "go the extra mile".
    "go": (
        r"\bGo\s+(?:programming|language|lang|developer|engineer|microservices)\b"
        r"|\b" + _LANGS + _SEP + r"Go" + _END
        + r"|\bGo" + _SEP + _LANGS + r"(?![A-Za-z0-9])"
        + r"|" + _EXP + r"Go" + _END
    ),
    # C the language. Not "Vitamin C", "C-level", "Plan C".
    "c": (
        r"\bC\s*/\s*C\+\+|\bC\s*,\s*C\+\+|\bC\s+(?:and|or)\s+C\+\+"
        r"|\bC\s+(?:programming|language|developer|embedded)\b"
        r"|\b(?:Embedded|Python|Java|C\+\+)" + _SEP + r"C" + _END
    ),
    # R the language. Not "R&D", "Plan R".
    "r": (
        r"\bR\s+(?:programming|language|Studio|Shiny)\b|\bRStudio\b"
        r"|\b(?:Python|SAS|SQL|MATLAB|Stata|SPSS|Julia)" + _SEP + r"R" + _END
        + r"|\bR" + _SEP + r"(?:Python|SAS|SQL|MATLAB|Stata|SPSS|Julia)\b"
    ),
    # Swift the language. Not "Swift Transportation" or "a swift response".
    "swift": (
        r"\bSwiftUI\b|\bSwift\s+(?:programming|language|developer|engineer)\b"
        r"|\b(?:Objective-C|Xcode|iOS|Kotlin|Java)" + _SEP + r"Swift" + _END
        + r"|\bSwift" + _SEP + r"(?:Objective-C|Kotlin|Java|iOS)\b"
        + r"|" + _EXP + r"Swift" + _END
    ),
    # Rust the language. Not "Rust Belt" or "rust prevention".
    "rust": (
        r"\bRust\s+(?:programming|language|developer|engineer)\b"
        r"|\b(?:Go|C\+\+|Python|Java|Kotlin)" + _SEP + r"Rust" + _END
        + r"|\bRust" + _SEP + r"(?:Go|C\+\+|Python|Java|Kotlin)\b"
        + r"|" + _EXP + r"Rust" + _END
    ),
    # Scala the language. Not "La Scala".
    "scala": (
        r"\bScala\s+(?:programming|language|developer|engineer)\b"
        r"|\b(?:Java|Spark|Kotlin|Python|Akka|Go)" + _SEP + r"Scala" + _END
        + r"|\bScala" + _SEP + r"(?:Java|Spark|Kotlin|Python|Akka|Go)\b"
        + r"|" + _EXP + r"Scala" + _END
    ),
    # Spark the engine. Not "spark creativity".
    "spark": (
        r"\bApache\s+Spark\b|\bSpark\s+(?:SQL|Streaming|MLlib|jobs?)\b"
        r"|\b(?:Hadoop|Scala|Kafka|Hive|Python|Databricks)" + _SEP + r"Spark" + _END
        + r"|\bSpark" + _SEP + r"(?:Hadoop|Scala|Kafka|Hive|Python|Databricks)\b"
        + r"|" + _EXP + r"Spark" + _END
    ),
    # React the library. Not "React to changes quickly".
    "react": r"(?<![A-Za-z])React(?![A-Za-z])(?!\s+(?:to|quickly|promptly|appropriately|effectively)\b)",
    # Flask the framework (capitalised). Not "a flask of reagent".
    "flask": r"\bFlask\b",
}
_SPECIAL_COMPILED = {name: re.compile(pat) for name, pat in SPECIAL_RULES.items()}  # case-sensitive


def load_skills(path: Path = SKILLS_FILE):
    """Return a list of (canonical, [aliases]) from the skills file."""
    skills = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        canonical, *aliases = [p.strip().lower() for p in line.split("|")]
        skills.append((canonical, aliases))
    return skills


def _build():
    term_to_skill = {}
    for canonical, aliases in load_skills():
        terms = aliases if canonical in SPECIAL_RULES else [canonical] + aliases
        for t in terms:
            term_to_skill[t] = canonical
    ordered = sorted(term_to_skill, key=len, reverse=True)  # longest first
    body = "|".join(re.escape(t) for t in ordered)
    generic = re.compile(
        r"(?<![A-Za-z0-9+#.])(?:" + body + r")(?![A-Za-z0-9+#])", re.IGNORECASE
    )
    return term_to_skill, generic


_TERM_TO_SKILL, _GENERIC = _build()


def _build_lookup():
    """Every canonical name and every alias, lowercase -> canonical. Unlike _TERM_TO_SKILL this
    includes the names of context-rule skills (go, c, r, rest, ...)."""
    lookup = {}
    for canonical, aliases in load_skills():
        lookup[canonical] = canonical
        for a in aliases:
            lookup[a] = canonical
    return lookup


_LOOKUP = _build_lookup()


def canonical_skill(term):
    """Exact lookup of ONE skill term (canonical or alias, case-insensitive, trimmed).
    Returns the canonical name, or None if the term is not in the vocabulary. No context rules:
    use this when a model has already said the term is a skill (so a bare "Go" or "R" is kept)."""
    if not term:
        return None
    return _LOOKUP.get(_WS.sub(" ", str(term)).strip().lower())
_WS = re.compile(r"\s+")


def extract_skills(text) -> list:
    """Sorted unique canonical skill names found in text. Works on raw or normalised text."""
    if not text:
        return []
    text = _WS.sub(" ", str(text))
    found = {_TERM_TO_SKILL[m.group(0).lower()] for m in _GENERIC.finditer(text)}
    for name, rx in _SPECIAL_COMPILED.items():
        if rx.search(text):
            found.add(name)
    return sorted(found)

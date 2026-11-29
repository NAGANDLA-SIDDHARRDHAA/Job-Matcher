"""Skill extraction tests. Each context rule has at least one positive and one negative case."""
import pytest

from app.skills import SPECIAL_RULES, extract_skills, load_skills


def has(text, skill):
    return skill in extract_skills(text)


def test_java_is_not_javascript():
    assert has("We use Java daily", "java")
    assert not has("We use JavaScript daily", "java")
    assert has("We use JavaScript daily", "javascript")


@pytest.mark.parametrize("text,skill", [
    ("Experience with C++ required", "c++"),
    ("Experience with C# required", "c#"),
    ("Build ASP.NET and .NET apps", ".net"),
    ("Strong Node.js skills", "node.js"),
    ("We use PostgreSQL and Docker", "postgresql"),
])
def test_symbol_terms(text, skill):
    assert has(text, skill)


def test_c_sharp_does_not_give_c():
    assert not has("Experience with C# and C++", "c")


def test_dotnet_not_inside_aspnet_only():
    assert not has("Build ASP.NET apps", "node.js")


# (skill, positive text, negative text)
SPECIAL = [
    ("rest", "Design REST APIs", "Take the rest of the day off"),
    ("spring", "Java with Spring Boot", "Internship in the spring of 2025"),
    ("lambda", "Deploy AWS Lambda functions", "Understand lambda calculus"),
    ("unity", "Games in Unity 3D", "Unity Health is hiring"),
    ("sap", "Experience with SAP", "Work at SAP America"),
    ("iam", "Manage IAM roles", "I am a team player"),
    ("workday", "Configure Workday HCM", "A typical workday is busy"),
    ("express.js", "Build with Express.js", "Express interest by email"),
    ("go", "Python, Go and Kafka", "Go to market strategy"),
    ("c", "Embedded C/C++ firmware", "Vitamin C and Plan C"),
    ("r", "Analysis in Python, R and SQL", "R&D and Plan R"),
    ("swift", "iOS developer, Swift programming", "Swift Transportation drivers"),
    ("rust", "Rust programming and Go", "Rust Belt region, rust prevention"),
    ("scala", "Spark and Scala pipelines", "La Scala opera house"),
    ("spark", "Apache Spark jobs", "Spark creativity in the team"),
]


@pytest.mark.parametrize("skill,pos,neg", SPECIAL)
def test_special_rules(skill, pos, neg):
    assert has(pos, skill), pos
    assert not has(neg, skill), neg


def test_special_rule_case_sensitive():
    assert not has("go programming", "go")
    assert not has("i am here", "iam")


def test_every_special_rule_has_tests():
    covered = {s for s, _, _ in SPECIAL} | {"react", "flask"}
    assert set(SPECIAL_RULES) <= covered


def test_react_flask():
    assert has("Build UIs with React and Redux", "react")
    assert not has("React quickly to changes", "react")
    assert has("APIs in Flask", "flask")
    assert not has("a flask of water", "flask")


def test_empty_and_sorted():
    assert extract_skills("") == [] and extract_skills(None) == []
    out = extract_skills("Python and Docker and AWS")
    assert out == sorted(out) and len(out) == len(set(out))


def test_skills_file_integrity():
    names = [c for c, _ in load_skills()]
    assert len(names) == len(set(names)), "duplicate canonical names"
    for bad in ("statistics",):
        assert bad not in names
    assert len(names) > 100

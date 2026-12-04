"""Every policy must parse into exactly the criteria IDs it contains (guards the bug in README #8)."""
import re
from pathlib import Path

from pa_agent.agent import parse_criteria
from pa_agent.kb import PROCEDURES

POLICIES = sorted((Path(__file__).resolve().parents[1] / "data" / "policies").glob("*.md"))


def _criteria_section(md: str) -> str:
    return md.split("## Coverage Criteria", 1)[1].split("\n## ", 1)[0]


def test_every_policy_parses_all_criteria():
    assert len(POLICIES) == 36
    for p in POLICIES:
        sec = _criteria_section(p.read_text())
        assert [cid for cid, _ in parse_criteria(sec)] == re.findall(r"\(([CR]\d)\)", sec), p.name


def test_parsed_criteria_match_knowledge_base():
    for p in POLICIES:
        cpt = p.stem.split("-")[1]
        proc = PROCEDURES[cpt]
        ids = [cid for cid, _ in parse_criteria(_criteria_section(p.read_text()))]
        if "Prior authorization required: No" in p.read_text():
            continue
        assert ids == [c.cid for c in proc.criteria] + [c.cid for c in proc.bypass], p.name


def test_parentheses_inside_criterion_text():
    txt = "(C1) Failure of 6 weeks of conservative management (physical therapy and NSAIDs). (C2) X-rays. Alternatively, (R1) Red flags."
    assert parse_criteria(txt) == [("C1", "Failure of 6 weeks of conservative management (physical therapy and NSAIDs)."),
                                   ("C2", "X-rays."), ("R1", "Red flags.")]

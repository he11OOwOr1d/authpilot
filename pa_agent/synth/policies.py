"""Render the structured KB into payer policy documents (the RAG corpus) + a labelled query set."""
from __future__ import annotations

import json
import random
from pathlib import Path

from pa_agent.kb import PAYERS, PROCEDURES, criterion_text, policy_id, requires_pa

SECTIONS = ["Overview", "Coverage Criteria", "Documentation Requirements", "Exclusions", "Coding"]


def render_policy(payer: str, cpt: str) -> dict[str, str]:
    """Return {section: text}. Payer name appears only in the Overview, like many real policies."""
    p = PROCEDURES[cpt]
    pname = PAYERS[payer]["name"]
    pa = requires_pa(payer, cpt)
    sec: dict[str, str] = {}
    sec["Overview"] = (
        f"{pname} Medical Policy {policy_id(payer, cpt)}: {p.title}. "
        f"This policy describes when {pname} considers {p.title[0].lower() + p.title[1:]} medically necessary "
        f"for members enrolled in commercial and individual plans. "
        + ("Prior authorization is required before the service is rendered."
           if pa else "Prior authorization is not required for this service; claims are subject to retrospective review.")
    )
    crit = " ".join(f"({c.cid}) {criterion_text(payer, c)}" for c in p.criteria)
    txt = f"The service is considered medically necessary when ALL of the following criteria are met: {crit}"
    if p.bypass:
        txt += " Alternatively, the criteria above are waived when ANY of the following is documented: " + " ".join(
            f"({c.cid}) {c.text}" for c in p.bypass)
    sec["Coverage Criteria"] = txt
    sec["Documentation Requirements"] = (
        "Submit office notes from the last 60 days that address each numbered criterion, the ordering clinician's "
        "name and NPI, the member identification number, and the requested procedure and diagnosis codes. "
        + " ".join(f"For criterion ({c.cid}), include: {criterion_text(payer, c).rstrip('.').lower()}." for c in p.criteria)
        + " Requests missing required documentation will be pended for up to 14 days and then denied."
    )
    sec["Exclusions"] = "The service is considered not medically necessary in the following situations: " + " ".join(p.exclusions)
    sec["Coding"] = (
        f"Applicable procedure code: CPT {cpt} ({p.title}). Commonly associated diagnosis codes: "
        + "; ".join(f"{code} {desc}" for code, desc in p.icd)
        + f". Prior authorization required: {'Yes' if pa else 'No'}."
    )
    return sec


QUERY_TEMPLATES = {
    "Coding": ["Does {payer} require prior authorization for CPT {cpt}?",
               "is pre-approval needed for {cpt} with {payer}"],
    "Coverage Criteria": ["{payer} medical necessity criteria for {lay}",
                          "when will {payer} approve a {lay}"],
    "Documentation Requirements": ["what paperwork does {payer} need before approving a {lay}",
                                   "{payer} {lay} required documents for authorization"],
    "Exclusions": ["when is a {lay} not medically necessary under {payer}",
                   "{payer} {lay} denial reasons exclusions"],
}


def build(out_dir: Path, seed: int = 7) -> None:
    rng = random.Random(seed)
    pol_dir = out_dir / "policies"
    pol_dir.mkdir(parents=True, exist_ok=True)
    for payer in PAYERS:
        for cpt in PROCEDURES:
            secs = render_policy(payer, cpt)
            md = f"# {PAYERS[payer]['name']} — {PROCEDURES[cpt].title}\n\n" + "\n\n".join(
                f"## {s}\n{t}" for s, t in secs.items())
            (pol_dir / f"{policy_id(payer, cpt)}.md").write_text(md)

    queries = []
    for payer in PAYERS:
        for cpt, p in PROCEDURES.items():
            for section, temps in QUERY_TEMPLATES.items():
                t = rng.choice(temps)
                q = t.format(payer=PAYERS[payer]["name"], cpt=cpt, lay=rng.choice(p.lay))
                queries.append({"qid": f"q{len(queries):03d}", "query": q, "policy": policy_id(payer, cpt),
                                "section": section, "type": "code" if "{cpt}" in t else "lay"})
    (out_dir / "retrieval_queries.json").write_text(json.dumps(queries, indent=1))
    print(f"wrote {len(PAYERS) * len(PROCEDURES)} policies and {len(queries)} queries -> {out_dir}")


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[2] / "data")

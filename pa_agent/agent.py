"""The prior-auth agent workflow.

    PDF -> OCR -> extract -> validate/repair -> retrieve payer policy -> decide -> route
                                   |                                        |
                                   +---- critical issues ---> NEEDS_HUMAN_REVIEW

Two decision engines: a keyword/rule baseline (offline) and Claude reading the retrieved policy.
"""
from __future__ import annotations

import importlib.util
import os
import re
import time
from dataclasses import dataclass, field
from typing import Iterator, Literal

from pydantic import BaseModel, Field

from pa_agent.extract import Referral, extract_llm, extract_rules, validate_and_repair
from pa_agent.kb import PAYERS
from pa_agent.llm import CallStats
from pa_agent.ocr import ocr_pdf
from pa_agent.retrieval import Chunk, Retriever, tokenize

DecisionLabel = Literal["MEETS_CRITERIA", "MISSING_DOCUMENTATION", "NO_PA_REQUIRED"]
CRITICAL_ISSUES = {"member_id_missing", "member_id_format", "cpt_format", "payer_unknown", "member_id_payer_mismatch"}


class CriterionCheck(BaseModel):
    criterion_id: str = Field(description="Policy criterion id, e.g. C1, C2 or R1")
    met: bool
    evidence: str | None = Field(None, description="Verbatim quote from the clinical note, or null if not found")


class Decision(BaseModel):
    pa_required: bool
    criteria: list[CriterionCheck]
    bypass_triggered: bool = Field(description="True if any waiver (R*) condition is documented")
    decision: DecisionLabel
    missing: list[str] = Field(description="Ids of unmet C* criteria; empty unless decision is MISSING_DOCUMENTATION")
    rationale: str = Field(description="One or two sentences citing the policy")


@dataclass
class Result:
    referral: Referral
    issues: list[str]
    policy_id: str | None
    policy_chunks: list[Chunk]
    decision: Decision | None
    status: str                     # AUTO_COMPLETE | NEEDS_HUMAN_REVIEW
    review_reasons: list[str] = field(default_factory=list)
    stats: CallStats | None = None
    timings: dict[str, float] = field(default_factory=dict)
    ocr_text: str = ""


# ------------------------------------------------------------------ retrieval for a referral

_RETRIEVER: Retriever | None = None


def retriever() -> Retriever:
    global _RETRIEVER
    if _RETRIEVER is None:
        _RETRIEVER = Retriever("section_ctx")
    return _RETRIEVER


def _search_mode() -> str:
    """hybrid_rerank by default. Small hosts (no torch) set POLICY_SEARCH_MODE=bm25, and BM25 is also
    used automatically when sentence-transformers isn't installed."""
    mode = os.environ.get("POLICY_SEARCH_MODE", "hybrid_rerank")
    if mode != "bm25" and importlib.util.find_spec("sentence_transformers") is None:
        return "bm25"
    return mode


def find_policy(ref: Referral, use_filter: bool = True, lookup: str = "search") -> tuple[str | None, list[Chunk]]:
    """lookup='search': hybrid search (payer as metadata filter).
    lookup='key': exact (payer, CPT) key lookup when both are valid, search only as fallback."""
    payer_code = next((k for k, v in PAYERS.items() if v["name"] == ref.payer_name), None)
    if lookup == "key" and payer_code and ref.cpt_code:
        pid = f"{payer_code}-{ref.cpt_code}"
        chunks = [c for c in retriever().chunks if c.policy == pid]
        if chunks:
            return pid, chunks
    q = f"{ref.payer_name or ''} prior authorization CPT {ref.cpt_code or ''} coverage criteria"
    hits = retriever().search(q, mode=_search_mode(), k=5, payer_filter=payer_code if use_filter else None)
    if not hits:
        return None, []
    pid = hits[0].policy
    return pid, [c for c in retriever().chunks if c.policy == pid]  # give the decider the full policy


# ------------------------------------------------------------------ decision engines

def _sentences(note: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", note or "") if s.strip()]


EMBED_THRESHOLD = 0.68  # tuned on the dev split (first half of referrals), see evals/tune_matcher.py


def _match_scores(ctext: str, sents: list[str], matcher: str) -> list[float]:
    if not sents:
        return []
    if matcher == "embed":
        from pa_agent.retrieval import _embedder
        e = _embedder().encode([ctext] + sents, normalize_embeddings=True, show_progress_bar=False)
        return list(e[1:] @ e[0])
    ct = set(tokenize(ctext))
    return [len(ct & set(tokenize(s))) / max(1, min(len(ct), len(set(tokenize(s))))) for s in sents]


def parse_criteria(crit_txt: str) -> list[tuple[str, str]]:
    """Split a Coverage Criteria section into [(id, text)] on its (C1)/(R1) markers.
    Criterion text may itself contain parentheses, e.g. '(physical therapy and NSAIDs)'."""
    parts = re.split(r"\(([CR]\d)\)", crit_txt)
    out = []
    for cid, text in zip(parts[1::2], parts[2::2]):
        text = re.split(r"\s*Alternatively,", text)[0].strip()
        out.append((cid, text))
    return out


def decide_rules(ref: Referral, chunks: list[Chunk], matcher: str = "keyword", thr: float | None = None) -> Decision:
    """Offline baseline: parse '(Cn) text' from the criteria section, match each criterion to note sentences
    by keyword overlap or embedding similarity; duration criteria use a regex on 'N weeks'."""
    thr = thr if thr is not None else (EMBED_THRESHOLD if matcher == "embed" else 0.34)
    text = {c.section: c.raw for c in chunks}
    pa_required = "Prior authorization required: No" not in text.get("Coding", "")
    crit_txt = text.get("Coverage Criteria", "")
    items = parse_criteria(crit_txt)
    sents = _sentences(ref.clinical_note or "")
    checks = []
    for cid, ctext in items:
        m = re.search(r"at least (\d+) weeks", ctext)
        if m:
            need = int(m.group(1))
            weeks = [int(w) for w in re.findall(r"(\d+)\s*weeks", ref.clinical_note or "")]
            ok = any(w >= need for w in weeks)
            checks.append(CriterionCheck(criterion_id=cid, met=ok, evidence=None))
            continue
        sc = _match_scores(ctext, sents, matcher)
        best = max(sc) if sc else 0.0
        best_s = sents[sc.index(best)] if sc else None
        checks.append(CriterionCheck(criterion_id=cid, met=best >= thr, evidence=best_s if best >= thr else None))
    bypass = any(c.met for c in checks if c.criterion_id.startswith("R"))
    missing = [] if bypass else [c.criterion_id for c in checks if c.criterion_id.startswith("C") and not c.met]
    decision = "NO_PA_REQUIRED" if not pa_required else ("MISSING_DOCUMENTATION" if missing else "MEETS_CRITERIA")
    return Decision(pa_required=pa_required, criteria=checks, bypass_triggered=bypass, decision=decision,
                    missing=missing if pa_required else [], rationale="keyword baseline")


DECIDE_SYSTEM = """You are a prior-authorization reviewer for a healthcare provider's front office.
You receive the payer's medical policy and a patient's referral. Decide, strictly from the policy text:
1. pa_required: read the policy's Coding/Overview section.
2. For every numbered criterion (C1, C2, ...) and waiver (R1, ...) in the policy, decide whether the clinical
   note documents it, quoting the note verbatim as evidence. Duration thresholds are payer-specific:
   compare numbers exactly (e.g. 5 weeks does NOT satisfy 'at least 6 weeks'). Absence of documentation = not met.
3. If any waiver R* is documented, all C* criteria are considered met.
4. decision: NO_PA_REQUIRED if pa_required is false; otherwise MISSING_DOCUMENTATION if any C* is unmet
   (list them in `missing`), else MEETS_CRITERIA.
Do not use outside medical knowledge to add or relax criteria."""


def decide_llm(ref: Referral, chunks: list[Chunk], model: str | None = None) -> tuple[Decision | None, CallStats]:
    from pa_agent.llm import DEFAULT_MODEL, structured_call
    policy = "\n\n".join(f"## {c.section}\n{c.raw}" for c in chunks)
    ref_txt = ref.model_dump_json(indent=1, exclude={"clinical_note"})
    user = (f"<policy>\n{policy}\n</policy>\n<referral>\n{ref_txt}\n</referral>\n"
            f"<clinical_note>\n{ref.clinical_note or ''}\n</clinical_note>")
    d, st = structured_call(Decision, DECIDE_SYSTEM, user, model=model or DEFAULT_MODEL, effort="medium")
    if d is not None:  # enforce internal consistency of the label with the per-criterion checks
        if not d.pa_required:
            d.decision, d.missing = "NO_PA_REQUIRED", []
    return d, st


# ------------------------------------------------------------------ end-to-end

def iter_process(pdf_path: str, extractor: str = "rules", decider: str = "rules", model: str | None = None,
                 repair: bool = True, use_filter: bool = True, matcher: str = "keyword",
                 policy_lookup: str = "search") -> Iterator[dict]:
    """The agent as a stream of stage events (used by the web UI). The last event is {"stage": "done", "result": Result}."""
    stats = CallStats(model=model or "none")
    tm: dict[str, float] = {}
    t = time.perf_counter()
    text = ocr_pdf(str(pdf_path))
    tm["ocr"] = time.perf_counter() - t
    yield {"stage": "ocr", "text": text, "seconds": tm["ocr"]}

    t = time.perf_counter()
    ref: Referral | None
    if extractor == "llm":
        ref, st = extract_llm(text, model=model)
        stats.add(st)
        ref = ref or Referral()
    else:
        ref = extract_rules(text)
    raw = ref
    yield {"stage": "extract", "raw": raw, "seconds": time.perf_counter() - t, "llm_errors": list(stats.errors)}
    if repair:
        ref, issues = validate_and_repair(ref)
    else:
        _, issues = validate_and_repair(ref)
    tm["extract"] = time.perf_counter() - t
    yield {"stage": "repair", "raw": raw, "referral": ref, "issues": issues}

    t = time.perf_counter()
    pid, chunks = find_policy(ref, use_filter=use_filter, lookup=policy_lookup)
    tm["retrieve"] = time.perf_counter() - t
    yield {"stage": "policy", "policy_id": pid, "chunks": chunks, "seconds": tm["retrieve"]}

    reasons = sorted(set(issues) & CRITICAL_ISSUES)
    if pid and ref.cpt_code and not pid.endswith(ref.cpt_code):
        reasons.append("policy_cpt_mismatch")

    t = time.perf_counter()
    decision = None
    if chunks:
        if decider == "llm":
            decision, st = decide_llm(ref, chunks, model=model)
            stats.add(st)
            if decision is None:
                reasons.append("llm_decision_failed")
        else:
            decision = decide_rules(ref, chunks, matcher=matcher)
    tm["decide"] = time.perf_counter() - t
    yield {"stage": "decide", "decision": decision, "seconds": tm["decide"]}
    status = "NEEDS_HUMAN_REVIEW" if reasons or decision is None else "AUTO_COMPLETE"
    yield {"stage": "done", "result": Result(ref, issues, pid, chunks, decision, status, reasons, stats, tm, text)}


def process(pdf_path: str, **kwargs) -> Result:
    for ev in iter_process(pdf_path, **kwargs):
        pass
    return ev["result"]

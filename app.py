"""Streamlit demo:  streamlit run app.py"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from pa_agent.agent import process
from pa_agent.llm import available_models, llm_available
from pa_agent.ocr import page_images

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "referrals"
RUNS = ROOT / "evals" / "runs"

st.set_page_config(page_title="AuthPilot", layout="wide")
st.title("AuthPilot: prior-authorization copilot")
st.caption("Faxed referral → OCR → field extraction → payer-policy RAG → criteria check → submit or route to a human. "
           "All data is synthetic (no PHI).")

tab_run, tab_evals = st.tabs(["Run the agent", "Eval dashboard"])

with tab_run:
    labels = {l["doc_id"]: l for l in json.loads((DATA / "labels.json").read_text())}
    c1, c2, c3 = st.columns([2, 1, 1])
    up = c1.file_uploader("Upload a referral PDF", type=["pdf"])
    doc = c1.selectbox("…or pick a synthetic referral", list(labels),
                       format_func=lambda d: f"{d}  ({labels[d]['noise']} scan, layout {labels[d]['layout']})")
    can_llm = llm_available()
    extractor = c2.radio("Extractor", ["llm", "rules"] if can_llm else ["rules"])
    decider = c2.radio("Decider", ["llm", "rules"] if can_llm else ["rules"])
    model = c3.selectbox("LLM", available_models() or ["(no key)"], disabled=not can_llm)
    if not can_llm:
        c3.info("Set GROQ_API_KEY or ANTHROPIC_API_KEY (env or .env) to enable the LLM extractor and decider.")

    if up is not None:
        path = ROOT / "data" / "_upload.pdf"
        path.write_bytes(up.getvalue())
        gold = None
    else:
        path, gold = DATA / f"{doc}.pdf", labels[doc]

    if st.button("Run agent", type="primary"):
        with st.spinner("Running…"):
            r = process(str(path), extractor=extractor, decider=decider, model=model, policy_lookup="key")
        left, right = st.columns([1, 1])
        left.image(page_images(path, dpi=110)[0], caption="Input (as received)")
        with left.expander("OCR text"):
            st.text(r.ocr_text)
        if r.status == "AUTO_COMPLETE":
            right.success(f"AUTO_COMPLETE — {r.decision.decision}")
        else:
            right.warning(f"NEEDS_HUMAN_REVIEW — {', '.join(r.review_reasons) or 'decision failed'}")
        rows = []
        for f, v in r.referral.model_dump(exclude={"clinical_note"}).items():
            g = gold["fields"].get(f) if gold else None
            rows.append({"field": f, "extracted": str(v), "gold": str(g) if gold else "", "ok": (v == g) if gold else None})
        right.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        if r.issues:
            right.caption("Validator issues: " + ", ".join(r.issues))
        right.markdown(f"**Policy used:** `{r.policy_id}`")
        if r.decision:
            d = r.decision
            right.markdown(f"**Decision:** `{d.decision}`  ·  PA required: `{d.pa_required}`  ·  missing: `{d.missing}`")
            right.dataframe(pd.DataFrame([c.model_dump() for c in d.criteria]), hide_index=True, use_container_width=True)
            right.caption(d.rationale)
        if gold:
            right.markdown(f"**Ground truth:** `{gold['decision']}` missing `{gold['missing']}`")
        if r.stats and r.stats.calls:
            right.caption(f"{r.stats.calls} LLM calls · {r.stats.input_tokens}+{r.stats.output_tokens} tokens · "
                          f"${r.stats.cost_usd:.4f}")
        right.caption("Timings (s): " + ", ".join(f"{k} {v:.2f}" for k, v in r.timings.items()))
        with st.expander("Retrieved policy"):
            for c in r.policy_chunks:
                st.markdown(f"**{c.section}** — {c.raw}")

with tab_evals:
    for suite, cols in [("extraction", ["macro_f1", "doc_exact_match", "exact_by_noise", "cost_usd", "latency_s_per_doc"]),
                        ("retrieval", ["mrr", "recall@1", "recall@5", "ndcg@10", "policy_hit@1", "ms_per_query"]),
                        ("e2e", ["task_completion", "decision_accuracy", "missing_exact", "human_review_rate",
                                 "unsafe_error_rate", "cost_usd_per_doc", "latency_p50_s", "latency_p95_s"])]:
        runs = sorted(RUNS.glob(f"{suite}_*.json"))
        if not runs:
            continue
        latest = json.loads(runs[-1].read_text())
        st.subheader(f"{suite} — {runs[-1].name}")
        df = pd.DataFrame({k: {c: v.get(c) for c in cols} for k, v in latest["results"].items()}).T
        st.dataframe(df, use_container_width=True)

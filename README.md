# AuthPilot: a prior-authorization copilot

**Live demo:** https://authpilot-fled.onrender.com (free tier: the first visit after idle takes about a minute to wake up)

An LLM agent (open-weight models on Groq, or Claude) that reads a **faxed referral**, extracts the patient, insurance and order details, looks up the **payer's prior-authorization policy** with RAG, checks each medical-necessity criterion against the clinical notes, and then either **completes the case automatically** or **routes it to a human**. It ships with an evaluation harness that measures every stage.

> Prior authorization is one of the slowest steps in getting care. Today a front-office staff member reads the fax, finds the insurer's policy, and checks the notes against it by hand. This project automates that loop and measures how far it can be trusted.

All data is **synthetic**: 90 generated scanned referrals, 3 fictional payers and 36 policy documents. No PHI is used.

---

## Web app

```bash
uvicorn server:app --port 8000      # then open http://localhost:8000
```

Pick a sample referral (or upload a PDF), choose the rules engine or an AI model, and press **Check referral**. The answer comes first, in plain language:

- **Ready to submit**, **Missing documentation** (and what to ask the clinic for), **No prior authorization needed**, or **Needs a person to review** (with the reasons).
- **Insurer's requirements** as a checklist. Each one is marked documented or missing, with the quote from the doctor's note that supports it. The UI flags quotes that don't appear word-for-word in the note, and verdicts that contradict their own evidence.
- **Details read from the fax**, showing each scanning correction ("corrected from ~~CVH91$594284~~"). The fax image sits beside it with those details highlighted.
- For the sample referrals, the **correct answer** and whether AuthPilot got it right, wrong, or safely handed it to a person.
- A **How well it works** page with the evaluation results and their confidence intervals.

### Deploy your own (free)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/he11OOwOr1d/authpilot)

`render.yaml` + `Dockerfile` run the whole web app (Tesseract OCR, uploads, AI checks) on Render's free tier. Paste a Groq key as `GROQ_API_KEY` when asked; it lives only in Render's secret store. To fit 512 MB, the hosted build skips torch: the policy is found by exact (payer, CPT) key as usual, and the search fallback uses BM25 instead of dense + rerank. Because the demo spends the owner's free Groq quota, AI checks are capped per visitor (`AI_RUNS_PER_IP_HOUR`, default 6) and per model per day (`AI_RUNS_PER_MODEL_DAY`, default 40); rules-only checks are unlimited. Free instances sleep after 15 idle minutes, so the first visit takes about a minute.

FastAPI streams each pipeline stage to the page (`server.py`). The frontend is plain HTML, CSS and JS with no build step (`web/`).

## Architecture

```
 referral.pdf (scanned / faxed)
      │
      ▼
 ┌─────────┐   ┌──────────────────────┐   ┌──────────────────────┐   ┌───────────────────────┐
 │  OCR    │──▶│ Extract              │──▶│ Validate + repair    │──▶│ Retrieve payer policy │
 │Tesseract│   │ rules | LLM          │   │ NPI Luhn, ID formats,│   │ section chunks +      │
 │+ cleanup│   │ (structured output)  │   │ OCR-confusion fixes, │   │ contextual headers,   │
 └─────────┘   └──────────────────────┘   │ payer↔member-ID check│   │ BM25 + dense → RRF →  │
                                          └──────────┬───────────┘   │ cross-encoder rerank, │
                                                     │ critical      │ payer metadata filter │
                                                     │ issues        └───────────┬───────────┘
                                                     ▼                           ▼
                                          ┌────────────────────┐     ┌───────────────────────┐
                                          │ NEEDS_HUMAN_REVIEW │◀────│ Decide (rules | LLM)  │
                                          └────────────────────┘ fail│ per-criterion checks  │
                                                                     │ with verbatim evidence│
                                                                     └───────────┬───────────┘
                                                                                 ▼
                                                     AUTO_COMPLETE: MEETS_CRITERIA / MISSING_DOCUMENTATION(C2…) / NO_PA_REQUIRED
```

| Module | What it does |
|---|---|
| `pa_agent/synth/referrals.py` | Generates referral PDFs in 3 form layouts (including a two-column layout) at 3 noise levels (clean, light, heavy fax). Every document has exact ground truth for each field and for the decision. |
| `pa_agent/synth/policies.py` | Builds the policy corpus (5 sections per policy) and a set of 144 retrieval queries with relevance labels. |
| `pa_agent/kb.py` | The payer rules that drive both the documents and the labels. Payers differ in a realistic way: Acme requires 6 weeks of conservative therapy, Northwind 4 and Cedar Valley 8. |
| `pa_agent/extract.py` | Pydantic `Referral` schema, a regex baseline, an LLM extractor with schema-validated JSON output, and a deterministic validate-and-repair layer. |
| `pa_agent/retrieval.py` | Three chunking strategies, BM25, dense retrieval (`bge-small`), RRF fusion and a cross-encoder reranker. |
| `pa_agent/agent.py` | The workflow, two decision engines (rules and LLM), and the human-review routing. |
| `pa_agent/llm.py` | Provider layer: Groq (gpt-oss-120b, gpt-oss-20b, Qwen3.8-27B; JSON mode → Pydantic validation → one repair retry) or Claude (native structured outputs). Token, cost and latency accounting per call. |
| `evals/` | Metrics, three eval suites, threshold tuning on the dev split only, and a run log that flags regressions. |
| `server.py`, `web/` | Web app: FastAPI streaming backend and a no-build HTML/CSS/JS frontend. |
| `app.py` | Streamlit demo with a run view and an eval dashboard. |

## Quickstart

```bash
uv venv .venv && uv pip install -r requirements.txt      # needs `brew install tesseract`
python -m pa_agent.synth.policies && python -m pa_agent.synth.referrals -n 90
python -m evals.run_retrieval          # offline
echo "GROQ_API_KEY=gsk_..." > .env      # (or ANTHROPIC_API_KEY) enables the LLM extractor/decider
python -m evals.run_extraction         # offline baselines + LLM configs when a key is set
python -m evals.run_e2e --split test   # offline baselines + LLM configs + model comparison
python -m evals.stats                  # 95% CIs + paired McNemar tests on the latest e2e run
streamlit run app.py
```

---

## Evaluation design

| Stage | Metrics | Why these |
|---|---|---|
| Extraction | Precision, recall and F1 for each field; exact match for the whole document; results split by scan noise and layout; precision and recall of the validator's flags | One wrong digit in a member ID means the claim is denied, so the whole-document score matters more than average F1. |
| Retrieval | Recall@1 and @5, MRR, nDCG@10 (grade 2 = correct section, grade 1 = same policy), **payer-confusion@1**, results split by query type | Retrieving the wrong payer's policy is the most dangerous retrieval error, because the criteria differ by payer. |
| End to end | **Task completion** (no human touches *and* correct), decision accuracy, exact match on the missing-criteria set, human-review rate, **unsafe-error rate** (completed automatically but wrong), $ per document, p50/p95 latency | Unsafe errors are the number that decides whether this can run in production. |

Any threshold that is tuned is tuned on the **dev split** (the first 45 referrals). End-to-end numbers are reported on the **test split** (the last 45). With only 45 test cases, every end-to-end rate is reported with a **95% Wilson interval**, and comparisons use an **exact paired McNemar test** on the same documents (`evals/stats.py`). Each run is saved to `evals/runs/` with its git SHA and compared with the previous run that has the same tag, so regressions are flagged automatically.

## Results

### Retrieval: 144 queries, 36 policies

| Chunking / search | MRR | R@1 | R@5 | nDCG@10 | latency |
|---|---|---|---|---|---|
| fixed 60-word windows / hybrid + rerank | 0.018 | 0.00 | 0.00 | 0.24 | 75 ms |
| section / hybrid + rerank | 0.035 | 0.00 | 0.01 | 0.20 | 60 ms |
| section + contextual header / BM25 | 0.433 | 0.27 | 0.63 | 0.53 | <1 ms |
| section + contextual header / dense | 0.525 | 0.39 | 0.72 | 0.61 | 12 ms |
| section + contextual header / hybrid (RRF) | 0.402 | 0.24 | 0.60 | 0.56 | 9 ms |
| **section + contextual header / hybrid + rerank** | **0.724** | **0.61** | **0.86** | **0.70** | 72 ms |
| + payer metadata filter | **0.735** | 0.62 | 0.88 | 0.70 | 75 ms |

### Extraction: 90 scanned referrals, rule-based extractor

| | macro-F1 | doc exact | clean | light | heavy | member_id F1 | dob F1 |
|---|---|---|---|---|---|---|---|
| regex | 0.737 | 0.12 | 0.27 | 0.10 | 0.00 | 0.69 | 0.36 |
| regex + validate/repair | **0.848** | **0.37** | 0.70 | 0.37 | 0.03 | **0.94** | **0.79** |

The validator flags have **precision 1.0 and recall 0.95** for finding documents that contain an error. When it raises a flag, the document really is wrong, which makes the flags reliable for routing to a human.

### End to end: test split, 45 referrals

Counts out of 45, with 95% Wilson intervals. p = exact McNemar test against "regex + repair / keyword".

| Extractor / decider | Task completion | p | Decision acc | Human review | **Unsafe errors** | p |
|---|---|---|---|---|---|---|
| regex, no repair / keyword | 16 = 0.36 [0.23, 0.50] | 0.031 | 0.82 | 0.20 | 20 = 0.44 [0.31, 0.59] | 0.031 |
| regex + repair / keyword | 22 = 0.49 [0.35, 0.63] | – | 0.82 | 0.20 | 14 = 0.31 [0.20, 0.46] | – |
| regex + repair / embedding matcher | 27 = 0.60 [0.45, 0.73] | 0.23 | 0.76 | 0.20 | 9 = 0.20 [0.11, 0.34] | 0.23 |
| regex + repair / **LLM** (3 models) | 30–31 = 0.67–0.69 | 0.012–0.057 | 0.82–0.84 | 0.24–0.29 | 2–4 = 0.04–0.09 | **≤ 0.002** |
| **LLM + repair / LLM** (3 models) | **35–40 = 0.78–0.89** | **≤ 0.003** | 0.87–0.93 | 0.02–0.11 | **2–5 = 0.04–0.11** | **≤ 0.012** |

What the data supports: the **LLM decider significantly cuts unsafe errors** (31% → 4–9%, p ≤ 0.002 for every model). The **full LLM pipeline significantly raises task completion** (0.49 → 0.78–0.89, p ≤ 0.003 for every model) and cuts unsafe errors too (p ≤ 0.012). Correct policy lookup rises from 0.84 to 0.98 because the LLM reads the two-column layout that defeats the regex extractor. The decider alone raises task completion less (0.67–0.69, p 0.012–0.057), because it can't fix extraction errors.

*Correction (Dec 4).* An earlier version of these tables used a rules baseline whose criteria parser silently skipped any criterion containing parentheses, in 27 of 36 policies (see #8 below). The rules rows above were re-run with the fix. The LLM rows are unchanged because the LLM decider reads the full policy text.

---

## Failure analysis and experiments

**1. Chunking was the main retrieval failure, not the search algorithm.**
With plain section chunks, MRR was 0.035. The right *policy* still came first 83% of the time, but almost always its *Overview* section. The reason is that only the Overview mentions the payer and the procedure. A "Coverage Criteria" chunk is a list of criteria that never says which payer or procedure it belongs to, and the exclusions text is identical across payers. Prefixing each chunk with `[payer | procedure | section]` (a contextual chunk header) raised MRR **20×, from 0.035 to 0.724**. Changing the search algorithm on bad chunks did almost nothing.

**2. Plain RRF fusion was worse than either retriever on its own.**
BM25 does well on code queries ("CPT 72148", MRR 0.75) and badly on plain-language queries (0.33). Dense retrieval is the reverse (0.05 against 0.68). Equal-weight RRF averaged the two and lost to both (MRR 0.40). Adding a cross-encoder reranker over the fused top 30 recovered both query types (0.72 and 0.73). The lesson: hybrid retrieval needs reranking or query-type-aware weighting, not just fusion.

**3. Constraining OCR repair with known formats is a cheap, large win.**
OCR on heavy scans confuses `S`/`5`, `$`/`S`, `O`/`0` and `,`/`.` (`CVH91$594284`, `MS4.12`, `G40,909`). Repairs are only accepted when they match a known format: member ID = 3 letters followed by 9 digits, NPI must pass its Luhn check digit, ICD-10 must match its pattern. That raised member-ID F1 from 0.69 to 0.94, whole-document exact match from 0.12 to 0.37, and cut unsafe errors from 44% to 31%, all at zero cost.

**4. The embedding matcher: a mixed result, and a retracted one.**
The embedding matcher for criteria (threshold tuned on dev, F1 0.95 on clean notes) completes more cases than keyword matching (0.60 vs 0.49) with fewer unsafe errors (20% vs 31%), but its decision accuracy is lower (0.76 vs 0.82), and neither gap is significant (p = 0.23). An earlier version of this README called it a clear negative result (accuracy 0.78 → 0.58). That finding was produced by the parser bug in #8, so it was retracted.

**5. Where the rule baseline's errors were.**
On regex + keyword, most errors that are completed automatically come from *criteria judgement*, not extraction: 4 cases of MEETS→MISSING, 1 of MISSING→MEETS, 3 wrongly labelled "no PA needed", and 13 with the right label but the wrong set of missing criteria. Payer-specific duration thresholds are the hardest case. The same "5 weeks of PT" note passes Northwind (4 weeks) but fails Acme (6 weeks). The LLM decider reads the retrieved policy, quotes evidence for each criterion, and is told to compare durations exactly. It removed every MISSING→MEETS error (the dangerous direction: telling a clinic a case is ready when it isn't), and MEETS→MISSING fell from 4 to 1–2. The two-column layout (layout 2) defeats the regex extractor completely, with 0 of 24 documents exactly right. LLM extraction fixes that, which is why policy lookup jumps to 0.98 in the LLM/LLM configs.

**6. The three models are statistically indistinguishable at n = 45, and that is the finding.**
The point estimates suggest a trade-off. Qwen3.8-27B completed the most cases (40/45) and rarely asked for a human. gpt-oss-20b auto-completed fewer cases wrongly (2 vs 4). gpt-oss-120b was not ahead on any metric at 2× the cost of 20b. But every pairwise difference is a handful of discordant documents (paired McNemar p = 0.06–1.0), and gpt-oss runs are not deterministic. Choosing a winner from this run would be over-reading noise. A decision would need about 300+ cases, repeated runs, and a cost weighting for "wrong auto-submit" against "human review". The harness supports all of that. Until then the defensible choice is the cheapest model (gpt-oss-20b), since nothing here shows the larger ones are better.

**7. Free-tier constraints shaped the experiments.**
Groq's free tier allows 200K tokens per model per day. The full end-to-end comparison (3 models × 2 configs × 45 cases) used it up, so the stand-alone LLM extraction eval (`run_extraction --methods llm_repair`) could not complete. Its rate-limited run was discarded rather than reported. The end-to-end policy-lookup accuracy (0.84 → 0.98) is the evidence for LLM extraction instead. A few decisions (2–4 per config) also failed on rate limits. The agent routed them to human review instead of guessing, which is the intended failure behaviour.

**8. The UI found a bug the evals didn't.**
Building the evidence checklist exposed that the rules baseline's criteria parser (a regex) skipped any criterion whose text contains parentheses, such as "conservative management (physical therapy and NSAIDs)". That affected 27 of 36 policies and often hid the duration rule entirely. The evals still produced plausible-looking numbers, so nothing looked wrong until the criteria were shown to a reader. After the fix (`parse_criteria`), the run log's regression check flagged the baseline change automatically (task completion 0.51 → 0.49). The rules rows were re-run and the LLM rows were unchanged. Lesson: aggregate metrics can hide a broken component, and a test that every policy parses into the expected criteria IDs now guards this.

## Model comparison: accuracy, cost, latency

Same 45 test referrals, LLM extraction + validate/repair + key lookup + LLM decision (`python -m evals.run_e2e --configs llm/llm`):

| Model (Groq) | Task completion | Decision acc | Missing-set exact | Human review | **Unsafe** | $ / doc* | p50 / p95 latency** |
|---|---|---|---|---|---|---|---|
| gpt-oss-120b | 35 = 0.78 [0.64, 0.87] | 0.87 | 0.80 | 0.11 | 5 = 0.11 [0.05, 0.23] | $0.0009 | 23 s / 72 s |
| gpt-oss-20b | 38 = 0.84 [0.71, 0.92] | 0.89 | 0.87 | 0.11 | 2 = 0.04 [0.01, 0.15] | **$0.0004** | 20 s / 85 s |
| Qwen3.8-27B | 40 = 0.89 [0.77, 0.95] | 0.93 | 0.89 | 0.02 | 4 = 0.09 [0.04, 0.21] | n/a | 29 s / 75 s |
| *rules baseline* | 0.49 | 0.82 | 0.53 | 0.20 | 0.31 | $0 | 0.1 s |

The intervals overlap heavily, and no pairwise difference is significant (see failure analysis #6).

\* Groq on-demand list price from token usage (the free tier bills $0). No list price is recorded for Qwen3.8-27B.
\*\* Measured on the free tier, where most of the wall time is SDK back-off on 429 rate limits. Model latency on a paid tier would be a few seconds, so these latency numbers are not a fair model comparison.

The extractor runs at `reasoning_effort: low` and the decider at `medium` (gpt-oss). Output is JSON-mode, validated against the Pydantic schema, with one retry that shows the model its validation error. Any failure routes to a human and is never auto-completed. The same code path runs Claude (`claude-*` models, native structured outputs) when `ANTHROPIC_API_KEY` is set.

## Limitations (read these before trusting the numbers)

- **Small n.** 45 test referrals, one run per configuration. One case moves a rate by 2.2 points. Only the large effects are significant (OCR repair, the LLM decider and LLM extraction versus the rules baseline, and the retrieval chunking fix). The model ranking is not.
- **Synthetic data is easier than real faxes.** Notes are assembled from a fixed set of paraphrases drawn from the same knowledge base that defines the criteria, so criterion matching is partly circular. The forms are one-page and typed, with simulated noise (no handwriting, multi-page packets, stamps or cover sheets), and there are only 3 payers and 12 procedures. Treat the scores as an upper bound on real-world performance.
- **Retrieval queries are templated** from the policy text. In the agent, retrieval is a fallback behind the exact (payer, CPT) key lookup, so the retrieval eval mainly measures that fallback path.
- **Free-tier contamination.** A few LLM decisions failed on 429 rate limits and counted as human review, which slightly lowers task completion. The latency numbers measure back-off, not the models. The stand-alone LLM extraction eval could not run, so per-field LLM extraction accuracy is unmeasured.
- **Unchecked evidence.** The decider's "verbatim" evidence quotes are not yet verified against the note. A string-containment check for made-up quotes is the next metric to add. Task completion checks member ID and CPT, not every field.
- **Minor leakage.** 3 test-split documents were inspected during the provider smoke test. Prompts were not changed afterwards.

## Design choices

- **Key lookup before semantic search.** Once payer and CPT are validated, the policy is fetched by `(payer, CPT)`. Search is only a fallback. Semantic search is not used where an exact key exists.
- **Precision-first routing.** Any critical validator issue, a mismatch between the policy and the CPT code, or a failed LLM call sends the case to a human. Automatic completion is only allowed when the system has evidence it is right.
- **Evidence-quoting decisions.** Every criterion check comes with a verbatim quote from the note, so a reviewer can audit a decision in seconds.
- **No PHI.** The synthetic generator makes the full pipeline and its evals reproducible and safe to share.

## Built with

Python, Groq (gpt-oss, Qwen) and Anthropic SDKs (schema-validated structured outputs via Pydantic), Tesseract, PyMuPDF, rank-bm25, sentence-transformers (`bge-small-en-v1.5`, `ms-marco-MiniLM` cross-encoder), FastAPI with Server-Sent Events, vanilla HTML/CSS/JS, and Streamlit. Developed with Claude Code as a coding agent.

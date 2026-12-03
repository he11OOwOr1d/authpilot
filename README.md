# PriorAuth Copilot

An LLM agent that reads a **faxed referral**, extracts the patient, insurance and order details, looks up the **payer's prior-authorization policy** with RAG, checks each medical-necessity criterion against the clinical notes, and then either **completes the case automatically** or **routes it to a human**. It ships with an evaluation harness that measures every stage.

> Prior authorization is one of the slowest steps in getting care. Today a front-office staff member reads the fax, finds the insurer's policy, and checks the notes against it by hand. This project automates that loop and measures how far it can be trusted.

All data is **synthetic**: 90 generated scanned referrals, 3 fictional payers and 36 policy documents. No PHI is used.

---

## Architecture

```
 referral.pdf (scanned / faxed)
      │
      ▼
 ┌─────────┐   ┌──────────────────────┐   ┌──────────────────────┐   ┌───────────────────────┐
 │  OCR    │──▶│ Extract              │──▶│ Validate + repair    │──▶│ Retrieve payer policy │
 │Tesseract│   │ rules | Claude       │   │ NPI Luhn, ID formats,│   │ section chunks +      │
 │+ cleanup│   │ (structured output)  │   │ OCR-confusion fixes, │   │ contextual headers,   │
 └─────────┘   └──────────────────────┘   │ payer↔member-ID check│   │ BM25 + dense → RRF →  │
                                          └──────────┬───────────┘   │ cross-encoder rerank, │
                                                     │ critical      │ payer metadata filter │
                                                     │ issues        └───────────┬───────────┘
                                                     ▼                           ▼
                                          ┌────────────────────┐     ┌───────────────────────┐
                                          │ NEEDS_HUMAN_REVIEW │◀────│ Decide (rules|Claude) │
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
| `pa_agent/extract.py` | Pydantic `Referral` schema, a regex baseline, a Claude extractor using structured outputs, and a deterministic validate-and-repair layer. |
| `pa_agent/retrieval.py` | Three chunking strategies, BM25, dense retrieval (`bge-small`), RRF fusion and a cross-encoder reranker. |
| `pa_agent/agent.py` | The workflow, two decision engines (rules and Claude), and the human-review routing. |
| `evals/` | Metrics, three eval suites, threshold tuning on the dev split only, and a run log that flags regressions. |
| `app.py` | Streamlit demo with a run view and an eval dashboard. |

## Quickstart

```bash
uv venv .venv && uv pip install -r requirements.txt      # needs `brew install tesseract`
python -m pa_agent.synth.policies && python -m pa_agent.synth.referrals -n 90
python -m evals.run_retrieval          # offline
python -m evals.run_extraction         # offline baselines; Claude configs when a key is set
python -m evals.run_e2e --split test   # offline baselines; Claude configs when a key is set
export ANTHROPIC_API_KEY=...           # enables Claude extractor/decider + model comparison
streamlit run app.py
```

---

## Evaluation design

| Stage | Metrics | Why these |
|---|---|---|
| Extraction | Precision, recall and F1 for each field; exact match for the whole document; results split by scan noise and layout; precision and recall of the validator's flags | One wrong digit in a member ID means the claim is denied, so the whole-document score matters more than average F1. |
| Retrieval | Recall@1 and @5, MRR, nDCG@10 (grade 2 = correct section, grade 1 = same policy), **payer-confusion@1**, results split by query type | Retrieving the wrong payer's policy is the most dangerous retrieval error, because the criteria differ by payer. |
| End to end | **Task completion** (no human touches *and* correct), decision accuracy, exact match on the missing-criteria set, human-review rate, **unsafe-error rate** (completed automatically but wrong), $ per document, p50/p95 latency | Unsafe errors are the number that decides whether this can run in production. |

Any threshold that is tuned is tuned on the **dev split** (the first 45 referrals). End-to-end numbers are reported on the **test split** (the last 45). Each run is saved to `evals/runs/` with its git SHA and compared with the previous run that has the same tag, so regressions are flagged automatically.

## Results (offline baselines)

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

| Extractor / decider | Task completion | Decision accuracy | Human review | **Unsafe errors** |
|---|---|---|---|---|
| regex, no repair / keyword | 0.36 | 0.78 | 0.20 | 0.44 |
| regex + repair / keyword | 0.51 | 0.78 | 0.20 | 0.29 |
| regex + repair / embedding matcher | 0.49 | 0.58 | 0.20 | 0.31 |
| Claude / Claude (Opus 5.5, Sonnet 5.5, Haiku 5.5) | *run `python -m evals.run_e2e` with an API key* | | | |

---

## Failure analysis and experiments

**1. Chunking was the main retrieval failure, not the search algorithm.**
With plain section chunks, MRR was 0.035. The right *policy* still came first 83% of the time, but almost always its *Overview* section. The reason is that only the Overview mentions the payer and the procedure. A "Coverage Criteria" chunk is a list of criteria that never says which payer or procedure it belongs to, and the exclusions text is identical across payers. Prefixing each chunk with `[payer | procedure | section]` (a contextual chunk header) raised MRR **20×, from 0.035 to 0.724**. Changing the search algorithm on bad chunks did almost nothing.

**2. Plain RRF fusion was worse than either retriever on its own.**
BM25 does well on code queries ("CPT 72148", MRR 0.75) and badly on plain-language queries (0.33). Dense retrieval is the reverse (0.05 against 0.68). Equal-weight RRF averaged the two and lost to both (MRR 0.40). Adding a cross-encoder reranker over the fused top 30 recovered both query types (0.72 and 0.73). The lesson: hybrid retrieval needs reranking or query-type-aware weighting, not just fusion.

**3. Constraining OCR repair with known formats is a cheap, large win.**
OCR on heavy scans confuses `S`/`5`, `$`/`S`, `O`/`0` and `,`/`.` (`CVH91$594284`, `MS4.12`, `G40,909`). Repairs are only accepted when they match a known format: member ID = 3 letters followed by 9 digits, NPI must pass its Luhn check digit, ICD-10 must match its pattern. That raised member-ID F1 from 0.69 to 0.94, whole-document exact match from 0.12 to 0.37, and cut unsafe errors from 44% to 29%, all at zero cost.

**4. A negative result: the threshold tuned on dev did not transfer.**
The embedding matcher for criteria reached F1 0.95 on the dev split's *clean* notes, but decision accuracy *dropped* from 0.78 to 0.58 on the test split. The cause is a mismatch between tuning data and real input: in production the matcher sees *OCR'd* notes with broken sentence boundaries and the other column of the form mixed in. Next step: tune on OCR output, not on the generator's clean text.

**5. Where the remaining errors are.**
On regex + keyword, most errors that are completed automatically come from *criteria judgement*, not extraction: 12 cases of MEETS→MISSING, 6 of MISSING→MEETS and 11 with the wrong missing set. Payer-specific duration thresholds are the hardest case. The same "5 weeks of PT" note passes Northwind (4 weeks) but fails Acme (6 weeks). This is where the Claude decider is expected to help most. It reads the retrieved policy, quotes evidence for each criterion, and is told to compare durations exactly. The two-column layout (layout 2) defeats the regex extractor completely, with 0 of 24 documents exactly right, which is the motivation for the Claude extractor (`extract_llm`).

## Model comparison: accuracy, cost, latency

`python -m evals.run_e2e --configs llm/llm --models claude-opus-5-5,claude-sonnet-5-5,claude-haiku-5-5` runs the same 45 test cases on each model. It records task completion, unsafe-error rate, $ per document (from token usage) and p50/p95 latency, so model choice becomes a measured trade-off rather than a guess. Extraction runs at `effort: low` and the decision at `effort: medium`. Refusals use the server-side fallback on Opus and Sonnet, and failures are routed to a human, never auto-completed.

## Design choices

- **Key lookup before semantic search.** Once payer and CPT are validated, the policy is fetched by `(payer, CPT)`. Search is only a fallback. Semantic search is not used where an exact key exists.
- **Precision-first routing.** Any critical validator issue, a mismatch between the policy and the CPT code, or a failed LLM call sends the case to a human. Automatic completion is only allowed when the system has evidence it is right.
- **Evidence-quoting decisions.** Every criterion check comes with a verbatim quote from the note, so a reviewer can audit a decision in seconds.
- **No PHI.** The synthetic generator makes the full pipeline and its evals reproducible and safe to share.

## Built with

Python, Anthropic SDK (structured outputs via Pydantic), Tesseract, PyMuPDF, rank-bm25, sentence-transformers (`bge-small-en-v1.5`, `ms-marco-MiniLM` cross-encoder) and Streamlit. Developed with Claude Code as a coding agent.

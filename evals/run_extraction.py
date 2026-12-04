"""Extraction eval: OCR -> {rules | rules+repair | llm | llm+repair} vs. ground truth.

Usage:  python -m evals.run_extraction --methods rules,rules_repair [--models claude-haiku-5-5,...]
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals.metrics import doc_exact, field_scores
from evals.runlog import save_run
from pa_agent.extract import FIELDS, extract_llm, extract_rules, validate_and_repair
from pa_agent.llm import CallStats, available_models, llm_available
from pa_agent.ocr import ocr_pdf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "referrals"


def run(methods: list[str], models: list[str], limit: int | None = None) -> dict:
    labels = json.loads((DATA / "labels.json").read_text())[:limit]
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        texts = list(ex.map(lambda l: ocr_pdf(str(DATA / f"{l['doc_id']}.pdf")), labels))
    print(f"OCR {len(texts)} docs in {time.time() - t0:.1f}s")
    golds = [l["fields"] for l in labels]

    configs: list[tuple[str, str | None]] = []
    for m in methods:
        if m.startswith("llm"):
            if not llm_available():
                print(f"skip {m}: no ANTHROPIC_API_KEY / GROQ_API_KEY")
                continue
            configs += [(m, model) for model in models]
        else:
            configs.append((m, None))

    results = {}
    for method, model in configs:
        name = method + (f"[{model}]" if model else "")
        stats = CallStats(model=model or "none")
        preds, issues_all = [], []

        def one(text):
            if method.startswith("llm"):
                r, st = extract_llm(text, model=model)
                return r, st
            return extract_rules(text), None

        t0 = time.time()
        with ThreadPoolExecutor((6 if model.startswith("claude") else 2) if model else 1) as ex:
            outs = list(ex.map(one, texts))
        for r, st in outs:
            if st:
                stats.add(st)
            if r is None:
                preds.append({})
                issues_all.append(["llm_failed"])
                continue
            if method.endswith("repair"):
                r, iss = validate_and_repair(r)
            else:
                _, iss = validate_and_repair(r)
            preds.append(r.model_dump())
            issues_all.append(iss)
        scores = field_scores(preds, golds, FIELDS)
        exact = [doc_exact(p, g, FIELDS) for p, g in zip(preds, golds)]
        by_noise = defaultdict(list)
        for l, e in zip(labels, exact):
            by_noise[l["noise"]].append(e)
        # how well do validator flags predict an actual error? (useful for human-in-the-loop routing)
        flagged = [bool(i) for i in issues_all]
        wrong = [not e for e in exact]
        tp = sum(f and w for f, w in zip(flagged, wrong))
        results[name] = {
            "macro_f1": scores["_macro_f1"],
            "doc_exact_match": sum(exact) / len(exact),
            "exact_by_noise": {k: sum(v) / len(v) for k, v in by_noise.items()},
            "fields": {k: v for k, v in scores.items() if not k.startswith("_")},
            "flag_precision": tp / sum(flagged) if sum(flagged) else None,
            "flag_recall": tp / sum(wrong) if sum(wrong) else None,
            "cost_usd": stats.cost_usd, "latency_s_per_doc": (time.time() - t0) / len(texts),
            "llm_errors": len(stats.errors), "refusals": stats.refusals,
            "per_doc": [{"doc_id": l["doc_id"], "noise": l["noise"], "layout": l["layout"], "exact": e,
                         "issues": i, "wrong_fields": [f for f in FIELDS if not doc_exact(p, g, [f])]}
                        for l, e, i, p, g in zip(labels, exact, issues_all, preds, golds)],
        }
        print(f"{name:40s} macroF1={scores['_macro_f1']:.3f} doc_exact={results[name]['doc_exact_match']:.3f} "
              f"by_noise={ {k: round(v, 2) for k, v in results[name]['exact_by_noise'].items()} } "
              f"cost=${stats.cost_usd:.4f}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="rules,rules_repair,llm,llm_repair")
    ap.add_argument("--models", default=",".join(available_models()))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    res = run(a.methods.split(","), a.models.split(","), a.limit)
    save_run("extraction", res, tag=a.tag)

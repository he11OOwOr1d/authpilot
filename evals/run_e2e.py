"""End-to-end eval of the agent: decision accuracy, task completion, routing safety, cost and latency.

Task completion (strict): the case is AUTO_COMPLETE (no human needed) AND the decision label is right AND
the missing-criteria set is right AND member ID + CPT were extracted correctly — i.e. the packet could be
submitted with zero human touches.
Unsafe error: the agent auto-completed a case it got wrong (the metric we most want at 0).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evals.runlog import save_run
from pa_agent.agent import process, retriever
from pa_agent.llm import CallStats, available_models, llm_available

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "referrals"

CONFIGS = {
    "rules/rules": dict(extractor="rules", decider="rules"),
    "rules/rules+key": dict(extractor="rules", decider="rules", policy_lookup="key"),
    "rules/embed+key": dict(extractor="rules", decider="rules", policy_lookup="key", matcher="embed"),
    "rules/rules-norepair": dict(extractor="rules", decider="rules", repair=False),
    "llm/llm": dict(extractor="llm", decider="llm", policy_lookup="key"),
    "rules/llm": dict(extractor="rules", decider="llm", policy_lookup="key"),
}


def evaluate(cfg_name: str, cfg: dict, labels: list[dict], model: str | None) -> dict:
    retriever()  # warm models once before threading

    def one(l):
        return process(str(DATA / f"{l['doc_id']}.pdf"), model=model, **cfg)

    with ThreadPoolExecutor((6 if (model or "").startswith("claude") else 2) if "llm" in cfg_name else 1) as ex:
        results = list(ex.map(one, labels))

    stats = CallStats(model=model or "none")
    m = defaultdict(list)
    conf = Counter()
    per_doc = []
    lat = []
    for l, r in zip(labels, results):
        if r.stats:
            stats.add(r.stats)
        lat.append(sum(r.timings.values()))
        d = r.decision
        pred = d.decision if d else "NONE"
        ok_label = pred == l["decision"]
        ok_missing = ok_label and (sorted(d.missing) if d else []) == l["missing"]
        ok_fields = (r.referral.member_id == l["fields"]["member_id"] and r.referral.cpt_code == l["fields"]["cpt_code"])
        ok_policy = r.policy_id == f"{l['payer']}-{l['fields']['cpt_code']}"
        auto = r.status == "AUTO_COMPLETE"
        correct = ok_label and ok_missing and ok_fields
        m["decision_accuracy"].append(ok_label)
        m["missing_exact"].append(ok_missing)
        m["policy_retrieved"].append(ok_policy)
        m["task_completion"].append(auto and correct)
        m["human_review_rate"].append(not auto)
        m["unsafe_error_rate"].append(auto and not correct)
        conf[(l["decision"], pred)] += 1
        per_doc.append({"doc_id": l["doc_id"], "noise": l["noise"], "layout": l["layout"], "gold": l["decision"],
                        "pred": pred, "gold_missing": l["missing"], "pred_missing": d.missing if d else None,
                        "status": r.status, "review_reasons": r.review_reasons, "policy": r.policy_id,
                        "ok_fields": ok_fields, "rationale": d.rationale if d else None})
    out = {k: sum(v) / len(v) for k, v in m.items()}
    lat.sort()
    out.update({"confusion": {f"{g}->{p}": n for (g, p), n in sorted(conf.items())},
                "cost_usd_total": stats.cost_usd, "cost_usd_per_doc": stats.cost_usd / len(labels),
                "latency_p50_s": lat[len(lat) // 2], "latency_p95_s": lat[int(len(lat) * 0.95) - 1],
                "llm_errors": len(stats.errors), "refusals": stats.refusals, "per_doc": per_doc})
    return out


def run(configs: list[str], models: list[str], limit: int | None, split: str = "all") -> dict:
    labels = json.loads((DATA / "labels.json").read_text())
    half = len(labels) // 2  # dev = first half (used for tuning thresholds), test = second half
    labels = {"all": labels, "dev": labels[:half], "test": labels[half:]}[split][:limit]
    res = {}
    for c in configs:
        uses_llm = "llm" in c
        if uses_llm and not llm_available(models[0] if models else None):
            print(f"skip {c}: no ANTHROPIC_API_KEY / GROQ_API_KEY")
            continue
        for model in (models if uses_llm else [None]):
            name = c + (f"[{model}]" if model else "")
            r = evaluate(name, CONFIGS[c], labels, model)
            res[name] = r
            print(f"{name:42s} task_completion={r['task_completion']:.3f} decision_acc={r['decision_accuracy']:.3f} "
                  f"missing_exact={r['missing_exact']:.3f} human_review={r['human_review_rate']:.3f} "
                  f"UNSAFE={r['unsafe_error_rate']:.3f} policy@1={r['policy_retrieved']:.3f} "
                  f"$/doc={r['cost_usd_per_doc']:.4f} p50={r['latency_p50_s']:.1f}s p95={r['latency_p95_s']:.1f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="rules/rules-norepair,rules/rules,rules/rules+key,rules/embed+key,rules/llm,llm/llm")
    ap.add_argument("--models", default=",".join(available_models()))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--split", default="test", choices=["all", "dev", "test"])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    save_run("e2e", run(a.configs.split(","), a.models.split(","), a.limit, a.split), tag=a.tag or a.split)

"""Retrieval eval: chunking strategy x search mode -> Recall@k, MRR, nDCG@10 (fully offline).

Relevance: the exact (policy, section) = grade 2 (the answer), another section of the same policy = grade 1.
MRR / Recall use grade-2 chunks only. Also reports 'payer confusion': top-1 hit from the right
procedure but the WRONG payer — the most dangerous error in prior auth.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

from evals.metrics import mrr, ndcg_at_k, recall_at_k
from evals.runlog import save_run
from pa_agent.retrieval import Retriever

ROOT = Path(__file__).resolve().parents[1]


def run(strategies: list[str], modes: list[str]) -> dict:
    queries = json.loads((ROOT / "data" / "retrieval_queries.json").read_text())
    res = {}
    for strat in strategies:
        R = Retriever(strat)
        for mode in modes:
            m = defaultdict(list)
            by_type = defaultdict(list)
            failures = []
            t0 = time.time()
            for q in queries:
                base, _, flt = mode.partition("+")
                hits = R.search(q["query"], mode=base, k=20,
                                payer_filter=q["policy"].split("-")[0] if flt == "filter" else None)
                ids = [h.cid for h in hits]
                rel = {c.cid for c in R.chunks if c.policy == q["policy"] and c.section == q["section"]}
                grades = {c.cid: (2 if c.section == q["section"] else 1) for c in R.chunks if c.policy == q["policy"]}
                rr = mrr(ids, rel)
                m["mrr"].append(rr)
                m["recall@1"].append(recall_at_k(ids, rel, 1))
                m["recall@5"].append(recall_at_k(ids, rel, 5))
                m["ndcg@10"].append(ndcg_at_k(ids, grades, 10))
                top = hits[0]
                m["policy_hit@1"].append(top.policy == q["policy"])
                m["payer_confusion@1"].append(top.policy != q["policy"] and top.policy.split("-")[1] == q["policy"].split("-")[1])
                by_type[q["type"]].append(rr)
                if rr < 0.5:
                    failures.append({"query": q["query"], "want": f"{q['policy']}#{q['section']}", "got_top3": ids[:3]})
            name = f"{strat}/{mode}"
            res[name] = {k: sum(v) / len(v) for k, v in m.items()}
            res[name]["mrr_by_query_type"] = {k: sum(v) / len(v) for k, v in by_type.items()}
            res[name]["ms_per_query"] = 1000 * (time.time() - t0) / len(queries)
            res[name]["failures"] = failures[:15]
            r = res[name]
            print(f"{name:28s} MRR={r['mrr']:.3f} R@1={r['recall@1']:.3f} R@5={r['recall@5']:.3f} "
                  f"nDCG@10={r['ndcg@10']:.3f} policy@1={r['policy_hit@1']:.2f} payer_conf@1={r['payer_confusion@1']:.3f} "
                  f"MRR(code/lay)={r['mrr_by_query_type'].get('code', 0):.2f}/{r['mrr_by_query_type'].get('lay', 0):.2f} "
                  f"{r['ms_per_query']:.0f}ms/q")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategies", default="fixed,section,section_ctx")
    ap.add_argument("--modes", default="bm25,dense,hybrid,hybrid_rerank,hybrid_rerank+filter")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    save_run("retrieval", run(a.strategies.split(","), a.modes.split(",")), tag=a.tag)

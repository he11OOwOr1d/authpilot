"""Statistical read-out of the latest e2e run: 95% Wilson intervals + exact paired McNemar tests.

With n=45, one case moves a rate by 2.2 points, so every comparison is reported with its uncertainty.
Usage:  python -m evals.stats [--run evals/runs/e2e_..._test.json] [--base rules/rules]
"""
from __future__ import annotations

import argparse
import glob
import json
from math import comb, sqrt


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts b, c."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def outcomes(per_doc: list[dict]) -> dict[str, list[bool]]:
    tc, unsafe = [], []
    for d in per_doc:
        auto = d["status"] == "AUTO_COMPLETE"
        ok = (d["pred"] == d["gold"] and sorted(d["pred_missing"] or []) == d["gold_missing"] and d["ok_fields"])
        tc.append(auto and ok)
        unsafe.append(auto and not ok)
    return {"task_completion": tc, "unsafe_error": unsafe}


def main(run: str, base: str) -> None:
    res = json.load(open(run))["results"]
    outs = {k: outcomes(v["per_doc"]) for k, v in res.items()}
    print(f"run: {run}\n")
    for metric in ["task_completion", "unsafe_error"]:
        print(f"{metric}  (95% Wilson CI; exact McNemar p vs {base})")
        for k, o in outs.items():
            x, y = o[metric], outs[base][metric]
            n, s = len(x), sum(x)
            lo, hi = wilson(s, n)
            b = sum(a and not c for a, c in zip(x, y))
            c = sum(c and not a for a, c in zip(x, y))
            p = mcnemar_exact(b, c) if k != base else float("nan")
            print(f"  {k:34s} {s:2d}/{n} = {s/n:.2f}  [{lo:.2f}, {hi:.2f}]  p={p:.3g}")
        print()
    llm = [k for k in outs if k.startswith("llm/llm")]
    print("pairwise between LLM models (exact McNemar p):")
    for metric in ["task_completion", "unsafe_error"]:
        for i, a in enumerate(llm):
            for bname in llm[i + 1:]:
                x, y = outs[a][metric], outs[bname][metric]
                b = sum(p and not q for p, q in zip(x, y)); c = sum(q and not p for p, q in zip(x, y))
                print(f"  {metric:15s} {a} vs {bname}: discordant {b}/{c}  p={mcnemar_exact(b, c):.3g}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=sorted(glob.glob("evals/runs/e2e_*_test.json"))[-1])
    ap.add_argument("--base", default="rules/rules")
    a = ap.parse_args()
    main(a.run, a.base)

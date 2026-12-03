"""Persist every eval run and compare against the last run to catch regressions."""
from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"

# headline metric per suite + config; drop larger than this is flagged as a regression
TOLERANCE = 0.01


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=RUNS.parent,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "nogit"


def _headline(suite: str, res: dict) -> dict[str, float]:
    key = {"extraction": "doc_exact_match", "retrieval": "mrr", "e2e": "task_completion"}[suite]
    return {cfg: v[key] for cfg, v in res.items() if isinstance(v, dict) and key in v}


def save_run(suite: str, results: dict, tag: str = "") -> Path:
    RUNS.mkdir(exist_ok=True)
    prev = [p for p in sorted(RUNS.glob(f"{suite}_*.json"))
            if json.loads(p.read_text()).get("tag", "") == tag]  # compare like with like
    ts = time.strftime("%Y%m%d-%H%M%S")
    path = RUNS / f"{suite}_{ts}{'_' + tag if tag else ''}.json"
    path.write_text(json.dumps({"suite": suite, "time": ts, "git": _git_sha(), "tag": tag, "results": results}, indent=1))
    if prev:
        old = _headline(suite, json.loads(prev[-1].read_text())["results"])
        new = _headline(suite, results)
        for cfg in sorted(set(old) & set(new)):
            d = new[cfg] - old[cfg]
            flag = "REGRESSION" if d < -TOLERANCE else ("improved" if d > TOLERANCE else "same")
            print(f"  [{flag:10s}] {cfg}: {old[cfg]:.3f} -> {new[cfg]:.3f} (vs {prev[-1].name})")
    print(f"saved {path.relative_to(RUNS.parent.parent)}")
    return path

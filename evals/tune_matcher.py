"""Tune the embedding-matcher threshold on the DEV split only (criterion-level F1), never on test."""
from __future__ import annotations

import json
from pathlib import Path

from pa_agent.agent import _match_scores, _sentences
from pa_agent.kb import PROCEDURES, criterion_text

DATA = Path(__file__).resolve().parents[1] / "data" / "referrals"

if __name__ == "__main__":
    labels = json.loads((DATA / "labels.json").read_text())
    dev = labels[: len(labels) // 2]
    pairs = []  # (best score, gold met?)
    for l in dev:
        p = PROCEDURES[l["fields"]["cpt_code"]]
        sents = _sentences(l["clinical_note"])
        for c in p.criteria:
            if c.kind == "weeks":
                continue
            sc = _match_scores(criterion_text(l["payer"], c), sents, "embed")
            pairs.append((max(sc), c.cid not in l["missing"] or l["decision"] == "NO_PA_REQUIRED"))
    best = None
    for t in [x / 100 for x in range(50, 91, 2)]:
        tp = sum(s >= t and g for s, g in pairs); fp = sum(s >= t and not g for s, g in pairs)
        fn = sum(s < t and g for s, g in pairs)
        f1 = 2 * tp / (2 * tp + fp + fn)
        print(f"thr={t:.2f} f1={f1:.3f}")
        best = max(best or (0, 0), (f1, t))
    print("best", best)

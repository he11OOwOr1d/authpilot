"""Metrics: field-level P/R/F1 for extraction, Recall@k / MRR / nDCG@k for retrieval."""
from __future__ import annotations

import math
import re


def norm(v) -> str | None:
    if v is None:
        return None
    s = re.sub(r"\s+", " ", str(v)).strip().lower()
    return s or None


def field_scores(preds: list[dict], golds: list[dict], fields: list[str]) -> dict:
    """Per field: precision = correct / predicted(non-null), recall = correct / gold(non-null).
    List fields (ICD codes) are scored per item (micro)."""
    out = {}
    for f in fields:
        tp = n_pred = n_gold = 0
        for p, g in zip(preds, golds):
            pv, gv = p.get(f), g.get(f)
            if isinstance(gv, list):
                ps, gs = {norm(x) for x in (pv or [])}, {norm(x) for x in gv}
                tp += len(ps & gs)
                n_pred += len(ps)
                n_gold += len(gs)
            else:
                pv, gv = norm(pv), norm(gv)
                n_pred += pv is not None
                n_gold += gv is not None
                tp += pv is not None and pv == gv
        prec = tp / n_pred if n_pred else 0.0
        rec = tp / n_gold if n_gold else 0.0
        out[f] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0}
    out["_macro_f1"] = sum(v["f1"] for k, v in out.items() if not k.startswith("_")) / len(fields)
    return out


def doc_exact(p: dict, g: dict, fields: list[str]) -> bool:
    for f in fields:
        if isinstance(g[f], list):
            if {norm(x) for x in p.get(f) or []} != {norm(x) for x in g[f]}:
                return False
        elif norm(p.get(f)) != norm(g[f]):
            return False
    return True


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def mrr(ranked: list[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, 1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    dcg = sum((2 ** grades.get(r, 0) - 1) / math.log2(i + 1) for i, r in enumerate(ranked[:k], 1))
    ideal = sorted(grades.values(), reverse=True)[:k]
    idcg = sum((2 ** g - 1) / math.log2(i + 1) for i, g in enumerate(ideal, 1))
    return dcg / idcg if idcg else 0.0

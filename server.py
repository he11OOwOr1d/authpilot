"""AuthPilot web app: FastAPI backend + the static "Fax Desk" frontend in web/.

    uvicorn server:app --port 8000      then open http://localhost:8000

The agent runs as a stream of Server-Sent Events, one per pipeline stage, so the UI can show
OCR -> extraction -> repair -> policy -> criteria -> routing as it happens.
"""
from __future__ import annotations

import glob
import io
import json
import re
import uuid
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from evals.stats import mcnemar_exact, outcomes, wilson
from pa_agent.agent import iter_process, retriever
from pa_agent.kb import PAYERS, PROCEDURES
from pa_agent.llm import available_models, llm_available
from pa_agent.ocr import ocr_words, page_images

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "referrals"
UPLOADS = ROOT / "data" / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
LABELS = {l["doc_id"]: l for l in json.loads((DATA / "labels.json").read_text())}

app = FastAPI(title="AuthPilot")


def _pdf_path(doc: str) -> Path:
    if doc in LABELS:
        return DATA / f"{doc}.pdf"
    if re.fullmatch(r"up_[0-9a-f]{12}", doc) and (UPLOADS / f"{doc}.pdf").exists():
        return UPLOADS / f"{doc}.pdf"
    raise HTTPException(404, "unknown document")


@app.get("/api/meta")
def meta():
    samples = []
    for d, l in LABELS.items():
        cpt = l["fields"]["cpt_code"]
        samples.append({"id": d, "noise": l["noise"], "layout": l["layout"], "payer": l["payer"],
                        "payer_name": PAYERS[l["payer"]]["name"], "cpt": cpt,
                        "procedure": PROCEDURES[cpt].lay[0] if cpt in PROCEDURES else cpt,
                        "split": "dev" if int(d.split("_")[1]) < len(LABELS) // 2 else "test"})
    return {"samples": samples, "models": available_models(), "llm": llm_available(),
            "payers": {k: {"name": v["name"], "weeks": v["therapy_weeks"]} for k, v in PAYERS.items()}}


@lru_cache(maxsize=256)
def _png(doc: str, dpi: int) -> bytes:
    buf = io.BytesIO()
    page_images(_pdf_path(doc), dpi=dpi)[0].save(buf, format="PNG", optimize=True)
    return buf.getvalue()


@app.get("/api/doc/{doc}/page.png")
def page_png(doc: str, dpi: int = 110):
    return Response(_png(doc, max(40, min(dpi, 200))), media_type="image/png",
                    headers={"Cache-Control": "max-age=86400"})


@app.get("/api/doc/{doc}/gold")
def gold(doc: str):
    if doc not in LABELS:
        raise HTTPException(404)
    return LABELS[doc]


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    body = await file.read()
    if not body.startswith(b"%PDF") or len(body) > 10_000_000:
        raise HTTPException(400, "please upload a PDF under 10 MB")
    doc = f"up_{uuid.uuid4().hex[:12]}"
    (UPLOADS / f"{doc}.pdf").write_bytes(body)
    return {"id": doc}


def _criteria_text(chunks) -> dict[str, str]:
    txt = next((c.raw for c in chunks if c.section == "Coverage Criteria"), "")
    return {cid: t.strip().rstrip(".") + "." for cid, t in
            re.findall(r"\(([CR]\d)\)\s*([^()]+?)(?=\s*\([CR]\d\)|\s*Alternatively|$)", txt)}


def _sse(obj: dict) -> str:
    return f"data: {json.dumps(obj, default=str)}\n\n"


@app.post("/api/run")
def run(doc: str = Form(...), extractor: str = Form("rules"), decider: str = Form("rules"),
        model: str | None = Form(None)):
    path = _pdf_path(doc)
    if (extractor == "llm" or decider == "llm") and not llm_available(model):
        raise HTTPException(400, "no LLM key configured")

    def stream():
        try:
            for ev in iter_process(str(path), extractor=extractor, decider=decider, model=model,
                                   policy_lookup="key"):
                st = ev["stage"]
                if st == "ocr":
                    words = [{"t": w[0], "x": w[1], "y": w[2], "w": w[3], "h": w[4]} for w in ocr_words(str(path))]
                    yield _sse({"stage": st, "text": ev["text"], "words": words, "seconds": ev["seconds"]})
                elif st == "extract":
                    yield _sse({"stage": st, "raw": ev["raw"].model_dump(), "seconds": ev["seconds"],
                                "llm_errors": ev["llm_errors"]})
                elif st == "repair":
                    yield _sse({"stage": st, "raw": ev["raw"].model_dump(), "fields": ev["referral"].model_dump(),
                                "issues": ev["issues"]})
                elif st == "policy":
                    chunks = ev["chunks"]
                    pid = ev["policy_id"] or ""
                    payer, _, cpt = pid.partition("-")
                    yield _sse({"stage": st, "policy_id": ev["policy_id"], "seconds": ev["seconds"],
                                "payer_name": PAYERS.get(payer, {}).get("name"),
                                "title": PROCEDURES[cpt].title if cpt in PROCEDURES else None,
                                "weeks": PAYERS.get(payer, {}).get("therapy_weeks"),
                                "sections": [{"section": c.section, "text": c.raw} for c in chunks],
                                "criteria": _criteria_text(chunks)})
                elif st == "decide":
                    d = ev["decision"]
                    yield _sse({"stage": st, "seconds": ev["seconds"], "decision": d.model_dump() if d else None})
                elif st == "done":
                    r = ev["result"]
                    s = r.stats
                    yield _sse({"stage": "done", "status": r.status, "reasons": r.review_reasons,
                                "timings": r.timings,
                                "llm": {"model": s.model, "calls": s.calls, "input_tokens": s.input_tokens,
                                        "output_tokens": s.output_tokens, "cost_usd": s.cost_usd,
                                        "errors": [e[:160] for e in s.errors]} if s and s.calls else None})
        except Exception as e:  # surface failures to the UI instead of a silent broken stream
            yield _sse({"stage": "error", "message": f"{type(e).__name__}: {e}"[:400]})

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/evals")
def evals():
    """Latest saved runs, summarised for the Lab view (CIs computed from per-document outcomes)."""
    out = {}
    e2e = sorted(glob.glob(str(ROOT / "evals/runs/e2e_*_test.json")))
    if e2e:
        res = json.loads(Path(e2e[-1]).read_text())["results"]
        oc = {k: outcomes(v["per_doc"]) for k, v in res.items()}
        base = "rules/rules"
        rows = []
        for k, v in res.items():
            row = {"config": k, "decision_accuracy": v["decision_accuracy"], "human_review": v["human_review_rate"],
                   "cost_per_doc": v["cost_usd_per_doc"], "policy_at_1": v["policy_retrieved"]}
            for m in ("task_completion", "unsafe_error"):
                x = oc[k][m]
                lo, hi = wilson(sum(x), len(x))
                b = sum(a and not c for a, c in zip(x, oc[base][m]))
                c = sum(c and not a for a, c in zip(x, oc[base][m]))
                row[m] = {"k": sum(x), "n": len(x), "p": sum(x) / len(x), "lo": lo, "hi": hi,
                          "p_vs_base": None if k == base else mcnemar_exact(b, c)}
            rows.append(row)
        out["e2e"] = {"run": Path(e2e[-1]).name, "base": base, "rows": rows}
    ret = sorted(glob.glob(str(ROOT / "evals/runs/retrieval_*.json")))
    if ret:
        res = json.loads(Path(ret[-1]).read_text())["results"]
        out["retrieval"] = [{"config": k, **{m: v.get(m) for m in ("mrr", "recall@1", "recall@5", "ndcg@10",
                                                                    "payer_confusion@1", "ms_per_query")}}
                            for k, v in res.items() if isinstance(v, dict)]
    ext = sorted(glob.glob(str(ROOT / "evals/runs/extraction_*.json")))
    if ext:
        res = json.loads(Path(ext[-1]).read_text())["results"]
        out["extraction"] = [{"config": k, "macro_f1": v["macro_f1"], "doc_exact": v["doc_exact_match"],
                              "by_noise": v["exact_by_noise"],
                              "member_id_f1": v["fields"]["member_id"]["f1"]} for k, v in res.items()]
    return out


@app.on_event("startup")
def _warm():
    retriever()  # load embedder + reranker once


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")

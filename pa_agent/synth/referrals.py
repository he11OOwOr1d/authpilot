"""Generate synthetic scanned/faxed referral PDFs with exact ground truth.

Because we generate the documents, every field and the correct prior-auth decision is known,
which gives a labelled evaluation set without touching real patient data (no PHI).
"""
from __future__ import annotations

import argparse
import io
import json
import random
import textwrap
from datetime import date, timedelta
from pathlib import Path

import pymupdf as fitz
from faker import Faker
from PIL import Image, ImageFilter
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

from pa_agent.kb import PAYERS, PROCEDURES, requires_pa


def npi_with_check_digit(base9: str) -> str:
    """NPI = 9 digits + Luhn check digit computed over '80840' + base9."""
    digits = [int(d) for d in "80840" + base9]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return base9 + str((10 - total % 10) % 10)


def fmt_date(d: date, style: int) -> str:
    return [d.strftime("%m/%d/%Y"), d.isoformat(), d.strftime("%b %-d, %Y")][style]


# ---------------------------------------------------------------- clinical scenario

FILLER = [
    "Vitals stable. BP 128/82, HR 74.",
    "Current medications reviewed and reconciled.",
    "No known drug allergies.",
    "Patient is alert and oriented, in no acute distress.",
    "Past medical history notable for hypertension and hyperlipidemia.",
    "Social history: nonsmoker, occasional alcohol use.",
]


def make_scenario(rng: random.Random, payer: str, cpt: str) -> tuple[str, dict]:
    """Return (clinical_note, label). label = {pa_required, decision, missing}."""
    p = PROCEDURES[cpt]
    weeks_req = PAYERS[payer]["therapy_weeks"]
    pa = requires_pa(payer, cpt)
    sentences: list[str] = []
    missing: list[str] = []

    use_bypass = bool(p.bypass) and rng.random() < 0.2
    drop = None
    if pa and not use_bypass and rng.random() < 0.5:
        drop = rng.choice(p.criteria).cid  # this criterion will NOT be satisfied

    for c in p.criteria:
        ev = rng.choice(c.evidence)
        if c.kind == "weeks":
            if drop == c.cid:
                # Either no therapy documented, or too few weeks for THIS payer (payer-specific trap)
                if rng.random() < 0.6 and weeks_req > 3:
                    n = rng.randint(2, weeks_req - 1)
                    sentences.append(ev.format(n=n))
            else:
                n = rng.randint(weeks_req, weeks_req + 4)
                sentences.append(ev.format(n=n))
        elif drop != c.cid:
            sentences.append(ev)
        if drop == c.cid:
            missing.append(c.cid)
    if use_bypass:
        sentences.append(rng.choice(rng.choice(p.bypass).evidence))
        # bypass means the dropped criterion no longer matters
        missing = []

    sentences = [x[0].upper() + x[1:] + ("" if x.endswith(".") else ".") for x in sentences]
    rng.shuffle(sentences)
    filler = rng.sample(FILLER, 2)
    note = " ".join([filler[0]] + sentences + [filler[1], f"Requesting {rng.choice(p.lay)}."])

    if not pa:
        decision, missing = "NO_PA_REQUIRED", []
    elif missing:
        decision = "MISSING_DOCUMENTATION"
    else:
        decision = "MEETS_CRITERIA"
    return note, {"pa_required": pa, "decision": decision, "missing": sorted(missing)}


# ---------------------------------------------------------------- PDF layouts

def _wrap(c: canvas.Canvas, text: str, x: float, y: float, width_chars: int, lead: float = 14) -> float:
    for line in textwrap.wrap(text, width_chars):
        c.drawString(x, y, line)
        y -= lead
    return y


def draw_form(path_pdf: io.BytesIO, layout: int, r: dict, rng: random.Random) -> None:
    c = canvas.Canvas(path_pdf, pagesize=letter)
    W, H = letter
    font = rng.choice(["Helvetica", "Times-Roman", "Courier"])
    c.setFont(font, 10)
    ds = r["_date_style"]
    if layout == 0:
        c.setFont({"Helvetica": "Helvetica-Bold", "Times-Roman": "Times-Bold", "Courier": "Courier-Bold"}[font], 15)
        c.drawString(72, H - 72, "PRIOR AUTHORIZATION REQUEST")
        c.setFont(font, 10)
        y = H - 110
        rows = [("Patient Name", r["patient_name"]), ("DOB", fmt_date(r["_dob"], ds)),
                ("Member ID", r["member_id"]), ("Health Plan", r["payer_name"]),
                ("Ordering Provider", r["provider_name"]), ("NPI", r["provider_npi"]),
                ("CPT Code", r["cpt_code"]), ("ICD-10 Code(s)", ", ".join(r["icd10_codes"]))]
        for k, v in rows:
            c.drawString(72, y, f"{k}:")
            c.drawString(210, y, v)
            y -= 20
        y -= 10
        c.drawString(72, y, "Clinical Notes:")
        _wrap(c, r["_note"], 72, y - 18, 92)
    elif layout == 1:
        c.drawString(72, H - 50, f"FAX FROM: {r['_clinic']}   {fmt_date(r['_sent'], ds)}   Page 1 of 1")
        c.line(72, H - 56, W - 72, H - 56)
        c.setFont(font, 13)
        c.drawString(72, H - 85, "REFERRAL / ORDER FORM")
        c.setFont(font, 10)
        last, first = r["_last"], r["_first"]
        y = H - 120
        rows = [("Pt", f"{last}, {first}"), ("Date of Birth", fmt_date(r["_dob"], ds)),
                ("Insurance", r["payer_name"]), ("Subscriber #", r["member_id"]),
                ("Referring Physician", r["provider_name"] + ", MD"), ("Provider NPI #", r["provider_npi"]),
                ("Procedure (CPT)", f"{r['cpt_code']} - {r['_cpt_title'][:48]}"),
                ("Dx", "  ".join(r["icd10_codes"]))]
        for k, v in rows:
            c.drawString(72, y, f"{k}: {v}")
            y -= 18
        y -= 10
        c.drawString(72, y, "Reason for referral / clinical summary:")
        _wrap(c, r["_note"], 72, y - 18, 90)
    else:  # two-column boxed layout
        c.setFont(font, 14)
        c.drawString(72, H - 70, f"{r['_clinic']} - Outpatient Order")
        c.setFont(font, 10)
        c.rect(66, H - 210, 240, 125)
        c.rect(316, H - 210, 230, 125)
        c.drawString(72, H - 100, "MEMBER INFORMATION")
        c.drawString(72, H - 120, f"Name: {r['patient_name']}")
        c.drawString(72, H - 138, f"Birth Date: {fmt_date(r['_dob'], ds)}")
        c.drawString(72, H - 156, f"Insurance ID: {r['member_id']}")
        c.drawString(72, H - 174, f"Plan: {r['payer_name']}")
        c.drawString(322, H - 100, "ORDERING PROVIDER")
        c.drawString(322, H - 120, f"Dr. {r['provider_name']}")
        c.drawString(322, H - 138, f"NPI: {r['provider_npi']}")
        c.drawString(322, H - 156, f"Phone: {r['_phone']}")
        c.drawString(72, H - 240, "SERVICE REQUESTED")
        c.drawString(72, H - 258, f"CPT/HCPCS: {r['cpt_code']}     Diagnosis: {', '.join(r['icd10_codes'])}")
        c.drawString(72, H - 290, "CLINICAL INFORMATION")
        _wrap(c, r["_note"], 72, H - 308, 92)
    c.showPage()
    c.save()


def scan(pdf_bytes: bytes, noise: str, rng: random.Random) -> bytes:
    """Rasterise and degrade the page like a fax/scan, return an image-only PDF."""
    dpi = {"clean": 200, "light": 150, "heavy": 125}[noise]
    page = fitz.open(stream=pdf_bytes, filetype="pdf")[0]
    pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csGRAY)
    img = Image.frombytes("L", (pix.width, pix.height), pix.samples)
    if noise != "clean":
        angle = rng.uniform(-1.0, 1.0) * (0.8 if noise == "light" else 2.0)
        img = img.rotate(angle, expand=False, fillcolor=255, resample=Image.BICUBIC)
        img = img.filter(ImageFilter.GaussianBlur(0.5 if noise == "light" else 0.65))
        px = img.load()
        n_specks = int(img.width * img.height * (0.0008 if noise == "light" else 0.0015))
        for _ in range(n_specks):
            px[rng.randrange(img.width), rng.randrange(img.height)] = rng.choice([0, 90])
        if noise == "heavy":  # fax-style binarisation
            img = img.point(lambda v: 0 if v < 185 else 255)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=60 if noise == "heavy" else 80)
    out = fitz.open()
    pg = out.new_page(width=page.rect.width, height=page.rect.height)
    pg.insert_image(pg.rect, stream=buf.getvalue())
    return out.tobytes()


def generate(n: int, out_dir: Path, seed: int = 42) -> None:
    rng = random.Random(seed)
    fake = Faker()
    Faker.seed(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = []
    payers, cpts = list(PAYERS), list(PROCEDURES)
    for i in range(n):
        payer, cpt = rng.choice(payers), rng.choice(cpts)
        p = PROCEDURES[cpt]
        first, last = fake.first_name(), fake.last_name()
        dob = date(1940, 1, 1) + timedelta(days=rng.randint(0, 365 * 60))
        member_id = PAYERS[payer]["member_id_prefix"] + "".join(rng.choice("0123456789") for _ in range(9))
        npi = npi_with_check_digit("1" + "".join(rng.choice("0123456789") for _ in range(8)))
        icd = [code for code, _ in rng.sample(p.icd, k=rng.randint(1, min(2, len(p.icd))))]
        note, label = make_scenario(rng, payer, cpt)
        noise = ["clean", "light", "heavy"][i % 3]
        layout = rng.randrange(3)
        rec = {
            "patient_name": f"{first} {last}", "dob": dob.isoformat(), "member_id": member_id,
            "payer_name": PAYERS[payer]["name"], "provider_name": fake.name().replace("Dr. ", "").split(" MD")[0],
            "provider_npi": npi, "cpt_code": cpt, "icd10_codes": icd,
        }
        rec["provider_name"] = " ".join(rec["provider_name"].split()[:2])
        render = dict(rec, _dob=dob, _note=note, _first=first, _last=last, _date_style=rng.randrange(3),
                      _clinic=fake.company() + " Clinic", _sent=date(2026, 11, rng.randint(1, 28)),
                      _phone=fake.numerify("(###) ###-####"), _cpt_title=p.title)
        buf = io.BytesIO()
        draw_form(buf, layout, render, rng)
        doc_id = f"ref_{i:03d}"
        (out_dir / f"{doc_id}.pdf").write_bytes(scan(buf.getvalue(), noise, rng))
        labels.append({"doc_id": doc_id, "noise": noise, "layout": layout, "payer": payer,
                       "fields": rec, "clinical_note": note, **label})
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=1))
    from collections import Counter
    print(f"wrote {n} referrals -> {out_dir}", Counter(l["decision"] for l in labels))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=90)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[2] / "data" / "referrals"))
    a = ap.parse_args()
    generate(a.n, Path(a.out))

"""Field extraction from OCR text: a regex baseline, a Claude extractor, and a validate-and-repair layer."""
from __future__ import annotations

import re
from datetime import datetime

from pydantic import BaseModel, Field

from pa_agent.kb import PAYERS

FIELDS = ["patient_name", "dob", "member_id", "payer_name", "provider_name", "provider_npi", "cpt_code", "icd10_codes"]


class Referral(BaseModel):
    patient_name: str | None = Field(None, description="Patient full name as 'First Last'")
    dob: str | None = Field(None, description="Date of birth, ISO format YYYY-MM-DD")
    member_id: str | None = Field(None, description="Insurance member / subscriber ID")
    payer_name: str | None = Field(None, description="Health plan / insurer name")
    provider_name: str | None = Field(None, description="Ordering/referring clinician 'First Last', no titles")
    provider_npi: str | None = Field(None, description="10-digit NPI of the ordering clinician")
    cpt_code: str | None = Field(None, description="5-digit CPT procedure code requested")
    icd10_codes: list[str] = Field(default_factory=list, description="ICD-10-CM diagnosis codes")
    clinical_note: str | None = Field(None, description="The clinical notes / reason for referral, verbatim")


# ------------------------------------------------------------------ regex baseline

_LABELS = {
    "patient_name": r"(?:Patient Name|Pt|Name)",
    "dob": r"(?:DOB|Date of Birth|Birth Date)",
    "member_id": r"(?:Member ID|Subscriber #|Insurance ID)",
    "payer_name": r"(?:Health Plan|Insurance|Plan)",
    "provider_name": r"(?:Ordering Provider|Referring Physician)",
    "provider_npi": r"(?:NPI #|Provider NPI #|NPI)",
    "cpt_code": r"(?:CPT Code|Procedure \(CPT\)|CPT/HCPCS)",
    "icd10_codes": r"(?:ICD-10 Code\(s\)|Dx|Diagnosis)",
}


def _grab(label: str, text: str) -> str | None:
    m = re.search(rf"^\s*{label}\s*:\s*(.+)$", text, flags=re.M)
    return m.group(1).strip() if m else None


def extract_rules(text: str) -> Referral:
    """Brittle label-based baseline: exact label strings, first match wins."""
    r = Referral()
    for f, lab in _LABELS.items():
        v = _grab(lab, text)
        if v is None:
            continue
        if f == "icd10_codes":
            r.icd10_codes = re.findall(r"\b[A-Z][A-Z0-9$]{2}[.,][0-9A-Z]{1,4}\b", v)
        elif f == "cpt_code":
            m = re.search(r"\b\d{5}\b", v)
            r.cpt_code = m.group(0) if m else None
        elif f == "provider_npi":
            m = re.search(r"\b\d{10}\b", v)
            r.provider_npi = m.group(0) if m else None
        else:
            setattr(r, f, v.split("  ")[0].strip())
    m = re.search(r"(?:Clinical Notes|clinical summary|CLINICAL INFORMATION)\s*:?\s*\n(.+)", text, flags=re.S | re.I)
    r.clinical_note = m.group(1).strip() if m else None
    if r.provider_name:
        r.provider_name = re.sub(r"^Dr\.?\s+|,?\s*MD$", "", r.provider_name)
    if r.patient_name and "," in r.patient_name:
        last, first = [x.strip() for x in r.patient_name.split(",", 1)]
        r.patient_name = f"{first} {last}"
    return r


# ------------------------------------------------------------------ Claude extractor

EXTRACT_SYSTEM = """You extract fields from OCR text of faxed healthcare referral / prior-authorization forms.
The OCR is noisy: letters and digits are often confused (O/0, S/5, l/1, $/S, B/8), punctuation is
misread (G40,909 means G40.909), and two-column layouts may interleave lines.
Rules:
- Return null for a field that is genuinely absent; never invent values.
- Normalise: dates to YYYY-MM-DD; names to 'First Last' without titles (Dr., MD); NPI = 10 digits;
  CPT = 5 digits; ICD-10 codes like M54.12 (letter, 2 digits, dot, rest).
- Correct obvious OCR confusions inside codes and IDs using the expected format
  (member IDs are 3 uppercase letters followed by 9 digits).
- clinical_note: the clinical narrative with OCR line-wrapping removed."""


def extract_llm(text: str, model: str | None = None, image_blocks: list[dict] | None = None):
    from pa_agent.llm import DEFAULT_MODEL, structured_call
    content: list[dict] = list(image_blocks or [])
    content.append({"type": "text", "text": f"<ocr_text>\n{text}\n</ocr_text>\nExtract the referral fields."})
    return structured_call(Referral, EXTRACT_SYSTEM, content, model=model or DEFAULT_MODEL, effort="low")


# ------------------------------------------------------------------ validation + deterministic repair

_DIGIT_FIX = str.maketrans({"O": "0", "o": "0", "D": "0", "Q": "0", "I": "1", "l": "1", "|": "1", "i": "1",
                            "S": "5", "s": "5", "$": "5", "B": "8", "Z": "2", "z": "2", "G": "6", "g": "9", "T": "7"})
_LETTER_FIX = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G", "$": "S"}
_PREFIXES = {v["member_id_prefix"] for v in PAYERS.values()}


def npi_valid(npi: str | None) -> bool:
    if not npi or not re.fullmatch(r"\d{10}", npi):
        return False
    digits = [int(d) for d in "80840" + npi[:9]]
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 0:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
    return (10 - total % 10) % 10 == int(npi[9])


def _norm_date(s: str | None) -> str | None:
    if not s:
        return None
    s = s.strip().translate(str.maketrans({"O": "0", "o": "0", "l": "1", "I": "1"}))
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%m-%d-%Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    m = re.search(r"(\d{1,2})/(\d{1,2})/(\d{4})", s)
    if m:
        try:
            return datetime(int(m[3]), int(m[1]), int(m[2])).date().isoformat()
        except ValueError:
            return None
    return s


def _fix_icd(code: str) -> str | None:
    c = code.strip().upper().replace(",", ".").replace(" ", "")
    if not c:
        return None
    head = _LETTER_FIX.get(c[0], c[0])
    body = c[1:].translate(_DIGIT_FIX)
    if len(body) >= 2 and "." not in body and len(body) > 2:
        body = body[:2] + "." + body[2:]
    c = head + body
    return c if re.fullmatch(r"[A-Z]\d{2}(\.[0-9A-Z]{1,4})?", c) else None


def _closest_payer(s: str | None) -> str | None:
    if not s:
        return None
    import difflib
    names = [v["name"] for v in PAYERS.values()]
    m = difflib.get_close_matches(s.strip(), names, n=1, cutoff=0.6)
    return m[0] if m else s.strip()


def validate_and_repair(r: Referral) -> tuple[Referral, list[str]]:
    """Format-constrained repair of OCR confusions. Returns repaired copy + list of issues still open."""
    r = r.model_copy(deep=True)
    issues: list[str] = []
    if r.member_id:
        mid = re.sub(r"[^A-Za-z0-9$|]", "", r.member_id)
        if len(mid) >= 12:
            prefix = "".join(_LETTER_FIX.get(ch, ch) for ch in mid[:3].upper())
            mid = prefix + mid[3:12].translate(_DIGIT_FIX)
        r.member_id = mid
        if not re.fullmatch(r"[A-Z]{3}\d{9}", mid) or mid[:3] not in _PREFIXES:
            issues.append("member_id_format")
    else:
        issues.append("member_id_missing")
    if r.provider_npi:
        r.provider_npi = re.sub(r"\D", "", r.provider_npi.translate(_DIGIT_FIX))
    if not npi_valid(r.provider_npi):
        issues.append("npi_checksum")
    if r.cpt_code:
        r.cpt_code = re.sub(r"\D", "", r.cpt_code.translate(_DIGIT_FIX))[:5]
    if not (r.cpt_code and re.fullmatch(r"\d{5}", r.cpt_code)):
        issues.append("cpt_format")
    r.icd10_codes = [c for c in (_fix_icd(x) for x in r.icd10_codes) if c]
    if not r.icd10_codes:
        issues.append("icd_missing")
    r.dob = _norm_date(r.dob)
    if not (r.dob and re.fullmatch(r"\d{4}-\d{2}-\d{2}", r.dob)):
        issues.append("dob_format")
    r.payer_name = _closest_payer(r.payer_name)
    if r.payer_name not in {v["name"] for v in PAYERS.values()}:
        issues.append("payer_unknown")
    for f in ("patient_name", "provider_name"):
        v = getattr(r, f)
        if v:
            setattr(r, f, re.sub(r"[^A-Za-z' -]", "", v).strip())
    # Cross-field check: member-ID prefix must agree with the payer
    if r.member_id and r.payer_name:
        exp = next((v["member_id_prefix"] for v in PAYERS.values() if v["name"] == r.payer_name), None)
        if exp and r.member_id[:3] != exp:
            issues.append("member_id_payer_mismatch")
    return r, issues

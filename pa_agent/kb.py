"""Structured knowledge base: fictional payers, procedures and their prior-auth policies.

Everything here is synthetic. The same structure is used to (a) render policy documents
for the retrieval corpus, (b) generate referrals whose clinical notes satisfy or miss
specific criteria, and (c) compute the ground-truth decision for each referral.
"""
from __future__ import annotations

from dataclasses import dataclass, field

PAYERS = {
    "ACME": {
        "name": "Acme Health Plan",
        "member_id_prefix": "ACM",
        "therapy_weeks": 6,
        "no_pa": {"93306", "97110"},
    },
    "NWM": {
        "name": "Northwind Mutual",
        "member_id_prefix": "NWM",
        "therapy_weeks": 4,
        "no_pa": {"93306"},
    },
    "CVH": {
        "name": "Cedar Valley Health",
        "member_id_prefix": "CVH",
        "therapy_weeks": 8,
        "no_pa": {"93306", "97110", "74177"},
    },
}


@dataclass
class Criterion:
    cid: str
    text: str                      # how the policy states it
    evidence: list[str]            # paraphrases that may appear in clinical notes
    kind: str = "flag"             # "flag" or "weeks" (conservative therapy duration)


@dataclass
class Procedure:
    cpt: str
    title: str                     # formal policy wording
    lay: list[str]                 # how clinicians / staff casually refer to it
    icd: list[tuple[str, str]]     # typical diagnoses (code, description)
    criteria: list[Criterion]
    bypass: list[Criterion] = field(default_factory=list)  # red flags: any one => criteria met
    exclusions: list[str] = field(default_factory=list)


def _weeks(what: str) -> Criterion:
    return Criterion(
        "C1",
        f"Documented failure of at least {{weeks}} weeks of conservative management ({what}).",
        [
            "completed {n} weeks of " + what + " without meaningful improvement",
            "{n} weeks of " + what + " have failed to relieve symptoms",
            "patient reports persistent symptoms despite {n} weeks of " + what,
        ],
        kind="weeks",
    )


PROCEDURES: dict[str, Procedure] = {p.cpt: p for p in [
    Procedure(
        "72148", "Magnetic resonance imaging (MRI) of the lumbar spine without contrast",
        ["lower back MRI", "MRI of the low back", "lumbar MRI scan"],
        [("M54.50", "Low back pain, unspecified"), ("M54.16", "Radiculopathy, lumbar region"),
         ("M51.26", "Other intervertebral disc displacement, lumbar region")],
        [_weeks("physical therapy and NSAIDs"),
         Criterion("C2", "Plain radiographs of the lumbar spine obtained within the prior 90 days.",
                   ["lumbar x-rays done last month", "L-spine radiographs obtained 3 weeks ago",
                    "recent lumbar spine x-ray on file"])],
        [Criterion("R1", "Red-flag findings such as cauda equina syndrome, progressive motor deficit, or suspected malignancy.",
                   ["new saddle anesthesia and urinary retention", "progressive foot drop noted on exam",
                    "history of metastatic prostate cancer with new back pain"])],
        ["Imaging for acute uncomplicated low back pain of less than six weeks duration.",
         "Routine repeat imaging without change in clinical status."],
    ),
    Procedure(
        "72141", "Magnetic resonance imaging (MRI) of the cervical spine without contrast",
        ["neck MRI", "MRI of the neck", "cervical MRI scan"],
        [("M54.2", "Cervicalgia"), ("M54.12", "Radiculopathy, cervical region")],
        [_weeks("physical therapy"),
         Criterion("C2", "Neurological examination documenting radicular findings in the upper extremity.",
                   ["diminished biceps reflex and dermatomal numbness in C6 distribution",
                    "positive Spurling test with radiating arm numbness",
                    "exam shows decreased grip strength and arm paresthesias"])],
        [Criterion("R1", "Myelopathic signs such as gait instability or hyperreflexia.",
                   ["new gait instability with positive Hoffmann sign", "bilateral hyperreflexia and clumsy hands"])],
        ["Imaging for neck pain without neurological findings of less than six weeks duration."],
    ),
    Procedure(
        "73721", "Magnetic resonance imaging (MRI) of a lower extremity joint (knee) without contrast",
        ["knee MRI", "MRI of the knee", "knee scan"],
        [("M25.561", "Pain in right knee"), ("S83.241A", "Other tear of medial meniscus, right knee, initial encounter")],
        [_weeks("rest, bracing and physical therapy"),
         Criterion("C2", "Weight-bearing radiographs of the knee within the prior 60 days.",
                   ["standing knee x-rays obtained two weeks ago", "weight-bearing knee radiographs on file from last month"])],
        [Criterion("R1", "Acute traumatic injury with mechanical locking or suspected ligament rupture.",
                   ["knee locks during walking after twisting injury", "positive Lachman test after acute sports injury"])],
        ["Screening imaging in asymptomatic patients."],
    ),
    Procedure(
        "70553", "Magnetic resonance imaging (MRI) of the brain without and with contrast",
        ["brain MRI with contrast", "head MRI", "MRI of the brain"],
        [("R51.9", "Headache, unspecified"), ("G40.909", "Epilepsy, unspecified, not intractable")],
        [Criterion("C1", "Documented focal neurological deficit, new-onset seizure, or headache with red-flag features.",
                   ["new-onset generalized seizure last week", "left-sided facial droop on exam",
                    "worst headache of life with papilledema"]),
         Criterion("C2", "Results of prior head CT if performed, or statement that none was performed.",
                   ["head CT performed in ED was unremarkable", "no prior head imaging has been performed"])],
        [],
        ["Uncomplicated chronic migraine with a normal neurological examination."],
    ),
    Procedure(
        "74177", "Computed tomography (CT) of the abdomen and pelvis with contrast",
        ["CT abdomen pelvis", "abdominal CT scan", "CAT scan of the belly"],
        [("R10.9", "Unspecified abdominal pain"), ("K57.92", "Diverticulitis of intestine, without perforation")],
        [Criterion("C1", "Abdominal pain with abnormal laboratory findings (e.g. leukocytosis) or abnormal physical exam.",
                   ["WBC elevated at 15.2", "rebound tenderness in the left lower quadrant", "leukocytosis on CBC"]),
         Criterion("C2", "Documented renal function (creatinine or eGFR) within 30 days for contrast safety.",
                   ["creatinine 0.9 checked this week", "eGFR 85 on labs from 10 days ago"])],
        [],
        ["Chronic stable abdominal pain previously evaluated with a normal CT within 12 months."],
    ),
    Procedure(
        "78815", "Positron emission tomography (PET) with concurrently acquired CT, skull base to mid-thigh",
        ["PET/CT scan", "PET scan for cancer staging", "PET CT"],
        [("C34.90", "Malignant neoplasm of unspecified part of bronchus or lung"),
         ("C18.9", "Malignant neoplasm of colon, unspecified")],
        [Criterion("C1", "Biopsy-proven malignancy or a suspicious pulmonary nodule larger than 8 mm.",
                   ["biopsy confirmed adenocarcinoma", "spiculated 1.4 cm nodule on chest CT"]),
         Criterion("C2", "Statement of how PET results will change management (initial staging or restaging).",
                   ["PET requested for initial staging prior to treatment planning",
                    "results will determine surgical candidacy"])],
        [],
        ["Surveillance in asymptomatic patients after completed therapy."],
    ),
    Procedure(
        "29881", "Arthroscopy, knee, surgical; with meniscectomy (medial or lateral)",
        ["knee scope", "arthroscopic knee surgery", "meniscus surgery"],
        [("S83.241A", "Other tear of medial meniscus, right knee, initial encounter"),
         ("M23.221", "Derangement of posterior horn of medial meniscus due to old tear, right knee")],
        [Criterion("C1", "MRI-confirmed meniscal tear.",
                   ["MRI shows complex tear of the posterior horn medial meniscus", "meniscal tear confirmed on knee MRI"]),
         _weeks("physical therapy")],
        [Criterion("R1", "Locked knee or displaced bucket-handle tear.",
                   ["displaced bucket-handle tear with locked knee"])],
        ["Arthroscopic debridement for osteoarthritis alone."],
    ),
    Procedure(
        "27447", "Arthroplasty, knee, condyle and plateau; total knee replacement",
        ["knee replacement", "total knee", "TKA surgery"],
        [("M17.11", "Unilateral primary osteoarthritis, right knee"), ("M17.0", "Bilateral primary osteoarthritis of knee")],
        [Criterion("C1", "Radiographic evidence of advanced arthritis (Kellgren-Lawrence grade 3 or 4).",
                   ["x-rays show Kellgren-Lawrence grade 4 changes", "bone-on-bone medial compartment on standing films"]),
         _weeks("NSAIDs, injections and physical therapy"),
         Criterion("C3", "Documented BMI below 40 or documented weight-management counseling.",
                   ["BMI 31.2", "BMI 36 with nutrition counseling completed"])],
        [],
        ["Active infection of the knee joint.", "Inability to participate in post-operative rehabilitation."],
    ),
    Procedure(
        "63030", "Laminotomy with decompression of nerve root(s) and/or excision of herniated disc, lumbar",
        ["back surgery", "lumbar discectomy", "microdiscectomy"],
        [("M51.16", "Intervertebral disc disorders with radiculopathy, lumbar region"),
         ("M51.26", "Other intervertebral disc displacement, lumbar region")],
        [Criterion("C1", "Imaging-confirmed disc herniation correlating with clinical findings.",
                   ["MRI shows L5-S1 disc extrusion compressing the S1 nerve root",
                    "L4-5 herniation on MRI consistent with exam findings"]),
         _weeks("physical therapy and epidural steroid injection")],
        [Criterion("R1", "Cauda equina syndrome or progressive neurological deficit.",
                   ["new saddle anesthesia and urinary retention", "progressive foot drop noted on exam"])],
        ["Axial back pain without radicular findings."],
    ),
    Procedure(
        "95810", "Polysomnography, attended, sleep staging with 4 or more additional parameters",
        ["sleep study", "overnight sleep test", "in-lab sleep study"],
        [("G47.33", "Obstructive sleep apnea (adult) (pediatric)"), ("G47.10", "Hypersomnia, unspecified")],
        [Criterion("C1", "Epworth Sleepiness Scale score documented, with symptoms such as witnessed apneas or loud snoring.",
                   ["Epworth score of 14 with witnessed apneas", "ESS 16, partner reports loud snoring and gasping"]),
         Criterion("C2", "Reason home sleep apnea testing is inappropriate (e.g. significant cardiopulmonary disease) or a prior inconclusive home study.",
                   ["home sleep test was inconclusive", "severe COPD makes home testing inappropriate"])],
        [],
        ["Testing for insomnia alone."],
    ),
    Procedure(
        "97110", "Therapeutic exercise to develop strength, endurance, range of motion and flexibility",
        ["physical therapy", "PT sessions", "rehab exercises"],
        [("M54.50", "Low back pain, unspecified"), ("M25.561", "Pain in right knee")],
        [Criterion("C1", "Documented functional goals and a plan of care signed by the treating clinician.",
                   ["plan of care with functional goals signed", "PT plan of care attached with measurable goals"])],
        [],
        ["Maintenance therapy without expectation of functional improvement."],
    ),
    Procedure(
        "93306", "Echocardiography, transthoracic, complete, with Doppler and color flow",
        ["echo", "heart ultrasound", "cardiac echo"],
        [("R01.1", "Cardiac murmur, unspecified"), ("I50.9", "Heart failure, unspecified")],
        [Criterion("C1", "Clinical indication such as new murmur, heart failure symptoms or syncope.",
                   ["new systolic murmur on exam", "dyspnea on exertion with leg edema"])],
        [],
        ["Routine screening in asymptomatic patients."],
    ),
]}


for _p in PROCEDURES.values():  # criterion ids are positional: C1, C2, ...
    for _i, _c in enumerate(_p.criteria):
        _c.cid = f"C{_i + 1}"


def requires_pa(payer: str, cpt: str) -> bool:
    return cpt not in PAYERS[payer]["no_pa"]


def criterion_text(payer: str, c: Criterion) -> str:
    return c.text.replace("{weeks}", str(PAYERS[payer]["therapy_weeks"]))


def policy_id(payer: str, cpt: str) -> str:
    return f"{payer}-{cpt}"

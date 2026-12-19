"""Build the course write-up (Word) from the experiment outputs.
Usage: python -m report.build_report   ->  report/Evidence_Grounded_MLLMs_Report.docx
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

from report.references import REFS

ROOT = Path(__file__).resolve().parent.parent
RES, RUNS = ROOT / "results", ROOT / "runs"
import sys
# The submitted report was hand-formatted in Word (fonts, colours). Never overwrite it: by default the build
# writes a separate draft; pass --overwrite-final only if the Word formatting should be discarded.
FINAL = ROOT / "report" / "Evidence_Grounded_MLLMs_Report.docx"
OUT = FINAL if "--overwrite-final" in sys.argv else ROOT / "report" / "Evidence_Grounded_MLLMs_Report_generated_draft.docx"

doc = Document()
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(11)
CITED: set[str] = set()
FIG = [0]
TAB = [0]


def cite(*keys):
    """APA in-text citation; records keys so the reference list can be checked."""
    parts = []
    for k in keys:
        CITED.add(k)
        ref = REFS[k]
        authors = ref.split(" (")[0]
        year = re.search(r"\((\d{4})", ref).group(1)
        surnames = re.findall(r"([A-Z][A-Za-z'\-]+(?:\s[A-Z][a-z]+)?),\s(?:[A-Z]\.)", authors)
        first = authors.split(",")[0]
        n_auth = authors.count(".,") + authors.count("&")
        if "&" in authors and authors.count(".,") <= 1 and len(surnames) == 2:
            name = f"{surnames[0]} & {surnames[1]}"
        elif n_auth >= 2 or "et al" in authors:
            name = f"{first} et al."
        else:
            name = first
        parts.append(f"{name}, {year}")
    return "(" + "; ".join(parts) + ")"


def H(text, level=1):
    doc.add_heading(text, level=level)


def P(text, bold_prefix=None, italic=False, size=None, align=None):
    p = doc.add_paragraph()
    if bold_prefix:
        r = p.add_run(bold_prefix)
        r.bold = True
    r = p.add_run(text)
    r.italic = italic
    if size:
        r.font.size = Pt(size)
    if align:
        p.alignment = align
    p.paragraph_format.space_after = Pt(6)
    return p


def bullets(items):
    for it in items:
        if isinstance(it, tuple):
            p = doc.add_paragraph(style="List Bullet")
            p.add_run(it[0]).bold = True
            p.add_run(it[1])
        else:
            doc.add_paragraph(it, style="List Bullet")


def figure(path, caption, width=6.3):
    if not Path(path).exists():
        P(f"[figure missing: {Path(path).name}]", italic=True)
        return
    FIG[0] += 1
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    c = P(f"Figure {FIG[0]}. {caption}", italic=True, size=9.5, align=WD_ALIGN_PARAGRAPH.CENTER)
    return FIG[0]


def table(header, rows, caption, widths=None, font=9):
    TAB[0] += 1
    P(f"Table {TAB[0]}. {caption}", bold_prefix="", italic=True, size=9.5)
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        r = cell.paragraphs[0].add_run(str(h))
        r.bold, r.font.size = True, Pt(font)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            cells[i].paragraphs[0].add_run(str(v)).font.size = Pt(font)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph()
    return TAB[0]


def f3(x):
    try:
        return f"{float(x):.3f}"
    except (TypeError, ValueError):
        return "–"


def load_json(p):
    return json.load(open(p)) if Path(p).exists() else None


def g0(run, split, *path):
    v = (det.get(run) or {}).get(split, {})
    for p in path:
        v = (v or {}).get(p)
    return f3(v)


# =====================================================================================
# Title
# =====================================================================================
t = doc.add_heading("Evidence-Grounded Multimodal Large Language Models: Hallucination Detection, "
                    "Uncertainty Estimation, and Abstention", 0)
P("Akinboye Yusuff", bold_prefix="")
P("PhD in Computer Science, North Dakota State University — Advanced Machine Learning (Instructor: Lu Liu, PhD)")
P("Final project report — December 2026", italic=True)

pope = load_json(RES / "uncertainty_syn_mhal.json")
pope_syn = load_json(RES / "uncertainty_syn.json")
rag = load_json(RES / "rag.json")
det = {r: load_json(RUNS / r / "eval.json") for r in ("det_syn", "det_claim_only", "det_mhal", "det_syn_mhal")}

H("Abstract", 1)
abs_txt = (
    "Multimodal large language models (MLLMs) answer questions about images fluently, but they often state "
    "details that the visual evidence does not support, and they do so with high confidence. This project "
    "implements and evaluates the core of an evidence-grounded uncertainty framework for MLLMs. A new "
    "claim-level cross-modal grounding detector — frozen SigLIP encoders with a trainable cross-attention "
    "fusion module and a hierarchical supported / contradicted / unverifiable head — is trained in two phases: "
    "on synthetic claims generated from COCO and Visual Genome annotations (300K generated; 134K from 8,000 images "
    "used for training here), then on the human labels of "
    "M-HalDetect. The detector's output is combined with two model signals from Qwen2.5-VL-7B — the "
    "probability of its own answer and the agreement of sampled answers — in a calibrated logistic combiner "
    "that drives an answer-or-abstain policy. All data were obtained from public sources and filtered so that "
    "no test image is used for training. ")
if pope and det.get("det_syn"):
    a = pope["baseline"]["adversarial"]
    s = pope["signals"]
    pol = {p["threshold"]: p for p in pope["abstention"]["policy"]}
    abs_txt += (
        f"The detector reaches {g0('det_syn', 'synthetic_test', 'three_way', 'accuracy')} three-way accuracy on held-out "
        f"synthetic claims but only {g0('det_syn', 'mhaldetect_test', 'not_supported', 'auroc')} AUROC on real MLLM outputs; "
        f"human labels raise this to {g0('det_mhal', 'mhaldetect_test', 'not_supported', 'auroc')}, and a claim-only control "
        f"reaches {g0('det_claim_only', 'synthetic_test', 'three_way', 'accuracy')} without the image, exposing priors in "
        "the synthetic data. On POPE, Qwen2.5-VL-7B is biased toward \"no\" rather than \"yes\" and its errors are "
        f"confident. Its calibrated answer probability detects errors with AUROC {f3(s['token (calibrated)']['auroc_error'])}; "
        f"answer-aware calibration raises this to {f3(s['combined: token + answer_prior']['auroc_error'])}, while the "
        "detector adds nothing beyond it, so the grounding hypothesis is not supported on POPE. An abstention policy "
        f"raises accuracy on answered questions from {pol[0.0]['accuracy_answered']:.1%} to "
        f"{pol[0.9]['accuracy_answered']:.1%} at {pol[0.9]['coverage']:.0%} coverage. ")
    if rag:
        pr = {p["policy"]: p for p in rag["policies"]}
        abs_txt += (f"A retrieval pilot on InfoSeek raises accuracy from {pr['never retrieve']['accuracy']:.1%} to "
                    f"{pr['always retrieve']['accuracy']:.1%} with retrieval on every question. ")
abs_txt += ("The report describes the datasets and where they were obtained, and states which parts of the proposal "
            "(LLaVA-1.5, the remaining benchmarks and the revision loop) remain future work.")
P(abs_txt)

# =====================================================================================
H("1. Introduction", 1)
P("MLLMs extend text-only language models with a vision encoder, so a single model can read a photograph, a chart "
  "or a scanned form and answer questions about it. Open models such as LLaVA " + cite("liu2023", "liu2024") +
  ", InstructBLIP " + cite("dai2023") + ", BLIP-2 " + cite("lij2023blip") + " and the Qwen-VL family " +
  cite("baij2023", "bais2025") + " have made this capability widely available. Their central weakness is "
  "hallucination: fluent output that is not supported by the input " + cite("baiz2024", "sahoo2024") + ". A model "
  "may name an object that is not in the image, assign the wrong colour or count, invent a spatial relation, or "
  "trust a misleading caption over the image itself " + cite("guan2024") + ". Object hallucination was documented "
  "early in image captioning " + cite("rohrbach2018") + " and persists in instruction-tuned MLLMs " +
  cite("liy2023", "zhou2024") + ".")
P("The stakes are highest where images carry decisions: a plausible but unsupported finding on a medical scan " +
  cite("zhu2025") + ", or a pothole reported where there is none in a road-maintenance system " + cite("arya2024") +
  ". Two lines of work address parts of this problem. Hallucination benchmarks such as POPE " + cite("liy2023") +
  ", AMBER " + cite("wangj2023") + " and HallusionBench " + cite("guan2024") + " measure how often models err, and "
  "confidence-estimation methods try to tell reliable answers from unreliable ones " + cite("geng2024", "kadavath2022") +
  ". Retrieval-augmented generation grounds answers in external evidence " + cite("lewis2020", "asai2024") + " and has "
  "been extended to multimodal inputs " + cite("abootorabi2025") + ". These threads have mostly developed "
  "separately; this project brings them together in one framework that judges each claim against the evidence and "
  "uses that judgement to decide whether to answer or abstain.")
P("Contributions of this submission. ", bold_prefix="")
bullets([
    ("A reproducible, leakage-controlled data pipeline ", "that downloads reduced versions of ten public datasets "
     "(≈7.3 GB instead of ≈56 GB) without weakening the experiments, and records where each was obtained."),
    ("A synthetic claim generator ", "that turns COCO and Visual Genome annotations into supported, contradicted and "
     "unverifiable claims under explicit rules, with matched wording across labels to limit shortcut learning."),
    ("A claim-level cross-modal grounding detector ", "(SigLIP + cross-attention, hierarchical head, evidence-conflict "
     "head) trained on synthetic claims and M-HalDetect, with a claim-only control."),
    ("A calibrated multimodal uncertainty estimator and abstention policy ", "evaluated on POPE with Qwen2.5-VL-7B for "
     "discrimination, calibration and selective prediction."),
])

# =====================================================================================
H("2. Research Questions and Scope of this Submission", 1)
table(["#", "Research question", "Status in this submission"], [
    ["RQ1", "Can unverifiable or contradicted claims be detected at the claim level from image, context and answer?",
     "Implemented and evaluated (synthetic, M-HalDetect, POPE; synthetic-to-real transfer; claim-only control)"],
    ["RQ2", "Can detector output be combined with model signals into calibrated confidence?",
     "Implemented and evaluated on POPE (token probability, sampling consistency, detector; Platt + logistic combiner)"],
    ["RQ3", "When does multimodal retrieval reduce hallucination, and when does it make it worse?",
     "Pilot: InfoSeek with 2022 Wikipedia retrieval — never / always / uncertainty-triggered (image-crop and chart sources: future work)"],
    ["RQ4", "Can verify–retrieve–revise with abstention lower hallucination at acceptable coverage?",
     "Abstention arm evaluated (risk–coverage, abstention precision); retrieval/revision arm is future work"],
], "Research questions from the proposal and what this submission delivers.", widths=[0.5, 3.0, 3.0])
P("Two changes to the proposal were made for the single 8 GB GPU available (RTX 4060 Laptop) and the deadline, and "
  "are reported openly. (i) Qwen-VL-Chat (9.6B, 2023) was replaced by its successor Qwen2.5-VL-7B " +
  cite("bais2025") + ", served 4-bit through Ollama (llama.cpp back end, model digest 5ced39dfa4ba), which exposes "
  "token log-probabilities but not internal states. (ii) The detector uses SigLIP-Base/16 at 224 px " +
  cite("zhai2023") + " rather than SigLIP-So400m/14 at 384 px; the code supports both. LLaVA-1.5-7B " +
  cite("liu2024") + " experiments are deferred: its weights could not be downloaded in time over the available "
  "connection (≈1 MB/s).")

# =====================================================================================
H("3. Related Work", 1)
P("Multimodal LLMs. ", bold_prefix="")
P("LLaVA connected a CLIP vision encoder " + cite("radford2021") + " to an LLM and trained on machine-generated "
  "instruction data " + cite("liu2023") + "; LLaVA-1.5 set a strong reproducible baseline " + cite("liu2024") +
  ". InstructBLIP " + cite("dai2023") + " and BLIP-2 " + cite("lij2023blip") + " use a query transformer, and the "
  "Qwen-VL family adds grounding and text reading " + cite("baij2023", "bais2025") + ". Vision encoders are Vision "
  "Transformers " + cite("dosovitskiy2021") + " built on the Transformer " + cite("vaswani2017") + "; SigLIP replaces "
  "CLIP's softmax contrastive loss with a pairwise sigmoid loss and gives strong image–text features " +
  cite("zhai2023") + ".")
P("Multimodal hallucination. ", bold_prefix="")
P("Surveys organise hallucination by cause and type " + cite("baiz2024", "sahoo2024") + ". CHAIR measured object "
  "hallucination in captions " + cite("rohrbach2018") + "; POPE turned it into balanced yes/no polling and showed a "
  "strong bias toward \"yes\" " + cite("liy2023") + "; AMBER covers existence, attribute and relation without an LLM "
  "judge " + cite("wangj2023") + "; HallusionBench targets language-prior and illusion failures " + cite("guan2024") +
  ". Mitigation methods act at decoding time — visual contrastive decoding " + cite("leng2024") + ", OPERA " +
  cite("huang2024") + " — or by post-hoc revision, such as LURE " + cite("zhou2024") + " and Woodpecker " +
  cite("yin2023") + ". Detectors label errors: M-HalDetect provides human segment labels and reward-model detectors " +
  cite("gunjal2024") + ", and MHaluBench/UniHD evaluate claims with external tools " + cite("chenx2024") + ". None of "
  "these turns labels into calibrated confidence and an abstain decision.")
P("Uncertainty, calibration and selective prediction. ", bold_prefix="")
P("For text LLMs, white-box (token probabilities) and black-box (sampling consistency, verbalised confidence) "
  "methods are reviewed by " + cite("geng2024") + "; models are partly aware of what they know " +
  cite("kadavath2022") + ". SelfCheckGPT uses agreement between samples " + cite("manakul2023") + ", and semantic "
  "entropy measures uncertainty over meanings " + cite("kuhn2023", "farquhar2024") + ". Calibration is measured with "
  "ECE " + cite("naeini2015", "guo2017") + " and the Brier score " + cite("brier1950") + ", and corrected with Platt "
  "scaling " + cite("platt1999") + ", isotonic regression " + cite("zadrozny2002") + " or temperature scaling " +
  cite("guo2017") + ". Selective classification formalises answering only when confident " + cite("geifman2017") +
  ". Factuality benchmarks such as TruthfulQA " + cite("lins2022") + " and HaluEval " + cite("lij2023halu") + " and "
  "the survey of " + cite("wangy2024") + " frame how factual error is measured; claim-level evaluation follows "
  "FEVER " + cite("thorne2018") + " and FActScore's atomic facts " + cite("min2023") + ".")
P("Retrieval-augmented generation. ", bold_prefix="")
P("RAG conditions generation on retrieved passages " + cite("lewis2020") + "; Self-RAG learns when to retrieve " +
  cite("asai2024") + "; multimodal RAG is surveyed by " + cite("abootorabi2025") + ", visually rich document "
  "retrieval by " + cite("zhang2025") + " and retrieval–reasoning systems by " + cite("liy2025") + ". RAGAs offers "
  "reference-free faithfulness metrics " + cite("es2024") + ". Dense retrieval uses sentence encoders " +
  cite("reimers2019", "nussbaum2024") + " and FAISS indexes " + cite("johnson2021") + ".")

# =====================================================================================
H("4. Methodology", 1)
H("4.1 Framework overview", 2)
P("The framework (Figure 1) wraps an open-weight MLLM. The drafted answer is split into atomic claims; each claim is "
  "judged by the grounding detector against the image and text context; the uncertainty estimator fuses the "
  "detector's claim probabilities with the MLLM's own signals into one calibrated confidence; and a routing policy "
  "answers, retrieves more evidence (medium confidence) or abstains (low confidence). In this submission the detector, "
  "estimator and answer/abstain policy are implemented and evaluated; retrieval and revision are prepared but not "
  "yet evaluated.")
figure(RES / "fig_framework.png", "Evidence-grounded uncertainty framework. Shaded components (detector, "
       "uncertainty estimator) form the core; the medium-confidence retrieval path is future work.", 5.6)

H("4.2 Datasets", 2)
P("All datasets are public and were downloaded with one script (scripts/download_datasets.py). To fit a single "
  "workstation, the collection was reduced from ≈56 GB to ≈7.3 GB by downloading only what the experiments read; "
  "every test set except InfoSeek is kept in full. Table 2 summarises each dataset, its role, what was kept and "
  "its source; Figure 2 shows the composition of the training and evaluation data.")
table(["Dataset", "Role", "What was used", "Source (downloaded from)"], [
    ["COCO 2014 " + cite("lint2014"), "Phase 1 images and object labels; images for M-HalDetect, POPE, MHaluBench",
     "instances + captions annotations; 20,000 train2014 images (with VG annotations); 4,097 val2014 images used by the test sets",
     "http://images.cocodataset.org (annotations_trainval2014.zip, train2014/, val2014/)"],
    ["Visual Genome v1.4 " + cite("krishna2017"), "Phase 1 attributes and relations",
     "image_data, objects, attributes, relationships JSON for the 20,000 COCO-overlap images",
     "https://homes.cs.washington.edu/~ranjay/visualgenome/data/dataset/"],
    ["M-HalDetect " + cite("gunjal2024"), "Phase 2 fine-tuning (train), tuning (dev), real-output test",
     "train_raw.json (10,979 responses), val_raw.json (3,164 responses); 55 test-overlap images removed",
     "https://github.com/hendryx-scale/mhal-detect"],
    ["POPE " + cite("liy2023"), "MLLM hallucination baseline; detector accuracy; uncertainty fit/test",
     "COCO random, popular, adversarial splits (3 × 3,000 questions over 500 images)",
     "https://github.com/AoiDragon/POPE"],
    ["MHaluBench " + cite("chenx2024"), "Held-out claim-level test (prepared)", "image-to-text part, 200 COCO images",
     "https://huggingface.co/datasets/openkg/MHaluBench"],
    ["AMBER " + cite("wangj2023"), "Held-out existence/attribute/relation test (prepared)",
     "15,220 queries, 1,004 images", "https://github.com/junyangwang0410/AMBER (images via the authors' Google Drive link)"],
    ["HallusionBench " + cite("guan2024"), "Language-prior vs. visual-evidence conflicts (prepared)",
     "1,129 questions (951 with images)", "https://github.com/tianyi-lab/HallusionBench; images from https://huggingface.co/datasets/lmms-lab/HallusionBench"],
    ["InfoSeek " + cite("cheny2023") + " + OVEN images " + cite("huh2023"), "Knowledge-seeking QA for RAG (prepared)",
     "2,000-question val subset with images; 798 Wikipedia articles (revisions ≤ 2022-10-01)",
     "https://storage.googleapis.com/gresearch/open-vision-language/infoseek/; images: https://huggingface.co/datasets/ychenNLP/oven; text: Wikipedia API"],
    ["ChartQA " + cite("masry2022"), "Chart/document QA for RAG (prepared)", "val + test parquet (1,920 questions)",
     "https://huggingface.co/datasets/HuggingFaceM4/ChartQA"],
    ["RDD2022 (United States) " + cite("arya2024"), "Road-damage case study (prepared)",
     "4,805 train + test images with D00/D10/D20/D40 boxes", "https://doi.org/10.6084/m9.figshare.21431547 (figshare)"],
], "Datasets, their role in this study, what was used, and where each was downloaded.", widths=[1.2, 1.4, 1.9, 2.0], font=8)
figure(RES / "fig_datasets.png", "Data used in this study: (a) Phase 1 synthetic claims by type and label, "
       "(b) M-HalDetect segments by split and label, (c) evaluation and case-study data (log scale).", 6.5)

P("COCO and Visual Genome (Phase 1). ", bold_prefix="")
P("COCO 2014 " + cite("lint2014") + " provides exhaustive instance labels for 80 object categories; Visual Genome " +
  cite("krishna2017") + " adds dense object, attribute and relationship annotations for about 51K of the same "
  "images. COCO 2014 (not 2017) is used because M-HalDetect and POPE both draw their images from val2014, which keeps "
  "image identifiers consistent for leakage control. The training pool is train2014 images that also have Visual "
  "Genome annotations; a seeded sample of 20,000 was downloaded and split by image into 18,000 / 1,000 / 1,000 for "
  "training, validation and held-out synthetic testing. The annotation files (up to 0.7 GB of JSON each) are streamed "
  "once and reduced to a 15 MB per-image file (147K COCO boxes, 612K VG objects, 437K attributes and 431K relations).")
P("M-HalDetect (Phase 2). ", bold_prefix="")
P("M-HalDetect " + cite("gunjal2024") + " contains detailed descriptions generated by InstructBLIP for COCO val2014 "
  "images, with human labels on text spans: ACCURATE, INACCURATE, ANALYSIS and UNSURE. Following the proposal, "
  "ACCURATE spans map to supported and INACCURATE spans to a combined not-supported class (M-HalDetect does not "
  "separate contradicted from unverifiable); ANALYSIS and UNSURE spans are excluded. The released training file is "
  "split by image into train (9,607 responses, 2,359 images, 35,062 supported / 14,240 not-supported spans) and a dev "
  "split for tuning (1,067 responses); the released validation file (3,130 responses, 778 images) serves as the "
  "real-output test set. The question that prompted each description is passed to the detector as text context.")
P("Evaluation benchmarks. ", bold_prefix="")
P("POPE " + cite("liy2023") + " asks \"Is there a <object> in the image?\" over 500 COCO val2014 images with "
  "balanced yes/no answers; its random, popular and adversarial splits differ in how negative objects are chosen "
  "(adversarial negatives are objects that frequently co-occur with the image's objects, the hardest case). "
  "MHaluBench " + cite("chenx2024") + ", AMBER " + cite("wangj2023") + " and HallusionBench " + cite("guan2024") +
  " were downloaded in full and are held out for the next evaluation round, together with the knowledge-seeking "
  "InfoSeek subset " + cite("cheny2023") + " (images from OVEN " + cite("huh2023") + "; Wikipedia passages as of the "
  "InfoSeek knowledge-base date, 2022-10-01, so the retrieval corpus matches the benchmark), ChartQA " +
  cite("masry2022") + " and the RDD2022 United States subset " + cite("arya2024") + ".")
P("Leakage control. ", bold_prefix="")
P("POPE and MHaluBench images (698 COCO val2014 images in total) form the test-image set. M-HalDetect images that "
  "overlap it (55 images) are removed from Phase 2, M-HalDetect test images are removed from its train/dev splits, "
  "and synthetic claims use only train2014 images, which never occur in any test set.")

H("4.3 Phase 1: synthetic claim generation", 2)
P("Each training image receives up to twelve visual claims plus about half as many unverifiable claims, generated "
  "from the annotations with the label definitions of the proposal: supported if the evidence entails the claim, "
  "contradicted if it contains inconsistent information, unverifiable if it neither entails nor contradicts it. "
  "Contradictions are only produced where the annotations truly rule a claim out (Table 3). Supported and "
  "contradicted claims of the same type share templates (\"There is a … in the image.\", \"The … is <colour>.\"), and "
  "unverifiable claims reuse the same sentence shapes with properties no image can settle (\"The bus is expensive.\"), "
  "so that the label cannot be read from the wording alone; the claim-only control (Section 4.5) tests whether this "
  "succeeded. Each image also receives two evidence-conflict pairs: a \"Report:\" statement that the image supports "
  "(no conflict) or contradicts (conflict), used to train the conflict flag. Figure 3 shows an example.")
table(["Claim type", "Supported (from)", "Contradicted (rule)", "Unverifiable"], [
    ["Object", "COCO category present", "COCO category absent (COCO labels its 80 categories exhaustively)", "–"],
    ["Count", "COCO instance count (no crowd boxes, ≤ 6)", "Count changed to a different number", "\"… outside the frame\""],
    ["Attribute", "VG colour / state attribute", "Value swapped within an exclusive group (red→blue; open→closed) only if the object has no attribute from the new value", "Non-visual property (\"is expensive\", \"is made in Italy\")"],
    ["Relation", "VG spatial or verb relation", "Spatial predicate replaced by its opposite (on→under; left of→right of) only when the subject name is unique", "–"],
    ["Other", "–", "–", "Names, intents, age in years, events outside the frame"],
], "Synthetic claim rules (egm/data/synthetic.py).", widths=[0.9, 1.6, 2.4, 1.6], font=8)
figure(RES / "fig_synthetic_example.png", "Synthetic claims for one COCO training image (boxes from COCO). Green: "
       "supported; red: contradicted; grey: unverifiable.", 6.5)
P("The full synthetic set contains 18,000 training images with 106,660 supported, 97,244 contradicted and 96,571 "
  "unverifiable claims (by type: object 56K, count 43K, attribute 50K, relation 54K, unverifiable 97K) and 35,985 "
  "conflict pairs; validation and test each contain 1,000 images and about 16.7K claims.")

H("4.4 Claim-level cross-modal grounding detector", 2)
P("The detector (Figure 4) receives an image, one claim and optional text context. SigLIP's vision encoder " +
  cite("zhai2023") + " turns the 224 × 224 image into 196 patch tokens and SigLIP's text encoder turns the claim and "
  "the context into token sequences (64 tokens each); both encoders are frozen, so their features share SigLIP's "
  "image–text space. A trainable fusion module of two Transformer layers " + cite("vaswani2017") + " (width 512, 8 "
  "heads) applies self-attention over the claim tokens and cross-attention from claim tokens to the image patches and "
  "context tokens (a learned null slot is always present). The mean-pooled claim representation feeds three heads. "
  "The hierarchical head computes p(sup) = σ(h_sup), p(con) = (1 − p(sup))·σ(h_con) and p(unv) = (1 − p(sup))·(1 − σ(h_con)), "
  "so M-HalDetect, which only distinguishes supported from not supported, trains h_sup alone, while the synthetic "
  "data train both levels. The conflict head scores a context statement against the image. The cross-attention "
  "weights over image patches are returned for attention analysis.")
figure(RES / "fig_detector.png", "Detector architecture: frozen SigLIP encoders, trainable cross-attention fusion, "
       "hierarchical supported/contradicted/unverifiable head and evidence-conflict head.", 6.3)
P("Training. ", bold_prefix="")
P("Batches are grouped by image (12 images and all their claims, at most 24 per image), so each image is encoded "
  "once per step. The loss is weighted binary cross-entropy on both head levels (positive-class weights from the "
  "label frequencies handle class imbalance) plus 0.5 × the conflict loss. AdamW (learning rate 3e-4, weight decay "
  "0.01), 5% warm-up and cosine decay, bf16 autocast and gradient clipping at 1.0 are used; the checkpoint with the "
  "best validation score is kept. To fit the deadline, Phase 1 uses 8,000 of the 18,000 synthetic training images for "
  "one epoch, and Phase 2 runs two epochs over M-HalDetect train. Following Section 6.1.2 of the proposal, four "
  "detectors are trained: synthetic only; M-HalDetect only; synthetic then M-HalDetect; and a claim-only control "
  "(identical but with the image removed). All are tested on the held-out synthetic test split and the M-HalDetect "
  "test split (real MLLM outputs).")

H("4.5 Drafting MLLM and claim extraction", 2)
P("Qwen2.5-VL-7B " + cite("bais2025") + " answers each question greedily (temperature 0). The Ollama API returns the "
  "log-probability of every generated token with its top-5 alternatives; for yes/no questions the answer probability "
  "is P(yes)/(P(yes)+P(no)) from the first token. Three further answers are sampled at temperature 0.7 for the "
  "consistency signal " + cite("manakul2023") + ". Free-form answers are split into atomic claims by a rule-based "
  "splitter that keeps character spans, so each claim can be scored with the mean log-probability of its own tokens, "
  "and that marks opinion sentences (\"it appears to be…\") as analysis, mirroring M-HalDetect. For POPE, each question "
  "\"Is there a X in the image?\" becomes the claim \"There is a X in the image.\" for the detector.")

H("4.6 Uncertainty estimator and abstention policy", 2)
P("Three signals are computed per answer: token — the probability the MLLM gives its own answer; consistency — the "
  "share of sampled answers that agree with the greedy answer; detector — the detector's probability that the answer "
  "is grounded (p(sup) if the answer is \"yes\", 1 − p(sup) if \"no\"). Each signal is calibrated with Platt scaling " +
  cite("platt1999") + ", and a logistic-regression combiner over the logits of all signals produces the final "
  "confidence. The estimator is fitted on POPE random + popular and tested on the held-out adversarial split, as the "
  "proposal prescribes (fit on a held-out split, test on unseen data). The abstention policy answers only when "
  "confidence ≥ τ; sweeping τ gives the accuracy–coverage trade-off as a curve rather than a single point " +
  cite("geifman2017") + ". Because the yes/no answer itself can carry information about reliability when a model "
  "errs in one direction, an answer_prior control — a feature encoding only which answer was given — is added to "
  "every combiner comparison; a signal only adds evidence if it improves on token + answer_prior.")

H("4.7 Retrieval pilot (RQ3)", 2)
P("The retrieval pilot uses 150 randomly sampled InfoSeek " + cite("cheny2023") + " validation questions whose entity has an article in the "
  "2022 Wikipedia subset (Section 4.2). The articles are split into 120-word passages (20,324 in total), embedded with "
  "the all-MiniLM-L6-v2 sentence encoder " + cite("reimers2019") + " and indexed with FAISS inner-product search " +
  cite("johnson2021") + ". For each question the MLLM (1) answers without retrieval, (2) names the main subject of "
  "the image, and (3) answers again with the top-3 passages retrieved for \"<named entity> <question>\" as context. "
  "The image is used only as a lookup key, never as evidence for the fact itself. Answers are scored with InfoSeek's "
  "own rule: numeric answers are correct inside the official tolerance range, string answers by alias match. Three "
  "policies are compared: never retrieve, always retrieve, and retrieve only when the no-retrieval confidence (mean "
  "token probability) is below τ.")

H("4.8 Metrics", 2)
bullets([
    ("Detection: ", "precision, recall and F1 of the not-supported class; AUROC and AUPRC of p(not supported); 3-way "
     "accuracy and macro-F1 on synthetic data; per-type accuracy."),
    ("Discrimination of confidence: ", "AUROC and AUPRC with error (hallucination) as the positive class, with 95% "
     "bootstrap confidence intervals (500 resamples)."),
    ("Calibration: ", "ECE with 15 bins " + cite("naeini2015") + ", Brier score " + cite("brier1950") + ", reliability "
     "diagrams and the error rate among answers with confidence ≥ 0.9."),
    ("Selective prediction: ", "risk–coverage curves, area under the curve (AURC), risk at fixed coverage, and "
     "abstention precision (share of abstentions on questions the model would have answered wrongly)."),
])

H("4.9 Implementation", 2)
P("Python with PyTorch " + cite("paszke2019") + ", Hugging Face Transformers " + cite("wolf2020") + " and "
  "scikit-learn " + cite("pedregosa2011") + "; Qwen2.5-VL-7B through Ollama (4-bit). Hardware: one NVIDIA RTX 4060 "
  "Laptop GPU (8 GB) and 16 GB RAM. Every step is a seeded script (seed 0) — download, annotation compaction, claim "
  "generation, training, scoring and analysis — listed in Appendix A.")

# =====================================================================================
H("5. Results", 1)
H("5.1 Baseline hallucination of the drafting MLLM on POPE", 2)
if pope:
    b = pope["baseline"]
    table(["POPE split", "Questions", "Accuracy", "F1", "Yes-ratio", "Hallucination rate"],
          [[sp, b[sp]["n"], f"{b[sp]['accuracy']:.3f}", f"{b[sp]['f1']:.3f}", f"{b[sp]['yes_ratio']:.3f}",
            f"{b[sp]['hallucination_rate']:.3f}"] for sp in ("random", "popular", "adversarial")],
          "Qwen2.5-VL-7B on POPE (greedy decoding). Hallucination rate = share of questions answered \"yes\" for an "
          "absent object.")
    raw = [json.loads(l) for l in open(RUNS / "pope_qwen-ollama.jsonl")]
    errs = [r for r in raw if r["answer"] != r["label"]]
    miss = sum(r["answer"] == "no" and r["label"] == "yes" for r in errs)
    fpos = sum(r["answer"] == "yes" and r["label"] == "no" for r in errs)
    other = sum(r["answer"] == "other" for r in raw)
    dis = sum(any(s != r["answer"] for s in r["samples"]) for r in raw)
    import statistics
    med = statistics.median([r["p_yes"] if r["answer"] == "yes" else 1 - r["p_yes"] for r in errs
                             if r["answer"] in ("yes", "no") and r["p_yes"] is not None])
    P(f"Accuracy is stable across splits (random {b['random']['accuracy']:.1%}, popular {b['popular']['accuracy']:.1%}, "
      f"adversarial {b['adversarial']['accuracy']:.1%}), but the error pattern differs sharply from the \"yes\" bias "
      "POPE reported for earlier MLLMs " + cite("liy2023") + ". Qwen2.5-VL-7B answers \"yes\" to only "
      f"{b['adversarial']['yes_ratio']:.0%} of the balanced questions. Of {len(errs)} errors over {len(raw)} answered "
      f"questions, {miss} are missed objects (\"no\" for a present object) and only {fpos} are false \"yes\" answers; "
      f"{other} answers did not start with yes/no and are excluded from Table 4. The errors are confident: the median "
      f"probability the model assigned to its own wrong answer is {med:.2f}. Sampling three further answers at "
      f"temperature 0.7 changed the answer for only {dis} of {len(raw)} questions, so sampling consistency carries "
      "almost no information for short answers from this model — a result that matters for RQ2 below.")
    figure(RES / "fig_pope_errors.png", "Qwen2.5-VL-7B on POPE. (a) Errors by type and split: almost all are missed "
           "objects, not hallucinated ones. (b) Probability the model gave its own answer, for correct and wrong answers "
           "(yes/no answers only): wrong answers are often near-certain.", 6.5)
    pope_raw_stats = dict(errors=len(errs), miss=miss, fpos=fpos, med=med, dis=dis, n=len(raw))
else:
    P("[POPE results pending]", italic=True)

H("5.2 Grounding detector (RQ1) and synthetic-to-real transfer", 2)
rows = []
names = {"det_syn": "Synthetic", "det_mhal": "M-HalDetect only", "det_syn_mhal": "Synthetic → M-HalDetect",
         "det_claim_only": "Synthetic, claim only (no image)"}
for k in ("det_syn", "det_claim_only", "det_mhal", "det_syn_mhal"):
    r = det.get(k)
    if not r:
        continue
    s, m = r.get("synthetic_test", {}), r.get("mhaldetect_test", {})
    rows.append([names[k], f3(s.get("three_way", {}).get("accuracy")), f3(s.get("three_way", {}).get("macro_f1")),
                 f3(s.get("not_supported", {}).get("auroc")), f3(m.get("not_supported", {}).get("f1")),
                 f3(m.get("not_supported", {}).get("auroc")), f3(m.get("not_supported", {}).get("auprc"))])
if rows:
    table(["Training data", "Synth. 3-way acc", "Synth. macro-F1", "Synth. AUROC", "M-HalDetect F1",
           "M-HalDetect AUROC", "M-HalDetect AUPRC"], rows,
          "Detector results on held-out synthetic test claims and on real MLLM outputs (M-HalDetect test). "
          "F1/AUROC/AUPRC use not-supported as the positive class.", font=8)
    if (RES / "fig_detector_results.png").exists():
        figure(RES / "fig_detector_results.png", "Detector accuracy by claim type on held-out synthetic claims "
               "(with and without the image) and not-supported AUROC on real M-HalDetect outputs.", 6.3)
    DETECTOR_DISCUSSION = True
else:
    P("[detector results pending]", italic=True)

H("5.3 Detector on POPE claims", 2)
pd_path = RES / "pope_detector.json"
pdj = load_json(pd_path)
if pdj:
    table(["Detector", "POPE split", "Accuracy", "F1 (absent objects)", "AUROC"],
          [[r["detector"], r["split"], f3(r["accuracy"]), f3(r["f1"]), f3(r["auroc"])] for r in pdj],
          "Grounding detector judging POPE object claims directly (\"There is a X in the image.\"), positive class = "
          "absent object.", font=9)
    d = {(r["detector"], r["split"]): r for r in pdj}
    P("Judged directly, POPE object claims are harder for the detector than its own synthetic object claims. The "
      f"synthetic-only detector separates present from absent objects with AUROC {f3(d[('Synthetic', 'random')]['auroc'])} "
      f"on the random split but only {f3(d[('Synthetic', 'adversarial')]['auroc'])} on the adversarial split, whose absent "
      "objects co-occur with the scene — exactly the frequency prior the claim-only control exposed (Section 6). After "
      "Phase 2 the detector labels almost every POPE claim supported (AUROC "
      f"{f3(d[('Synthetic → M-HalDetect', 'adversarial')]['auroc'])}): M-HalDetect's long descriptive segments are mostly "
      "accurate and stylistically unlike short existence claims, and two epochs on them overwrite the Phase 1 object "
      "judgement. Mixing synthetic and human-labelled batches during Phase 2 is the obvious remedy.")
else:
    P("[POPE detector results pending]", italic=True)

H("5.4 Calibrated uncertainty (RQ2)", 2)
if pope:
    rows = []
    for k, v in pope["signals"].items():
        ci = v.get("auroc_ci", [None, None])
        rows.append([k, f3(v.get("auroc_error")), f"{f3(ci[0])}–{f3(ci[1])}", f3(v.get("auprc_error")), f3(v["ece"]),
                     f3(v["brier"]), f3(v["aurc"]), f3(v.get("high_conf_error_rate"))])
    table(["Confidence signal", "AUROC (error)", "95% CI", "AUPRC (error)", "ECE", "Brier", "AURC",
           "Error rate at conf ≥ 0.9"], rows,
          f"Confidence signals on the held-out POPE adversarial split (n = {pope['baseline']['n_test']}; fitted on "
          f"random + popular, n = {pope['baseline']['n_train']}). Detector = synthetic → M-HalDetect. answer_prior is a "
          "control that encodes only which answer (yes/no) was given. Lower is better for ECE, Brier, AURC.", font=8)
    figure(RES / "uncertainty_syn_mhal.png", "Left: risk–coverage curves on POPE adversarial (error rate among answered "
           "questions as the least confident are withheld). Right: reliability diagram of the full combined confidence.", 6.5)
else:
    P("[uncertainty results pending]", italic=True)

H("5.5 Abstention (RQ4, abstention arm)", 2)
if pope:
    pol = pope["abstention"]["policy"]
    table(["Threshold τ", "Coverage", "Accuracy on answered", "Errors answered", "Abstained", "Abstention precision"],
          [[f"{p['threshold']:.2f}", f3(p["coverage"]), f3(p["accuracy_answered"]), p["errors_answered"],
            p["abstained"], f3(p["abstention_precision"])] for p in pol],
          f"Answer-or-abstain policy using \"{pope['abstention']['confidence']}\" on POPE adversarial.", font=9)
else:
    P("[abstention results pending]", italic=True)

H("5.6 Retrieval pilot on InfoSeek (RQ3)", 2)
if rag:
    table(["Policy", "Accuracy", "Retrieval rate", "Latency (s / question)"],
          [[p["policy"], f3(p["accuracy"]), f"{p['retrieval_rate']:.2f}", f"{p['latency_s']:.2f}"] for p in rag["policies"]],
          f"Qwen2.5-VL-7B on {rag['n']} InfoSeek questions with and without retrieved 2022 Wikipedia passages (top-3, "
          "MiniLM + FAISS). Confidence = mean token probability of the no-retrieval answer.", font=9)
    P(f"The MLLM named the entity correctly for {rag['entity_id_acc']:.0%} of images, and the correct article was among "
      f"the top-3 passages for {rag['recall_at_3']:.0%} of questions (recall@3). Retrieval turned {rag['helped']} wrong "
      f"answers into correct ones and {rag['hurt']} correct answers into wrong ones. When the right article was retrieved, "
      f"RAG accuracy was {f3(rag['rag_acc_when_recalled'])}; when it was not, {f3(rag['rag_acc_when_missed'])}.")
    figure(RES / "fig_rag.png", "InfoSeek retrieval pilot. (a) Accuracy against the share of questions that trigger "
           "retrieval (note the zoomed accuracy axis). (b) Accuracy with and without retrieval, split by whether the "
           "correct Wikipedia article was among the top-3 passages.", 6.5)
else:
    P("[retrieval results pending]", italic=True)

# =====================================================================================
H("6. Discussion", 1)


def g(run, split, *path):
    v = (det.get(run) or {}).get(split, {})
    for p in path:
        v = (v or {}).get(p)
    return v


if det.get("det_syn"):
    s_acc, s_auc = g("det_syn", "synthetic_test", "three_way", "accuracy"), g("det_syn", "synthetic_test", "not_supported", "auroc")
    m_syn = g("det_syn", "mhaldetect_test", "not_supported", "auroc")
    m_mh = g("det_mhal", "mhaldetect_test", "not_supported", "auroc")
    m_both = g("det_syn_mhal", "mhaldetect_test", "not_supported", "auroc")
    c_acc = g("det_claim_only", "synthetic_test", "three_way", "accuracy")
    conf = g("det_syn", "synthetic_test", "conflict", "auroc")
    P("RQ1 — claim-level detection and synthetic-to-real transfer (H5). ", bold_prefix="")
    txt = (f"Trained on synthetic claims, the detector separates supported, contradicted and unverifiable claims well "
           f"on held-out synthetic data (3-way accuracy {f3(s_acc)}, not-supported AUROC {f3(s_auc)})")
    if conf:
        txt += f", and the evidence-conflict head reaches AUROC {f3(conf)}"
    txt += (f". On real MLLM outputs (M-HalDetect test) the same detector falls to AUROC {f3(m_syn)}, close to chance: "
            "the synthetic task is learnable, but its corruptions do not resemble how a real MLLM hallucinates in long "
            "descriptions. This is the large drop between the first two rows of the proposal's transfer design, and it "
            "supports the first half of H5. ")
    if m_mh is not None and m_both is not None:
        txt += (f"Human labels recover much of the gap: M-HalDetect-only training reaches AUROC {f3(m_mh)}, and "
                f"synthetic pre-training followed by M-HalDetect reaches {f3(m_both)}. ")
        txt += ("Synthetic pre-training therefore adds value on top of human labels. " if m_both > m_mh + 0.005 else
                "With this budget, synthetic pre-training does not add measurable value on top of human labels; "
                "a longer Phase 1 on all 18,000 images and the larger encoder are needed to test it properly. ")
    P(txt)
    if c_acc is not None:
        P("Claim-only control. ", bold_prefix="")
        bt_img = g("det_syn", "synthetic_test", "by_type_acc") or {}
        bt_txt = g("det_claim_only", "synthetic_test", "by_type_acc") or {}
        diffs = sorted(((bt_img[t] - bt_txt.get(t, 0), t) for t in bt_img if t in bt_txt), reverse=True)
        per = "; ".join(f"{t} {bt_img[t]:.3f} vs {bt_txt[t]:.3f}" for _, t in diffs)
        P(f"Without the image, the same architecture still reaches 3-way accuracy {f3(c_acc)} on synthetic test claims, "
          f"against {f3(s_acc)} with the image. This is the warning sign the proposal built the control to detect: most "
          "of the synthetic task can be solved from the claim text alone. Matched templates remove obvious wording "
          "cues, but frequency priors remain — present objects are dominated by common COCO categories (person, car, "
          "chair) while contradicted objects are drawn uniformly from the 80 categories; true counts are mostly small "
          "while altered counts are uniform over 1–6; true spatial relations are dominated by \"on\"; and unverifiable "
          "claims have recognisable content (names, intents, hidden properties). Per-type supported-vs-not accuracy "
          f"with vs without the image (Figure 6a) is: {per}. The types with the largest gap are where the detector "
          "actually uses visual evidence. Two fixes follow directly and are planned: sample contradicted objects and "
          "counts from the same distribution as supported ones (so the prior is uninformative), and report "
          "image-minus-text accuracy as the headline Phase 1 metric. Together with the weak transfer above, this "
          "explains why Phase 1 alone does not prepare the detector for real hallucinations.")

if pope:
    sig = pope["signals"]
    tok = sig.get("token (calibrated)", {})
    tok_raw = sig.get("token (raw)", {})
    best_key = pope["abstention"]["confidence"]
    best = sig.get(best_key, {})
    P("RQ2 — calibrated confidence (H2). ", bold_prefix="")
    txt = (f"The MLLM's own answer probability is a useful but miscalibrated signal: it detects errors with AUROC "
           f"{f3(tok_raw.get('auroc_error'))} on the held-out adversarial split, and Platt scaling fitted on the other "
           f"splits lowers its ECE from {f3(tok_raw.get('ece'))} to {f3(tok.get('ece'))}. Sampling consistency is "
           "uninformative here (AUROC 0.500): sampled yes/no answers almost never disagree with the greedy answer, so "
           "for short answers from a peaked model the black-box consistency signal collapses. ")
    dk = sig.get("detector (calibrated)", {})
    td = sig.get("combined: token + detector", {})
    ta = sig.get("combined: token + answer_prior", {})
    tad = sig.get("combined: token + answer_prior + detector", {})
    txt += (f"The detector alone reaches AUROC {f3(dk.get('auroc_error'))}, and token + detector reaches "
            f"{f3(td.get('auroc_error'))} (95% CI {f3(td.get('auroc_ci', [None])[0])}–{f3(td.get('auroc_ci', [None, None])[1])}), "
            f"well above the token signal alone ({f3(tok.get('auroc_error'))}). Taken at face value this would support H2. "
            "The answer_prior control shows that it does not: a feature that encodes only whether the model said "
            f"\"yes\" gives the same gain (token + answer_prior: {f3(ta.get('auroc_error'))}), and adding the detector to it "
            f"changes nothing ({f3(tad.get('auroc_error'))}). Because Qwen2.5-VL-7B's errors are almost all \"no\" answers "
            "for present objects, the combiner learns that a \"no\" is less reliable than a \"yes\"; a detector that "
            "calls nearly every claim supported transmits exactly this answer identity, not visual evidence. ")
    if pope_syn:
        s2 = pope_syn["signals"]
        txt += (f"The synthetic-only detector, which does discriminate on POPE, behaves the same way (token + detector "
                f"{f3(s2['combined: token + detector']['auroc_error'])}; with answer_prior "
                f"{f3(s2['combined: token + answer_prior + detector']['auroc_error'])} vs "
                f"{f3(s2['combined: token + answer_prior']['auroc_error'])} without the detector). ")
    txt += ("H2 is therefore not supported on POPE with the current detector. Two positive results remain. First, "
            "answer-aware calibration — conditioning the confidence on which answer was given — is a cheap, strong "
            f"improvement for a model with a directional bias (AURC {f3(tok.get('aurc'))} → {f3(ta.get('aurc'))}). Second, "
            "the control itself is a methodological contribution: any combiner evaluated on yes/no benchmarks should "
            "include it, or a degenerate detector will appear to help.")
    P(txt)
    pol = {p["threshold"]: p for p in pope["abstention"]["policy"]}
    p0, p8 = pol[0.0], pol.get(0.8)
    P("RQ4 — abstention (H4). ", bold_prefix="")
    P(f"Answering everything gives {f3(p0['accuracy_answered'])} accuracy with {p0['errors_answered']} errors on the "
      f"adversarial split. With threshold 0.8 the system answers {p8['coverage']:.0%} of questions at "
      f"{f3(p8['accuracy_answered'])} accuracy, leaving {p8['errors_answered']} errors, and abstention precision is "
      f"{f3(p8['abstention_precision'])} — roughly {p8['abstention_precision'] / max(1e-9, 1 - p0['accuracy_answered']):.1f}× "
      "the base error rate, i.e. abstentions concentrate on questions the model would have answered wrongly. H4 is "
      "supported for the abstention arm: error on answered questions falls at every stated coverage level (Table 8). "
      "The cost is coverage, which the retrieval step (RQ3) is meant to recover by answering medium-confidence "
      "questions with more evidence instead of abstaining.")
if rag:
    pr = {p["policy"]: p for p in rag["policies"]}
    trig = [p for p in rag["policies"] if p["policy"].startswith("retrieve if")]
    bestt = max(trig, key=lambda p: p["accuracy"])
    P("RQ3 — when retrieval helps (H3, pilot). ", bold_prefix="")
    P(f"On {rag['n']} InfoSeek questions, which need facts the image cannot show, the MLLM alone answers "
      f"{pr['never retrieve']['accuracy']:.1%} correctly and always retrieving gives {pr['always retrieve']['accuracy']:.1%}. "
      f"Retrieval helped on {rag['helped']} questions and hurt on {rag['hurt']}: when the retrieved passages came from "
      f"the right article RAG accuracy was {f3(rag['rag_acc_when_recalled'])}, and when they did not it was "
      f"{f3(rag['rag_acc_when_missed'])} — irrelevant evidence is the failure mode RQ3 asks about. The best "
      f"uncertainty-triggered policy ({bestt['policy']}) reaches {bestt['accuracy']:.1%} while retrieving for "
      f"{bestt['retrieval_rate']:.0%} of questions, at {bestt['latency_s']:.2f} s per question against "
      f"{pr['always retrieve']['latency_s']:.2f} s for always retrieving. "
      + (f"Triggered retrieval thus matches always retrieving at lower cost — the accuracy difference is "
         f"{abs(bestt['accuracy'] - pr['always retrieve']['accuracy']) * rag['n']:.0f} question(s) out of {rag['n']}, well "
         "within noise — which is directionally consistent with H3 but not a significant result. The main lesson is "
         f"where retrieval fails: the MLLM names the entity correctly for only {rag['entity_id_acc']:.0%} of images and "
         f"the right article is retrieved for {rag['recall_at_3']:.0%} of questions, so entity recognition and retrieval "
         "quality, not the trigger, limit the gain. "
         if bestt["accuracy"] >= pr["always retrieve"]["accuracy"] - 0.005 else
         "Triggered retrieval lowers latency but loses accuracy against always retrieving, so H3 is not supported in "
         "this pilot: the token confidence of a short no-retrieval answer is a weak trigger for knowledge questions. ")
      + "The pilot is small and uses only the text-knowledge source; the image-crop and chart sources remain to be run.")
P("Hypothesis H1 (claim-level verification beats answer-level text-only consistency on free-form answers) needs the "
  "MHaluBench evaluation and remains open.")

H("6.1 Limitations", 2)
bullets([
    "Only one drafting MLLM (Qwen2.5-VL-7B, 4-bit) was evaluated; LLaVA-1.5 experiments are pending.",
    "The detector was trained with SigLIP-Base at 224 px on 8,000 of 18,000 synthetic images for one epoch, and "
    "with a single seed; the proposal's multi-seed confidence intervals are reported here only through bootstrap "
    "resampling of the test items.",
    "POPE probes object existence only; attribute and relation hallucination (AMBER), language-prior conflicts "
    "(HallusionBench) and claim-level free-form evaluation (MHaluBench) are prepared but not yet run.",
    "Retrieval (RQ3) was evaluated only as a small text-knowledge pilot, and the revision loop (RQ4) is not yet "
    "evaluated.",
    "The detector was not yet useful as a grounding signal on POPE; the answer_prior control shows that its apparent "
    "contribution there is answer identity.",
    "Synthetic claims use templates; despite matched wording, the claim-only control shows how much of the task can "
    "be solved from text alone.",
])

H("7. Conclusion and Future Work", 1)
P("This project built and evaluated the core of an evidence-grounded uncertainty framework for MLLMs: a "
  "leakage-controlled data pipeline over ten public datasets, a rule-based synthetic claim generator, a claim-level "
  "cross-modal grounding detector, and a calibrated uncertainty estimator with an abstention policy, evaluated on "
  "POPE with Qwen2.5-VL-7B, plus a retrieval pilot on InfoSeek. Four findings stand out. The synthetic task is "
  "learnable but transfers poorly to real hallucinations, and a claim-only control shows it is largely solvable "
  "from text priors; human labels are what make the detector useful on real outputs. Qwen2.5-VL-7B's POPE errors "
  "are confident misses rather than the classic \"yes\" bias, and sampling consistency carries no signal for it. "
  "Answer-aware calibration of the model's own probability is a strong, cheap confidence signal, and with an "
  "answer-identity control the detector adds nothing on POPE, so H2 is not yet supported. Abstention reliably "
  "trades coverage for accuracy, and retrieval helps knowledge questions when the right article is found. "
  "Next steps, in order: (0) remove the frequency priors from the synthetic generator and mix synthetic batches "
  "into Phase 2; (1) LLaVA-1.5-7B as a second drafting model, including the visual "
  "contrastive decoding baseline " + cite("leng2024") + "; (2) evaluation on MHaluBench, AMBER and HallusionBench, "
  "and comparison with a prompted MLLM verifier and HalDet-LLaVA " + cite("chenx2024") + "; (3) claim-triggered "
  "multimodal retrieval with FAISS indexes " + cite("johnson2021") + " over image crops, the 2022 Wikipedia subset "
  "and ChartQA, and the two-round verify–retrieve–revise loop; (4) the RDD2022 road-damage case study with the "
  "proposal's annotation-based labelling rules and ~100 manually verified images; (5) the full-size detector "
  "(SigLIP-So400m/384, all synthetic data, LoRA on the top encoder layers " + cite("hue2022", "dettmers2023") + ") "
  "with three seeds.")

# =====================================================================================
H("References", 1)
for k in sorted(REFS, key=lambda k: REFS[k].lower()):
    p = doc.add_paragraph(REFS[k])
    p.paragraph_format.left_indent = Inches(0.4)
    p.paragraph_format.first_line_indent = Inches(-0.4)
    p.paragraph_format.space_after = Pt(4)
    for r in p.runs:
        r.font.size = Pt(9.5)

H("Appendix A. Reproducibility", 1)
for line in [
    "python scripts/download_datasets.py            # all datasets (reduced, ≈7.3 GB)",
    "python -m egm.data.compact                     # stream COCO + VG annotations for the 20K subset",
    "python -m egm.data.synthetic                   # Phase 1 claims (18K / 1K / 1K images)",
    "python -m egm.data.mhaldetect                  # Phase 2 splits with test images removed",
    "bash scripts/run_detector_experiments.sh       # four detectors, evaluation, POPE scoring",
    "python -m egm.run_pope --per-split 500 --samples 3     # Qwen2.5-VL-7B on POPE (Ollama)",
    "python -m egm.analyze_uncertainty --detector-tag syn_mhal   # and --detector-tag syn",
    "python -m egm.summarize_detectors              # detector figure + POPE detector table",
    "python -m egm.run_rag --n 150                  # InfoSeek retrieval pilot",
    "python -m egm.figures && python -m egm.figures_results && python -m report.build_report",
]:
    p = doc.add_paragraph(line)
    for r in p.runs:
        r.font.name, r.font.size = "Consolas", Pt(8.5)

missing = set(REFS) - CITED
if missing:
    print("references not cited in text:", sorted(missing))
print(f"{len(REFS)} references, {len(CITED)} cited, {FIG[0]} figures, {TAB[0]} tables")
doc.save(OUT)
print("saved", OUT)

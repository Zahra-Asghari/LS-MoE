#!/usr/bin/env python
# coding: utf-8

# PYTHONHASHSEED=3 python -u MM_LDAM_BreastCancer_v11_two_experts.py 2>&1 | tee v11.log
#
# v11: identical to the two-expert v9 script up to section 12b (same OUT_DIR, so every finished run is loaded from
# its cache and all earlier results stay the same). New sections, in order of running time:
#   13) reader-study package for a radiologist (20 out-of-fold cases, original images + explanation card)
#   14) report supervision with three fusion methods (one new experiment: concatenation without the report)
#   15) sensitivity analysis (one hyperparameter at a time; 12 settings x 3 splits)
# Each of them can be switched off with RUN_READER_STUDY / RUN_REPORT_EFFECT / RUN_SENSITIVITY.
#
# v10: controlled two-imaging-expert variant of v9.
# Only MG and US contribute prediction logits in moe_mgus mode.
# Joint context is retained for routing and auxiliary report supervision.
# Separate output directory prevents reuse of four-expert predictions/checkpoints.
# Frozen feature caches remain shared with v9.

# # Two-expert variant: language-supervised multimodal experts for BI-RADS ≥ 4

# **Proposed method (one model):**
# 1. Every MG and US image is encoded by a frozen DINOv2 and summarised by label-dependent attention.
# 2. The modalities are fused by a **label-dependent mixture of experts** with two experts: MG and US.
# 3. **The report supervises training only**, in four ways:
#    - (a) cross-fitted distillation from a report teacher
#    - (b) image-report alignment
#    - (c) routing guided by the MG and US sections of the report
#    - (d) a local LLM (Qwen2.5-7B-Instruct) extracts 15 structured BI-RADS lexicon findings from every masked report, and the image model learns to predict them from the pixels.
# 4. At test time only the images enter the model.
# 
# **Confirmatory evaluation:** all runs use **new outer splits** (seeds 11, 12, 13) that were not used for any design decision. The only comparisons are with the published method on this dataset (Nouman & Haraguchi 2026, re-implemented on the same encoders) and the necessary ablations.

# ## 0) Libraries and folder structure
# 
# Expected structure. Place the notebook **next to** the data folder (or change `DATA_DIR` in the settings cell):
# ```
# project/
# ├── MM_LDAM_BreastCancer.ipynb
# └── Breast Cancer Project/
#     ├── BCMID_annotations.tsv      (or an Excel .xlsx file; both are supported)
#     ├── 0103y17/
#     │   ├── Mammogram/0103y17_L_CC_3.png, 0103y17_L_MLO_2.png, ...
#     │   ├── Ultrasound/0103y17_US_L_1.png, ...
#     │   └── 0103y17_US_MG_Report.pdf
#     └── ...
# ```
# The first run downloads the pretrained weights from Hugging Face (Bio_ClinicalBERT about 440 MB, DINOv2-Base about 350 MB).

# In[1]:


# Installs any missing package into THIS kernel's Python (works in Anaconda / Windows too).
# torch is not installed automatically: for a GPU install the CUDA build from https://pytorch.org
# Reproducibility configuration: set before importing PyTorch or initializing CUDA.
# For complete Python hash determinism, launch with PYTHONHASHSEED=42.
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import importlib, importlib.util, subprocess, sys
REQUIRED = {"timm": "timm", "transformers": "transformers", "pypdf": "pypdf", "sklearn": "scikit-learn",
            "scipy": "scipy", "pandas": "pandas", "openpyxl": "openpyxl", "matplotlib": "matplotlib", "tqdm": "tqdm"}
missing = [pip for mod, pip in REQUIRED.items() if importlib.util.find_spec(mod) is None]
if missing:
    print("installing:", missing)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    importlib.invalidate_caches()
if importlib.util.find_spec("torch") is None:
    raise ImportError("PyTorch is missing: see https://pytorch.org/get-started/locally/")
print("all required packages are available")


# In[ ]:


import os, re, math, json, glob, random, hashlib, warnings, time
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from scipy import ndimage as ndi
from tqdm.auto import tqdm
from IPython.display import HTML, display

import torch
import torch.nn as nn
import torch.nn.functional as TF

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (roc_auc_score, average_precision_score, roc_curve,
                             confusion_matrix, f1_score, balanced_accuracy_score)

warnings.filterwarnings("ignore", category=UserWarning)
Image.MAX_IMAGE_PIXELS = None          # full-field mammograms are ~28 MP
from PIL import ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True  # accept slightly truncated PNG/JPEG files

DEVICE = ("cuda" if torch.cuda.is_available()
          else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
          else "cpu")
print("torch", torch.__version__, "| device:", DEVICE)


# ## 1) Settings
# All important parameters are here. Changing feature-extraction parameters (models, image size, `TEXT_MODE`) builds a new cache; training parameters do not.

# In[3]:


# ---------------- paths ----------------
def _find_data_dir():
    for cand in [Path("Breast cancer"), Path("Breast_cancer"), Path("data"), Path(".")]:
        if cand.is_dir() and any(cand.glob("*.tsv")) | any(cand.glob("*.xlsx")) | any(cand.glob("*.xls")) | any(cand.glob("*.csv")):
            return cand
    return Path(".")

DATA_DIR   = _find_data_dir()     # folder with patient sub-folders + label file
LABEL_FILE = None                 # None = auto-detect (*.xlsx / *.xls / *.csv / *.tsv inside DATA_DIR)
CACHE_DIR  = Path("cache_mmldam") # extracted features are stored here (safe to delete)
OUT_DIR    = Path("outputs_mmldam_two_experts")

# ---------------- pretrained encoders (frozen) ----------------
TEXT_MODEL     = "emilyalsentzer/Bio_ClinicalBERT"    # the Clinical-BERT used by the LDAM paper [ref 2]
IMG_BACKBONE   = "vit_base_patch14_dinov2.lvd142m"    # any timm model; e.g. "convnext_small.fb_in22k_ft_in1k"
IMG_PRETRAINED = True
MG_SIZE = (518, 406)          # (H, W) mammogram input after breast crop, multiple of 14 for DINOv2
US_SIZE = (392, 518)          # (H, W) ultrasound input after scan-area crop
GRID_MG = (8, 6)              # patch-token grid kept per mammogram (adaptive average pooling)
GRID_US = (6, 8)              # patch-token grid kept per ultrasound image
MAX_MG_IMAGES = 8
MAX_US_IMAGES = 12            # if a patient has more, evenly spaced images are kept
MAX_TEXT_TOKENS = 1024        # long reports are encoded in 512-token chunks

# ---------------- labels / leakage control ----------------
TEXT_MODE    = "masked"       # "masked" | "findings_only" | "raw" (raw = leaks BI-RADS, only for comparison)
DROP_BIRADS6 = False          # True = drop already biopsy-proven cancers (BI-RADS 6) from the study
LABELS = ["Normal", "Benign", "Malignant"]            # multi-label head as in the paper; cancer = "Malignant"
LABEL_TEXTS = {                                        # label *names* embedded by Clinical-BERT (E_Y)
    "Normal":    "normal breast with no abnormality, negative for cancer",
    "Benign":    "benign breast lesion, negative for cancer",
    "Malignant": "malignant breast cancer, carcinoma, positive for cancer",
}
CANCER_IDX = LABELS.index("Malignant")

# ---------------- model / training ----------------
F_DIM        = 256     # size of z vectors (F in the paper)
TEXT_NGRAM   = 3       # k1 of the 1D-CNN on the cross-attention matrix (text)
CTX_LAYERS   = 1       # Transformer layers over image tokens (paper: BiGRU); 0 = off
DROPOUT      = 0.3
MOD_DROPOUT  = 0.2     # probability to hide a whole modality during training (robust to missing data)
IMG_DROPOUT  = 0.15    # probability to drop individual images during training
TOKEN_DROPOUT= 0.1     # probability to drop individual tokens (words / patches) during training
AUX_W        = 0.3     # weight of per-modality auxiliary heads
LABEL_REG_W  = 0.1     # weight of the label-embedding term of Eq. (12)
LR, WEIGHT_DECAY = 3e-4, 1e-2
EPOCHS, PATIENCE, BATCH_SIZE = 60, 12, 16
N_FOLDS, SEED = 5, 3
RUN_ABLATIONS = False # True

CACHE_DIR.mkdir(parents=True, exist_ok=True); OUT_DIR.mkdir(parents=True, exist_ok=True)

def seed_everything(s=SEED):
    """Seed RNGs and require deterministic PyTorch operations.

    Call before model initialization for each independently seeded run.
    """
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)

seed_everything()
print("DATA_DIR =", DATA_DIR.resolve())


# In[4]:


# ==================== v2/v3 settings ====================
# Main task: image-only prediction of BI-RADS >= 4. The report is used ONLY during training (privileged information).
N_SEEDS       = 3        # members per outer fold (different seed AND inner-validation split); predictions are averaged
CALIBRATE     = True     # Platt scaling of each member on its own inner-validation set before averaging
SPEC_TARGET   = 0.90     # sensitivity is also reported at 90 % specificity
N_BOOT        = 2000     # bootstrap resamples for confidence intervals

TEACHER_USE   = ("text",)  # teachers read only the (masked) report or one of its sections
TEACHER_FOLDS = 3          # cross-fitting: the teacher target of every training patient is out-of-fold
KD_W, KD_T    = 1.0, 2.0   # distillation weight / temperature     (fixed a priori - NOT tuned on test folds)
ALIGN_W       = 0.1        # image-report contrastive weight       (fixed a priori)
ALIGN_DIM     = 128
GATE_W, GATE_T = 0.5, 1.0  # report-guided routing weight / temperature (fixed a priori)

RUN_ALL_COHORT = True     # secondary analysis on all patients (incl. BI-RADS 6); the primary cohort is BI-RADS 1-5
ORD_W, N_ORD   = 0.5, 5   # ordinal BI-RADS auxiliary head: P(BI-RADS > k), k = 1..5 (candidate, chosen on inner validation)
REPEAT_SEEDS   = (1, 2)   # repeat MM-LDAM / mask-aware fusion / final with two other outer-fold splits (confirmation)
LOO_ALL_COHORT = True     # leave-one-component-out ablation also on all patients
SHORTCUT_PID   = "00263y23"   # BI-RADS 6 case whose US attention fell on a biopsy-clip annotation (shortcut example)
PUBLISHED = {"Nouman and Haraguchi 2026": 0.871}   # reported positive-class AUROC on all 332 cases (different protocol)
FORCE_RERUN   = False    # False = reuse saved out-of-fold predictions of experiments that already finished
MOD_NAME      = {"text": "Report", "mg": "MG", "us": "US"}
FIG_DIR = OUT_DIR / "figures"; FIG_DIR.mkdir(parents=True, exist_ok=True)
(OUT_DIR / "oof").mkdir(parents=True, exist_ok=True)
# ---------------- v7: unified method ----------------
ATTR_W      = 0.3                           # weight of the LLM-findings head (training only)
USE_LLM     = True                          # False = rule-based extraction of the same findings
LLM_MODEL   = "Qwen/Qwen2.5-7B-Instruct"    # open model, runs locally; smaller GPU: "Qwen/Qwen2.5-3B-Instruct"
LLM_4BIT    = True # False                         # True = 4-bit loading (needs bitsandbytes), for GPUs with < 16 GB
REPEATS_P   = (113, 123, 133)                  # fresh outer splits, primary cohort (BI-RADS 1-5); add 14, 15 if time allows
REPEATS_ALL = (113,)                         # outer split(s) for the all-patient cohort
print("settings loaded (v7)")


# ## 2) Labels and data checks
# - IDs are read as text so that leading zeros (e.g. `00263y23`) are kept.
# - BI-RADS 0 rows (incomplete assessment) have no binary label and are left out.
# - **Patient group** = the part of the ID before `y` (e.g. `1000y16` and `1000y17` → group `1000`).

# In[6]:


def find_label_file(data_dir):
    if LABEL_FILE is not None:
        return Path(LABEL_FILE)
    cands = [p for ext in ("*.xlsx", "*.xls", "*.csv", "*.tsv") for p in Path(data_dir).glob(ext)]
    if not cands:
        raise FileNotFoundError(f"No label file (*.xlsx/*.csv/*.tsv) found in {data_dir}")
    return cands[0]

def read_labels(path):
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, dtype=str)
    else:
        df = pd.read_csv(path, sep="\t" if path.suffix.lower() == ".tsv" else None, dtype=str, engine="python")
    df.columns = [c.strip() for c in df.columns]
    cols = list(df.columns)
    def pick(keys, default_pos):
        for c in cols:
            if any(k in c.lower() for k in keys):
                return c
        return cols[default_pos]
    c_id, c_bi = pick(["id"], 0), pick(["bi-rads", "birads", "bi_rads"], 1)
    c_bin, c_pat = pick(["binary"], 2), pick(["patholog"], 3)
    out = pd.DataFrame({
        "pid":       df[c_id].astype(str).str.strip(),
        "birads":    pd.to_numeric(df[c_bi], errors="coerce"),
        "binary":    df[c_bin].astype(str).str.strip().str.capitalize().replace({"Nan": np.nan, "": np.nan}),
        "pathology": df[c_pat].astype(str).str.strip().str.capitalize().replace({"Nan": np.nan, "": np.nan}),
    })
    return out

labels_df = read_labels(find_label_file(DATA_DIR))
print("rows:", len(labels_df))
display(pd.crosstab(labels_df.birads, labels_df.pathology.fillna("—"), margins=True))

# keep rows with a usable label
labels_df = labels_df[labels_df.binary.isin(["Positive", "Negative"])].copy()
if DROP_BIRADS6:
    labels_df = labels_df[labels_df.birads != 6].copy()
labels_df["y"] = (labels_df.binary == "Positive").astype(int)
# fill pathology from binary when missing
labels_df.loc[labels_df.pathology.isna() & (labels_df.y == 1), "pathology"] = "Malignant"
labels_df.loc[labels_df.pathology.isna() & (labels_df.y == 0), "pathology"] = "Benign"
labels_df["group"] = labels_df.pid.str.split("y").str[0]
labels_df = labels_df.drop_duplicates("pid").reset_index(drop=True)
print(f"labelled patients: {len(labels_df)} | cancer-positive: {labels_df.y.sum()} "
      f"({labels_df.y.mean():.1%}) | patient groups: {labels_df.group.nunique()}")


# In[7]:


IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".dcm")
TXT_EXT = (".pdf", ".txt", ".docx")

def index_patient_folders(data_dir):
    """Map folder name -> path (searching two levels deep, case-insensitive)."""
    idx = {}
    for p in Path(data_dir).iterdir():
        if p.is_dir():
            idx[p.name.lower()] = p
            for q in p.iterdir():
                if q.is_dir() and q.name.lower() not in idx and re.search(r"y\d", q.name):
                    idx[q.name.lower()] = q
    return idx

def list_patient_files(folder):
    folder = Path(folder)
    files = [p for p in folder.rglob("*") if p.is_file()]
    mg = sorted([p for p in files if p.suffix.lower() in IMG_EXT and
                 ("mammo" in str(p.parent).lower() or re.search(r"_(CC|MLO)_", p.name, re.I))])
    us = sorted([p for p in files if p.suffix.lower() in IMG_EXT and p not in mg and
                 ("ultra" in str(p.parent).lower() or "_US_" in p.name.upper())])
    rep = sorted([p for p in files if p.suffix.lower() in TXT_EXT])
    return mg, us, rep

folder_index = index_patient_folders(DATA_DIR)
labels_df["folder"] = labels_df.pid.str.lower().map(folder_index)
audit = []
for r in labels_df.itertuples():
    if r.folder is None or (isinstance(r.folder, float) and np.isnan(r.folder)):
        audit.append((0, 0, 0)); continue
    mg, us, rep = list_patient_files(r.folder)
    audit.append((len(mg), len(us), len(rep)))
labels_df[["n_mg", "n_us", "n_report"]] = audit
missing = labels_df.folder.isna().sum()
print(f"patients with a folder: {len(labels_df) - missing} / {len(labels_df)}")
if missing:
    print("  (patients without a folder are skipped:", ", ".join(labels_df.pid[labels_df.folder.isna()].head(10)), "...)")
labels_df = labels_df[labels_df.folder.notna()].reset_index(drop=True)
display(labels_df[["n_mg", "n_us", "n_report"]].describe().T[["mean", "min", "max"]])
display(labels_df.head())


# ## 3) Report text preprocessing (with label-leakage control)

# In[8]:


def _pdf_pymupdf(path):
    try:
        import pymupdf as fitz
    except ImportError:
        import fitz
    with fitz.open(str(path)) as doc:
        return "\n".join(p.get_text("text") for p in doc)

def _pdf_pypdf(path):
    from pypdf import PdfReader
    return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)

def _pdf_pdfplumber(path):
    import pdfplumber
    with pdfplumber.open(str(path)) as pdf:
        return "\n".join((p.extract_text() or "") for p in pdf.pages)

def _pdf_pdfminer(path):
    from pdfminer.high_level import extract_text
    return extract_text(str(path))

PDF_BACKENDS = [_pdf_pymupdf, _pdf_pypdf, _pdf_pdfplumber, _pdf_pdfminer]   # first one that works is used
REPORT_ERRORS = {}

def read_report(path):
    """Text of a report (.pdf / .docx / .txt). Tries several PDF libraries; '' if nothing works."""
    path = Path(path)
    ext = path.suffix.lower()
    try:
        if ext == ".docx":
            import docx
            return "\n".join(par.text for par in docx.Document(str(path)).paragraphs)
        if ext != ".pdf":
            return path.read_text(errors="ignore")
    except Exception as e:
        REPORT_ERRORS[str(path)] = repr(e); return ""
    errs = []
    for fn in PDF_BACKENDS:
        try:
            txt = fn(path)
            if txt and txt.strip():
                return txt
            errs.append(f"{fn.__name__}: empty text")
        except Exception as e:
            errs.append(f"{fn.__name__}: {type(e).__name__}: {e}")
    REPORT_ERRORS[str(path)] = " | ".join(errs)
    return ""

_LEGEND  = re.compile(r"Category\s+Breast\s+imaging\s+reporting.*", re.I | re.S)
# no leading \b on purpose: some PDF libraries glue words together ("follow upBIRADS 2Category ...")
_BIRADS  = re.compile(r"(?:B\W{0,2}I\W{0,2}-?\W{0,2}RADS?|BIRADS?|BI\W{0,2}RAD|B\W{0,2}IRAD)\W{0,4}(?:category\W*)?\(?\s*[0-6](?:\s*[abc](?![a-z]))?\s*\)?", re.I)
_BIWORD  = re.compile(r"(?:B\W{0,2}I\W{0,2}-?\W{0,2}RADS?|BIRADS?|B\W{0,2}IRAD)", re.I)
_DOCTOR  = re.compile(r"(?:Dr|DR)\s*\.\s*[A-Za-z][\w\.]*(?:\s+[A-Za-z][\w\.]*){0,3}(?:\s*,\s*M\.?\s*S\.?c?\.?)?")   # case-sensitive on purpose
_ADMIN   = re.compile(r"|".join([                     # administrative header fields (IDs, referring doctor, dates)
    r"\bID\s*:\s*[\d/]+",
    r"Ref\.?\s*(?:Dr|Prof)\.?\s*:?.*?(?=procedure|study\s*date|clinical\s*data|age\s*:|\n|$)",
    r"Study\s*Date\s*:\s*[\w/\-\.]+(?:\s+[\d:]+)?(?:\s*[AP]M)?"]), re.I)
_LEXICON = re.compile("|".join([          # BI-RADS assessment-category wording (= the label itself)
    r"incomplete assessment", r"negative findings?", r"normal study", r"benign findings?", r"probably benign",
    r"suspicious abnormality", r"biopsy is recommended", r"highly suggestive of malignan\w*",
    r"proved malign\w* by \w+", r"proven malign\w*", r"(?:small|moderate|substantial) risk",
    r"\d+\s*months? follow\s*-?\s*up", r"annual follow\s*-?\s*up"]), re.I)
_OPINION = re.compile(r"(?:OPINION|IMPRESSION|CONCLUSION)S?\b\s*:?.*", re.I | re.S)   # radiologist's conclusion
_PROCEDURE = re.compile(r"procedure\s*:.*?(?=study\s*date|clinical\s*data|\n|$)", re.I)       # e.g. "clip insertion" (= known cancer)

def clean_report(raw, mode=TEXT_MODE):
    t = raw.replace("…", " ").replace("’", "'")
    if mode != "raw":
        t = _LEGEND.sub(" ", t)
        if mode == "findings_only":
            t = _OPINION.sub(" ", t); t = _PROCEDURE.sub(" ", t)
        t = _BIRADS.sub(" ", t); t = _BIWORD.sub(" ", t); t = _LEXICON.sub(" ", t)
        t = _ADMIN.sub(" ", t)
        t = _DOCTOR.sub(" ", t)          # radiologist names can act as a shortcut (who reads which cases)
    t = re.sub(r"[\.…]{2,}", " . ", t)
    t = re.sub(r"[^\w\s\.,;:%/\-\(\)'x]", " ", t)
    return re.sub(r"\s+", " ", t).strip().lower()

def patient_report_text(folder, mode=TEXT_MODE):
    _, _, reps = list_patient_files(folder)
    return " ".join(clean_report(read_report(p), mode) for p in reps).strip()

ex = labels_df.iloc[0]
_, _, _reps = list_patient_files(ex.folder)
if _reps:
    raw = read_report(_reps[0])
    print("RAW  :", re.sub(r"\s+", " ", raw)[:700], "\n")
    print("CLEAN:", clean_report(raw)[:700])
# read every report once: (1) were they readable?  (2) does any BI-RADS mention survive the masking?
REPORT_TEXT = {r.pid: patient_report_text(r.folder) for r in tqdm(labels_df.itertuples(), total=len(labels_df), desc="reports")}
has_file = labels_df.set_index("pid").n_report > 0
empty = [p for p, t in REPORT_TEXT.items() if has_file[p] and not t]
print(f"\nreports read: {sum(bool(t) for t in REPORT_TEXT.values())} | report file present but no text: {len(empty)}")
if REPORT_ERRORS:
    k, v = next(iter(REPORT_ERRORS.items())); print("example error ->", k, "\n   ", v)
if len(empty) > 0.2 * max(has_file.sum(), 1):
    raise RuntimeError("Most reports could not be read. Install a PDF library in this kernel, e.g. run "
                       "`%pip install pypdf` in a cell, restart the kernel, and run the notebook again. "
                       "If the PDFs are scanned images (no text layer) they need OCR first.")
_left = [p for p, t in REPORT_TEXT.items() if re.search(r"b\W?i\W?-?\W?rads?\W{0,3}[0-6]", t)]
print("reports still containing a BI-RADS score:", _left[:10] if _left else "none ✓")


# ## 4) Image preprocessing
# **Mammography:** (1) polarity correction: some images are stored as negatives (white background) and are inverted; (2) breast segmentation with the largest connected component (removes labels such as `L` and `R-CC`); (3) crop to the breast; (4) orientation (chest wall on the left); (5) intensity normalisation and resizing with preserved aspect ratio.
# 
# **Ultrasound:** (1) removal of coloured caliper markers; (2) crop to the scan area (removes scanner panels, depth numbers and the `Dist A` measurement box); (3) normalisation and resizing. Removing calipers matters because a measurement on the image is itself a cue that the finding is suspicious.

# In[9]:


def _read_dicom(path):
    import pydicom
    ds = pydicom.dcmread(str(path), force=True); a = ds.pixel_array.astype(np.float32)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        a = a.max() - a
    return a

def read_image_array(path):
    """Returns a float32 array (H,W) or (H,W,3). Works even if the extension is wrong
    (e.g. a JPEG or DICOM saved as .png). Raises IOError with a diagnostic if nothing can read it."""
    path = Path(path); errs = []
    if path.suffix.lower() == ".dcm":
        return _read_dicom(path)
    try:
        with Image.open(path) as im:
            im.load()
            if im.mode in ("I;16", "I;16B", "I", "F"):
                return np.asarray(im, np.float32)
            return np.asarray(im.convert("RGB" if im.mode in ("RGB", "RGBA", "P", "CMYK") else "L"), np.float32)
    except Exception as e:
        errs.append(f"PIL: {type(e).__name__}")
    try:
        return _read_dicom(path)
    except Exception as e:
        errs.append(f"pydicom: {type(e).__name__}")
    try:
        import cv2
        a = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_UNCHANGED)
        if a is not None:
            if a.ndim == 3: a = cv2.cvtColor(a[..., :3], cv2.COLOR_BGR2RGB)
            return a.astype(np.float32)
        errs.append("cv2: None")
    except Exception as e:
        errs.append(f"cv2: {type(e).__name__}")
    size = path.stat().st_size if path.exists() else -1
    head = path.read_bytes()[:8] if size > 0 else b""
    raise IOError(f"unreadable image ({size} bytes, header {head!r}; {'; '.join(errs)})")

def _unit(a):
    a = a - a.min()
    return a / max(float(a.max()), 1e-6)

def load_gray(path):
    a = read_image_array(path)
    return _unit(a.mean(-1) if a.ndim == 3 else a)

def load_rgb(path):
    a = read_image_array(path)
    return np.stack([_unit(a)] * 3, -1) if a.ndim == 2 else _unit(a[..., :3])

def _otsu(x):
    hist, edges = np.histogram(x, bins=256, range=(0, 1))
    p = hist / max(hist.sum(), 1); w = np.cumsum(p); mu = np.cumsum(p * np.arange(256))
    sb = (mu[-1] * w - mu) ** 2 / (w * (1 - w) + 1e-12)
    return edges[np.argmax(sb)]

def _resize(a, hw):
    return np.asarray(Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).resize((hw[1], hw[0]), Image.BILINEAR), np.float32) / 255

def letterbox(a, out_hw):
    H, W = out_hw; h, w = a.shape; s = min(H / h, W / w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    out = np.zeros((H, W), np.float32); out[:nh, :nw] = _resize(a, (nh, nw))
    return out

def _largest_component(m):
    lab, n = ndi.label(m)
    if n == 0:
        return m, 0.0
    sizes = ndi.sum(m, lab, range(1, n + 1)); k = int(np.argmax(sizes)) + 1
    return lab == k, sizes[k - 1] / m.size

def preprocess_mammogram(path, out_hw=MG_SIZE):
    a = load_gray(path)
    s = max(a.shape) / 2048
    if s > 1:
        a = _resize(a, (int(a.shape[0] / s), int(a.shape[1] / s)))
    if (a > 0.85).mean() > (a < 0.15).mean():          # stored as negative -> invert
        a = 1.0 - a
    b = max(2, int(0.015 * min(a.shape)))               # scanner edge strips
    a[:b] = 0; a[-b:] = 0; a[:, :b] = 0; a[:, -b:] = 0
    sm = ndi.gaussian_filter(a, 3)
    m = ndi.binary_opening(sm > max(_otsu(sm) * 0.5, 0.04), iterations=3)
    m, frac = _largest_component(m)
    if frac > 0.05:
        m = ndi.binary_fill_holes(m); ys, xs = np.where(m)
        a = (a * m)[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        m = m[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    else:
        m = np.ones_like(a, bool)
    if a[:, : a.shape[1] // 2].sum() < a[:, a.shape[1] // 2:].sum():   # chest wall to the left
        a, m = a[:, ::-1], m[:, ::-1]
    lo, hi = np.percentile(a[m], [0.5, 99.5])
    return letterbox(np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * m, out_hw)

def preprocess_ultrasound(path, out_hw=US_SIZE):
    rgb = load_rgb(path)
    g = rgb.mean(-1)
    col = ndi.binary_dilation((rgb.max(-1) - rgb.min(-1)) > 0.15, iterations=2)   # coloured calipers
    if col.any():
        g = np.where(col, ndi.median_filter(g, size=9), g)
    m = ndi.binary_opening(ndi.gaussian_filter(g, 2) > 0.06, iterations=4)
    m, frac = _largest_component(m)
    if frac > 0.08:
        ys, xs = np.where(m); g = g[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    lo, hi = np.percentile(g, [0.5, 99.5])
    return letterbox(np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1), out_hw)

def parse_view(path, kind):
    """-> human-readable view name that is embedded with Clinical-BERT (the 'feature name' of the paper)."""
    n = Path(path).stem.upper()
    side = "left" if re.search(r"_L(_|$)", n) else "right" if re.search(r"_R(_|$)", n) else "unknown side"
    if kind == "mg":
        v = "craniocaudal (CC)" if "_CC" in n else "mediolateral oblique (MLO)" if "_MLO" in n else "other"
        return f"{side} breast {v} mammogram view"
    return f"{side} breast ultrasound image"

VIEW_NAMES = ([f"{s} breast {v} mammogram view" for s in ("left", "right", "unknown side")
               for v in ("craniocaudal (CC)", "mediolateral oblique (MLO)", "other")] +
              [f"{s} breast ultrasound image" for s in ("left", "right", "unknown side")])
VIEW2IDX = {v: i for i, v in enumerate(VIEW_NAMES)}

def subsample(lst, k):
    if len(lst) <= k: return list(lst)
    return [lst[i] for i in np.linspace(0, len(lst) - 1, k).round().astype(int)]

# visual check on one malignant and one benign patient
fig, axes = plt.subplots(2, 6, figsize=(18, 6))
for row, lab in enumerate([1, 0]):
    sub = labels_df[labels_df.y == lab]
    for ax in axes[row]: ax.axis("off")
    if len(sub) == 0: continue
    r = sub.iloc[0]; mg, us, _ = list_patient_files(r.folder)
    ims = []
    for p, prep in [(p, preprocess_mammogram) for p in mg[:3]] + [(p, preprocess_ultrasound) for p in us[:3]]:
        try: ims.append((prep(p), p))
        except Exception as e: print("skipped", p, e)
    for ax, (im, p) in zip(axes[row], ims):
        ax.imshow(im, cmap="gray"); ax.set_title(f"{r.pid} ({r.pathology})\n{Path(p).name}", fontsize=8)
plt.tight_layout(); plt.show()


# ## 5) Feature extraction with frozen encoders (cached)
# - **Text:** token embeddings from the last layer of Bio_ClinicalBERT (E_M in the LDAM paper).
# - **Label names and view names:** the `[CLS]` vector of the same model (E_Y and E_S in the paper).
# - **Images:** DINOv2 patch tokens, average-pooled to a small grid (e.g. 8×6) to keep spatial information at low memory cost.
# 
# This step runs once (a few minutes on a GPU, up to about an hour on a CPU). If interrupted, it resumes where it stopped.

# In[10]:


from transformers import AutoTokenizer, AutoModel
from transformers.utils import logging as hf_logging
import timm
hf_logging.set_verbosity_error()      # silences the harmless '>512 tokens' warning (long reports are chunked)

def cfg_hash(d):
    return hashlib.md5(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]

TEXT_CACHE = CACHE_DIR / f"text_{cfg_hash([TEXT_MODEL, TEXT_MODE, MAX_TEXT_TOKENS, 'v2'])}"
IMG_CACHE  = CACHE_DIR / f"img_{cfg_hash([IMG_BACKBONE, IMG_PRETRAINED, MG_SIZE, US_SIZE, GRID_MG, GRID_US, MAX_MG_IMAGES, MAX_US_IMAGES])}"
TEXT_CACHE.mkdir(parents=True, exist_ok=True); IMG_CACHE.mkdir(parents=True, exist_ok=True)

_text_enc = {}
def get_text_encoder():
    if not _text_enc:
        tok = AutoTokenizer.from_pretrained(TEXT_MODEL)
        mdl = AutoModel.from_pretrained(TEXT_MODEL).to(DEVICE).eval()
        _text_enc.update(tok=tok, model=mdl)
    return _text_enc["tok"], _text_enc["model"]

@torch.no_grad()
def embed_cls(sentences):
    tok, mdl = get_text_encoder()
    b = tok(sentences, padding=True, truncation=True, max_length=64, return_tensors="pt").to(DEVICE)
    return mdl(**b).last_hidden_state[:, 0].float().cpu()

@torch.no_grad()
def embed_tokens(text):
    """-> (L, D) token embeddings (no [CLS]/[SEP]) and the word-piece strings."""
    tok, mdl = get_text_encoder()
    D = mdl.config.hidden_size
    ids = tok(text, add_special_tokens=False)["input_ids"][:MAX_TEXT_TOKENS] if text else []
    if not ids:
        return torch.zeros(0, D, dtype=torch.float16), []
    embs, maxlen = [], tok.model_max_length if tok.model_max_length < 10000 else 512
    step = maxlen - 2
    for i in range(0, len(ids), step):
        chunk = [tok.cls_token_id] + ids[i:i + step] + [tok.sep_token_id]
        x = torch.tensor([chunk], device=DEVICE)
        embs.append(mdl(input_ids=x, attention_mask=torch.ones_like(x)).last_hidden_state[0, 1:-1].float().cpu())
    return torch.cat(embs).half(), tok.convert_ids_to_tokens(ids)

_img_enc = {}
def get_image_encoder():
    if not _img_enc:
        try:
            m = timm.create_model(IMG_BACKBONE, pretrained=IMG_PRETRAINED, num_classes=0, dynamic_img_size=True)
        except TypeError:
            m = timm.create_model(IMG_BACKBONE, pretrained=IMG_PRETRAINED, num_classes=0)
        cfg = m.pretrained_cfg if hasattr(m, "pretrained_cfg") else {}
        _img_enc.update(model=m.to(DEVICE).eval(),
                        mean=torch.tensor(cfg.get("mean", (0.485, 0.456, 0.406))).view(1, 3, 1, 1),
                        std=torch.tensor(cfg.get("std", (0.229, 0.224, 0.225))).view(1, 3, 1, 1))
    return _img_enc

@torch.no_grad()
def image_tokens(arrs, grid):
    """list of HxW arrays in [0,1] (same size) -> (N, gh*gw, C) patch tokens."""
    enc = get_image_encoder(); m = enc["model"]
    x = torch.from_numpy(np.stack(arrs))[:, None].repeat(1, 3, 1, 1)
    x = ((x - enc["mean"]) / enc["std"]).to(DEVICE)
    with torch.autocast("cuda", enabled=(DEVICE == "cuda")):
        f = m.forward_features(x)
    f = f.float()
    if f.ndim == 3:                                        # ViT: (N, prefix + h*w, C)
        npfx = getattr(m, "num_prefix_tokens", 1)
        ps = m.patch_embed.patch_size; ps = ps[0] if isinstance(ps, (tuple, list)) else ps
        h, w = x.shape[2] // ps, x.shape[3] // ps
        f = f[:, npfx:npfx + h * w].transpose(1, 2).reshape(len(arrs), -1, h, w)
    f = TF.adaptive_avg_pool2d(f, grid)                    # (N, C, gh, gw)
    return f.flatten(2).transpose(1, 2).half().cpu()

BAD_IMAGES = {}

def extract_patient(pid, folder):
    """Compute (or load) cached features for one patient -> dict."""
    tpath, ipath = TEXT_CACHE / f"{pid}.pt", IMG_CACHE / f"{pid}.pt"
    if tpath.exists():
        tfeat = torch.load(tpath)
    else:
        text = patient_report_text(folder)
        emb, toks = embed_tokens(text)
        tfeat = {"text": emb, "tokens": toks, "clean_text": text}
        if text or not list_patient_files(folder)[2]:      # never cache a failed report read
            torch.save(tfeat, tpath)
    if ipath.exists():
        ifeat = torch.load(ipath)
    else:
        mg, us, _ = list_patient_files(folder)
        ifeat = {}
        for key, files, prep, grid, cap in (("mg", mg, preprocess_mammogram, GRID_MG, MAX_MG_IMAGES),
                                            ("us", us, preprocess_ultrasound, GRID_US, MAX_US_IMAGES)):
            first = subsample(files, cap)                   # evenly spaced images; others are back-ups
            done = {}
            for p in first + [q for q in files if q not in first]:
                if len(done) >= cap: break
                try:
                    done[p] = prep(p)
                except Exception as e:                      # corrupt / unreadable file -> skip it
                    BAD_IMAGES[str(p)] = str(e)
                    print(f"  skipped {p}: {e}")
            ok = [p for p in files if p in done]; arrs = [done[p] for p in ok]
            ifeat[f"{key}_files"] = [str(p) for p in ok]
            ifeat[f"{key}_view"] = [VIEW2IDX[parse_view(p, key)] for p in ok]
            ifeat[key] = image_tokens(arrs, grid) if arrs else None
        torch.save(ifeat, ipath)
    return {**tfeat, **ifeat}

# label-name (E_Y) and view-name (E_S) embeddings
emb_path = CACHE_DIR / f"names_{cfg_hash([TEXT_MODEL, LABEL_TEXTS, VIEW_NAMES])}.pt"
if emb_path.exists():
    E_Y, E_VIEW = torch.load(emb_path)
else:
    E_Y = embed_cls([LABEL_TEXTS[l] for l in LABELS]); E_VIEW = embed_cls(VIEW_NAMES)
    torch.save((E_Y, E_VIEW), emb_path)
print("E_Y", tuple(E_Y.shape), "| E_VIEW", tuple(E_VIEW.shape))

FEATS = {}
t0 = time.time()
for r in tqdm(labels_df.itertuples(), total=len(labels_df), desc="feature extraction"):
    FEATS[r.pid] = extract_patient(r.pid, r.folder)
print(f"done in {time.time() - t0:.0f}s")
if BAD_IMAGES:
    print(f"⚠️ {len(BAD_IMAGES)} unreadable image(s) were skipped (listed in {OUT_DIR / 'unreadable_images.csv'})")
    pd.Series(BAD_IMAGES, name="error").to_csv(OUT_DIR / "unreadable_images.csv")
_any = next(iter(FEATS.values()))
TXT_DIM = E_Y.shape[1]
IMG_DIM = next((v[k].shape[-1] for v in FEATS.values() for k in ("mg", "us") if v[k] is not None), 768)
print("text dim", TXT_DIM, "| image token dim", IMG_DIM)


# ## 6) Dataset and batch construction
# Patients have different numbers of text tokens, views and images; all are put in one batch with **padding + masks**. Augmentation happens at the feature level: random token dropout, random image dropout and hiding a whole modality.

# In[11]:


MODALITIES = ("text", "mg", "us")
IMAGING_EXPERTS = ("mg", "us")

def make_records(df):
    recs = []
    for r in df.itertuples():
        f = FEATS[r.pid]
        tgt = np.zeros(len(LABELS), np.float32); tgt[LABELS.index(r.pathology)] = 1.0
        t = f.get("text")
        tmean = t.float().mean(0) if (t is not None and len(t) > 0) else None   # report embedding, used ONLY as a training target
        recs.append({"pid": r.pid, "y": int(r.y), "target": tgt, **f, "text_mean": tmean, "birads": float(r.birads),
                     "attr": globals().get("ATTR", {}).get(r.pid)})            # LLM findings, training target only
    return recs

def _img_tokens(rec, key, train):
    feats, views = rec.get(key), rec.get(f"{key}_view", [])
    if feats is None or len(feats) == 0:
        return None
    keep = list(range(len(feats)))
    if train and len(keep) > 1:
        keep = [i for i in keep if random.random() > IMG_DROPOUT] or [random.choice(keep)]
    P = feats.shape[1]
    tok = feats[keep].reshape(-1, feats.shape[-1])
    view = torch.tensor([views[i] for i in keep]).repeat_interleave(P)
    pos = torch.arange(P).repeat(len(keep))
    img = torch.tensor(keep).repeat_interleave(P)
    return tok, view, pos, img

def collate(recs, use=MODALITIES, train=False):
    B = len(recs)
    out = {"target": torch.tensor(np.stack([r["target"] for r in recs])),
           "y": torch.tensor([r["y"] for r in recs])}
    # training-only targets (never a model input): report embedding, teacher soft targets, routing, ordinal and LLM findings
    out["txt_mean"] = torch.stack([r["text_mean"] if r.get("text_mean") is not None else torch.zeros(TXT_DIM) for r in recs])
    out["txt_mean_mask"] = torch.tensor([r.get("text_mean") is not None for r in recs], dtype=torch.bool)
    out["soft"] = torch.tensor(np.stack([r["soft"] if r.get("soft") is not None else np.zeros(len(LABELS), np.float32)
                                         for r in recs]), dtype=torch.float32)
    out["soft_mask"] = torch.tensor([r.get("soft") is not None for r in recs], dtype=torch.bool)
    out["gate_t"] = torch.tensor([r["gate_t"] if r.get("gate_t") is not None else 0.5 for r in recs], dtype=torch.float32)
    out["gate_mask"] = torch.tensor([r.get("gate_t") is not None for r in recs], dtype=torch.bool)
    bir = np.array([r.get("birads", np.nan) for r in recs], dtype=float)
    out["ord_t"] = torch.tensor((bir[:, None] > np.arange(1, N_ORD + 1)[None, :]).astype(np.float32))
    out["ord_mask"] = torch.tensor(~np.isnan(bir), dtype=torch.bool)
    K = len(globals().get("FKEYS", [])) or 1
    A = np.stack([r["attr"] if r.get("attr") is not None else np.full(K, np.nan, np.float32) for r in recs]).astype(np.float32)
    out["attr_t"] = torch.tensor(np.nan_to_num(A, nan=0.0)); out["attr_mask"] = torch.tensor(~np.isnan(A), dtype=torch.bool)
    # which modalities are visible for each sample
    avail = {m: [] for m in MODALITIES}
    for r in recs:
        has = {"text": m_ok("text", r, use), "mg": m_ok("mg", r, use), "us": m_ok("us", r, use)}
        if train:
            present = [m for m in MODALITIES if has[m]]
            for m in present:
                if random.random() < MOD_DROPOUT and sum(has.values()) > 1:
                    has[m] = False
        for m in MODALITIES: avail[m].append(has[m])
    # text
    txt = [r["text"] if avail["text"][i] else None for i, r in enumerate(recs)]
    L = max([1] + [t.shape[0] for t in txt if t is not None])
    X = torch.zeros(B, L, TXT_DIM); M = torch.zeros(B, L, dtype=torch.bool)
    for i, t in enumerate(txt):
        if t is None: continue
        X[i, :len(t)] = t.float(); M[i, :len(t)] = True
    out["text"], out["text_mask"] = X, M
    # images
    for key in ("mg", "us"):
        items = [_img_tokens(r, key, train) if avail[key][i] else None for i, r in enumerate(recs)]
        N = max([1] + [it[0].shape[0] for it in items if it is not None])
        T = torch.zeros(B, N, IMG_DIM); Mk = torch.zeros(B, N, dtype=torch.bool)
        V = torch.zeros(B, N, dtype=torch.long); Pp = torch.zeros(B, N, dtype=torch.long)
        I = torch.full((B, N), -1, dtype=torch.long)
        for i, it in enumerate(items):
            if it is None: continue
            tok, view, pos, img = it; n = tok.shape[0]
            T[i, :n], V[i, :n], Pp[i, :n], I[i, :n], Mk[i, :n] = tok.float(), view, pos, img, True
        out[key], out[f"{key}_mask"], out[f"{key}_view"], out[f"{key}_pos"], out[f"{key}_img"] = T, Mk, V, Pp, I
    # token dropout (never empties a sample)
    if train and TOKEN_DROPOUT > 0:
        for key in MODALITIES:
            mk = out[f"{key}_mask"]
            drop = (torch.rand_like(mk, dtype=torch.float) < TOKEN_DROPOUT) & mk
            new = mk & ~drop
            keep_old = new.sum(1) == 0
            new[keep_old] = mk[keep_old]
            out[f"{key}_mask"] = new
    return out

def m_ok(m, r, use):
    if m not in use: return False
    if m == "text": return r["text"] is not None and len(r["text"]) > 0
    return r.get(m) is not None and len(r[m]) > 0

def to_device(b):
    return {k: v.to(DEVICE) if torch.is_tensor(v) else v for k, v in b.items()}

_b = collate(make_records(labels_df.head(4)), train=True)
print({k: tuple(v.shape) for k, v in _b.items()})


# ## 6b) Report sections (mammography / ultrasound) and breast density (ACR)
# The masked report is split at the headings *MAMMOGRAPHY* and *ULTRASONOGRAPHY / SONOMAMMOGRAPHY* (the OPINION part belongs to neither), and each section is encoded separately with Bio_ClinicalBERT. The sections are training targets only; at test time the model input is the images.

# In[12]:


SEC_CACHE = CACHE_DIR / f"sections_{cfg_hash([TEXT_MODEL, TEXT_MODE, MAX_TEXT_TOKENS, 'sec-v1'])}.pt"
_MG_HDR  = re.compile(r"\bmam+o?gr\w*")                                   # mammography / mammogrphy ...
_US_HDR  = re.compile(r"\b(?:ul\s?tra\s?so\w*|sono\w*|ultra\s?sound)")      # ultrasonography / ul trasonography / sonomammography
_OP_HDR  = re.compile(r"\b(?:opinion|impression|conclusion)s?\b")
_REP_HDR = re.compile(r"\breport\b")
_ACR     = re.compile(r"\bacr\W{0,3}([abcd])\b")

def split_report(t):
    """masked, lower-cased report -> (mammography section, ultrasound section); '' when not found."""
    if not t: return "", ""
    m = _REP_HDR.search(t); start = m.end() if (m and m.start() < 0.4 * len(t)) else 0
    op = _OP_HDR.search(t, start); end = op.start() if op else len(t)
    mg, us = _MG_HDR.search(t, start, end), _US_HDR.search(t, start, end)
    if mg and us:
        if mg.start() < us.start(): return t[mg.start():us.start()].strip(), t[us.start():end].strip()
        return t[mg.start():end].strip(), t[us.start():mg.start()].strip()
    if mg: return t[mg.start():end].strip(), ""
    if us: return "", t[us.start():end].strip()
    return "", ""

def _clean_text(pid):
    return (REPORT_TEXT.get(pid) if "REPORT_TEXT" in globals() else None) or FEATS[pid].get("clean_text", "") or ""

if SEC_CACHE.exists():
    SECTIONS = torch.load(SEC_CACHE)
else:
    SECTIONS = {}

@torch.no_grad()
def _section_entry(pid):
    mg_t, us_t = split_report(_clean_text(pid))
    return {"mg_text": mg_t, "us_text": us_t, "mg": embed_tokens(mg_t)[0].detach().cpu(), "us": embed_tokens(us_t)[0].detach().cpu()}

missing_sec = [p for p in labels_df.pid if p not in SECTIONS]
for p in tqdm(missing_sec, desc="report sections") if missing_sec else []:
    SECTIONS[p] = _section_entry(p)
if missing_sec: torch.save(SECTIONS, SEC_CACHE)

labels_df["acr"] = [(m.group(1).upper() if (m := _ACR.search(_clean_text(p))) else "NA") for p in labels_df.pid]
n = len(labels_df)
print(f"MG section found: {sum(len(SECTIONS[p]['mg']) > 0 for p in labels_df.pid)}/{n} | "
      f"US section found: {sum(len(SECTIONS[p]['us']) > 0 for p in labels_df.pid)}/{n}")
print("breast density (ACR):", labels_df.acr.value_counts().to_dict())
ex = labels_df.pid.iloc[0]
print("\nexample MG section:", SECTIONS[ex]["mg_text"][:250], "\nexample US section:", SECTIONS[ex]["us_text"][:250])


# ## 6c) Structured findings from the report with an LLM (training only)
# The LLM reads the **masked** report (no BI-RADS) and returns true/false for 15 findings. The same findings are also extracted by a rule-based extractor, (1) as a fallback when no LLM is available and (2) to report the agreement between the LLM and the rules.

# In[14]:


import json
FINDINGS = [  # key, section used by the rule-based extractor, description given to the LLM
    ("mg_mass",            "mg",  "a mass, focal density or nodule on mammography"),
    ("mg_calc_suspicious", "mg",  "suspicious calcifications on mammography (pleomorphic, fine-linear, clustered or amorphous microcalcifications)"),
    ("mg_calc_benign",     "mg",  "benign-appearing calcifications on mammography (macro-, coarse, vascular or popcorn)"),
    ("mg_distortion",      "mg",  "architectural distortion on mammography"),
    ("mg_asymmetry",       "mg",  "focal, global or developing asymmetry on mammography"),
    ("skin_thickening",    "any", "skin thickening, skin or nipple retraction"),
    ("us_mass",            "us",  "a mass, lesion or nodule on ultrasound"),
    ("us_cyst",            "us",  "a simple or complicated cyst on ultrasound"),
    ("us_irregular",       "us",  "irregular shape or non-circumscribed (angular, spiculated, ill-defined, microlobulated) margins on ultrasound"),
    ("us_hypoechoic",      "us",  "a hypoechoic lesion on ultrasound"),
    ("us_shadowing",       "us",  "posterior acoustic shadowing on ultrasound"),
    ("us_vascular",        "us",  "internal vascularity of a lesion on ultrasound"),
    ("ln_suspicious",      "any", "suspicious, enlarged or pathological axillary lymph nodes"),
    ("post_treatment",     "any", "post-operative or post-treatment changes (scar, lumpectomy, mastectomy, clip)"),
    ("duct_ectasia",       "any", "duct ectasia or dilated ducts"),
]
FKEYS = [k for k, _, _ in FINDINGS]
_RULES = {
    "mg_mass": r"\b(mass(es)?|focal density|dense lesion|opacit\w*|nodul\w*|lesions?)\b",
    "mg_calc_suspicious": r"(pleomorphic|fine[- ]linear|linear branching|clustered|micro-?\s?calcif\w*|amorphous|suspicious calcif\w*|pathological calcif\w*)",
    "mg_calc_benign": r"(macro-?\s?calcif\w*|coarse calcif\w*|vascular calcif\w*|benign calcif\w*|popcorn)",
    "mg_distortion": r"(architectural distortion|distorted (breast )?architecture|distortion)",
    "mg_asymmetry": r"(asymmetr\w*)",
    "skin_thickening": r"(skin thicken\w*|thickened skin|nipple retraction|skin retraction)",
    "us_mass": r"\b(mass(es)?|lesions?|nodul\w*|nodules?)\b",
    "us_cyst": r"(cyst\w*)",
    "us_irregular": r"(irregular|spiculat\w*|angular|ill[- ]defined|non[- ]?circumscribed|micro-?lobulated)",
    "us_hypoechoic": r"(hypo-?\s?echoic|hypoechogen\w*)",
    "us_shadowing": r"(shadow\w*)",
    "us_vascular": r"(vasculari\w*|internal flow|doppler signal)",
    "ln_suspicious": r"(suspicious (axillary )?(lymph )?nod\w*|enlarged (axillary )?(lymph )?nod\w*|lymphadenopath\w*|pathological (axillary )?(lymph )?nod\w*|nodal enlargement)",
    "post_treatment": r"(post[- ]?operative|post[- ]?surgical|scar|lumpectomy|mastectomy|conservative surgery|post[- ]?management|post[- ]?treatment|\bclip\b)",
    "duct_ectasia": r"(duct(al)? ectasia|ductal dilat\w*|dilated ducts?|duct dilat\w*)",
}
_NEG = re.compile(r"\b(no|without|not|nor|absent|negative for|free of|neither)\b")

def rule_findings(pid):
    """Negation-aware lexicon matching per clause; None when the needed report section is missing."""
    full = _clean_text(pid); sec = SECTIONS.get(pid, {})
    out = {}
    for key, where, _ in FINDINGS:
        text = full if where == "any" else sec.get(f"{where}_text", "")
        if not text: out[key] = None; continue
        pos = False
        for clause in re.split(r"[.;:\n•]|\.\.+", text):
            for m in re.finditer(_RULES[key], clause):
                if not _NEG.search(clause[:m.start()]): pos = True
        out[key] = pos
    return out

LLM_SYS = "You are an expert breast radiologist who extracts findings from breast imaging reports. Reply with JSON only."
LLM_USER = ("Breast imaging report (BI-RADS categories were removed):\n\"\"\"\n{report}\n\"\"\"\n\n"
            "For each key, answer true if the report describes the finding as present in either breast, and false if it is "
            "absent or not mentioned. Answer null only if the report contains no {modality_note}.\n\nKeys:\n{keys}\n\n"
            "Return one JSON object with exactly these keys and boolean or null values.")

def _parse_llm(ans):
    m = re.search(r"\{.*\}", ans, re.S)
    if not m: return None
    try: d = json.loads(m.group(0))
    except Exception:
        try: d = json.loads(re.sub(r",\s*}", "}", m.group(0).replace("'", '"')))
        except Exception: return None
    conv = lambda v: (v if isinstance(v, bool) or v is None else
                      {"true": True, "yes": True, "present": True, "false": False, "no": False, "absent": False}.get(str(v).strip().lower()))
    return {k: conv(d.get(k)) for k in FKEYS}

def llm_findings(pids):
    from transformers import AutoTokenizer, AutoModelForCausalLM
    kw = {"torch_dtype": torch.float16, "device_map": "auto"}
    if LLM_4BIT:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(LLM_MODEL); mdl = AutoModelForCausalLM.from_pretrained(LLM_MODEL, **kw).eval()
    keys = "\n".join(f"- {k}: {d}" for k, _, d in FINDINGS)
    res, fails = {}, 0
    for pid in tqdm(pids, desc="LLM findings"):
        text = _clean_text(pid)
        if not text: res[pid] = {k: None for k in FKEYS}; continue
        msgs = [{"role": "system", "content": LLM_SYS},
                {"role": "user", "content": LLM_USER.format(report=text[:6000], keys=keys, modality_note="section for that modality")}]
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(mdl.device)
        with torch.no_grad():
            gen = mdl.generate(ids, max_new_tokens=400, do_sample=False, pad_token_id=tok.eos_token_id)
        d = _parse_llm(tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True))
        if d is None: fails += 1; d = rule_findings(pid)                  # fall back to rules for this report
        res[pid] = d
    del mdl; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(f"LLM outputs that could not be parsed (rules used instead): {fails}/{len(pids)}")
    return res

RULES = {p: rule_findings(p) for p in labels_df.pid}
ATTR_SOURCE = f"llm:{LLM_MODEL}" if USE_LLM else "rules"
F_CACHE = CACHE_DIR / f"findings_{cfg_hash([ATTR_SOURCE, TEXT_MODE, FKEYS, 'v1'])}.json"
if F_CACHE.exists():
    FIND = json.loads(F_CACHE.read_text())
else:
    FIND = RULES
    if USE_LLM:
        try:
            FIND = llm_findings(list(labels_df.pid))
        except Exception as ex:
            print(f"LLM could not be run ({type(ex).__name__}: {ex}) -> rule-based findings are used"); ATTR_SOURCE = "rules"
    F_CACHE.write_text(json.dumps(FIND))
ATTR = {p: np.array([np.nan if FIND[p].get(k) is None else float(FIND[p][k]) for k in FKEYS], np.float32) for p in labels_df.pid}

# prevalence and LLM-vs-rules agreement (report in the paper)
from sklearn.metrics import cohen_kappa_score
rows = []
for j, k in enumerate(FKEYS):
    a = np.array([ATTR[p][j] for p in labels_df.pid]); r = np.array([np.nan if RULES[p][k] is None else float(RULES[p][k]) for p in labels_df.pid])
    ok = ~np.isnan(a) & ~np.isnan(r); yv = labels_df.y.values
    rows.append({"finding": k, "available": int((~np.isnan(a)).sum()), "prevalence": np.nanmean(a),
                 "prev. BI-RADS≥4": np.nanmean(a[yv == 1]), "prev. BI-RADS≤3": np.nanmean(a[yv == 0]),
                 "agreement with rules": (a[ok] == r[ok]).mean() if ok.any() else np.nan,
                 "kappa": cohen_kappa_score(a[ok], r[ok]) if ok.sum() > 1 and len(set(a[ok])) > 1 and len(set(r[ok])) > 1 else np.nan})
FIND_TABLE = pd.DataFrame(rows); FIND_TABLE.to_csv(OUT_DIR / "findings_extraction.csv", index=False)
print("findings source:", ATTR_SOURCE); display(FIND_TABLE.round(3))


# ## 7) Model: MM-LDAM with a label-dependent mixture of experts
# **Base (LDAM, Eqs. 1-4):** label-dependent attention over text tokens and image patches, then `z_text ⊕ z_MG ⊕ z_US → f6 → f7` (concatenation fusion).
# 
# **LD-MoE:** the experts are the per-modality heads on z_m and the joint expert f7(f6(·)). For every label l and expert e:
# 
# $$s_{e,l}=\frac{\langle W^g_e\,[u_e;\,h],\;Y_l\rangle}{\sqrt{F}}+b_e,\qquad g_{e,l}=\mathrm{softmax}_e(s_{e,l})\ \text{(present experts only)},\qquad \hat y_l=\sigma\Big(\sum_e g_{e,l}\,o_{e,l}\Big)$$
# 
# where u_e is the representation of expert e, h the joint representation of all modalities (so the router can, for example, trust US more when the mammogram is dense) and Y_l the label-name embedding of LDAM.
# 
# **Mask-aware fusion (comparison):** $f=\frac{\sum_m b_m z_m}{\max(\sum_m b_m,1)}$ followed by a linear head (Nouman & Haraguchi 2026).
# 
# **Ordinal supervision (optional candidate):** $\hat q_k=\sigma(w_k^\top h)$ for $k=1..5$ with target $\mathbb 1[\text{BI-RADS}>k]$ (training only).
# 
# **Joint expert (two options):** an MLP on the concatenation (f7∘f6 in LDAM) or the mask-aware mean of the modality representations with a linear head (`moe_avg`).
# 
# **Report-guided routing:** from the **calibrated**, out-of-fold probabilities of two section teachers, $\ell_m=\log p_m(y)$, the target is $t=\sigma((\ell_{MG}-\ell_{US})/\tau)$, and $\mathrm{BCE}\big(g_{MG}/(g_{MG}+g_{US}),\,t\big)$ is added with weight `GATE_W` (training only).
# 
# **v10:** experts = MG and US (`moe_mgus`). An auxiliary head on h predicts the LLM-extracted findings, $\mathcal{L}_{find}=\mathrm{BCE}(\sigma(W_f h), a)$, only for available findings and only during training.

# In[15]:


class LabelDependentAttention(nn.Module):
    """Eq. (1)-(4) of LDAM: scaled-dot cross-attention between items and label names,
    1D-CNN (n-gram) + max-pool over labels -> softmax weights beta -> weighted sum."""
    def __init__(self, d_in, F, n_labels, k1=3):
        super().__init__()
        self.f1 = nn.Linear(d_in, F)
        self.conv = nn.Conv1d(n_labels, n_labels, k1, padding=k1 // 2)
        self.F = F

    def forward(self, X, mask, Y):
        H = self.f1(X)                                            # (B, L, F)
        G = torch.einsum("blf,nf->bnl", H, Y) / math.sqrt(self.F)  # (B, NY, L)
        G = G * mask[:, None, :].float()
        u = TF.relu(self.conv(G)).max(dim=1).values                # (B, L)
        u = u.masked_fill(~mask, -1e4)
        beta = torch.softmax(u, dim=-1) * mask.float()
        beta = beta / beta.sum(-1, keepdim=True).clamp_min(1e-9)   # all-zero for samples without items
        z = torch.einsum("bl,blf->bf", beta, H)
        return z, beta


class ImageBranch(nn.Module):
    def __init__(self, d_img, d_name, F, n_labels, n_pos, E_view, ctx_layers=1, dropout=0.3):
        super().__init__()
        self.feat = nn.Sequential(nn.LayerNorm(d_img), nn.Linear(d_img, F))
        self.name = nn.Linear(d_name, F)                          # embeds the BERT view-name vector (E_S)
        self.register_buffer("E_view", E_view.clone())
        self.pos = nn.Embedding(n_pos, F)
        self.norm, self.drop = nn.LayerNorm(F), nn.Dropout(dropout)
        self.ctx = (nn.TransformerEncoder(nn.TransformerEncoderLayer(F, 4, 2 * F, dropout, batch_first=True,
                                                                     norm_first=True), ctx_layers)
                    if ctx_layers > 0 else None)
        self.att = LabelDependentAttention(F, F, n_labels, k1=1)

    def forward(self, tok, mask, view, pos, Y):
        h = self.feat(tok) + self.name(self.E_view[view]) + self.pos(pos)
        h = self.drop(self.norm(h))
        if self.ctx is not None:
            safe = mask.clone(); safe[safe.sum(1) == 0, 0] = True   # avoid all-masked rows
            h = self.ctx(h, src_key_padding_mask=~safe)
        return self.att(h, mask, Y)


class MMLDAM(nn.Module):
    def __init__(self, d_txt, d_img, E_Y, E_view, F=F_DIM, n_pos_mg=48, n_pos_us=48, fusion="concat", ordinal=False, n_attr=0):
        super().__init__()
        NY = E_Y.shape[0]
        self.register_buffer("E_Y", E_Y.clone())
        self.label_f1 = nn.Linear(E_Y.shape[1], F)                 # f1 applied to label names (shared)
        self.txt_drop = nn.Dropout(DROPOUT)
        self.text = LabelDependentAttention(d_txt, F, NY, k1=TEXT_NGRAM)
        self.mg = ImageBranch(d_img, E_view.shape[1], F, NY, n_pos_mg, E_view, CTX_LAYERS, DROPOUT)
        self.us = ImageBranch(d_img, E_view.shape[1], F, NY, n_pos_us, E_view, CTX_LAYERS, DROPOUT)
        self.missing = nn.Parameter(torch.zeros(len(MODALITIES), F))
        self.f6 = nn.Sequential(nn.Linear(len(MODALITIES) * F, F), nn.ReLU(), nn.Dropout(DROPOUT))
        self.f7 = nn.Linear(F, NY)
        self.aux = nn.ModuleDict({m: nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(F, NY)) for m in (IMAGING_EXPERTS if fusion == "moe_mgus" else MODALITIES)})
        # v2: projection heads for the image-report contrastive term (used only in the training loss)
        self.align_img = nn.Sequential(nn.Linear(F, F), nn.ReLU(), nn.Linear(F, ALIGN_DIM))
        self.align_txt = nn.Sequential(nn.Linear(d_txt, F), nn.ReLU(), nn.Linear(F, ALIGN_DIM))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))
        # v3: label-dependent mixture of experts (created last, so concat models are identical to v2)
        self.fusion = fusion
        if fusion in ("moe", "moe_avg", "moe2", "moe_mgus"):
            n_exp = len(IMAGING_EXPERTS) if fusion == "moe_mgus" else len(MODALITIES) + (2 if fusion == "moe2" else 1)                            # one expert per modality + the joint expert
            self.gate_proj = nn.ModuleList([nn.Linear(2 * F, F) for _ in range(n_exp)])   # sees [expert ; joint context]
            self.gate_bias = nn.Parameter(torch.zeros(n_exp))
        if fusion in ("avg", "moe_avg", "moe2"):                           # mask-aware average fusion (Nouman & Haraguchi 2026)
            self.avg_head = nn.Linear(F, NY)
        self.ordinal = ordinal
        if ordinal:                                                # cumulative logits P(BI-RADS > k)
            self.ord_head = nn.Linear(F, N_ORD)
        self.n_attr = n_attr
        if n_attr:                                                 # v7: head for LLM-extracted report findings
            self.attr_head = nn.Sequential(nn.Dropout(DROPOUT), nn.Linear(F, n_attr))

    def forward(self, b):
        Y = self.label_f1(self.E_Y)                                # (NY, F)
        z, beta, present = {}, {}, {}
        z["text"], beta["text"] = self.text(self.txt_drop(b["text"]), b["text_mask"], Y)
        for key, branch in (("mg", self.mg), ("us", self.us)):
            z[key], beta[key] = branch(b[key], b[f"{key}_mask"], b[f"{key}_view"], b[f"{key}_pos"], Y)
        zs = []
        for i, m in enumerate(MODALITIES):
            present[m] = b[f"{m}_mask"].any(1)
            zs.append(torch.where(present[m][:, None], z[m], self.missing[i].expand_as(z[m])))
        h = self.f6(torch.cat(zs, -1))                             # joint representation
        aux = {m: head(z[m]) for m, head in self.aux.items()}
        out = {"aux": aux, "beta": beta, "present": present, "label_logits": self.f7(Y), "h": h}
        if self.fusion == "moe_mgus":
            # Exactly two prediction experts; h is context, not an expert.
            O = torch.stack([aux[m] for m in IMAGING_EXPERTS], 1)
            S = torch.stack([self.gate_proj[e](torch.cat([z[m], h], -1)) @ Y.t()
                             for e, m in enumerate(IMAGING_EXPERTS)], 1) / math.sqrt(Y.shape[1])
            S = S + self.gate_bias[None, :, None]
            avail = torch.stack([present[m] for m in IMAGING_EXPERTS], 1)
            G = torch.softmax(S.masked_fill(~avail[:, :, None], -1e4), dim=1)
            G = G * avail[:, :, None].to(G.dtype)
            G = G / G.sum(1, keepdim=True).clamp_min(1e-8)
            # No visible imaging: zero logits (uncalibrated probability 0.5),
            # zero routing weights. Needed for missing-modality/occlusion tests.
            out["logits"], out["gate"] = (G * O).sum(1), G
        elif self.fusion in ("moe", "moe_avg", "moe2"):
            joint = self.f7(h)
            if self.fusion in ("moe_avg", "moe2"):                                     # mask-aware average of modalities
                Pm = torch.stack([present[m].float() for m in MODALITIES], 1)
                f_avg = (torch.stack([z[m] for m in MODALITIES], 1) * Pm[..., None]).sum(1) / Pm.sum(1, keepdim=True).clamp_min(1.0)
            if self.fusion == "moe_avg": J, UJ = [self.avg_head(f_avg)], [f_avg]
            elif self.fusion == "moe2":  J, UJ = [joint, self.avg_head(f_avg)], [h, f_avg]   # dual joint experts
            else:                        J, UJ = [joint], [h]
            U = [z[m] for m in MODALITIES] + UJ                                        # expert representations
            O = torch.stack([aux[m] for m in MODALITIES] + J, 1)                       # (B, E, NY) expert logits
            S = torch.stack([self.gate_proj[e](torch.cat([u, h], -1)) @ Y.t() for e, u in enumerate(U)], 1) / math.sqrt(Y.shape[1])
            S = S + self.gate_bias[None, :, None]
            avail = torch.stack([present[m] for m in MODALITIES] + [torch.ones_like(present[MODALITIES[0]])] * len(J), 1)
            G = torch.softmax(S.masked_fill(~avail[:, :, None], -1e4), dim=1)          # (B, E, NY), per label
            out["logits"], out["gate"] = (G * O).sum(1), G
        elif self.fusion == "avg":
            Pm = torch.stack([present[m].float() for m in MODALITIES], 1)                # (B, M)
            Zm = torch.stack([z[m] for m in MODALITIES], 1)                              # (B, M, F)
            out["logits"] = self.avg_head((Zm * Pm[..., None]).sum(1) / Pm.sum(1, keepdim=True).clamp_min(1.0))
        else:
            out["logits"] = self.f7(h)
        if self.ordinal:
            out["ord_logits"] = self.ord_head(h)
        if self.n_attr:
            out["attr_logits"] = self.attr_head(h)
        if "txt_mean" in b:                                        # report embedding is a TARGET, never an input
            out["align_img"], out["align_txt"] = self.align_img(h), self.align_txt(b["txt_mean"])
        return out


def compute_loss(out, b, pos_weight, kd_w=0.0, align_w=0.0, model=None, gate_w=0.0, ord_w=0.0, attr_w=0.0):
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight, reduction="none")
    loss = bce(out["logits"], b["target"]).mean()
    aux_l = []
    for m in out["aux"]:
        p = out["present"][m]
        if p.any():
            aux_l.append(bce(out["aux"][m][p], b["target"][p]).mean())
    if aux_l:
        loss = loss + AUX_W * torch.stack(aux_l).mean()
    NY = out["label_logits"].shape[0]
    loss = loss + LABEL_REG_W * TF.cross_entropy(out["label_logits"], torch.arange(NY, device=out["logits"].device))
    # (training only) distillation from the report teacher
    if kd_w > 0 and b["soft_mask"].any():
        sm = b["soft_mask"]
        loss = loss + kd_w * TF.binary_cross_entropy_with_logits(out["logits"][sm] / KD_T, b["soft"][sm])
    # (training only) image <-> report contrastive alignment (symmetric InfoNCE)
    if align_w > 0 and model is not None and "align_img" in out:
        am = b["txt_mean_mask"] & (out["present"]["mg"] | out["present"]["us"])
        if am.sum() >= 2:
            zi = TF.normalize(out["align_img"][am], dim=-1); zt = TF.normalize(out["align_txt"][am], dim=-1)
            sim = model.logit_scale.exp().clamp(max=100) * zi @ zt.t()
            tgt = torch.arange(sim.shape[0], device=sim.device)
            loss = loss + align_w * 0.5 * (TF.cross_entropy(sim, tgt) + TF.cross_entropy(sim.t(), tgt))
    # (training only) report-guided routing: MG-vs-US share of the gate for the BI-RADS>=4 label
    if gate_w > 0 and "gate" in out and b["gate_mask"].any():
        gm = b["gate_mask"] & out["present"]["mg"] & out["present"]["us"]
        if gm.any():
            G = out["gate"][gm][:, :, CANCER_IDX]
            order = IMAGING_EXPERTS if model is not None and model.fusion == "moe_mgus" else MODALITIES
            i_mg, i_us = order.index("mg"), order.index("us")
            frac = (G[:, i_mg] / (G[:, i_mg] + G[:, i_us]).clamp_min(1e-6)).clamp(1e-4, 1 - 1e-4)
            loss = loss + gate_w * TF.binary_cross_entropy(frac, b["gate_t"][gm])
    # (training only) ordinal BI-RADS supervision
    if ord_w > 0 and "ord_logits" in out and b["ord_mask"].any():
        om = b["ord_mask"]
        loss = loss + ord_w * TF.binary_cross_entropy_with_logits(out["ord_logits"][om], b["ord_t"][om])
    # (training only) LLM-extracted report findings
    if attr_w > 0 and "attr_logits" in out and b["attr_mask"].any():
        fm = b["attr_mask"]
        loss = loss + attr_w * TF.binary_cross_entropy_with_logits(out["attr_logits"][fm], b["attr_t"][fm])
    return loss

def new_model(fusion="concat", ordinal=False, n_attr=0):
    return MMLDAM(TXT_DIM, IMG_DIM, E_Y, E_VIEW, n_pos_mg=GRID_MG[0] * GRID_MG[1],
                  n_pos_us=GRID_US[0] * GRID_US[1], fusion=fusion, ordinal=ordinal, n_attr=n_attr).to(DEVICE)

for _f, _o in (("concat", False), ("avg", False), ("moe_mgus", False)):
    _m = new_model(_f, _o, n_attr=len(FKEYS) if _f == "moe_mgus" else 0).cpu()
    with torch.no_grad():
        _sample_out = _m(_b)
    print(f"[{_f}{' + ordinal' if _o else ''}] trainable parameters: {sum(p.numel() for p in _m.parameters() if p.requires_grad) / 1e6:.2f} M |",
          {k: tuple(v.shape) for k, v in _sample_out.items() if torch.is_tensor(v)})


# ## 8) Training and evaluation protocol
# - **Outer loop:** five-fold `StratifiedGroupKFold` with group = patient; the folds are the same for all experiments, so comparisons are paired.
# - **Within each fold:** `N_SEEDS` models, each with its own seed and inner-validation split (used for early stopping, Platt calibration and the Youden threshold). The final prediction is the mean of the calibrated probabilities. The test fold plays no role in any choice.
# - **Teacher (for distillation):** in every outer fold the training patients are split into `TEACHER_FOLDS` parts; a teacher trained on the other parts gives the soft labels of each part (cross-fitting). Test patients are never seen by a teacher.
# - The results of every experiment are saved in `outputs_mmldam_two_experts/oof/`; if a run is interrupted, finished experiments are not repeated.

# In[ ]:


from scipy.stats import norm, spearmanr, kruskal
from sklearn.linear_model import LogisticRegression

def batches(recs, bs, shuffle):
    idx = list(range(len(recs)))
    if shuffle: random.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield [recs[j] for j in idx[i:i + bs]]

@torch.no_grad()
def predict(model, recs, use=MODALITIES, pos_weight=None, return_attn=False):
    model.eval(); probs, losses, attn, gates, hs, auxp, attrs = [], [], [], [], [], [], []
    for chunk in batches(recs, 32, False):
        b = to_device(collate(chunk, use, train=False)); out = model(b)
        probs.append(torch.sigmoid(out["logits"]).cpu()); hs.append(out["h"].cpu())
        auxp.append(torch.stack([torch.sigmoid(out["aux"][m][:, CANCER_IDX]) for m in out["aux"]], 1).cpu())
        if "gate" in out: gates.append(out["gate"].cpu())
        if "attr_logits" in out: attrs.append(torch.sigmoid(out["attr_logits"]).cpu())
        if pos_weight is not None:
            losses.append(compute_loss(out, b, pos_weight).item() * len(chunk))   # hard-label loss only
        if return_attn:
            for i in range(len(chunk)):
                attn.append({m: out["beta"][m][i][b[f"{m}_mask"][i]].cpu().numpy() for m in MODALITIES} |
                            {f"{m}_img": b[f"{m}_img"][i][b[f"{m}_mask"][i]].cpu().numpy() for m in ("mg", "us")} |
                            {f"{m}_pos": b[f"{m}_pos"][i][b[f"{m}_mask"][i]].cpu().numpy() for m in ("mg", "us")})
    P = torch.cat(probs).numpy()
    res = {"probs": P, "p_cancer": P[:, CANCER_IDX], "h": torch.cat(hs).numpy(), "aux_p": torch.cat(auxp).numpy()}
    if gates: res["gate"] = torch.cat(gates).numpy()
    if attrs: res["attr_p"] = torch.cat(attrs).numpy()
    if pos_weight is not None: res["loss"] = sum(losses) / len(recs)
    if return_attn: res["attn"] = attn
    return res

def safe_auc(y, p):
    return roc_auc_score(y, p) if len(set(y)) > 1 else float("nan")

def youden_threshold(y, p):
    if len(set(y)) < 2: return 0.5
    fpr, tpr, thr = roc_curve(y, p); return float(min(thr[np.argmax(tpr - fpr)], 1.0))

def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); return np.log(p / (1 - p))

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))

def fit_platt(y, p):
    """Platt scaling fitted on an inner-validation set -> (a, b) or None (= identity).
    A non-positive slope is rejected so that calibration can never flip the ranking."""
    y = np.asarray(y)
    if not CALIBRATE or len(set(y)) < 2: return None
    lr = LogisticRegression(C=1.0).fit(_logit(p)[:, None], y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    return (a, b) if a > 0 else None

def apply_platt(params, q):
    q = np.asarray(q, float)
    if params is None: return q
    a, b = params
    return _sigmoid(a * _logit(q) + b)

def sens_at_spec(y, p, spec=SPEC_TARGET):
    fpr, tpr, _ = roc_curve(y, p); ok = fpr <= 1 - spec + 1e-12
    return float(tpr[ok].max()) if ok.any() else 0.0

def _midrank(x):
    J = np.argsort(x, kind="mergesort"); Z = x[J]; N = len(x); T = np.zeros(N); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]: j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1; i = j
    out = np.empty(N); out[J] = T
    return out

def delong_test(y, p1, p2):
    """Paired DeLong test (fast version of Sun & Xu, 2014). Returns (auc1, auc2, two-sided p)."""
    y = np.asarray(y).astype(bool); P = np.vstack([p1, p2]).astype(float)
    pos, neg = P[:, y], P[:, ~y]; m, n = pos.shape[1], neg.shape[1]
    tx = np.array([_midrank(r) for r in pos]); ty = np.array([_midrank(r) for r in neg])
    tz = np.array([_midrank(np.concatenate([a, b])) for a, b in zip(pos, neg)])
    aucs = tz[:, :m].sum(1) / m / n - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n; v10 = 1.0 - (tz[:, m:] - ty) / m
    S = np.cov(v01) / m + np.cov(v10) / n
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(max(var, 1e-12))
    return float(aucs[0]), float(aucs[1]), float(2 * norm.sf(abs(z)))

def paired_bootstrap_delta(y, p1, p2, n_boot=N_BOOT):
    """ΔAUC = AUC(p1) - AUC(p2) with a 95 % paired bootstrap CI."""
    y = np.asarray(y); rng = np.random.default_rng(SEED); d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1: d.append(roc_auc_score(y[i], p1[i]) - roc_auc_score(y[i], p2[i]))
    return roc_auc_score(y, p1) - roc_auc_score(y, p2), np.percentile(d, 2.5), np.percentile(d, 97.5)

def holm(pvals):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(pvals, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

print("utilities ready")


# In[ ]:


def train_model(tr, va, use=MODALITIES, val_use=None, seed=SEED, kd_w=0.0, align_w=0.0, verbose=False,
                fusion="concat", gate_w=0.0, ord_w=0.0, attr_w=0.0):
    """Train one model. `use` = inputs seen during training, `val_use` = inputs at validation/test time."""
    val_use = val_use or use
    seed_everything(seed)
    model = new_model(fusion, ordinal=ord_w > 0, n_attr=len(FKEYS) if attr_w > 0 else 0)
    T = np.stack([r["target"] for r in tr]); pos = T.sum(0)
    pos_weight = torch.tensor(np.clip((len(T) - pos) / np.maximum(pos, 1), 1.0, 10.0), dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=EPOCHS * math.ceil(len(tr) / BATCH_SIZE),
                                                pct_start=0.1)
    yv = [r["y"] for r in va]
    best, best_state, wait, hist = -np.inf, None, 0, []
    for ep in range(EPOCHS):
        model.train(); tl = 0
        for chunk in batches(tr, BATCH_SIZE, True):
            b = to_device(collate(chunk, use, train=True))
            loss = compute_loss(model(b), b, pos_weight, kd_w, align_w, model, gate_w, ord_w, attr_w)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
            tl += loss.item() * len(chunk)
        pv = predict(model, va, val_use, pos_weight)
        auc = safe_auc(yv, pv["p_cancer"])
        score = auc - 1e-3 * pv["loss"] if not np.isnan(auc) else -pv["loss"]
        hist.append({"epoch": ep, "train_loss": tl / len(tr), "val_loss": pv["loss"], "val_auc": auc})
        if score > best + 1e-4:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= PATIENCE: break
        if verbose and ep % 5 == 0:
            print(f"  ep {ep:3d} train {tl / len(tr):.4f} | val loss {pv['loss']:.4f} auc {auc:.3f}")
    model.load_state_dict(best_state)
    return model, pd.DataFrame(hist)


def report_records(recs, src):
    """Records whose teacher input ('text') and alignment target ('text_mean') come from `src`:
    'full' = whole masked report, 'mg_sec' / 'us_sec' = only that section of the report."""
    if src == "full": return recs
    key = src.replace("_sec", "")
    out = []
    for r in recs:
        e = SECTIONS[r["pid"]][key]
        out.append({**r, "text": e, "text_mean": e.float().mean(0) if len(e) > 0 else None})
    return out


TEACHER_CACHE, TEACHER_AUC = {}, {}

def teacher_targets(recs, y, groups, tr_i, k, df_key, src="full", outer_seed=SEED, crossfit=True):
    """Out-of-fold probabilities of a report teacher (whole report or one section) for the training patients.
    Returns (raw, cal): raw = 3-label probabilities (distillation targets),
    cal = Platt-calibrated P(BI-RADS>=4) (used for the routing targets, which compare log-likelihoods)."""
    key = (df_key, k, src, outer_seed, crossfit)
    if key in TEACHER_CACHE: return TEACHER_CACHE[key]
    raw, calp, ys, ps = {}, {}, [], []
    cf = StratifiedGroupKFold(n_splits=TEACHER_FOLDS, shuffle=True, random_state=outer_seed + 7 * k)
    splits = (list(cf.split(np.zeros(len(tr_i)), y[tr_i], groups[tr_i])) if crossfit
              else [(np.arange(len(tr_i)), np.arange(len(tr_i)))])     # in-sample: teacher scores its own training data
    for j, (a, h) in enumerate(splits):
        a_idx, h_idx = tr_i[a], tr_i[h]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=outer_seed + 7 * k + j)
        t_i, v_i = next(inner.split(np.zeros(len(a_idx)), y[a_idx], groups[a_idx]))
        teacher, _ = train_model([recs[i] for i in a_idx[t_i]], [recs[i] for i in a_idx[v_i]],
                                 TEACHER_USE, seed=outer_seed + 7 * k + j)
        held = [recs[i] for i in h_idx]
        P = predict(teacher, held, TEACHER_USE)["probs"]
        for i, prob, r in zip(h_idx, P, held):
            if any(m_ok(m, r, TEACHER_USE) for m in TEACHER_USE):     # no target if the report (section) is missing
                raw[i] = prob.astype(np.float32); ys.append(r["y"]); ps.append(prob[CANCER_IDX])
        del teacher
    # calibration on the pooled out-of-fold predictions of ALL training patients (large set, no test patients)
    cal = fit_platt(ys, ps)
    calp = {i: float(apply_platt(cal, raw[i][CANCER_IDX])) for i in raw}
    TEACHER_CACHE[key], TEACHER_AUC[key] = (raw, calp), safe_auc(ys, ps)
    print(f"    teacher [{src}{'' if crossfit else ', in-sample'}] (fold {k}): AUC on training patients = {TEACHER_AUC[key]:.3f}, "
          f"targets for {len(raw)}/{len(tr_i)} patients")
    return raw, calp


def run_cv(df, train_use, test_use=None, tag="exp", kd_w=0.0, align_w=0.0, n_seeds=None, save_models=False,
           fusion="concat", report_src="full", gate_w=0.0, outer_seed=SEED, ord_w=0.0, teacher_cf=True, attr_w=0.0,
           extra_tests=()):
    """extra_tests (v9): further test-time inputs, e.g. (("mg",), ("us",)). The same trained members are evaluated
    with each of them (calibrated and thresholded on their own inner validation set) -> columns p_<input>, pred_<input>.
    These predictions use no random numbers, so the main predictions are exactly those of a run without them."""
    n_seeds = n_seeds or N_SEEDS
    xo = {"+".join(u): np.full(len(df), np.nan) for u in extra_tests}
    xb = {"+".join(u): np.zeros(len(df), int) for u in extra_tests}
    test_use = test_use or train_use
    base = make_records(df); recs = report_records(base, report_src)
    sec = {s: report_records(base, s) for s in ("mg_sec", "us_sec")} if gate_w > 0 else {}
    y = df.y.values; groups = df.group.values
    df_key = cfg_hash(sorted(df.pid))
    outer = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=outer_seed)
    oof = np.full(len(df), np.nan); oof_bin = np.zeros(len(df), int); fold_of = np.zeros(len(df), int)
    fold_rows = []
    for k, (tr_i, te_i) in enumerate(outer.split(np.zeros(len(y)), y, groups)):
        soft, gate_t = {}, {}
        if kd_w > 0:
            raw, _ = teacher_targets(recs, y, groups, tr_i, k, df_key, report_src, outer_seed, teacher_cf)
            soft = {i: _sigmoid(_logit(p) / KD_T).astype(np.float32) for i, p in raw.items()}
        if gate_w > 0:
            _, c_mg = teacher_targets(sec["mg_sec"], y, groups, tr_i, k, df_key, "mg_sec", outer_seed)
            _, c_us = teacher_targets(sec["us_sec"], y, groups, tr_i, k, df_key, "us_sec", outer_seed)
            for i in set(c_mg) & set(c_us):
                pm, pu = np.clip([c_mg[i], c_us[i]], 1e-4, 1 - 1e-4)          # calibrated P(BI-RADS>=4)
                lm, lu = (np.log(pm), np.log(pu)) if y[i] == 1 else (np.log(1 - pm), np.log(1 - pu))
                gate_t[i] = float(_sigmoid((lm - lu) / GATE_T))
        te = [recs[i] for i in te_i]
        val_y, val_p, test_p = [], [], []
        xval_p, xtest_p = {u: [] for u in extra_tests}, {u: [] for u in extra_tests}
        for s in range(n_seeds):
            sd = outer_seed + 100 * k + s
            inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=sd)
            a_i, v_i = next(inner.split(np.zeros(len(tr_i)), y[tr_i], groups[tr_i]))
            tr = [{**recs[i], "soft": soft.get(i), "gate_t": gate_t.get(i)} for i in tr_i[a_i]]
            va = [recs[i] for i in tr_i[v_i]]
            model, _ = train_model(tr, va, train_use, test_use, seed=sd, kd_w=kd_w, align_w=align_w,
                                   fusion=fusion, gate_w=gate_w, ord_w=ord_w, attr_w=attr_w)
            pv = predict(model, va, test_use)["p_cancer"]; pt = predict(model, te, test_use)["p_cancer"]
            yv = [r["y"] for r in va]; cal = fit_platt(yv, pv)
            val_y += yv; val_p.append(apply_platt(cal, pv)); test_p.append(apply_platt(cal, pt))
            for u in extra_tests:                                   # v9: the same model with a modality withheld
                pvu = predict(model, va, u)["p_cancer"]; ptu = predict(model, te, u)["p_cancer"]; calu = fit_platt(yv, pvu)
                xval_p[u].append(apply_platt(calu, pvu)); xtest_p[u].append(apply_platt(calu, ptu))
            if save_models:
                d = OUT_DIR / "models" / tag; d.mkdir(parents=True, exist_ok=True)
                torch.save({"state": {kk: v.cpu() for kk, v in model.state_dict().items()}, "platt": cal,
                            "use": test_use, "fold": k, "seed": s, "fusion": fusion, "ordinal": ord_w > 0,
                            "n_attr": len(FKEYS) if attr_w > 0 else 0},
                           d / f"fold{k}_seed{s}.pt")
            del model
        if DEVICE == "cuda": torch.cuda.empty_cache()
        thr = youden_threshold(np.array(val_y), np.concatenate(val_p))
        p = np.mean(test_p, 0)
        oof[te_i], oof_bin[te_i], fold_of[te_i] = p, (p >= thr).astype(int), k
        fold_rows.append({"fold": k, "n_test": len(te_i), "pos": int(y[te_i].sum()),
                          "AUC": safe_auc(y[te_i], p), "thr": thr,
                          "val_AUC": safe_auc(np.array(val_y), np.concatenate(val_p))})   # inner validation only
        print(f"[{tag}] fold {k}: n={len(te_i)} pos={int(y[te_i].sum())} | AUC={fold_rows[-1]['AUC']:.3f} | thr={thr:.3f}")
        for u in extra_tests:
            nm_ = "+".join(u); thr_u = youden_threshold(np.array(val_y), np.concatenate(xval_p[u])); p_u = np.mean(xtest_p[u], 0)
            xo[nm_][te_i], xb[nm_][te_i] = p_u, (p_u >= thr_u).astype(int)
            fold_rows[-1][f"AUC_{nm_}"] = safe_auc(y[te_i], p_u)
            print(f"[{tag}]   fold {k} with {nm_.upper()} only: AUC={fold_rows[-1][f'AUC_{nm_}']:.3f}")
    res = pd.DataFrame({"pid": df.pid.values, "y": y, "p_cancer": oof, "pred": oof_bin,
                        "fold": fold_of, "birads": df.birads.values})
    for nm_ in xo: res[f"p_{nm_}"], res[f"pred_{nm_}"] = xo[nm_], xb[nm_]
    return res, pd.DataFrame(fold_rows)


def exp_hash(train_use, test_use, kd_w, align_w, df, fusion="concat", report_src="full", gate_w=0.0, outer_seed=SEED,
             ord_w=0.0, teacher_cf=True, attr_w=0.0, extra_tests=()):
    items = [train_use, test_use, kd_w, align_w, N_SEEDS, CALIBRATE, KD_T, TEACHER_USE, TEACHER_FOLDS,
             ALIGN_DIM, TEXT_CACHE.name, IMG_CACHE.name, F_DIM, DROPOUT, MOD_DROPOUT, IMG_DROPOUT,
             TOKEN_DROPOUT, AUX_W, LR, EPOCHS, PATIENCE, BATCH_SIZE, N_FOLDS, SEED, sorted(df.pid)]
    if fusion != "concat" or report_src != "full" or gate_w > 0:      # v3 options (v2 experiments keep their hash)
        items += [fusion, report_src, gate_w, GATE_T, "moe-ctx-oofcal"]
    if outer_seed != SEED:
        items += ["outer", outer_seed]
    if ord_w > 0: items += ["ord", ord_w, N_ORD]                      # v4 options (earlier experiments keep their hash)
    if not teacher_cf: items += ["teacher-insample"]
    if attr_w > 0: items += ["attr", attr_w, ATTR_SOURCE, FKEYS]
    if extra_tests: items += ["extra-tests", [list(u) for u in extra_tests]]   # v9 (earlier experiments keep their hash)
    return cfg_hash(items)

def run_experiment(tag, train_use, test_use, kd_w=0.0, align_w=0.0, df=None, save_models=False,
                   fusion="concat", report_src="full", gate_w=0.0, outer_seed=SEED, ord_w=0.0, teacher_cf=True,
                   need_cols=(), attr_w=0.0, extra_tests=()):
    df = labels_df if df is None else df
    h = exp_hash(train_use, test_use, kd_w, align_w, df, fusion, report_src, gate_w, outer_seed, ord_w, teacher_cf, attr_w, extra_tests)
    need_cols = tuple(need_cols) + tuple(f"AUC_{'+'.join(u)}" for u in extra_tests)
    f_oof, f_fold = OUT_DIR / "oof" / f"{tag}_{h}.csv", OUT_DIR / "oof" / f"{tag}_{h}_folds.csv"
    have_models = (not save_models) or (OUT_DIR / "models" / tag / "fold0_seed0.pt").exists()
    if f_oof.exists() and f_fold.exists() and have_models and not FORCE_RERUN:
        folds = pd.read_csv(f_fold)
        if all(c in folds.columns for c in need_cols):
            print(f"[{tag}] loaded from {f_oof.name}")
            return pd.read_csv(f_oof, dtype={"pid": str}), folds
        print(f"[{tag}] cached result lacks {need_cols} - re-running")
    t0 = time.time()
    res, folds = run_cv(df, train_use, test_use, tag, kd_w, align_w, save_models=save_models,
                        fusion=fusion, report_src=report_src, gate_w=gate_w, outer_seed=outer_seed,
                        ord_w=ord_w, teacher_cf=teacher_cf, attr_w=attr_w, extra_tests=extra_tests)
    res.to_csv(f_oof, index=False); folds.to_csv(f_fold, index=False)
    print(f"[{tag}] done in {(time.time() - t0) / 60:.1f} min | pooled AUC = {roc_auc_score(res.y, res.p_cancer):.3f}\n")
    return res, folds


def summarize(res, folds, label, test_use):
    y, p, yh = res.y.values, res.p_cancer.values, res.pred.values
    rng = np.random.default_rng(SEED); boots = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) > 1: boots.append(roc_auc_score(y[i], p[i]))
    tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return {"Method": label, "Test-time input": "+".join(MOD_NAME[m] for m in test_use),
            "AUC": roc_auc_score(y, p), "AUC lo": np.percentile(boots, 2.5), "AUC hi": np.percentile(boots, 97.5),
            "Fold AUC mean": folds.AUC.mean(), "Fold AUC sd": folds.AUC.std(ddof=1),
            "AUPRC": average_precision_score(y, p), f"Sens@{int(SPEC_TARGET * 100)}%Spec": sens_at_spec(y, p),
            "Accuracy": (tp + tn) / len(y), "Sensitivity": tp / max(tp + fn, 1), "Specificity": tn / max(tn + fp, 1),
            "Balanced acc": balanced_accuracy_score(y, yh), "F1": f1_score(y, yh, zero_division=0)}

print("training functions ready")


# ## 9) Experiments
# | key | what |
# |---|---|
# | `ours` | **proposed method** (MG+US at test time) |
# | `nouman` | fusion of Nouman & Haraguchi 2026, the only published MG+US work on BCMID, re-implemented on the same encoders and folds |
# | `ours_norep` | same architecture without any report signal (contribution of the report and the LLM) |
# | `ours_noattr` | without the LLM findings (contribution of the LLM) |
# | `ours_mg`, `ours_us` | proposed method with one modality (contribution of each modality) |
# | `ours_fixcat`, `ours_fixavg` | **v9:** the same report supervision, but a fixed fusion (concatenation / mean) instead of the mixture of experts; also tested with MG only and US only |
# 
# Experiments run in order of priority (first `ours` and `nouman` on all splits), so the main comparison is ready if a run is interrupted. Expected time on a GPU is about 4 hours (3 splits for the primary cohort and 1 split for all patients). Results are cached, and a new run resumes where the last one stopped.

# In[ ]:


IMG = ("mg", "us")
def E(tag, label, train, test, kd=0.0, align=0.0, fusion="concat", gate=0.0, attr=0.0, extra=(), cohorts=("p", "all")):
    return dict(tag=tag, label=label, train=train, test=test, kd=kd, align=align, fusion=fusion, src="full",
                gate=gate, ord=0.0, cf=True, attr=attr, extra=extra, cohorts=cohorts)
MISSING_TESTS = (("mg",), ("us",))          # v9: models trained on MG+US are also tested with MG only and US only
OURS = dict(kd=KD_W, align=ALIGN_W, fusion="moe_mgus", gate=GATE_W, attr=ATTR_W)
EXPERIMENTS = [                                   # in order of priority
    E("ours",        "Ours (MG+US)",                      IMG, IMG, **OURS),
    E("nouman",      "Nouman & Haraguchi (re-impl.)",     IMG, IMG, fusion="avg"),
    E("ours_norep",  "Ours w/o report supervision",       IMG, IMG, fusion="moe_mgus"),
    E("ours_noattr", "Ours w/o LLM findings",             IMG, IMG, **{**OURS, "attr": 0.0}),
    E("ours_us",     "Ours (US only)",                    ("us",), ("us",), KD_W, ALIGN_W, fusion="moe_mgus", attr=ATTR_W),
    E("ours_mg",     "Ours (MG only)",                    ("mg",), ("mg",), KD_W, ALIGN_W, fusion="moe_mgus", attr=ATTR_W),
    # v9 (reviewer): same report supervision (distillation, alignment, LLM findings), fixed fusion instead of the router
    E("ours_fixcat", "Ours w/ fixed fusion (concat.)",    IMG, IMG, KD_W, ALIGN_W, fusion="concat", attr=ATTR_W, extra=MISSING_TESTS),
    E("ours_fixavg", "Ours w/ fixed fusion (mean)",       IMG, IMG, KD_W, ALIGN_W, fusion="avg", attr=ATTR_W, extra=MISSING_TESTS),
]
SPEC = {e["tag"]: e for e in EXPERIMENTS}
df_primary = labels_df[labels_df.birads != 6].reset_index(drop=True)
COHORTS = {"p": (df_primary, "_noBR6", "BI-RADS 1-5 (primary)", tuple(REPEATS_P)),
           "all": (labels_df, "", "all patients", tuple(REPEATS_ALL))}
COHORTS = {k: v for k, v in COHORTS.items() if v[3]}
for ck, (d, _, nm, seeds) in COHORTS.items():
    print(f"{nm}: {len(d)} patients, {int(d.y.sum())} positive | outer splits {seeds}")

RUNS = {ck: {e["tag"]: {} for e in EXPERIMENTS} for ck in COHORTS}
t_all = time.time()
for e in EXPERIMENTS:
    for ck, (dfc, suf, nm, seeds) in COHORTS.items():
        if ck not in e["cohorts"]: continue
        for rs in seeds:
            res, folds = run_experiment(f"{e['tag']}{suf}_s{rs}", e["train"], e["test"], e["kd"], e["align"], df=dfc,
                                        save_models=(e["tag"] == "ours" and rs == seeds[0]), fusion=e["fusion"],
                                        report_src="full", gate_w=e["gate"], outer_seed=rs, attr_w=e["attr"],
                                        extra_tests=e["extra"])
            RUNS[ck][e["tag"]][rs] = {**e, "res": res, "folds": folds}
print(f"all experiments: {(time.time() - t_all) / 60:.1f} min")


# In[ ]:


from scipy.stats import t as tdist
METRICS = ["AUC", "AUPRC", "Accuracy", "Balanced acc", "Sensitivity", "Specificity", "F1", f"Sens@{int(SPEC_TARGET * 100)}%Spec"]
def corrected_ttest(d, n_folds=N_FOLDS):
    d = np.asarray(d, float); J = len(d); var = d.var(ddof=1) * (1.0 / J + 1.0 / (n_folds - 1))
    return float(2 * tdist.sf(abs(d.mean() / np.sqrt(max(var, 1e-12))), J - 1))

AGG, CMP = {}, {}
for ck, (dfc, suf, nm, seeds) in COHORTS.items():
    rows = []
    for e in EXPERIMENTS:
        runs = RUNS[ck][e["tag"]]
        S = pd.DataFrame([summarize(r["res"], r["folds"], e["label"], e["test"]) for r in runs.values()])
        row = {"tag": e["tag"], "Method": e["label"], "Test-time input": S["Test-time input"].iloc[0], "n splits": len(S)}
        for m in METRICS: row[m], row[m + " sd"] = S[m].mean(), (S[m].std(ddof=1) if len(S) > 1 else 0.0)
        row["AUC per split"] = " / ".join(f"{a:.3f}" for a in S["AUC"])
        rows.append(row)
    AGG[ck] = pd.DataFrame(rows).set_index("tag"); AGG[ck].to_csv(OUT_DIR / f"v7_summary_{ck}.csv")
    comps = []
    for a, b, claim in [("ours", "nouman", "ours vs. Nouman'26 fusion"), ("ours", "ours_norep", "report + LLM supervision"),
                        ("ours", "ours_noattr", "LLM findings"), ("ours", "ours_us", "MG+US vs. US"), ("ours", "ours_mg", "MG+US vs. MG"),
                        ("ours", "ours_fixcat", "mixture of experts vs. fixed concat."), ("ours", "ours_fixavg", "mixture of experts vs. fixed mean")]:
        d_fold, d_pool, ps = [], [], []
        for rs in seeds:
            ra, rb = RUNS[ck][a][rs], RUNS[ck][b][rs]
            assert (ra["res"].pid.values == rb["res"].pid.values).all()
            d_fold += list(ra["folds"].AUC.values - rb["folds"].AUC.values)
            y = ra["res"].y.values; a1, a0, p = delong_test(y, ra["res"].p_cancer.values, rb["res"].p_cancer.values)
            d_pool.append(a1 - a0); ps.append(p)
        comps.append({"claim": claim, "mean ΔAUC": np.mean(d_pool), "ΔAUC per split": " / ".join(f"{x:+.3f}" for x in d_pool),
                      "splits better": f"{sum(x > 0 for x in d_pool)}/{len(d_pool)}", "folds better": f"{sum(x > 0 for x in d_fold)}/{len(d_fold)}",
                      "DeLong p per split": " / ".join(f"{x:.3f}" for x in ps),
                      "corrected p (all folds)": corrected_ttest(d_fold) if len(d_fold) > 2 else np.nan})
    CMP[ck] = pd.DataFrame(comps); CMP[ck].to_csv(OUT_DIR / f"v7_comparisons_{ck}.csv", index=False)
    print(f"\n######## {nm} — mean over {len(seeds)} outer split(s)")
    show = AGG[ck].copy()
    for m in METRICS: show[m] = [f"{v:.3f} ± {s:.3f}" for v, s in zip(AGG[ck][m], AGG[ck][m + " sd"])]
    display(show[["Method", "Test-time input"] + METRICS + ["AUC per split"]])
    display(CMP[ck].round(4))


# ## 10b) 95 % confidence intervals (bootstrap over women)
# Women, not examinations, are resampled with replacement (`N_BOOT` times), because some women have two examinations.
# In every resample each metric is computed on the out-of-fold predictions of every outer repetition and then averaged
# over the repetitions, exactly as in the results table, so the point estimates below are the table values.
# The 2.5th and 97.5th percentiles give the 95 % CI. Paired differences (ours minus a comparison) use the same resamples
# for both methods; `P(ΔAUROC ≤ 0)` is the share of resamples in which ours is not better.

# In[ ]:


from scipy.stats import rankdata
CI_METRICS = ["AUROC", "AUPRC", "Bal. acc.", "Sensitivity", "Specificity", "F1"]

def _auc_fast(y, p):
    n1 = int(y.sum()); n0 = len(y) - n1; r = rankdata(p)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def _metrics_one(y, p, yh):
    """Same definitions as `summarize`: threshold metrics use the saved binary prediction (Youden threshold)."""
    tp = int(((yh == 1) & (y == 1)).sum()); tn = int(((yh == 0) & (y == 0)).sum())
    fp = int(((yh == 1) & (y == 0)).sum()); fn = int(((yh == 0) & (y == 1)).sum())
    se, sp = tp / max(tp + fn, 1), tn / max(tn + fp, 1)
    return [_auc_fast(y, p), average_precision_score(y, p), (se + sp) / 2, se, sp, 2 * tp / max(2 * tp + fp + fn, 1)]

def _reps(ck, tag):
    """(y, p, pred) of every outer repetition in the cohort's patient order, and the woman of every row."""
    dfc = COHORTS[ck][0]; out = []
    for s in COHORTS[ck][3]:
        r = RUNS[ck][tag][s]["res"].set_index("pid").loc[dfc.pid.values]
        out.append((r.y.values.astype(int), r.p_cancer.values.astype(float), r.pred.values.astype(int)))
    return out, dfc.group.values

def _rep_mean(reps, ix=None):
    vals = []
    for y, p, yh in reps:
        if ix is not None: y, p, yh = y[ix], p[ix], yh[ix]
        if y.min() == y.max(): return None                     # resample without positives (or negatives)
        vals.append(_metrics_one(y, p, yh))
    return np.mean(vals, 0)

_RESAMPLES = {}
def _resamples(groups, n_boot=N_BOOT, seed=SEED):
    """Row indices of `n_boot` bootstrap samples of women; the same samples are used for every method."""
    key = (tuple(groups), n_boot, seed)
    if key not in _RESAMPLES:
        uniq = np.unique(groups); rows = [np.where(groups == g)[0] for g in uniq]; rng = np.random.default_rng(seed)
        _RESAMPLES[key] = [np.concatenate([rows[j] for j in rng.integers(0, len(uniq), len(uniq))]) for _ in range(n_boot)]
    return _RESAMPLES[key]

def ci_table(ck, tags):
    rows = []
    for t in tags:
        if not RUNS[ck].get(t): continue
        reps, groups = _reps(ck, t); point = _rep_mean(reps)
        boots = np.array([v for ix in _resamples(groups) if (v := _rep_mean(reps, ix)) is not None])
        lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
        row = {"tag": t, "Method": SPEC[t]["label"]}
        for m, v, a, b in zip(CI_METRICS, point, lo, hi): row[m], row[m + " lo"], row[m + " hi"] = v, a, b
        rows.append(row)
    return pd.DataFrame(rows).set_index("tag")

def delta_ci(ck, pairs):
    rows = []
    for a, b, claim in pairs:
        if not (RUNS[ck].get(a) and RUNS[ck].get(b)): continue
        (ra, groups), (rb, _) = _reps(ck, a), _reps(ck, b)
        def d(ix=None):
            ma, mb = _rep_mean(ra, ix), _rep_mean(rb, ix)
            return None if ma is None or mb is None else (ma - mb)[:2]          # ΔAUROC, ΔAUPRC
        point = d(); D = np.array([v for ix in _resamples(groups) if (v := d(ix)) is not None])
        lo, hi = np.percentile(D, [2.5, 97.5], axis=0)
        rows.append({"comparison": claim, "ΔAUROC": point[0], "ΔAUROC lo": lo[0], "ΔAUROC hi": hi[0],
                     "P(ΔAUROC ≤ 0)": float((D[:, 0] <= 0).mean()),
                     "ΔAUPRC": point[1], "ΔAUPRC lo": lo[1], "ΔAUPRC hi": hi[1]})
    return pd.DataFrame(rows)

CI_PAIRS = [("ours", "nouman", "ours vs. Nouman & Haraguchi (re-impl.)"), ("ours", "ours_norep", "report supervision"),
            ("ours", "ours_noattr", "LLM findings"), ("ours", "ours_us", "MG+US vs. US only"), ("ours", "ours_mg", "MG+US vs. MG only"),
            ("ours", "ours_fixcat", "mixture of experts vs. fixed concat."), ("ours", "ours_fixavg", "mixture of experts vs. fixed mean")]
CI, DCI = {}, {}
for ck, (dfc, suf, nm, seeds) in COHORTS.items():
    t0 = time.time()
    CI[ck] = ci_table(ck, [e["tag"] for e in EXPERIMENTS]); CI[ck].to_csv(OUT_DIR / f"v7_ci_{ck}.csv")
    DCI[ck] = delta_ci(ck, CI_PAIRS); DCI[ck].to_csv(OUT_DIR / f"v7_ci_differences_{ck}.csv", index=False)
    assert np.allclose(CI[ck]["AUROC"].values, AGG[ck].loc[CI[ck].index, "AUC"].values), "CI point estimates differ from the table"
    print(f"\n######## 95 % CI, {nm}: {len(seeds)} repetition(s), {N_BOOT} resamples of women ({time.time() - t0:.0f} s)")
    display(pd.DataFrame({m: [f"{r[m]:.3f} ({r[m + ' lo']:.3f}–{r[m + ' hi']:.3f})" for _, r in CI[ck].iterrows()]
                          for m in CI_METRICS}, index=CI[ck].Method))
    show_d = DCI[ck].copy()
    for m in ("ΔAUROC", "ΔAUPRC"):
        show_d[m] = [f"{v:+.3f} ({a:+.3f} to {b:+.3f})" for v, a, b in zip(DCI[ck][m], DCI[ck][m + " lo"], DCI[ck][m + " hi"])]
    display(show_d[["comparison", "ΔAUROC", "P(ΔAUROC ≤ 0)", "ΔAUPRC"]].round(3))
    if "ours" in CI[ck].index:
        r = CI[ck].loc["ours"]; f3 = lambda m: f"{r[m]:.3f} ({r[m + ' lo']:.3f}–{r[m + ' hi']:.3f})"
        print(f"for the paper ({nm}): AUROC {r['AUROC']:.3f} (95% CI {r['AUROC lo']:.3f}–{r['AUROC hi']:.3f}), "
              f"AUPRC {f3('AUPRC')}, sensitivity {f3('Sensitivity')}, specificity {f3('Specificity')}")


# ## 10c) Robustness to a missing modality (v9, reviewer comment)
# Every model below is trained on MG+US (with the usual modality dropout) and then tested three times on the same test
# folds: with both modalities, with MG only and with US only. LS-MoE is retrained here with these extra tests; because
# training is deterministic, its MG+US predictions must equal those of the main run (checked and printed). The two
# fixed-fusion models are the new ablation rows, so the only difference to LS-MoE is the fusion.

# In[ ]:


pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
MT = {"ours": {}}
for rs in REPEATS_P:
    res_, _ = run_experiment(f"ours_mt_noBR6_s{rs}", IMG, IMG, KD_W, ALIGN_W, df=df_primary, fusion="moe_mgus",
                             gate_w=GATE_W, outer_seed=rs, attr_w=ATTR_W, extra_tests=MISSING_TESTS)
    MT["ours"][rs] = res_
    dmax = float(np.abs(res_.p_cancer.values - RUNS["p"]["ours"][rs]["res"].p_cancer.values).max())
    print(f"split {rs}: largest difference to the main LS-MoE predictions = {dmax:.1e}"
          + ("  -> identical" if dmax < 1e-6 else "  -> NOT identical (training not fully deterministic here)"))
for t in ("ours_fixcat", "ours_fixavg"):
    MT[t] = {rs: RUNS["p"][t][rs]["res"] for rs in REPEATS_P}
MT_LABEL = {"ours": "LS-MoE (mixture of experts)", "ours_fixcat": "Fixed fusion (concatenation)", "ours_fixavg": "Fixed fusion (mean)"}
MT_INPUTS = [("p_cancer", "MG+US"), ("p_mg", "MG only"), ("p_us", "US only")]
groups_p = COHORTS["p"][0].group.values

def _mt_reps(t, col):
    out = []
    for rs in REPEATS_P:
        r_ = MT[t][rs].set_index("pid").loc[COHORTS["p"][0].pid.values]
        out.append((r_.y.values.astype(int), r_[col].values.astype(float)))
    return out

def _auc_mean(reps, ix=None):
    v = []
    for y_, p_ in reps:
        if ix is not None: y_, p_ = y_[ix], p_[ix]
        if y_.min() == y_.max(): return None
        v.append(_auc_fast(y_, p_))
    return float(np.mean(v))

def _diff_ci(ra, rb):
    D = []
    for ix in _resamples(groups_p):
        a_, b_ = _auc_mean(ra, ix), _auc_mean(rb, ix)
        if a_ is not None and b_ is not None: D.append(a_ - b_)
    lo_, hi_ = np.percentile(D, [2.5, 97.5])
    return _auc_mean(ra) - _auc_mean(rb), lo_, hi_, float(np.mean(np.array(D) <= 0))

rows = []
for t in MT:
    row = {"tag": t, "Method": MT_LABEL[t]}
    for col, nm in MT_INPUTS:
        reps = _mt_reps(t, col); per = [_auc_fast(y_, p_) for y_, p_ in reps]
        row[f"AUROC {nm}"] = float(np.mean(per)); row[f"AUROC {nm} sd"] = float(np.std(per, ddof=1)) if len(per) > 1 else 0.0
        if t != "ours":
            d_, lo_, hi_, pneg = _diff_ci(_mt_reps("ours", col), reps)
            row[f"LS-MoE minus this, {nm}"], row[f"lo {nm}"], row[f"hi {nm}"], row[f"P(diff<=0) {nm}"] = d_, lo_, hi_, pneg
    rows.append(row)
MISSING = pd.DataFrame(rows).set_index("tag"); MISSING.to_csv(OUT_DIR / "v9_missing_modality.csv")
print(f"\n######## AUROC when a modality is missing at test time (BI-RADS 1-5, mean ± SD over {len(REPEATS_P)} repetitions)")
display(pd.DataFrame({nm: [f"{MISSING.loc[t, f'AUROC {nm}']:.3f} ± {MISSING.loc[t, f'AUROC {nm} sd']:.3f}" for t in MISSING.index]
                      for _, nm in MT_INPUTS}, index=MISSING.Method))
print("LS-MoE minus fixed fusion (95% CI, bootstrap over women):")
display(pd.DataFrame({nm: [f"{MISSING.loc[t, f'LS-MoE minus this, {nm}']:+.3f} ({MISSING.loc[t, f'lo {nm}']:+.3f} to {MISSING.loc[t, f'hi {nm}']:+.3f})"
                           for t in ("ours_fixcat", "ours_fixavg")] for _, nm in MT_INPUTS},
                     index=[MT_LABEL[t] for t in ("ours_fixcat", "ours_fixavg")]))
L_ = [r"\begin{tabular}{lccc}", r"\toprule", r"Fusion & MG+US & MG only & US only \\", r"\midrule"]
for t in MISSING.index:
    L_.append(str(MISSING.loc[t, "Method"]) + " & " + " & ".join(
        f"{MISSING.loc[t, f'AUROC {nm}']:.3f}$\\pm${MISSING.loc[t, f'AUROC {nm} sd']:.3f}" for _, nm in MT_INPUTS) + r" \\")
L_ += [r"\bottomrule", r"\end{tabular}"]
(OUT_DIR / "v9_table_missing.tex").write_text("\n".join(L_), encoding="utf-8")
m_ = MISSING
print("\nfor the paper: when one modality was missing at test time, LS-MoE reached an AUROC of "
      f"{m_.loc['ours', 'AUROC MG only']:.3f} with MG only and {m_.loc['ours', 'AUROC US only']:.3f} with US only, "
      f"compared with {m_.loc['ours_fixcat', 'AUROC MG only']:.3f}/{m_.loc['ours_fixcat', 'AUROC US only']:.3f} for fixed concatenation "
      f"and {m_.loc['ours_fixavg', 'AUROC MG only']:.3f}/{m_.loc['ours_fixavg', 'AUROC US only']:.3f} for the fixed mean.")


# In[ ]:


# Results figure. Every number is the same quantity as in the table: the AUC of the pooled out-of-fold
# predictions of one outer repetition, averaged over the repetitions.
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.8, "axes.labelsize": 7.5, "legend.fontsize": 6.3, "xtick.labelsize": 6.8,
                     "ytick.labelsize": 6.8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "savefig.bbox": "tight"})
COL = {"ours": "#d62728", "nouman": "#2ca02c", "ours_norep": "#7f7f7f", "ours_noattr": "#ff7f0e", "ours_us": "#6baed6", "ours_mg": "#c7a76c"}
SHORT = {"ours_mg": "Ours\n(MG only)", "ours_us": "Ours\n(US only)", "nouman": "Nouman &\nHaraguchi", "ours_norep": "w/o report\nsupervision",
         "ours_noattr": "w/o LLM\nfindings", "ours": "Ours\n(MG+US)"}
def savefig(fig, name): fig.savefig(FIG_DIR / f"{name}.pdf"); fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
GRID = np.linspace(0, 1, 201)
def split_auc(ck, t): return np.array([roc_auc_score(RUNS[ck][t][s]["res"].y, RUNS[ck][t][s]["res"].p_cancer) for s in COHORTS[ck][3]])
def mean_roc(ck, t):
    T = []
    for s in COHORTS[ck][3]:
        r = RUNS[ck][t][s]["res"]; f, tp, _ = roc_curve(r.y, r.p_cancer); T.append(np.interp(GRID, f, tp)); T[-1][0] = 0.0
    T = np.array(T); return T.mean(0), (T.std(0, ddof=1) if len(T) > 1 else np.zeros(len(GRID)))
ck0 = "p"; seeds = COHORTS[ck0][3]
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1, 1.35]})
for t in ["ours_mg", "ours_us", "nouman", "ours"]:                      # (a) ROC averaged over the repetitions
    m, sd = mean_roc(ck0, t); a = split_auc(ck0, t)
    ax[0].plot(GRID, m, color=COL[t], lw=1.9 if t == "ours" else 1.0, label=f"{SPEC[t]['label']}  {a.mean():.3f}", zorder=3 if t == "ours" else 2)
    if t == "ours" and len(seeds) > 1: ax[0].fill_between(GRID, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=COL[t], alpha=0.14, lw=0)
ax[0].plot([0, 1], [0, 1], ":", color="k", lw=0.6); ax[0].set_xlabel("1 − specificity"); ax[0].set_ylabel("Sensitivity")
ax[0].set_title(f"(a) Mean ROC, BI-RADS 1–5 ({len(seeds)} repetitions)")
leg = ax[0].legend(loc="lower right", title="mean AUC", title_fontsize=6.3, frameon=True, borderpad=0.3, handlelength=1.4)
leg.get_frame().set(facecolor="white", edgecolor="none", alpha=0.92)
tags = ["ours_mg", "ours_us", "nouman", "ours_norep", "ours_noattr", "ours"]   # (b) every repetition, mean +- SD
jit = np.linspace(-0.12, 0.12, len(seeds))
for i, t in enumerate(tags):
    v = split_auc(ck0, t); sd = v.std(ddof=1) if len(v) > 1 else 0.0
    ax[1].scatter(i + jit, v, s=14, color=COL[t], zorder=3, edgecolor="white", lw=0.4)
    ax[1].errorbar(i + 0.3, v.mean(), yerr=sd, fmt="_", color="k", capsize=2, ms=8, lw=0.9)
    ax[1].text(i + 0.3, v.mean() + sd + 0.004, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=6.0)
a0, a1 = split_auc(ck0, "ours_norep"), split_auc(ck0, "ours")            # same repetition without / with report supervision
for k in range(len(seeds)): ax[1].plot([tags.index("ours_norep") + jit[k], tags.index("ours") + jit[k]], [a0[k], a1[k]], color="#bbbbbb", lw=0.5, zorder=1)
ax[1].set_xticks(range(len(tags)), [SHORT[t] for t in tags]); ax[1].set_ylabel("AUC per repetition")
ax[1].set_title(f"(b) {len(seeds)} repetitions of 5-fold CV, mean ± SD")
plt.tight_layout(); savefig(fig, "v7_fig_results"); plt.show()
print("values shown in the figure (identical to the table):")
display(pd.DataFrame({SPEC[t]["label"]: [split_auc(ck0, t).mean(), split_auc(ck0, t).std(ddof=1) if len(seeds) > 1 else 0.0] for t in tags},
                     index=["mean AUC", "SD"]).T.round(3))


# In[ ]:


def esc(s): return str(s).replace("&", r"\&").replace("%", r"\%")
def latex_v7(path):
    A = AGG["p"]; B = AGG.get("all"); n = A["n splits"].iloc[0]
    M = ["AUC", "AUPRC", "Accuracy", "Balanced acc", "Sensitivity", "Specificity", "F1"]
    rows = ["ours_mg", "ours_us", "nouman", "ours"]; best = {m: A.loc[rows, m].max() for m in M}
    f = lambda t, m: (r"\textbf{%.3f}" if abs(A.loc[t, m] - best[m]) < 1e-9 else "%.3f") % A.loc[t, m] + (r"$\pm$%.3f" % A.loc[t, m + " sd"] if m == "AUC" and n > 1 else "")
    L = [r"\begin{table}[t]", r"\centering",
         r"\caption{BI-RADS $\geq$4 from MG+US images on BCMID (BI-RADS 1--5, $n{=}%d$, %d positive): mean over %d repetitions of patient-grouped 5-fold CV.}"
         % (len(COHORTS["p"][0]), int(COHORTS["p"][0].y.sum()), n), r"\label{tab:main}", r"\resizebox{\columnwidth}{!}{",
         r"\begin{tabular}{l" + "c" * (len(M) + (1 if B is not None else 0)) + "}", r"\toprule",
         "Method & " + " & ".join(["AUC", "AUPRC", "Acc.", "Bal.\\,acc.", "Sens.", "Spec.", "F1"]) + (r" & AUC (all) \\" if B is not None else r" \\"), r"\midrule"]
    for t in rows:
        L.append(esc(A.loc[t, "Method"]) + " & " + " & ".join(f(t, m) for m in M) + (f" & {B.loc[t, 'AUC']:.3f}" if B is not None else "") + r" \\")
    L += [r"Nouman \& Haraguchi (reported)$^\ast$ & " + " & ".join(["--"] * len(M)) + (r" & 0.871 \\" if B is not None else r" \\"),
          r"\midrule", r"\multicolumn{%d}{l}{\textit{Ablation}} \\" % (len(M) + 1 + (1 if B is not None else 0))]
    for t in ["ours_norep", "ours_noattr", "ours_fixcat", "ours_fixavg"]:
        L.append(esc(A.loc[t, "Method"]) + " & " + " & ".join(f(t, m) for m in M) + (f" & {B.loc[t, 'AUC']:.3f}" if B is not None else "") + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    Path(path).write_text("\n".join(L), encoding="utf-8"); return "\n".join(L)
print(latex_v7(OUT_DIR / "v7_table_main.tex"))

def latex_ci(path, ck="p", tags=("ours_mg", "ours_us", "nouman", "ours", "ours_norep", "ours_noattr", "ours_fixcat", "ours_fixavg"),
             M=("AUROC", "AUPRC", "Sensitivity", "Specificity")):
    """Results with 95 % CIs (bootstrap over women), e.g. for the paper or its appendix."""
    C = CI[ck]; tags = [t for t in tags if t in C.index]
    L = [r"\begin{tabular}{l" + "c" * len(M) + "}", r"\toprule", "Method & " + " & ".join(M) + r" \\", r"\midrule"]
    for t in tags:
        L.append(esc(C.loc[t, "Method"]) + " & " + " & ".join(
            f"{C.loc[t, m]:.3f} [{C.loc[t, m + ' lo']:.3f}, {C.loc[t, m + ' hi']:.3f}]" for m in M) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    Path(path).write_text("\n".join(L), encoding="utf-8"); return "\n".join(L)
print(latex_ci(OUT_DIR / "v7_table_ci.tex"))


# ## 12) Interpretability of the final model (all out-of-fold)
# - **Findings from images:** out-of-fold AUC of every LLM-extracted report finding, predicted by the findings head from the pixels.
# - **Routing:** mean router weights for BI-RADS 1-3 versus 4-5 (Mann-Whitney test).
# - **Deletion test:** does removing the most-attended patches lower the risk more than removing random patches?
# - **Case cards:** true/false positives and negatives with occlusion maps (computed on the logit over 3×3 token neighbourhoods), the risk without each modality, the expert weights, and the findings predicted from the images next to what the report says.

# In[ ]:


# ---- out-of-fold XAI of the proposed model (first outer split of each cohort)
def load_members(dirname):
    out = []
    for f in sorted((OUT_DIR / "models" / dirname).glob("fold*_seed*.pt")):
        ck_ = torch.load(f, map_location=DEVICE)
        m = new_model(ck_.get("fusion", "concat"), ordinal=ck_.get("ordinal", False), n_attr=ck_.get("n_attr", 0))
        m.load_state_dict(ck_["state"]); m.eval()
        out.append({"fold": ck_["fold"], "seed": ck_["seed"], "model": m, "platt": ck_["platt"], "use": ck_["use"]})
    return out
MEM, RECS = {}, {}
def members(ck, k=None):
    if ck not in MEM: MEM[ck] = load_members(f"ours{COHORTS[ck][1]}_s{COHORTS[ck][3][0]}")
    return sorted([m for m in MEM[ck] if k is None or m["fold"] == k], key=lambda m: m["seed"])
def recs_of(ck):
    if ck not in RECS: RECS[ck] = make_records(COHORTS[ck][0])
    return RECS[ck]
def final_res(ck): return RUNS[ck]["ours"][COHORTS[ck][3][0]]["res"]
I_MG, I_US = IMAGING_EXPERTS.index("mg"), IMAGING_EXPERTS.index("us")

def oof(ck):
    res = final_res(ck); recs = recs_of(ck); N = len(res); out = {"gate": None, "attr": None}
    for k in sorted(res.fold.unique()):
        idx = np.where(res.fold.values == k)[0]; P = [predict(m["model"], [recs[i] for i in idx], m["use"]) for m in members(ck, k)]
        for key, src in (("gate", "gate"), ("attr", "attr_p")):
            if src in P[0]:
                if out[key] is None: out[key] = np.zeros((N,) + P[0][src].shape[1:])
                out[key][idx] = np.mean([q[src] for q in P], 0)
    return out

O = oof("p"); dfp = COHORTS["p"][0]; yy = dfp.y.values
# (1) can the image model read report findings from pixels? out-of-fold AUC of each LLM finding
if O["attr"] is not None:
    rows = []
    for j, k in enumerate(FKEYS):
        a = np.array([ATTR[p][j] for p in dfp.pid]); ok = ~np.isnan(a)
        if ok.sum() > 10 and 0 < a[ok].sum() < ok.sum(): rows.append({"finding": k, "n positive": int(a[ok].sum()), "image AUC": roc_auc_score(a[ok], O["attr"][ok, j])})
    FIND_AUC = pd.DataFrame(rows).sort_values("image AUC", ascending=False); FIND_AUC.to_csv(OUT_DIR / "v7_findings_from_images.csv", index=False)
    print("report findings predicted from images (out-of-fold):"); display(FIND_AUC.round(3))
# (2) routing weights by label
if O["gate"] is not None:
    G = O["gate"][:, :, CANCER_IDX]; names = ["MG", "US"]; idx_ = [I_MG, I_US]
    from scipy.stats import mannwhitneyu
    ROUTE = pd.DataFrame([{"expert": n, "BI-RADS 1-3": G[yy == 0, j].mean(), "BI-RADS 4-5": G[yy == 1, j].mean(),
                           "Mann-Whitney p": mannwhitneyu(G[yy == 0, j], G[yy == 1, j]).pvalue} for n, j in zip(names, idx_)])
    ROUTE.to_csv(OUT_DIR / "v7_routing.csv", index=False); print(ROUTE.round(4).to_string()) # display(ROUTE.round(4))
# (3) deletion test
@torch.no_grad()
def p_removed(model, rec, use, remove):
    b = to_device(collate([rec], use, train=False))
    for key, idx in remove.items():
        if len(idx): b[f"{key}_mask"][0, torch.as_tensor(np.asarray(idx), dtype=torch.long, device=DEVICE)] = False
    model.eval(); return torch.sigmoid(model(b)["logits"])[0, CANCER_IDX].item()
res = final_res("p"); rng = np.random.default_rng(SEED); top_d, rnd_d = [], []
for i in np.where(res.y.values == 1)[0]:
    m = members("p", int(res.fold.iloc[i]))[0]; rec = recs_of("p")[i]; use = m["use"]
    a = predict(m["model"], [rec], use, return_attn=True)["attn"][0]
    p0 = p_removed(m["model"], rec, use, {})
    if p0 < 1e-3: continue
    top = {k: np.argsort(-a[k])[:max(1, int(0.2 * len(a[k])))] for k in ("mg", "us") if len(a[k])}
    rnd = {k: rng.choice(len(a[k]), len(v), replace=False) for k, v in top.items()}
    top_d.append(1 - p_removed(m["model"], rec, use, top) / p0); rnd_d.append(1 - p_removed(m["model"], rec, use, rnd) / p0)
from scipy.stats import wilcoxon
print(f"deletion of the 20% most-attended patches: relative drop {np.mean(top_d):.3f} vs. random {np.mean(rnd_d):.3f} "
      f"(Wilcoxon p = {wilcoxon(top_d, rnd_d).pvalue:.2e}, n = {len(top_d)})")
# (4) case cards: out-of-fold examples (true/false positive/negative)
# For each case: the most influential MG view and US image with an occlusion map (drop of the logit of the malignant
# label when a 3x3 token neighbourhood is removed), the risk without each modality, the expert weights, and the
# findings predicted from the images next to what the report says. All risks are the calibrated ensemble, as in the table.
from scipy.ndimage import gaussian_filter
from matplotlib.patches import Rectangle, Patch
from matplotlib.lines import Line2D
CARD_CASES = ("TP", "FP", "TN", "FN")      # e.g. ("TP", "FP") for a single-row figure
CARD_NAMES = {"TP": "True positive", "FP": "False positive", "TN": "True negative", "FN": "False negative"}
EXCLUDE_FINDINGS = ("post_treatment",)     # not a lesion finding; left off the cards
OCCL_MIN = 0.05                            # smallest logit drop that is drawn
EXP_COLORS = ["#2f6db5", "#1a9e77"]
EXP_NAMES = ["MG expert", "US expert"]
NICE = {"mg_mass": "MG mass", "mg_calc_suspicious": "MG suspicious calcification", "mg_calc_benign": "MG benign calcification",
        "mg_distortion": "MG architectural distortion", "mg_asymmetry": "MG asymmetry", "skin_thickening": "skin thickening",
        "us_mass": "US mass", "us_cyst": "US cyst", "us_irregular": "US irregular margin", "us_hypoechoic": "US hypoechoic lesion",
        "us_shadowing": "US posterior shadowing", "us_vascular": "US internal vascularity", "ln_suspicious": "suspicious lymph node",
        "post_treatment": "post-treatment change", "duct_ectasia": "duct ectasia"}

@torch.no_grad()
def _case_logit(model, rec, use, remove=None):
    b = to_device(collate([rec], use, train=False))
    for key, idx in (remove or {}).items():
        if len(idx): b[f"{key}_mask"][0, torch.as_tensor(np.asarray(idx), dtype=torch.long, device=DEVICE)] = False
    model.eval(); return float(model(b)["logits"][0, CANCER_IDX].item())
def _risk(mem, logits):
    return float(np.mean([apply_platt(m["platt"], np.atleast_1d(1.0 / (1.0 + np.exp(-z))))[0] for m, z in zip(mem, logits)]))

def case_data(ck, i):
    res = final_res(ck); k = int(res.fold.iloc[i]); mem = members(ck, k); rec = recs_of(ck)[i]; use = mem[0]["use"]
    F = RUNS[ck]["ours"][COHORTS[ck][3][0]]["folds"]; pid = res.pid.iloc[i]
    full = [_case_logit(m["model"], rec, use) for m in mem]
    P = [predict(m["model"], [rec], use, return_attn=True) for m in mem]; a = P[0]["attn"][0]
    D = {"pid": pid, "y": int(res.y.iloc[i]), "pred": int(res.pred.iloc[i]), "p": float(res.p_cancer.iloc[i]),
         "birads": int(COHORTS[ck][0].birads.iloc[i]), "thr": float(F.loc[F.fold == k, "thr"].iloc[0]),
         "gate": np.mean([q["gate"][0, :, CANCER_IDX] for q in P], 0)[[I_MG, I_US]] if "gate" in P[0] else None,
         "attr": np.mean([q["attr_p"][0] for q in P], 0) if "attr_p" in P[0] else None,
         "report": ATTR.get(pid) if "ATTR" in globals() else None, "maps": {}, "without": {}}
    for key, files, grid in (("mg", rec["mg_files"], GRID_MG), ("us", rec["us_files"], GRID_US)):
        if key not in use or len(a[key]) == 0: continue
        others = tuple(u for u in use if u != key)
        D["without"][key] = _risk(mem, [_case_logit(m["model"], rec, others) for m in mem]) if others else np.nan
        img, pos = a[f"{key}_img"], a[f"{key}_pos"]
        drop_img = [np.mean([f - _case_logit(m["model"], rec, use, {key: np.where(img == j)[0]}) for m, f in zip(mem, full)]) for j in range(len(files))]
        j = int(np.argmax(drop_img)); sel = np.where(img == j)[0]; rr, cc = np.divmod(pos[sel], grid[1])
        hm = np.zeros(grid[0] * grid[1])
        for t_, r0, c0 in zip(sel, rr, cc):
            nb = sel[(np.abs(rr - r0) <= 1) & (np.abs(cc - c0) <= 1)]
            hm[pos[t_]] = np.mean([f - _case_logit(m["model"], rec, use, {key: nb}) for m, f in zip(mem, full)])
        D["maps"][key] = (files[j], hm.reshape(grid))
    return D

def _overlay(ax, im, hm):
    up = np.asarray(Image.fromarray(np.clip(hm, 0, None).astype(np.float32)).resize(im.shape[::-1], Image.BICUBIC))
    up = gaussian_filter(up, 0.25 * min(im.shape) / max(hm.shape)) * (gaussian_filter((im > 0.04).astype(float), 3) > 0.5)
    ax.imshow(im, cmap="gray", vmin=0, vmax=1)
    if up.max() > OCCL_MIN:
        u = up / up.max(); rgba = plt.get_cmap("inferno")(u); rgba[..., 3] = np.where(u > 0.25, 0.55 * u, 0.0)
        ax.imshow(rgba); ax.contour(u, levels=[0.6], colors=["#ffd84d"], linewidths=0.6)
    ax.set_xticks([]); ax.set_yticks([]); [s.set_linewidth(0.4) for s in ax.spines.values()]

def _report_status(v):
    if v is None or (isinstance(v, float) and np.isnan(v)): return "not stated", "#777777"
    return ("present", "#1b7837") if v >= 0.5 else ("absent", "#b2182b")

def case_cards(cards, name, ncols=2):
    nrows = int(np.ceil(len(cards) / ncols)); H = 2.3 * nrows + 0.3
    fig = plt.figure(figsize=(7.0, H))
    outer = fig.add_gridspec(nrows, ncols, left=0.01, right=0.99, top=1 - 0.3 / H, bottom=0.01, wspace=0.12, hspace=0.14)
    for c, (code, D) in enumerate(cards):
        g = outer[c // ncols, c % ncols].subgridspec(2, 2, height_ratios=[1.3, 1.0], width_ratios=[0.72, 1.28], hspace=0.10, wspace=0.04)
        for col, key in enumerate(("mg", "us")):
            ax = fig.add_subplot(g[0, col])
            if key in D["maps"]:
                f, hm = D["maps"][key]; _overlay(ax, (preprocess_mammogram if key == "mg" else preprocess_ultrasound)(f), hm)
                w = D["without"].get(key, np.nan)
                ax.set_title(f"{key.upper()}   risk without {key.upper()}: {w:.2f}" if np.isfinite(w) else key.upper(), fontsize=6.2, pad=2)
            else:
                ax.axis("off"); ax.text(0.5, 0.5, f"no {key.upper()}", ha="center", va="center", fontsize=6.5, transform=ax.transAxes)
        ax = fig.add_subplot(g[1, :]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ok = D["y"] == D["pred"]
        ax.text(0.0, 0.99, f"{CARD_NAMES[code]}  ·  BI-RADS {D['birads']}", fontsize=7.2, weight="bold", color="#1b7837" if ok else "#b2182b", va="top")
        X0, XW = 0.30, 0.42
        ax.text(0.0, 0.76, "P(BI-RADS ≥ 4)", fontsize=6.2, va="center")
        ax.add_patch(Rectangle((X0, 0.71), XW, 0.10, fc="#eeeeee", lw=0)); ax.add_patch(Rectangle((X0, 0.71), XW * D["p"], 0.10, fc="#c0392b", lw=0))
        ax.plot([X0 + XW * D["thr"]] * 2, [0.66, 0.86], color="k", lw=0.9)
        ax.text(X0 + XW + 0.02, 0.76, f"{D['p']:.2f}  (threshold {D['thr']:.2f})", fontsize=6.0, va="center")
        if D["gate"] is not None:
            gw = D["gate"] / max(D["gate"].sum(), 1e-9); x = X0
            ax.text(0.0, 0.55, "expert weights", fontsize=6.2, va="center")
            for w_, c_ in zip(gw, EXP_COLORS): ax.add_patch(Rectangle((x, 0.50), XW * w_, 0.10, fc=c_, lw=0)); x += XW * w_
            ax.text(X0 + XW + 0.02, 0.55, f"MG {gw[0]:.2f}  US {gw[1]:.2f}", fontsize=6.0, va="center")
        if D["attr"] is not None:
            ax.text(0.0, 0.34, "findings predicted from the images", fontsize=6.2, va="center")
            ax.text(0.62, 0.34, "probability", fontsize=6.0, va="center", color="#555555"); ax.text(0.80, 0.34, "in the report", fontsize=6.0, va="center", color="#555555")
            idx = [j for j in np.argsort(-D["attr"]) if FKEYS[j] not in EXCLUDE_FINDINGS][:3]
            for r_, j in enumerate(idx):
                y_ = 0.20 - r_ * 0.12; st, sc = _report_status(None if D["report"] is None else float(D["report"][j]))
                ax.text(0.02, y_, NICE.get(FKEYS[j], FKEYS[j].replace("_", " ")), fontsize=6.0, va="center")
                ax.text(0.62, y_, f"{D['attr'][j]:.2f}", fontsize=6.0, va="center"); ax.text(0.80, y_, st, fontsize=6.0, va="center", color=sc)
    handles = [Patch(color=c_, label=n_) for c_, n_ in zip(EXP_COLORS, EXP_NAMES)] + \
              [Patch(color=plt.get_cmap("inferno")(0.75), label="region whose removal lowers the risk"),
               Line2D([0], [0], color="k", marker="|", ls="none", ms=7, label="decision threshold")]
    fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=6.2, handlelength=1.0, bbox_to_anchor=(0.5, 1.0))
    savefig(fig, name); plt.show()

r = final_res("p"); dfp_ = COHORTS["p"][0]
SELECT = {"TP": r[(r.y == 1) & (r.pred == 1)].sort_values("p_cancer", ascending=False),
          "FP": r[(r.y == 0) & (r.pred == 1)].sort_values("p_cancer", ascending=False),
          "TN": r[(r.y == 0) & (r.pred == 0)].sort_values("p_cancer", ascending=True),
          "FN": r[(r.y == 1) & (r.pred == 0)].sort_values("p_cancer", ascending=True)}
cards = []
for code in CARD_CASES:
    if len(SELECT[code]) == 0: print(f"no {CARD_NAMES[code].lower()} in the out-of-fold predictions"); continue
    pid = SELECT[code].pid.iloc[0]; i = int(np.where(dfp_.pid.values == pid)[0][0])
    cards.append((code, case_data("p", i))); print(f"{CARD_NAMES[code]}: {pid}  P = {cards[-1][1]['p']:.2f}")
case_cards(cards, "v7_fig_cases")


# ## 12b) Does the router weigh the modalities as a radiologist would? (v9, reviewer comment)
# Three hypotheses, fixed from clinical practice before the analysis:
#   H1  calcifications on mammography (in the report)  -> more weight on the MG expert
#   H2  a cyst on ultrasound (in the report)            -> more weight on the US expert
#   H3  dense breasts (ACR C-D)                         -> more weight on the US expert
# Outcome: the router's MG share for the malignant label, g_MG / (g_MG + g_US), out-of-fold on test patients (first outer
# split; the model sees only images at test time). Differences are adjusted for BI-RADS group (1-3 vs 4-5) by linear
# regression; 95 % CIs come from a bootstrap over women, and the H1-H3 p-values are Holm-adjusted. All findings are also
# shown (second figure), so nothing is selected after the fact. The same analysis on the model trained without the report
# (retrained here once with saved models; deterministic, so identical to the table row) shows whether the report is what
# teaches this behaviour.

# In[ ]:


from scipy.stats import mannwhitneyu
rs0 = COHORTS["p"][3][0]
res_nr, _ = run_experiment(f"ours_norep_xai_noBR6_s{rs0}", IMG, IMG, df=df_primary, save_models=True, fusion="moe_mgus", outer_seed=rs0)
dmax = float(np.abs(res_nr.p_cancer.values - RUNS["p"]["ours_norep"][rs0]["res"].p_cancer.values).max())
print(f"model without report supervision, split {rs0}: largest difference to the table run = {dmax:.1e}"
      + ("  -> identical" if dmax < 1e-6 else "  -> NOT identical (training not fully deterministic here)"))

def oof_gates(dirname, res_ref):
    """Out-of-fold router weights (N, experts, labels), averaged over the members of each fold."""
    mem = load_members(dirname); recs = recs_of("p"); out = None
    for k in sorted(res_ref.fold.unique()):
        idx = np.where(res_ref.fold.values == k)[0]
        P = [predict(m["model"], [recs[i] for i in idx], m["use"])["gate"] for m in mem if m["fold"] == k]
        if out is None: out = np.zeros((len(recs),) + P[0].shape[1:])
        out[idx] = np.mean(P, 0)
    return out

def mg_share(Gt):
    g = Gt[:, :, CANCER_IDX]
    den = g[:, I_MG] + g[:, I_US]
    return np.divide(g[:, I_MG], den, out=np.full(len(g), np.nan), where=den > 0)

SHARE = {"LS-MoE": mg_share(O["gate"]), "w/o report supervision": mg_share(oof_gates(f"ours_norep_xai_noBR6_s{rs0}", res_nr))}
groups_r = dfp.group.values
Ap = {k: np.array([ATTR[p][j] for p in dfp.pid], float) for j, k in enumerate(FKEYS)}
acr_p = labels_df.set_index("pid").acr.reindex(dfp.pid).values
calc_any = np.where(np.isnan(Ap["mg_calc_suspicious"]) | np.isnan(Ap["mg_calc_benign"]), np.nan,
                    np.fmax(Ap["mg_calc_suspicious"], Ap["mg_calc_benign"]))
dense = np.where(np.isin(acr_p, ["C", "D"]), 1.0, np.where(np.isin(acr_p, ["A", "B"]), 0.0, np.nan))
print("breast density (ACR) in the primary cohort:", pd.Series(acr_p).value_counts().to_dict())
HYP = [("H1", "MG calcifications", calc_any, +1), ("H2", "US cyst", Ap["us_cyst"], -1), ("H3", "Dense breast (ACR C–D)", dense, -1)]

def routing_effect(s, x, y=yy, g=groups_r, n_boot=N_BOOT):
    """Difference in MG share (present minus absent), raw and adjusted for BI-RADS group, with bootstrap CIs over women."""
    ok = ~np.isnan(x) & np.isfinite(s); s, x, y, g = s[ok], x[ok], y[ok], g[ok]
    if x.sum() < 5 or (1 - x).sum() < 5: return None
    def est(ix):
        xs, ss, ys = x[ix], s[ix], y[ix]
        if xs.min() == xs.max(): return None
        beta = np.linalg.lstsq(np.column_stack([np.ones(len(ix)), xs, ys]), ss, rcond=None)[0]
        return ss[xs == 1].mean() - ss[xs == 0].mean(), beta[1]
    full = est(np.arange(len(s)))
    uniq = np.unique(g); rows_ = [np.where(g == u)[0] for u in uniq]; rng_ = np.random.default_rng(SEED); B = []
    for _ in range(n_boot):
        e_ = est(np.concatenate([rows_[j] for j in rng_.integers(0, len(uniq), len(uniq))]))
        if e_ is not None: B.append(e_)
    B = np.array(B)
    return {"n present": int(x.sum()), "n absent": int((1 - x).sum()),
            "MG share present": float(s[x == 1].mean()), "MG share absent": float(s[x == 0].mean()),
            "diff": full[0], "diff lo": np.percentile(B[:, 0], 2.5), "diff hi": np.percentile(B[:, 0], 97.5),
            "adj diff": full[1], "adj lo": np.percentile(B[:, 1], 2.5), "adj hi": np.percentile(B[:, 1], 97.5),
            "Mann-Whitney p": float(mannwhitneyu(s[x == 1], s[x == 0]).pvalue)}

rows = []
for hid, name, x, sign in HYP:
    for model_, s in SHARE.items():
        e_ = routing_effect(s, x)
        if e_ is None: print(f"{hid} {name}: fewer than 5 cases in a group - skipped"); continue
        rows.append({"hypothesis": hid, "finding": name, "expected": "more MG" if sign > 0 else "more US", "model": model_, **e_})
HYP_T = pd.DataFrame(rows)
m_ = HYP_T.model == "LS-MoE"
HYP_T.loc[m_, "Holm p"] = holm(HYP_T.loc[m_, "Mann-Whitney p"].values)
HYP_T["as expected"] = [(np.sign(r["adj diff"]) == (1 if r["expected"] == "more MG" else -1)) and
                        (r["adj lo"] > 0 or r["adj hi"] < 0) for _, r in HYP_T.iterrows()]
print("\n######## Router MG share by report finding (pre-specified H1-H3; differences in percentage points)")
show_h = HYP_T.copy()
for c in ("MG share present", "MG share absent"): show_h[c] = (100 * show_h[c]).round(1)
show_h["adjusted difference (95% CI)"] = [f"{100 * r['adj diff']:+.1f} ({100 * r['adj lo']:+.1f} to {100 * r['adj hi']:+.1f})" for _, r in HYP_T.iterrows()]
display(show_h[["hypothesis", "finding", "expected", "model", "n present", "n absent", "MG share present", "MG share absent",
                "adjusted difference (95% CI)", "Mann-Whitney p", "Holm p", "as expected"]])

# every finding (exploratory, shown in full)
ALL_F = [("Pre-specified", "MG calcifications", calc_any), ("Pre-specified", "US cyst", Ap["us_cyst"]),
         ("Pre-specified", "Dense breast (ACR C–D)", dense)]
ALL_F += [("Mammography findings", NICE.get(k, k), Ap[k]) for k in FKEYS if k.startswith("mg_")]
ALL_F += [("Ultrasound findings", NICE.get(k, k), Ap[k]) for k in FKEYS if k.startswith("us_")]
ALL_F += [("Other findings", NICE.get(k, k), Ap[k]) for k in FKEYS if not k.startswith(("mg_", "us_"))]
rows = []
for grp, name, x in ALL_F:
    for model_, s in SHARE.items():
        e_ = routing_effect(s, x)
        if e_ is not None: rows.append({"group": grp, "finding": name, "model": model_, **e_})
ROUTE_F = pd.DataFrame(rows); ROUTE_F.to_csv(OUT_DIR / "v9_routing_findings.csv", index=False)

def routing_forest(table, name, width, row_h=0.22):
    """Adjusted change in the router's MG share with 95 % CIs; LS-MoE in red, the model without report in grey."""
    rows_ = list(dict.fromkeys(zip(table.group, table.finding)))
    groups_order = list(dict.fromkeys(table.group))
    ypos, labels, heads, yy_ = {}, [], [], 0.0
    for gname in groups_order:
        if len(groups_order) > 1: heads.append((yy_, gname)); yy_ += 0.8
        for g_, f_ in rows_:
            if g_ != gname: continue
            n_ = table[(table.group == g_) & (table.finding == f_) & (table.model == "LS-MoE")]["n present"]
            ypos[(g_, f_)] = yy_; labels.append((yy_, f"{f_} (n={int(n_.iloc[0])})" if len(n_) else f_)); yy_ += 1.0
        yy_ += 0.3
    fig, ax = plt.subplots(figsize=(width, 0.9 + row_h * yy_))
    style = {"LS-MoE": dict(color="#d62728", mfc="#d62728", off=-0.17, z=3),
             "w/o report supervision": dict(color="#8c8c8c", mfc="white", off=0.17, z=2)}
    for model_, st in style.items():
        for _, r in table[table.model == model_].iterrows():
            y_ = ypos[(r.group, r.finding)] + st["off"]
            ax.plot([100 * r["adj lo"], 100 * r["adj hi"]], [y_, y_], color=st["color"], lw=1.1, zorder=st["z"])
            ax.plot(100 * r["adj diff"], y_, "o", ms=4.2, color=st["color"], mfc=st["mfc"], mew=1.0, zorder=st["z"] + 1)
    ax.axvline(0, color="k", lw=0.6, zorder=1)
    ax.set_yticks([p for p, _ in labels], [t for _, t in labels])
    ax.set_ylim(yy_ - 0.3 - 0.5, -0.6 if not heads else -0.5)
    for p, t in heads: ax.text(-0.01, p, t, transform=ax.get_yaxis_transform(), ha="right", va="center",
                               fontsize=7.5, style="italic", color="#444444")
    # symmetric x-axis so that zero sits in the middle and both directions have room
    xm = np.nanmax(np.abs(100 * table[["adj lo", "adj hi"]].to_numpy(float)))
    xm = 1.0 if not np.isfinite(xm) or xm == 0 else 1.1 * xm
    ax.set_xlim(-xm, xm)
    ax.set_xlabel("Change in the router's weight on MG (percentage points),\nadjusted for BI-RADS group, 95% CI")
    ax.tick_params(axis="y", length=0)
    for side in ("left", "top", "right"): ax.spines[side].set_visible(False)
    tr = ax.get_xaxis_transform()
    ax.text(-0.03 * xm, 1.01, "\u2190 more on US", transform=tr, ha="right", va="bottom", fontsize=7, color="#555555")
    ax.text(0.03 * xm, 1.01, "more on MG \u2192", transform=tr, ha="left", va="bottom", fontsize=7, color="#555555")
    from matplotlib.lines import Line2D as _L2
    ax.legend(handles=[_L2([0], [0], marker="o", color="#d62728", mfc="#d62728", lw=1.1, label="LS-MoE"),
                       _L2([0], [0], marker="o", color="#8c8c8c", mfc="white", lw=1.1, label="w/o report supervision")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0 + 0.22 / (0.9 + row_h * yy_) * 2.2), ncol=2, frameon=False,
              fontsize=7, handlelength=1.6, columnspacing=1.2, borderaxespad=0.0)
    plt.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.show()

with plt.rc_context({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7.5}):
    routing_forest(ROUTE_F[ROUTE_F.group == "Pre-specified"], "v9_fig_routing", width=3.5, row_h=0.34)
    routing_forest(ROUTE_F, "v9_fig_routing_all", width=7.0, row_h=0.21)

h_ = HYP_T[HYP_T.model == "LS-MoE"].set_index("hypothesis"); n_ = HYP_T[HYP_T.model != "LS-MoE"].set_index("hypothesis")
txt = lambda r: f"{100 * r['adj diff']:+.1f} percentage points (95% CI {100 * r['adj lo']:+.1f} to {100 * r['adj hi']:+.1f})"
print("\nfor the paper (MG share of the router, out-of-fold, adjusted for BI-RADS group):")
for hid in h_.index:
    print(f"  {hid} {h_.loc[hid, 'finding']}: LS-MoE {txt(h_.loc[hid])}, Holm p = {h_.loc[hid, 'Holm p']:.3g}, "
          f"as expected: {h_.loc[hid, 'as expected']}" + (f" | without report supervision {txt(n_.loc[hid])}" if hid in n_.index else ""))
print(f"  H1-H3 all as expected: {bool(h_['as expected'].all())}")


# ## What to send back
# 1. LLM findings table (`findings_extraction.csv`): prevalence of the findings and agreement of the LLM with the rules
# 2. The results tables (`v7_summary_p.csv`, `v7_comparisons_p.csv`, and the same two for `all`)
# 3. The confidence intervals (`v7_ci_p.csv`, `v7_ci_differences_p.csv`, the same two for `all`, and `v7_table_ci.tex`)
# 4. XAI outputs: findings predicted from the pixels, routing weights and the patch-deletion test
# 5. The figures `v7_fig_results` and `v7_fig_cases`, and `v7_table_main.tex`
# 6. **v9:** `v7_summary_p.csv` / `v7_ci_p.csv` again (they now include the two fixed-fusion rows), `v9_missing_modality.csv`,
#    `v9_routing_findings.csv`, the figures `v9_fig_routing` and `v9_fig_routing_all`, and the log (`v9.log`)


# ## 13) Reader study package (v11): 20 out-of-fold cases for a radiologist
# Cases are drawn at random from the out-of-fold predictions of the first outer split (the split whose models are saved),
# five per outcome of the model's decision. Every page shows the original images of one examination (mammograms with
# their polarity corrected, otherwise as stored) next to the explanation card of LS-MoE. With `READER_BLIND = True` the
# card hides the true outcome, the BI-RADS category and the report column, so the radiologist judges the images and the
# explanation only. Output in `outputs_mmldam_two_experts/reader_study/`:
#   reader_study_cases.pdf        -> send to the radiologist (instructions on page 1, one case per page)
#   reader_study_ratings.xlsx     -> send to the radiologist (one row per case)
#   reader_study_key.csv          -> keep; links every case number to the examination and its true outcome
# When the filled sheet comes back, save it as `reader_study/reader_study_ratings_filled.xlsx` and run this cell again.

# In[ ]:


from matplotlib.backends.backend_pdf import PdfPages
RUN_READER_STUDY = True
READER_N = {"TP": 5, "FP": 5, "TN": 5, "FN": 5}      # cases per outcome of the model's decision
READER_SEED = 2027
READER_BLIND = True
READER_MAX_MG, READER_MAX_US = 4, 8                    # original images shown per case
READER_DIR = OUT_DIR / "reader_study"; READER_DIR.mkdir(parents=True, exist_ok=True)
READER_Q = [("Q1 agree (yes/no)", "Do you agree with the model's decision for this case (biopsy recommended or not)? Answer yes or no."),
            ("Q2 findings (1-5)", "The findings listed on the card are visible in the images."),
            ("Q3 weights (1-5)", "The expert weights (how much the model relied on MG and on US) are reasonable for this case."),
            ("Q4 regions (1-5/NA)", "The highlighted regions show the finding that matters for the decision (NA if nothing is highlighted)."),
            ("Q5 helpful (1-5)", "The card helps me decide whether to trust or overrule the model."),
            ("Comments", "Anything else, e.g. what you would have expected the model to show.")]
LIKERT = "1 = strongly disagree, 2 = disagree, 3 = neutral, 4 = agree, 5 = strongly agree"

def _short_view(path, kind):
    n = Path(path).stem.upper()
    side = "R" if re.search(r"_R(_|$)", n) else "L" if re.search(r"_L(_|$)", n) else ""
    if kind == "mg":
        v = "CC" if "_CC" in n else "MLO" if "_MLO" in n else ""
        return " ".join(x for x in ("MG", side, v) if x)
    return " ".join(x for x in ("US", side) if x)

def _orig_mg(path, max_px=1400):
    a = load_gray(path)
    if (a > 0.85).mean() > (a < 0.15).mean():          # stored as a negative: same rule as the preprocessing
        a = 1.0 - a
    s = max(a.shape) / max_px
    return _resize(a, (int(a.shape[0] / s), int(a.shape[1] / s))) if s > 1 else a

def _orig_us(path, max_px=1000):
    im = Image.fromarray((np.clip(load_rgb(path), 0, 1) * 255).astype(np.uint8)); im.thumbnail((max_px, max_px))
    return np.asarray(im)

def draw_card(fig, cell, D, blind=True, fs=1.0, hr=(1.3, 1.0), code=None):
    """One explanation card (same content as the cards of section 12) in a gridspec cell of `fig`."""
    g = cell.subgridspec(2, 2, height_ratios=list(hr), width_ratios=[0.72, 1.28], hspace=0.16, wspace=0.06)
    for col, key in enumerate(("mg", "us")):
        ax = fig.add_subplot(g[0, col])
        if key in D["maps"]:
            f, hm = D["maps"][key]; _overlay(ax, (preprocess_mammogram if key == "mg" else preprocess_ultrasound)(f), hm)
            w = D["without"].get(key, np.nan)
            ttl = _short_view(f, key) + (f"\nrisk without {key.upper()}: {w:.2f}" if np.isfinite(w) else "")
            ax.set_title(ttl, fontsize=6.2 * fs, pad=2)
        else:
            ax.axis("off"); ax.text(0.5, 0.5, f"no {key.upper()}", ha="center", va="center", fontsize=6.5 * fs, transform=ax.transAxes)
    ax = fig.add_subplot(g[1, :]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    dec = "BI-RADS ≥ 4 (biopsy recommended)" if D["p"] >= D["thr"] else "BI-RADS ≤ 3 (no biopsy)"
    if blind:
        ax.text(0.0, 0.99, f"Model decision: {dec}", fontsize=7.2 * fs, weight="bold", va="top")
    else:
        ok = D["y"] == D["pred"]
        ax.text(0.0, 0.99, f"{CARD_NAMES[code]}  ·  BI-RADS {D['birads']}", fontsize=7.2 * fs, weight="bold",
                color="#1b7837" if ok else "#b2182b", va="top")
    X0, XW = 0.30, 0.42
    ax.text(0.0, 0.76, "P(BI-RADS ≥ 4)", fontsize=6.2 * fs, va="center")
    ax.add_patch(Rectangle((X0, 0.71), XW, 0.10, fc="#eeeeee", lw=0)); ax.add_patch(Rectangle((X0, 0.71), XW * D["p"], 0.10, fc="#c0392b", lw=0))
    ax.plot([X0 + XW * D["thr"]] * 2, [0.66, 0.86], color="k", lw=0.9)
    ax.text(X0 + XW + 0.02, 0.76, f"{D['p']:.2f}  (threshold {D['thr']:.2f})", fontsize=6.0 * fs, va="center")
    if D["gate"] is not None:
        gw = D["gate"] / max(D["gate"].sum(), 1e-9); x = X0
        ax.text(0.0, 0.55, "expert weights", fontsize=6.2 * fs, va="center")
        for w_, c_ in zip(gw, EXP_COLORS): ax.add_patch(Rectangle((x, 0.50), XW * w_, 0.10, fc=c_, lw=0)); x += XW * w_
        ax.text(X0 + XW + 0.02, 0.55, f"MG {gw[0]:.2f}  US {gw[1]:.2f}", fontsize=6.0 * fs, va="center")
    if D["attr"] is not None:
        ax.text(0.0, 0.34, "findings predicted from the images", fontsize=6.2 * fs, va="center")
        ax.text(0.62, 0.34, "probability", fontsize=6.0 * fs, va="center", color="#555555")
        if not blind: ax.text(0.80, 0.34, "in the report", fontsize=6.0 * fs, va="center", color="#555555")
        idx = [j for j in np.argsort(-D["attr"]) if FKEYS[j] not in EXCLUDE_FINDINGS][:3]
        for r_, j in enumerate(idx):
            y_ = 0.20 - r_ * 0.12
            ax.text(0.02, y_, NICE.get(FKEYS[j], FKEYS[j].replace("_", " ")), fontsize=6.0 * fs, va="center")
            ax.text(0.62, y_, f"{D['attr'][j]:.2f}", fontsize=6.0 * fs, va="center")
            if not blind:
                st, sc = _report_status(None if D["report"] is None else float(D["report"][j]))
                ax.text(0.80, y_, st, fontsize=6.0 * fs, va="center", color=sc)

def _card_legend(fig, x, y, fs=1.0):
    handles = [Patch(color=c_, label=n_) for c_, n_ in zip(EXP_COLORS, EXP_NAMES)] + \
              [Patch(color=plt.get_cmap("inferno")(0.75), label="region whose removal lowers the risk"),
               Line2D([0], [0], color="k", marker="|", ls="none", ms=7, label="decision threshold")]
    fig.legend(handles=handles, loc="lower left", ncol=2, frameon=False, fontsize=6.2 * fs, handlelength=1.0,
               bbox_to_anchor=(x, y), columnspacing=1.2)

READER_INTRO = [
    ("title", "Reader study: explanation cards of an AI model for BI-RADS assessment"),
    ("p", "Thank you for your help. The model reads the mammograms (MG) and the ultrasound images (US) of an examination and "
          "estimates the probability that the examination is rated BI-RADS 4 or 5, i.e. that a biopsy is recommended. It never "
          "sees the report. Each of the following pages shows one examination, with the original images on the left and the "
          "model's explanation card on the right. The cases were drawn at random from the test predictions; some decisions of the "
          "model are correct and some are wrong. The true BI-RADS category is not shown."),
    ("h", "What the card shows"),
    ("p", "1. Two images with a colour overlay. The model picks the mammographic view and the ultrasound frame that changed its "
          "risk the most. They are shown as the model sees them: cropped, mammograms turned so that the chest wall is on the "
          "left, contrast normalised. The coloured area marks where hiding the image content lowers the model's risk; brighter "
          "means a larger effect, and the yellow line encloses the strongest part. No overlay means that no area changed the "
          "risk noticeably. The heading gives the risk that the model would give without that modality."),
    ("p", "2. P(BI-RADS ≥ 4): the model's risk (red bar) and its decision threshold (black line). Above the threshold, the "
          "model recommends a biopsy."),
    ("p", "3. Expert weights: how much the risk relies on the mammography part (blue) and the ultrasound part (green) of the "
          "model. The two weights add up to 1."),
    ("p", "4. Findings predicted from the images: the three BI-RADS lexicon findings that the model considers most likely, "
          "with its probability from 0 to 1. They are predicted from the images, not read from a report."),
    ("h", "What we ask"),
    ("p", "Please look at the images first, then at the card, and fill in one row of the Excel file per case. Questions Q2 to Q5 "
          f"use the scale {LIKERT}. About 3 to 5 minutes per case."),
] + [("q", f"{q.split(' ')[0]}  {t}") for q, t in READER_Q if q != "Comments"]

def reader_intro_page(pdf, n_cases):
    import textwrap
    fig = plt.figure(figsize=(11.69, 8.27)); y = 0.95
    for kind, txt in READER_INTRO:
        if kind == "title":
            fig.text(0.06, y, txt, fontsize=15, weight="bold", va="top"); y -= 0.06; continue
        if kind == "h":
            y -= 0.012; fig.text(0.06, y, txt, fontsize=11.5, weight="bold", va="top"); y -= 0.04; continue
        lines = textwrap.wrap(txt.replace("following pages", f"following {n_cases} pages"), 150 if kind == "p" else 140)
        fig.text(0.06 if kind == "p" else 0.08, y, "\n".join(lines), fontsize=10, va="top", linespacing=1.35)
        y -= 0.026 * len(lines) + 0.014
    pdf.savefig(fig); plt.close(fig)

def reader_page(pdf, num, D, rec, png=None):
    fig = plt.figure(figsize=(11.69, 8.27))
    fig.text(0.03, 0.975, f"Case {num:02d}", fontsize=16, weight="bold", va="top")
    outer = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], left=0.03, right=0.985, top=0.90, bottom=0.03, wspace=0.07)
    fig.text(0.03, 0.925, "Original images (mammograms with polarity corrected, otherwise as stored)", fontsize=9.5, color="#444444", va="top")
    fig.text(0.618, 0.925, "Explanation card of the model", fontsize=9.5, color="#444444", va="top")
    mg = subsample(rec["mg_files"], READER_MAX_MG); us = subsample(rec["us_files"], READER_MAX_US)
    left = outer[0, 0].subgridspec(3, 4, height_ratios=[1.45, 1, 1], hspace=0.22, wspace=0.05)
    for j in range(4):
        ax = fig.add_subplot(left[0, j]); ax.axis("off")
        if j < len(mg): ax.imshow(_orig_mg(mg[j]), cmap="gray", vmin=0, vmax=1); ax.set_title(_short_view(mg[j], "mg"), fontsize=8.5, pad=2)
    for j in range(8):
        ax = fig.add_subplot(left[1 + j // 4, j % 4]); ax.axis("off")
        if j < len(us): ax.imshow(_orig_us(us[j])); ax.set_title(f"{_short_view(us[j], 'us')} ({j + 1})", fontsize=8.5, pad=2)
    if len(rec["us_files"]) > len(us):
        fig.text(0.03, 0.012, f"{len(us)} of {len(rec['us_files'])} ultrasound frames shown (evenly spaced).", fontsize=8, color="#666666")
    right = outer[0, 1].subgridspec(2, 1, height_ratios=[1.0, 0.17], hspace=0.02)
    draw_card(fig, right[0, 0], D, blind=READER_BLIND, fs=1.45, hr=(1.0, 1.05))
    _card_legend(fig, 0.615, 0.012, fs=1.4)
    pdf.savefig(fig)
    if png: fig.savefig(png, dpi=110)
    plt.close(fig)

def reader_summary(path=None):
    """Summary of the filled rating sheet, merged with the key (outcome of the model's decision)."""
    path = Path(path or READER_DIR / "reader_study_ratings_filled.xlsx")
    if not path.exists():
        print(f"no filled rating sheet yet ({path.name})"); return None
    R = pd.read_excel(path, sheet_name="Ratings"); K = pd.read_csv(READER_DIR / "reader_study_key.csv")
    R["case"] = R["Case"].astype(str).str.extract(r"(\d+)")[0].astype(int); M = R.merge(K, on="case")
    agree = M[READER_Q[0][0]].astype(str).str.strip().str.lower().str.startswith("y")
    correct = M.outcome.isin(["TP", "TN"])
    print(f"the radiologist agreed with {int(agree[correct].sum())}/{int(correct.sum())} correct decisions of the model "
          f"and with {int(agree[~correct].sum())}/{int((~correct).sum())} wrong ones")
    rows = []
    for q, _ in READER_Q[1:-1]:
        v = pd.to_numeric(M[q], errors="coerce")
        for grp, m in (("all", np.ones(len(M), bool)), ("correct decisions", correct.values), ("wrong decisions", ~correct.values)):
            vv = v[m].dropna()
            rows.append({"question": q, "cases": grp, "n rated": len(vv), "mean": vv.mean(), "SD": vv.std(ddof=1),
                         "share rated 4 or 5": (vv >= 4).mean() if len(vv) else np.nan})
    S = pd.DataFrame(rows); S.to_csv(READER_DIR / "reader_study_summary.csv", index=False); display(S.round(2))
    return S

if RUN_READER_STUDY:
    r_ = final_res("p"); dfp_ = COHORTS["p"][0]; rng_r = np.random.default_rng(READER_SEED)
    OUTCOME = {"TP": (1, 1), "FP": (0, 1), "TN": (0, 0), "FN": (1, 0)}
    picked = []
    for code, n_ in READER_N.items():
        yv, pv = OUTCOME[code]; pool = r_[(r_.y == yv) & (r_.pred == pv)].pid.astype(str).tolist()
        if len(pool) < n_: print(f"only {len(pool)} {CARD_NAMES[code].lower()}s available")
        picked += [(code, str(p)) for p in rng_r.choice(pool, min(n_, len(pool)), replace=False)]
    picked = [picked[j] for j in rng_r.permutation(len(picked))]          # mixed order, outcomes not in blocks
    key_rows = []
    with PdfPages(READER_DIR / "reader_study_cases.pdf") as pdf:
        reader_intro_page(pdf, len(picked))
        for num, (code, pid) in enumerate(picked, 1):
            i = int(np.where(dfp_.pid.values == pid)[0][0]); D = case_data("p", i); rec = recs_of("p")[i]
            reader_page(pdf, num, D, rec, png=(READER_DIR / "preview_case01.png") if num == 1 else None)
            gw = D["gate"] / max(D["gate"].sum(), 1e-9) if D["gate"] is not None else [np.nan, np.nan]
            key_rows.append({"case": num, "pid": pid, "outcome": code, "y (BI-RADS>=4)": D["y"], "BI-RADS": D["birads"],
                             "risk": round(D["p"], 3), "threshold": round(D["thr"], 3), "model decision": int(D["p"] >= D["thr"]),
                             "MG weight": round(float(gw[0]), 3), "US weight": round(float(gw[1]), 3),
                             "n MG": len(rec["mg_files"]), "n US": len(rec["us_files"])})
            print(f"case {num:02d}: {pid} ({code}) risk {D['p']:.2f}")
    KEY = pd.DataFrame(key_rows); KEY.to_csv(READER_DIR / "reader_study_key.csv", index=False)
    sheet = pd.DataFrame({"Case": [f"Case {k:02d}" for k in KEY.case]} | {q: "" for q, _ in READER_Q})
    with pd.ExcelWriter(READER_DIR / "reader_study_ratings.xlsx", engine="openpyxl") as xw:
        sheet.to_excel(xw, sheet_name="Ratings", index=False)
        pd.DataFrame([(q, t + ("" if q.startswith(("Q1", "Comments")) else f" ({LIKERT})")) for q, t in READER_Q],
                     columns=["Column", "Question"]).to_excel(xw, sheet_name="Questions", index=False)
        for col, w_ in zip("ABCDEFG", (10, 18, 18, 18, 20, 18, 60)): xw.sheets["Ratings"].column_dimensions[col].width = w_
        xw.sheets["Questions"].column_dimensions["A"].width = 22; xw.sheets["Questions"].column_dimensions["B"].width = 120
    print(f"\nreader study: {len(KEY)} cases ({KEY.outcome.value_counts().to_dict()}) -> {READER_DIR}")
    print("send reader_study_cases.pdf and reader_study_ratings.xlsx; keep reader_study_key.csv")
    reader_summary()


# ## 14) Does report supervision help other fusions too? (v11, reviewer comment)
# The same report supervision is applied to three fusion methods, each trained with and without it on the primary cohort:
# the mixture of experts (LS-MoE vs. LS-MoE without the report), the mask-aware mean (re-implemented Nouman & Haraguchi
# vs. the same fusion with report supervision) and concatenation. Only concatenation without the report is new here.
# The fixed fusions have no router, so their report supervision is distillation, alignment and findings (no routing target).
# Differences are paired, with 95 % CIs from the bootstrap over women of section 10b.

# In[ ]:


RUN_REPORT_EFFECT = True
if RUN_REPORT_EFFECT:
    RUNS["p"]["concat_norep"] = {}
    for rs in REPEATS_P:
        res_, folds_ = run_experiment(f"concat_norep_noBR6_s{rs}", IMG, IMG, df=df_primary, fusion="concat", outer_seed=rs)
        RUNS["p"]["concat_norep"][rs] = {"res": res_, "folds": folds_}
    SPEC["concat_norep"] = {"label": "Concatenation w/o report supervision"}
    FUSIONS = [("Mixture of experts (LS-MoE)", "ours_norep", "ours"), ("Mean (Nouman \\& Haraguchi)", "nouman", "ours_fixavg"),
               ("Concatenation", "concat_norep", "ours_fixcat")]
    D_ = delta_ci("p", [(w, wo, nm) for nm, wo, w in FUSIONS]).set_index("comparison")
    rows = []
    for nm, wo, w in FUSIONS:
        a_wo, a_w = _rep_mean(_reps("p", wo)[0])[0], _rep_mean(_reps("p", w)[0])[0]
        rows.append({"Fusion": nm, "without report": a_wo, "with report": a_w, "difference": D_.loc[nm, "ΔAUROC"],
                     "lo": D_.loc[nm, "ΔAUROC lo"], "hi": D_.loc[nm, "ΔAUROC hi"], "P(diff<=0)": D_.loc[nm, "P(ΔAUROC ≤ 0)"]})
    REP_EFF = pd.DataFrame(rows); REP_EFF.to_csv(OUT_DIR / "v11_report_effect.csv", index=False)
    print(f"\n######## AUROC with and without report supervision (BI-RADS 1-5, mean over {len(REPEATS_P)} repetitions)")
    display(REP_EFF.round(3))
    L_ = [r"\begin{table}[t]", r"\centering",
          r"\caption{Report supervision with three fusion methods (BI-RADS 1--5, AUROC, mean over %d repetitions). "
          r"The fixed fusions have no router and therefore no routing target. The difference is paired, with a 95\%% CI "
          r"from a bootstrap over women.}" % len(REPEATS_P), r"\label{tab:report_effect}",
          r"\begin{tabular}{lccc}", r"\toprule", r"Fusion & Without report & With report & Difference (95\% CI) \\", r"\midrule"]
    for _, r in REP_EFF.iterrows():
        L_.append(f"{r['Fusion']} & {r['without report']:.3f} & {r['with report']:.3f} & "
                  f"{r['difference']:.3f} ({r['lo']:.3f} to {r['hi']:.3f})" + r" \\")
    L_ += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "v11_table_report_effect.tex").write_text("\n".join(L_), encoding="utf-8"); print("\n".join(L_))


# ## 15) Sensitivity analysis (v11, reviewer comment)
# One hyperparameter of LS-MoE is changed at a time, to half and to twice its value (temperature 1 and 4, modality
# dropout 0.1 and 0.3); all others keep the values that were fixed before the experiments. Every setting is trained and
# tested with the full protocol on the primary cohort (same outer splits, folds, seeds and inner validation as LS-MoE),
# so each setting costs as much as one LS-MoE run per split. The default setting is the LS-MoE run of section 9.
# Splits are the outer loop, so a stopped run already has every setting on the first split; results are cached and an
# interrupted run resumes where it stopped.

# In[ ]:


RUN_SENSITIVITY = True
SENS_SPLITS = tuple(REPEATS_P)        # (REPEATS_P[0],) = one repetition only, about three times faster
SENS_GRID = [                         # key, name in the paper, lower value, higher value (default = current setting)
    ("kd_w",     r"Weight of $\mathcal{L}_{\mathrm{KD}}$",    0.5,  2.0),
    ("gate_w",   r"Weight of $\mathcal{L}_{\mathrm{route}}$", 0.25, 1.0),
    ("attr_w",   r"Weight of $\mathcal{L}_{\mathrm{find}}$",  0.15, 0.6),
    ("align_w",  r"Weight of $\mathcal{L}_{\mathrm{align}}$", 0.05, 0.2),
    ("kd_t",     r"Distillation temperature $T$",             1.0,  4.0),
    ("mod_drop", r"Modality dropout",                         0.1,  0.3),
]
SENS_DEFAULT = {"kd_w": KD_W, "gate_w": GATE_W, "attr_w": ATTR_W, "align_w": ALIGN_W, "kd_t": KD_T, "mod_drop": MOD_DROPOUT}

def sens_run(key, val, rs):
    """LS-MoE on the primary cohort with one hyperparameter changed (the default setting reuses the run of section 9)."""
    global MOD_DROPOUT, KD_T
    if np.isclose(val, SENS_DEFAULT[key]):
        return RUNS["p"]["ours"][rs]["res"]
    old = (MOD_DROPOUT, KD_T)
    w = {k: SENS_DEFAULT[k] for k in ("kd_w", "gate_w", "attr_w", "align_w")}
    if key in w: w[key] = val
    try:
        if key == "mod_drop": MOD_DROPOUT = val          # read by collate() and part of the run's hash
        if key == "kd_t": KD_T = val                     # read by run_cv() and compute_loss() and part of the hash
        res_, _ = run_experiment(f"sens_{key}_{val:g}_noBR6_s{rs}", IMG, IMG, w["kd_w"], w["align_w"], df=df_primary,
                                 fusion="moe_mgus", gate_w=w["gate_w"], outer_seed=rs, attr_w=w["attr_w"])
    finally:
        MOD_DROPOUT, KD_T = old
    return res_

if RUN_SENSITIVITY:
    SENS = {}
    print(f"sensitivity analysis: {2 * len(SENS_GRID) * len(SENS_SPLITS)} new runs of LS-MoE on splits {SENS_SPLITS}, "
          "each about as long as one LS-MoE run in section 9")
    t0 = time.time()
    for rs in SENS_SPLITS:
        for key, _, lo, hi in SENS_GRID:
            for v in (lo, hi):
                SENS[(key, v, rs)] = sens_run(key, v, rs)
    assert (MOD_DROPOUT, KD_T) == (SENS_DEFAULT["mod_drop"], SENS_DEFAULT["kd_t"]), "defaults were not restored"
    print(f"sensitivity analysis done in {(time.time() - t0) / 60:.1f} min")

    def _sens_auc(results):
        a = [roc_auc_score(r.y, r.p_cancer) for r in results]
        return float(np.mean(a)), (float(np.std(a, ddof=1)) if len(a) > 1 else 0.0)
    def _sens_ap(results):
        return float(np.mean([average_precision_score(r.y, r.p_cancer) for r in results]))
    d_res = [RUNS["p"]["ours"][rs]["res"] for rs in SENS_SPLITS]
    d_auc, d_sd = _sens_auc(d_res); nr_auc, _ = _sens_auc([RUNS["p"]["ours_norep"][rs]["res"] for rs in SENS_SPLITS])
    rows = []
    for key, name, lo, hi in SENS_GRID:
        (a_lo, s_lo), (a_hi, s_hi) = _sens_auc([SENS[(key, lo, rs)] for rs in SENS_SPLITS]), _sens_auc([SENS[(key, hi, rs)] for rs in SENS_SPLITS])
        rows.append({"key": key, "hyperparameter": name, "lower": lo, "default": SENS_DEFAULT[key], "higher": hi,
                     "AUROC lower": a_lo, "SD lower": s_lo, "AUROC default": d_auc, "SD default": d_sd, "AUROC higher": a_hi, "SD higher": s_hi,
                     "AUPRC lower": _sens_ap([SENS[(key, lo, rs)] for rs in SENS_SPLITS]), "AUPRC default": _sens_ap(d_res),
                     "AUPRC higher": _sens_ap([SENS[(key, hi, rs)] for rs in SENS_SPLITS])})
    SENS_T = pd.DataFrame(rows); SENS_T.to_csv(OUT_DIR / "v11_sensitivity.csv", index=False)
    print(f"\n######## Sensitivity analysis (BI-RADS 1-5, AUROC, mean ± SD over {len(SENS_SPLITS)} repetition(s))")
    display(pd.DataFrame({"values (lower / default / higher)": [f"{r['lower']:g} / {r['default']:g} / {r['higher']:g}" for _, r in SENS_T.iterrows()],
                          **{c: [f"{r['AUROC ' + c]:.3f} ± {r['SD ' + c]:.3f}" for _, r in SENS_T.iterrows()] for c in ("lower", "default", "higher")}},
                         index=SENS_T.key))
    L_ = [r"\begin{table}[t]", r"\centering",
          r"\caption{Sensitivity analysis on BI-RADS 1--5. One hyperparameter is changed at a time and all others keep their "
          r"default values. AUROC, mean over %d repetition%s of %d-fold cross-validation.}" % (len(SENS_SPLITS), "s" if len(SENS_SPLITS) > 1 else "", N_FOLDS),
          r"\label{tab:sensitivity}", r"\begin{tabular}{lcccc}", r"\toprule",
          r"Hyperparameter & Values & Lower & Default & Higher \\", r"\midrule"]
    for _, r in SENS_T.iterrows():
        L_.append(f"{r['hyperparameter']} & {r['lower']:g} / {r['default']:g} / {r['higher']:g} & "
                  f"{r['AUROC lower']:.3f} & {r['AUROC default']:.3f} & {r['AUROC higher']:.3f}" + r" \\")
    L_ += [r"\midrule", r"Without report supervision & -- & \multicolumn{3}{c}{%.3f} \\" % nr_auc,
           r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (OUT_DIR / "v11_table_sensitivity.tex").write_text("\n".join(L_), encoding="utf-8"); print("\n".join(L_))
    allv = SENS_T[["AUROC lower", "AUROC higher"]].to_numpy().ravel()
    print(f"\nfor the paper: across the {len(allv)} changed settings the AUROC ranged from {allv.min():.3f} to {allv.max():.3f} "
          f"(default {d_auc:.3f}); {int((allv > nr_auc).sum())} of {len(allv)} stayed above the model without report "
          f"supervision ({nr_auc:.3f}). Largest change from the default: {np.abs(allv - d_auc).max():.3f}.")


# ## What to send back (v11)
# 1. `reader_study/` : keep `reader_study_key.csv`; send `reader_study_cases.pdf` and `reader_study_ratings.xlsx` to the radiologist
# 2. `v11_report_effect.csv` and `v11_table_report_effect.tex`
# 3. `v11_sensitivity.csv` and `v11_table_sensitivity.tex`
# 4. the log (`v11.log`)

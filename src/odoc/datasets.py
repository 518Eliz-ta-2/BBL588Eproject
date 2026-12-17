"""Dataset loaders -> list[Sample]. Ground truth is returned in original image coordinates.

Drishti-GS1 (primary): official 50 train / 51 test split, soft maps from 4 experts, expert CDR values.
PAPILA (external validation): contours from 2 experts, clinical diagnosis. No official split -> all "test".

The loaders search folders by name, so the exact nesting of the extracted archives does not matter.
"""
from __future__ import annotations  # allows modern type-hint syntax

import re                       # regular expressions: find image names / numbers in text
import warnings                 # print a warning without stopping the program
from functools import partial   # "freeze" some arguments of a function (used for PAPILA GT loading)
from pathlib import Path        # file paths

import cv2                      # OpenCV: draw filled polygons
import numpy as np              # arrays

from .io_utils import imread_gray, imread_rgb   # safe image readers
from .types import Sample                       # one dataset image


# ----------------------------------------------------------------------------- Drishti-GS1
def _find_split_dir(root: Path, name: str) -> Path:
    """Find the 'Training' or 'Test' folder (the one that has an 'Images' subfolder)."""
    for d in sorted(root.rglob(name)):                   # search all subfolders with this name
        if d.is_dir() and (d / "Images").is_dir():       # the real split folder contains Images/
            return d
    raise FileNotFoundError(f"no folder {name!r} with an 'Images' subfolder under {root}")


def _drishti_labels(root: Path) -> dict[str, int]:
    """Labels from the spreadsheets shipped with Drishti-GS1.

    - Drishti-GS1_diagnosis.xlsx (official site): rows with 'drishtiGS_NNN' and 'Glaucomatous'/'Normal'
    - Notching___Image__level_decisions.xlsx: image number + column 'Normal/Glaucomal' with G / N
    Image-folder names (Images/glaucoma, Images/normal; Kaggle copy) are used as a fallback in load_drishti.
    """
    import openpyxl                                      # Excel reader (imported only when needed)
    labels: dict[str, int] = {}                          # image name -> 1 glaucoma / 0 normal
    for f in root.rglob("*.xlsx"):                       # every spreadsheet in the dataset folder
        wb = openpyxl.load_workbook(f, read_only=True, data_only=True)
        for ws in wb.worksheets:                         # every sheet
            gn_col = None                                # column index of 'Normal/Glaucomal' (2nd file format)
            for row in ws.iter_rows(values_only=True):   # every row as plain values
                cells = [str(c).strip() if c is not None else "" for c in row]   # cells as clean strings
                name = next((c for c in cells if re.fullmatch(r"drishtiGS_\d+", c, re.I)), None)   # e.g. 'drishtiGS_012'
                diag = next((c.lower() for c in cells if c.lower().startswith(("glaucom", "normal"))), None)  # diagnosis text
                if name and diag:                        # format 1: name + diagnosis in the same row
                    labels[name] = 1 if diag.startswith("glaucom") else 0
                    continue
                if gn_col is None:                       # format 2: first find the header column
                    gn_col = next((i for i, c in enumerate(cells) if "normal/glauc" in c.lower()), None)
                    continue
                if cells and re.fullmatch(r"\d+(\.0)?", cells[0]) and gn_col < len(cells) and cells[gn_col]:  # row = image number + G/N
                    labels.setdefault(f"drishtiGS_{int(float(cells[0])):03d}", 1 if cells[gn_col].upper().startswith("G") else 0)  # format 1 wins if both exist
    return labels


def _folder_label(image_path: Path) -> int | None:
    """Label from the folder name (Kaggle copy: Images/glaucoma/..., Images/normal/...)."""
    parent = image_path.parent.name.lower()
    return 1 if parent.startswith("glauc") else 0 if parent.startswith("normal") else None


def _load_drishti_gt(od_path: str, cup_path: str, thr: float):
    """Soft map (0..255 = fraction of experts) -> binary disc and cup masks at threshold `thr`."""
    od = imread_gray(od_path).astype(np.float32) / 255.0     # disc soft map as 0..1 (0.75 = 3 of 4 experts)
    cup = imread_gray(cup_path).astype(np.float32) / 255.0   # cup soft map as 0..1
    return od >= thr - 0.01, cup >= thr - 0.01     # tolerance: 2/4 experts is stored as 127 or 128


class _DrishtiGT:
    """Ground-truth loader (called like a function). `alternatives()` gives the same image's ground truth at the
    extra thresholds in data.drishti.gt_threshold_extra, used only for scoring (comparison with papers)."""

    def __init__(self, od_path: str, cup_path: str, thr: float, extra: tuple[float, ...] = (),
                 center_path: str | None = None):
        self.od_path, self.cup_path, self.thr, self.extra = od_path, cup_path, thr, extra   # remember the file paths + thresholds
        self.center_path = center_path                       # <name>_diskCenter.txt (may be missing)

    def __call__(self):
        return _load_drishti_gt(self.od_path, self.cup_path, self.thr)   # main GT (official 0.75)

    def disk_center(self) -> tuple[float, float] | None:
        """Experts' disk centre (x, y) from <name>_diskCenter.txt, used by the official boundary measure.
        The file stores 'row col' (checked on drishtiGS_001 against the GT centroid)."""
        if not self.center_path:                             # no centre file -> official measure skipped
            return None
        row, col = (float(v) for v in Path(self.center_path).read_text().split()[:2])   # first two numbers
        return col, row                                      # return as (x, y)

    def alternatives(self) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{'gt50': (disc, cup), ...}"""
        return {f"gt{round(t * 100)}": _load_drishti_gt(self.od_path, self.cup_path, t) for t in self.extra}  # e.g. 0.5 -> 'gt50'


def _str_or_none(p: Path | None) -> str | None:
    return str(p) if p is not None else None             # Path -> string, keep None


def load_drishti(root: Path, split: str, cfg: dict) -> list[Sample]:
    """All Drishti-GS1 images of a split ('train', 'test' or 'all') as Sample objects."""
    thr = float(cfg["data"]["drishti"]["gt_threshold"])  # main GT threshold (0.75 = official)
    extra = tuple(float(t) for t in cfg["data"]["drishti"].get("gt_threshold_extra") or () if float(t) != thr)  # extra thresholds for scoring only
    labels = _drishti_labels(root)                       # glaucoma / normal labels
    wanted = {"train": ["train"], "test": ["test"], "all": ["train", "test"]}[split]   # which official splits to load
    out: list[Sample] = []
    for sp in wanted:
        sdir = _find_split_dir(root, {"train": "Training", "test": "Test"}[sp])   # dataset folder names
        index = {p.name.lower(): p for p in sdir.rglob("*") if p.is_file()}       # every file, by lowercase name (fast lookup)
        images = sorted((sdir / "Images").rglob("*.png"), key=lambda p: p.stem)   # flat or glaucoma/normal subfolders
        for ip in images:                                # one fundus image
            name = ip.stem                               # e.g. 'drishtiGS_001'
            od = index.get(f"{name}_odsegsoftmap.png".lower())    # disc soft map
            cup = index.get(f"{name}_cupsegsoftmap.png".lower())  # cup soft map
            cdr_file = index.get(f"{name}_cdrvalues.txt".lower()) # the 4 experts' CDR values
            if od is None or cup is None:                # no GT -> cannot evaluate, skip
                warnings.warn(f"{name}: soft maps not found, skipped")
                continue
            vcdr, experts = None, None
            if cdr_file is not None:
                vals = [float(v) for v in re.findall(r"[-+]?\d*\.\d+|\d+", cdr_file.read_text())]   # all numbers in the file
                if vals:
                    vcdr, experts = float(np.mean(vals)), tuple(vals)   # reference vCDR = mean of experts
            label = labels.get(name, _folder_label(ip))  # spreadsheet label, else folder label
            if name in labels and _folder_label(ip) not in (None, labels[name]):   # both exist but differ
                warnings.warn(f"{name}: spreadsheet label and folder name disagree; using spreadsheet")
            out.append(Sample(id=name, dataset="drishti", split=sp, image_path=str(ip), label=label,
                              vcdr_expert=vcdr, vcdr_experts=experts,
                              gt_loader=_DrishtiGT(str(od), str(cup), thr, extra,
                                                   _str_or_none(index.get(f"{name}_diskCenter.txt".lower())))))
    return out


# ----------------------------------------------------------------------------- PAPILA
def _papila_labels(root: Path, suspect: str) -> dict[str, int | None]:
    """Diagnosis per image id (e.g. RET002OD): 0 healthy, 1 glaucoma, 2 suspect."""
    import openpyxl                                      # Excel reader
    labels: dict[str, int | None] = {}
    for f in root.rglob("*.xlsx"):                       # one spreadsheet per eye (OD = right, OS = left)
        eye = "OD" if "_od" in f.stem.lower() else "OS" if "_os" in f.stem.lower() else None
        if eye is None:                                  # not a clinical-data file
            continue
        ws = openpyxl.load_workbook(f, read_only=True, data_only=True).worksheets[0]
        id_col = diag_col = None                         # columns found from the header rows
        for row in ws.iter_rows(values_only=True):
            cells = [str(c).strip() if c is not None else "" for c in row]
            if id_col is None or diag_col is None:       # still in the header: in the PAPILA files 'Diagnosis'
                low = [c.lower() for c in cells]         # is in rows 1-2 and 'ID' only in row 3, so look for
                if "id" in low:                          # each word separately, in any header row
                    id_col = low.index("id")
                if "diagnosis" in low:
                    diag_col = low.index("diagnosis")
                continue
            digits = re.sub(r"\D", "", cells[id_col]) if id_col < len(cells) else ""   # patient number only
            if not digits or diag_col >= len(cells) or cells[diag_col] == "":          # empty row -> skip
                continue
            dg = int(float(cells[diag_col]))             # 0 / 1 / 2
            lab = {0: 0, 1: 1}.get(dg, {"positive": 1, "negative": 0, "exclude": None}[suspect])  # suspect (2) handled by config
            labels[f"RET{int(digits):03d}{eye}"] = lab   # e.g. 'RET002OD'
    if not labels:
        warnings.warn("PAPILA clinical spreadsheets not parsed -> labels unavailable")
    return labels


def _contour_mask(path: Path, shape) -> np.ndarray:
    """Expert contour (text file of x y points) -> filled binary mask."""
    pts = np.loadtxt(path, ndmin=2)[:, :2]               # read the points
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1) # fill the polygon
    return m.astype(bool)


def _load_papila_gt(image_path: str, files: dict, expert: str):
    """PAPILA disc + cup masks from expert 1, expert 2, their union or intersection."""
    shape = imread_rgb(image_path).shape                 # image size for the masks
    def combine(kind):
        m1 = _contour_mask(files[f"{kind}_exp1"], shape) # expert 1
        if expert == "exp1":
            return m1
        m2 = _contour_mask(files[f"{kind}_exp2"], shape) # expert 2
        return {"exp2": m2, "union": m1 | m2, "intersection": m1 & m2}[expert]
    return combine("disc"), combine("cup")


def load_papila(root: Path, split: str, cfg: dict) -> list[Sample]:
    """PAPILA images as Samples (external test set only, never used for tuning)."""
    if split == "train":                                 # we never tune on PAPILA
        warnings.warn("PAPILA is used only as external test data -> no train split")
        return []
    pc = cfg["data"]["papila"]
    img_dirs = [d for d in root.rglob("FundusImages") if d.is_dir()]
    if not img_dirs:
        raise FileNotFoundError(f"no 'FundusImages' folder under {root}")
    contours = {p.name.lower(): p for p in root.rglob("*.txt")}   # all contour files by name
    labels = _papila_labels(root, pc["suspect"])
    out = []
    for ip in sorted(img_dirs[0].glob("*.jpg")):
        name = ip.stem
        files = {f"{k}_exp{e}": contours.get(f"{name}_{k}_exp{e}.txt".lower())
                 for k in ("disc", "cup") for e in (1, 2)}      # 4 contour files per image
        if files["disc_exp1"] is None or files["cup_exp1"] is None:
            warnings.warn(f"{name}: contours not found, skipped")
            continue
        out.append(Sample(id=name, dataset="papila", split="test", image_path=str(ip), label=labels.get(name),
                          vcdr_expert=None, gt_loader=partial(_load_papila_gt, str(ip), files, pc["expert"])))
    return out


LOADERS = {"drishti": load_drishti, "papila": load_papila}   # dataset name -> loader function


def load_samples(dataset: str, root: Path, split: str, cfg: dict) -> list[Sample]:
    """Entry point used by all scripts: load one dataset split."""
    if dataset not in LOADERS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {list(LOADERS)}")
    sub = {"drishti": "Drishti-GS1_files", "papila": "PAPILA"}[dataset]   # expected subfolder name
    base = root / sub if (root / sub).exists() else root                 # use it if it exists
    return LOADERS[dataset](base, split, cfg)

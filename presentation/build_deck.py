"""Build the presentation from saved results.

    .\\.venv\\Scripts\\python.exe presentation\\build_deck.py

Every number on the slides is read from results/ (summary.json, per_image.csv, meta.json, ablation CSVs) or
from the saved configuration of the run (config.yaml). Images are produced by running our own code.
Hand-written text (names, method descriptions, literature facts with their reference) comes from
presentation/deck.yaml. Slides whose results do not exist yet are drawn as dashed "TO FILL" boxes and listed
at the end of the run.
Output: presentation/BBL588E_presentation.pptx (+ images in presentation/build/).
"""
from __future__ import annotations

# standard library: json files, maths, module path
import json
import math
import sys
from pathlib import Path

# image / table / config libraries
import cv2
import numpy as np
import pandas as pd
import yaml
from PIL import Image
# python-pptx: builds the PowerPoint file (shapes, tables, charts, text)
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.enum.dml import MSO_LINE_DASH_STYLE
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

# folders: presentation/ and the project root; make 'import odoc' work
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))

# our own pipeline code (used to re-create the step images)
from odoc.config import data_root, load_config  # noqa: E402
from odoc.datasets import load_samples  # noqa: E402
from odoc.pipeline import run_image  # noqa: E402
from odoc.viz import CUP_COLOR, DISC_COLOR, _draw, overlay  # noqa: E402

# hand-written slide text (names, literature, references) lives in deck.yaml
D = yaml.safe_load((HERE / "deck.yaml").read_text(encoding="utf-8"))
B = D.get("member_b") or {}
OUT = HERE / "BBL588E_presentation.pptx"
BUILD = HERE / "build"
BUILD.mkdir(exist_ok=True)
PENDING: list[str] = []          # what is still a placeholder, printed at the end and shown on the last slides


# ============================================================ references and citations
# reference list from deck.yaml; REF_NO gives each key its number [1], [2], ...
REFS = D["references"]
REF_NO = {r["key"]: i + 1 for i, r in enumerate(REFS)}


# cite('otsu') -> '[7]'; stops the build if a key is missing (no invented references)
def cite(*keys) -> str:
    missing = [k for k in keys if k not in REF_NO]
    if missing:
        raise SystemExit(f"unknown reference key(s) {missing} - add them to references in deck.yaml")
    return "[" + ", ".join(str(REF_NO[k]) for k in keys) + "]"


# 'text [joshi]' (hand-written in deck.yaml) -> 'text [18]'
def cite_text(t: str) -> str:
    import re
    return re.sub(r"\[([a-z0-9_]+)\]", lambda m: cite(m.group(1)), t)


# ============================================================ data (read only, nothing estimated)
# path relative to the project root / read a JSON file if it exists
def rpath(p) -> Path:
    return ROOT / p


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# load the saved results of the main run: summary, meta (hardware), per-image scores, exact config
MAIN = rpath(D["runs"]["main"])
S = read_json(MAIN / "summary.json")
if S is None:
    raise SystemExit(f"{MAIN}/summary.json not found: run scripts/run_pipeline.py first")
META = read_json(MAIN / "meta.json") or {}
PI = pd.read_csv(MAIN / "per_image.csv")
RUNCFG = yaml.safe_load((MAIN / "config.yaml").read_text(encoding="utf-8"))
TR = S["splits"]["train"]
TE = S["splits"].get("test")
SCR = {k: v for k, v in (S.get("screening") or {}).items() if isinstance(v, dict) and "threshold" in v}
PIT = PI[PI.split == "train"]
ORC = read_json(rpath(D["runs"]["oracle"]) / "summary.json") if D["runs"].get("oracle") else None
ORC_TR = ORC["splits"].get("train") if ORC else None
ABL_DIR = rpath(D["runs"]["ablations"])


# ablation tables (one CSV per design-choice group) and helpers to read single values
def abl(group: str) -> pd.DataFrame | None:
    p = ABL_DIR / f"drishti_train_{group}.csv"
    return pd.read_csv(p) if p.exists() else None


def abl_val(group, variant, col):
    df = abl(group)
    if df is None or variant not in set(df.variant):
        return None
    return float(df.loc[df.variant == variant, col].iloc[0])


# lowest per-image disc Dice of one ablation variant (worst image)
def abl_min(variant, col="disc_dice"):
    p = ABL_DIR / f"drishti_train_{variant}" / "per_image.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p)
    return float(d[d.split == "train"][col].min())


# paired comparison of two ablation variants: (images where a scores higher than b, number of images)
def abl_wins(a, b, col="disc_dice"):
    pa, pb = (ABL_DIR / f"drishti_train_{v}" / "per_image.csv" for v in (a, b))
    if not (pa.exists() and pb.exists()):
        return None
    da, db = pd.read_csv(pa), pd.read_csv(pb)
    m = da[da.split == "train"].merge(db[db.split == "train"], on="id", suffixes=("_a", "_b"))
    return int((m[f"{col}_a"] > m[f"{col}_b"]).sum()), len(m)


def se_fact(se_tab, chosen):
    """One honest sentence about the closing-size comparison (tie or clear best), read from the vessels table."""
    se = se_tab[se_tab.variant.str.startswith("se_disc")]
    lo, hi = float(se.disc_dice.min()), float(se.disc_dice.max())
    sizes = se.variant.str.replace("se_disc_", "")
    if hi - lo <= 0.005:
        return (f"Sizes {sizes.iloc[0]}–{sizes.iloc[-1]} compared on train: disc Dice {f3(lo)}–{f3(hi)}, a tie, so "
                f"{chosen:g} was kept")
    best = se.sort_values("disc_dice").iloc[-1]
    return (f"Sizes compared on train: best disc Dice with {best.variant.replace('se_disc_', '')} "
            f"({f3(best.disc_dice)}); larger elements blur the disc edge")


def abl_paired(variant, col, ref="enh_stretch", n_boot=2000):
    """Paired bootstrap of the per-image difference (variant - ref) on train: (mean, ci_low, ci_high).
    Same images in both runs, failures scored 0, seed 0 (as in metrics.bootstrap_ci)."""
    pa, pb = (ABL_DIR / f"drishti_train_{v}" / "per_image.csv" for v in (ref, variant))
    if not (pa.exists() and pb.exists()):
        return None
    a, b = pd.read_csv(pa), pd.read_csv(pb)
    m = a[a.split == "train"].merge(b[b.split == "train"], on="id", suffixes=("_a", "_b"))
    d = (m[col + "_b"].fillna(0) - m[col + "_a"].fillna(0)).to_numpy()
    rng = np.random.default_rng(0)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


# until member B marks the cup as final, slides call it 'placeholder cup'
CUP_FINAL = bool(B.get("cup_final"))
CUP_WORD = "cup" if CUP_FINAL else "placeholder cup"


# number formatting for the slides: 3 decimals / percent / short fraction
def f3(x):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3f}"


def pct(x):
    return f"{100 * x:.0f} %"


def frac_txt(x):
    return f"{x:g}"


# ============================================================ images made by running our own code
# load the dataset with the SAME config as the shown run (only the data folder is this computer's)
CFG = load_config(MAIN / "config.yaml")                      # exactly the settings of the shown run
_local_root = load_config()["data"].get("root")               # ... but this computer's data folder
if _local_root:
    CFG["data"]["root"] = _local_root
TRAIN = {s.id: s for s in load_samples("drishti", data_root(CFG), "train", CFG)}
TEST = load_samples("drishti", data_root(CFG), "test", CFG)    # only counted, never evaluated here


# convert any image (bool mask, float map) to 8-bit for saving as PNG
def u8(a):
    a = np.asarray(a)
    if a.dtype == bool:
        return (a * 255).astype(np.uint8)
    if a.dtype != np.uint8:
        a = a.astype(float)
        lo, hi = np.nanmin(a), np.nanmax(a)
        a = np.nan_to_num((a - lo) / (hi - lo + 1e-9), nan=0.0)      # NaN = outside the FOV -> black
        a = (np.clip(a, 0, 1) * 255).astype(np.uint8)
    return a


# save an image into presentation/build/ and return its path
def save(name: str, a) -> Path:
    p = BUILD / f"{name}.png"
    Image.fromarray(u8(a)).save(p)
    return p


# resize to a fixed width (keeps the aspect ratio)
def shrink(rgb, width=900):
    s = width / rgb.shape[1]
    return cv2.resize(rgb, (width, round(rgb.shape[0] * s)), interpolation=cv2.INTER_AREA)


def step_images() -> dict[str, Path]:
    """Run the saved configuration of the main run on the example image and save single step images."""
    ex = D["runs"]["example_image"]
    rgb = TRAIN[ex].load_image()
    res = run_image(rgb, CFG)
    dbg = res.disc.debug
    marked = np.ascontiguousarray(dbg["pre_work_rgb"]).copy()
    x0, y0, x1, y1 = res.disc.box
    cv2.rectangle(marked, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 3)
    final = np.ascontiguousarray(res.disc.roi_rgb).copy()
    _draw(final, res.disc.mask, DISC_COLOR, 2)
    _draw(final, res.cup.mask, CUP_COLOR, 2)
    disc_only = np.ascontiguousarray(res.disc.roi_rgb).copy()
    _draw(disc_only, res.disc.mask, DISC_COLOR, 2)
    imgs = {"original": shrink(rgb), "fov": dbg["pre_fov"], "enh_gray": dbg["pre_enh_gray"],
            "input": marked, "bright": dbg["loc_brightness_map"], "ncc": dbg["loc_ncc_map"],
            "combined": dbg["loc_score_map"], "roi": dbg["roi_rgb"],
            # vessel map (closed - raw) is faint: shown contrast-stretched (display only)
            "red_raw": dbg["roi_red_raw"], "red_vessels": dbg["roi_red_vessels"].astype(np.float32),
            "closing": dbg["roi_red_closed"],
            "green_raw": dbg["roi_green_raw"], "green_closed": dbg["roi_green_closed"],
            "region": dbg["otsu_region"], "otsu": dbg["otsu_binary"], "otsu_mask": dbg["otsu_mask"],
            "canny": dbg["canny_edges"], "edges": dbg["edge_points"], "disc_only": disc_only, "result": final}
    return {k: save(f"{ex}_{k}", a) for k, a in imgs.items()}


# experts' outlines on a training image / the raw image (for the background slides)
def gt_view(sid: str) -> Path:
    s = TRAIN[sid]
    gd, gc = s.load_gt()
    return save(f"{sid}_gt", overlay(s.load_image(), None, None, gd, gc))


def raw_view(sid: str) -> Path:
    return save(f"{sid}_raw", shrink(TRAIN[sid].load_image(), 700))


# dataset facts for the slides: counts, classes, typical size, image with the largest expert spread
def dataset_stats():
    tr = list(TRAIN.values())
    sizes = [Image.open(s.image_path).size for s in tr + TEST]
    spread = [(s.id, min(s.vcdr_experts), max(s.vcdr_experts)) for s in tr if s.vcdr_experts]
    wid = max(spread, key=lambda t: t[2] - t[1]) if spread else None
    return dict(n=len(tr) + len(TEST), ntr=len(tr), nte=len(TEST),
                g=sum(1 for s in tr if s.label == 1), nrm=sum(1 for s in tr if s.label == 0),
                w=int(np.median([s[0] for s in sizes])), h=int(np.median([s[1] for s in sizes])), widest=wid)


# colours and fonts used on every slide
# ============================================================ drawing helpers
NAVY = RGBColor(0x10, 0x2A, 0x3A); INK = RGBColor(0x1E, 0x2B, 0x33); MUTED = RGBColor(0x5F, 0x6B, 0x73)
AMBER = RGBColor(0xE0, 0x7A, 0x1F); TEAL = RGBColor(0x1F, 0x8A, 0x84); TINT = RGBColor(0xEE, 0xF3, 0xF5)
WHITE = RGBColor(0xFF, 0xFF, 0xFF); LIGHT = RGBColor(0xC9, 0xD6, 0xDE); DARKCARD = RGBColor(0x1C, 0x3D, 0x50)
TODO_FILL = RGBColor(0xFD, 0xF3, 0xE8); GRID = RGBColor(0xDD, 0xE3, 0xE6); BAR = RGBColor(0x9F, 0xB4, 0xC0)
HEAD, BODY = "Cambria", "Calibri"

# new 16:9 presentation with blank slides; N counts slides (for the footer)
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
N = 0


# add a slide (dark or white background) with optional speaker notes
def new(dark=False, notes=""):
    global N
    N += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid(); s.background.fill.fore_color.rgb = NAVY if dark else WHITE
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


# add a text box; `runs` can mix bold / coloured pieces in one paragraph
def text(slide, x, y, w, h, runs, size=16, color=INK, bold=False, font=BODY, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, name=None):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    for i, para in enumerate(runs if isinstance(runs, list) else [runs]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align; p.space_after = Pt(6)
        for seg, o in (para if isinstance(para, list) else [(para, {})]):
            r = p.add_run(); r.text = seg
            r.font.size = Pt(o.get("size", size)); r.font.name = o.get("font", font)
            r.font.bold = o.get("bold", bold); r.font.italic = o.get("italic", italic)
            r.font.color.rgb = o.get("color", color)
    return tb


# add a bulleted list
def bullets(slide, x, y, w, h, items, size=16, color=INK, after=8):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        for seg, o in (it if isinstance(it, list) else [(it, {})]):
            r = p.add_run(); r.text = seg
            r.font.size = Pt(size); r.font.name = BODY
            r.font.color.rgb = o.get("color", color); r.font.bold = o.get("bold", False)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", str(int(Inches(0.25)))); pPr.set("indent", str(-int(Inches(0.25))))
        pPr.append(pPr.makeelement(qn("a:buChar"), {"char": "•"}))
        p.space_after = Pt(after)
    return tb


# rounded rectangle used as a background 'card'
def card(slide, x, y, w, h, fill=TINT):
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.06
    s.fill.solid(); s.fill.fore_color.rgb = fill
    s.line.fill.background(); s.shadow.inherit = False
    return s


def todo(slide, x, y, w, h, who, what, source, size=14):
    """Dashed placeholder box: what goes here and which file fills it."""
    s = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    s.adjustments[0] = 0.05; s.name = "TO FILL"
    s.fill.solid(); s.fill.fore_color.rgb = TODO_FILL
    s.line.color.rgb = AMBER; s.line.width = Pt(1.5); s.line.dash_style = MSO_LINE_DASH_STYLE.DASH
    s.shadow.inherit = False
    text(slide, x + 0.3, y + 0.25, w - 0.6, h - 0.5,
         [[(f"TO FILL · {who}", {"bold": True, "color": AMBER, "size": size + 2})], what,
          [(source, {"italic": True, "color": MUTED, "size": size - 2})]], size=size)


# slide title (+ optional italic subtitle)
def title(slide, t, sub=None, dark=False):
    text(slide, 0.6, 0.45, 12.1, 0.8, t, size=34, bold=True, font=HEAD, color=WHITE if dark else NAVY,
         name="Title")
    if sub:
        text(slide, 0.6, 1.2, 12.1, 0.45, sub, size=16, color=LIGHT if dark else MUTED, italic=True)


# insert a picture / insert it as large as possible inside a box
def pic(slide, path, x, y, w=None, h=None, name=None):
    p = slide.shapes.add_picture(str(path), Inches(x), Inches(y),
                                 Inches(w) if w else None, Inches(h) if h else None)
    if name:
        p.name = name
    return p


def pic_fit(slide, path, x, y, w, h, name=None):
    """Largest picture with the image's aspect ratio inside the box, centred."""
    iw, ih = Image.open(path).size
    s = min(w / iw, h / ih)
    pw, ph = iw * s, ih * s
    return pic(slide, path, x + (w - pw) / 2, y + (h - ph) / 2, pw, ph, name)


def strip(slide, items, y, size, x0=0.6, gap=0.13, label_size=12):
    """Row of square images with a bold caption under each."""
    for i, (path, lb) in enumerate(items):
        x = x0 + i * (size + gap)
        pic_fit(slide, path, x, y, size, size, name=lb)
        text(slide, x, y + size + 0.1, size, 0.6, lb, size=label_size, bold=True)


# footer text + slide number
def footer(slide, dark=False):
    c = LIGHT if dark else MUTED
    text(slide, 0.6, 7.0, 9, 0.3, "BBL 588E  ·  Classical OD/OC segmentation and vCDR", size=10, color=c)
    text(slide, 11.9, 7.0, 0.8, 0.3, str(N), size=10, color=c, align=PP_ALIGN.RIGHT)


# big number with a label underneath (e.g. Dice 0.950)
def stat(slide, x, y, w, value, label, sub=None, color=NAVY, h=1.75):
    card(slide, x, y, w, h)
    text(slide, x + 0.25, y + 0.2, w - 0.5, 0.8, value, size=38, bold=True, font=HEAD, color=color)
    text(slide, x + 0.25, y + 1.0, w - 0.5, 0.35, label, size=14, bold=True)
    if sub:
        text(slide, x + 0.25, y + 1.33, w - 0.5, h - 1.4, sub, size=11, color=MUTED)


# native PowerPoint bar chart, one bar highlighted
def bar_chart(slide, cats, vals, highlight, x, y, w, h, series="Dice", horizontal=True):
    cd = CategoryChartData(); cd.categories = cats; cd.add_series(series, vals)
    kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart; ch.has_legend = False
    ch.font.size = Pt(12); ch.font.name = BODY; ch.font.color.rgb = INK
    plot = ch.plots[0]; plot.gap_width = 45; plot.has_data_labels = True
    dl = plot.data_labels; dl.number_format = "0.000"; dl.number_format_is_linked = False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END; dl.font.size = Pt(12); dl.font.color.rgb = INK
    ser = plot.series[0]; ser.format.fill.solid(); ser.format.fill.fore_color.rgb = BAR
    if highlight is not None:
        pt = ser.points[highlight]; pt.format.fill.solid(); pt.format.fill.fore_color.rgb = AMBER
    va = ch.value_axis
    va.minimum_scale = max(0.0, math.floor(min(vals) * 20) / 20 - 0.05); va.maximum_scale = 1.0
    va.has_major_gridlines = True; va.major_gridlines.format.line.color.rgb = GRID
    va.tick_labels.font.size = Pt(11); va.tick_labels.font.color.rgb = MUTED; va.format.line.fill.background()
    ch.category_axis.tick_labels.font.size = Pt(12); ch.category_axis.format.line.color.rgb = GRID
    return gf


# native PowerPoint table; first row is the header
def table(slide, rows, x, y, w, col_w=None, size=13, row_h=0.36, bold_first_col=True):
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                               Inches(row_h * len(rows))).table
    if col_w:
        for i, cw in enumerate(col_w):
            t.columns[i].width = Inches(cw)
    for r, row in enumerate(rows):
        for c, v in enumerate(row):
            cell = t.cell(r, c); cell.text = str(v) if v not in (None, "") else " "
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.fill.solid(); cell.fill.fore_color.rgb = NAVY if r == 0 else TINT
            for para in cell.text_frame.paragraphs:
                for run in para.runs:
                    run.font.size = Pt(size); run.font.name = BODY
                    run.font.bold = r == 0 or (c == 0 and bold_first_col)
                    run.font.color.rgb = WHITE if r == 0 else INK
    return t


def flow(slide, steps, y, h_head=0.95, h_body=2.4, x0=0.6, total_w=12.1, colors=None, head_size=15, body_size=13):
    """Row of step cards with arrows: steps = [(head, body), ...]."""
    n = len(steps); gap = 0.13
    w = (total_w - gap * (n - 1)) / n
    for i, (head, body) in enumerate(steps):
        x = x0 + i * (w + gap)
        card(slide, x, y, w, h_head, fill=(colors[i] if colors else NAVY))
        text(slide, x + 0.12, y + 0.07, w - 0.24, h_head - 0.14, head, size=head_size, bold=True, font=HEAD,
             color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
        card(slide, x, y + h_head + 0.15, w, h_body)
        text(slide, x + 0.12, y + h_head + 0.27, w - 0.24, h_body - 0.24, body, size=body_size)
        if i < n - 1:
            a = slide.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + w + 0.005), Inches(y + h_head / 2 - 0.1),
                                       Inches(0.12), Inches(0.2))
            a.fill.solid(); a.fill.fore_color.rgb = MUTED; a.line.fill.background()


# ============================================================ prepare
# ---- run our code once on the example image and read the main numbers used below
STEPS = step_images()
DS = dataset_stats()
disc_d, disc_i, disc_b = TR["disc_dice"], TR["disc_iou"], TR["disc_bloc24"]   # official 24-direction boundary
vce = TR["vcdr_vs_expert"]
P, L, RO, V, DC = RUNCFG["preprocess"], RUNCFG["localize"], RUNCFG["roi"], RUNCFG["vessels"], RUNCFG["disc"]
CU = RUNCFG.get("cup", {})                                    # cup settings of the shown run (member B)
CUP_CH = CU.get("channel", "green")                           # channel the final cup is searched in
ntr = TR["n"]
hits = int(round(TR["loc_hit"]["mean"] * ntr))
FINAL_DICE = disc_d["mean"]

# ================================================================================ TITLE + OUTLINE
# slide: title
s = new(dark=True, notes="~30 s. Introduce both members and who did which stages.")
title_img = MAIN / "overlays" / f"{D['runs']['example_image']}.png"   # run result on the step-by-step example image
pic(s, title_img if title_img.exists() else STEPS["result"], 8.0, 1.2, h=4.9, name="Fundus close-up")
text(s, 0.7, 1.5, 7.2, 1.9, D["title"], size=36, bold=True, font=HEAD, color=WHITE)
text(s, 0.7, 3.65, 7.2, 0.5, "No learning: thresholding, morphology, template matching, edges and ellipses",
     size=16, italic=True, color=LIGHT)
text(s, 0.7, 4.6, 7.2, 1.2, [[(D["members"]["a"], {"bold": True}),
                              ("  –  stages 1–4: preprocessing, localisation, vessel removal, disc", {})],
                             [(D["members"]["b"], {"bold": True}), ("  –  stages 5–6: cup, vCDR", {})]],
     size=15, color=WHITE)
text(s, 0.7, 5.9, 7.2, 0.4, f"{D['course']}  ·  {D['date']}", size=13, color=LIGHT)
for k in ("a", "b"):
    if D["members"][k].startswith("["):
        PENDING.append(f"Slide 1: member {k.upper()} name (deck.yaml: members.{k})")
if D["date"].startswith("["):
    PENDING.append("Slide 1: date (deck.yaml: date)")

# slide: outline
s = new(notes="~20 s. Road map of the talk.")
title(s, "Outline")
parts = [("1", "Introduction", "glaucoma, the optic nerve head, why vCDR, why it is hard, why this project"),
         ("2", "Data", "dataset choice and Drishti-GS1"),
         ("3", "Literature review", "the classical recipe, related methods, where our approach stands"),
         ("4", "Methodology", "pipeline, course topics, stages 1–4 in detail, stages 5–6, methods we compared"),
         ("5", "Evaluation and results", "metrics, disc results, design choices, vCDR, failures, test set"),
         ("6", "Comparison and conclusions", "literature comparison, computing resources, conclusions, code, future work")]
for i, (num, head, sub) in enumerate(parts):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 6.15, 1.65 + row * 1.7
    card(s, x, y, 5.95, 1.5)
    text(s, x + 0.3, y + 0.25, 0.8, 1.0, num, size=40, bold=True, font=HEAD, color=AMBER)
    text(s, x + 1.2, y + 0.28, 4.5, 0.45, head, size=20, bold=True, font=HEAD, color=NAVY)
    text(s, x + 1.2, y + 0.78, 4.5, 0.65, sub, size=13, color=MUTED)
footer(s)

# ================================================================================ 1 INTRODUCTION
nid, gid = D["runs"]["normal_example"], D["runs"]["glaucoma_example"]
# slide: background (glaucoma, optic disc / cup); real training images with expert outlines
s = new(notes="~1 min. Background. Prevalence numbers are from Tham et al. (reference list). The two images are "
              "real training images with the experts' outlines; the vCDR values are the mean of the 4 experts.")
title(s, "Background: glaucoma and the optic nerve head")
stat(s, 0.6, 1.6, 2.9, "64.3 M", "people with glaucoma", f"aged 40–80, estimate for 2013 {cite('tham')}", h=1.9)
stat(s, 0.6, 3.65, 2.9, "111.8 M", "projected for 2040", f"same study {cite('tham')}", color=AMBER, h=1.9)
bullets(s, 3.8, 1.65, 3.6, 4.9, [
    [("Glaucoma ", {"bold": True}), (f"is the leading cause of irreversible blindness worldwide {cite('tham')}", {})],
    [("It damages the optic nerve fibres; the nerve leaves the eye at the ", {}), ("optic disc", {"bold": True})],
    [("The pale central hollow of the disc is the ", {}), ("optic cup", {"bold": True}),
     ("; it widens as fibres are lost", {})],
    f"The cup-to-disc ratio is regarded as the most valuable structural sign for diagnosis {cite('almazroa_survey')}",
], size=15, after=8)
for i, (sid, kind) in enumerate([(nid, "Normal"), (gid, "Glaucoma")]):
    x = 7.75 + i * 2.5
    pic_fit(s, gt_view(sid), x, 1.65, 2.35, 2.35, name=f"{kind} eye")
    v = PIT.loc[PIT.id == sid, "vcdr_expert"]
    text(s, x, 4.1, 2.35, 0.9, [[(kind, {"bold": True})],
                               [(f"{sid}, expert vCDR {v.iloc[0]:.2f}" if len(v) else sid, {"size": 11, "color": MUTED})]],
         size=14)
text(s, 7.75, 5.2, 4.85, 1.2, "Green: the experts' disc (outer) and cup (inner) outlines on real Drishti-GS1 "
     "training images. The glaucoma eye has a larger cup relative to its disc.", size=12, color=MUTED, italic=True)
footer(s)

# slide: why measure the cup-to-disc ratio
s = new(notes="~1 min. Problem statement and importance.")
title(s, "Why measure the cup-to-disc ratio?")
bullets(s, 0.6, 1.6, 6.3, 4.6, [
    [("The ratio summarises the cup enlargement in one number; clinicians use the ", {}),
     ("vertical", {"bold": True}), (" ratio", {})],
    f"Segmenting disc and cup is what lets this ratio be computed automatically {cite('almazroa_survey')}",
    f"Manual outlining is subjective: public datasets collect outlines from several experts to capture the "
    f"variation between them {cite('sivaswamy2015', 'riga')}",
    "An automatic, explainable measurement can support screening",
    [("Our goal: segment disc and cup with ", {}), ("classical image processing only", {"bold": True}),
     (" and compute the vCDR", {})],
], size=17)
card(s, 7.4, 1.6, 5.3, 4.6)
pic(s, STEPS["result"], 7.75, 1.9, h=2.9, name="Disc and cup outline")
text(s, 10.8, 2.1, 1.8, 2.6, [[("cyan", {"bold": True, "color": TEAL}), (" = disc", {})],
                              [("yellow", {"bold": True, "color": AMBER}), (f" = {CUP_WORD}", {})]], size=14)
text(s, 7.75, 5.0, 4.7, 1.0, [[("vCDR = D", {"bold": True}), ("cup", {"bold": True, "size": 12}),
                               (" / D", {"bold": True}), ("disc", {"bold": True, "size": 12})],
                              "vertical diameters; a larger ratio means a more suspicious eye"],
     size=20, color=NAVY)
footer(s)

# slide: why is it hard (illumination, vessels, faint cup, expert disagreement)
ex = D["runs"]["example_image"]
s = new(notes="~1 min. All four images/numbers are from our own data. Challenges are those named in the survey.")
title(s, "Why is it hard to automate?", f"Difficulties named in the literature {cite('barkana')}, shown on our own images")
w4 = 2.9
items = [("Uneven illumination", f"Brightness and contrast change between and within images.", [raw_view(nid), raw_view(ex)]),
         ("Vessels cross the disc", "Dark vessels break the bright disc boundary (red channel of the disc region).",
          [STEPS["red_raw"]]),
         ("Low-contrast cup", "The cup edge is much fainter than the disc edge (green channel).", [STEPS["green_raw"]]),
         ("Experts disagree", "", [])]
for i, (head, desc, ims) in enumerate(items):
    x = 0.6 + i * (w4 + 0.167)
    card(s, x, 1.75, w4, 4.95)
    text(s, x + 0.2, 1.9, w4 - 0.4, 0.4, head, size=16, bold=True, font=HEAD, color=NAVY)
    if len(ims) == 2:
        pic_fit(s, ims[0], x + 0.2, 2.4, w4 - 0.4, 1.2); pic_fit(s, ims[1], x + 0.2, 3.65, w4 - 0.4, 1.2)
    elif ims:
        pic_fit(s, ims[0], x + 0.2, 2.45, w4 - 0.4, 2.3)
    if desc:
        text(s, x + 0.2, 4.95, w4 - 0.4, 1.6, desc, size=13)
wid = DS["widest"]
ie = TR.get("inter_expert_vcdr_mae")
x = 0.6 + 3 * (w4 + 0.167)
text(s, x + 0.2, 2.5, w4 - 0.4, 0.8, f3(ie), size=36, bold=True, font=HEAD, color=AMBER)
text(s, x + 0.2, 3.3, w4 - 0.4, 1.2, "mean vCDR difference between one expert and the others (train)", size=13)
if wid:
    text(s, x + 0.2, 4.5, w4 - 0.4, 1.9, f"Largest spread: {wid[0]}, expert vCDRs from {wid[1]:.2f} to {wid[2]:.2f}. "
         f"Each image has 4 expert values {cite('sivaswamy2015')}.", size=13)
footer(s)

# slide: why we chose this project
s = new(notes="~1 min. Why this topic. The speed number is our own measurement.")
title(s, "Why we chose this project")
why = [("Clinically important", f"Leading cause of irreversible blindness {cite('tham')}; the cup-to-disc ratio is a key "
                                f"structural sign {cite('almazroa_survey')}."),
       ("Measurable", f"Public data with several experts' outlines and ratios {cite('sivaswamy2015')}, so every result "
                      "can be scored objectively."),
       ("Fits the course", "Uses seven course topics: point operations, filters, morphology, edges, fitting, "
                           "segmentation, region description."),
       ("Transparent and light", f"No training data and every step can be inspected {cite('barkana')}; our pipeline "
                                 f"runs in {TR['time_s_mean']:.2f} s per image on a CPU.")]
for i, (head, body) in enumerate(why):
    col, row = i % 2, i // 2
    x, y = 0.6 + col * 6.15, 1.6 + row * 2.6
    card(s, x, y, 5.95, 2.35)
    text(s, x + 0.3, y + 0.25, 5.4, 0.5, head, size=20, bold=True, font=HEAD, color=NAVY)
    text(s, x + 0.3, y + 0.85, 5.35, 1.4, body, size=15)
footer(s)

# ================================================================================ 2 DATA
# slide: dataset choice table
s = new(notes="~1 min. Our proposal planned Chákṣu as the main set; we switched to Drishti-GS1 for the reasons in "
              "the table. The Kaggle mirror was checked against an independent copy (same ground-truth pixels).")
title(s, "Which dataset, and why Drishti-GS1?")
rows = [["Dataset", "Images", "Ground truth", "Our use", "Reason"],
        [f"Drishti-GS1 {cite('sivaswamy2015', 'sivaswamy2014')}", f"{DS['n']} ({DS['ntr']} train / {DS['nte']} test)",
         "4 experts: disc and cup maps, 4 CDR values per image", "Main dataset",
         "Official split; full images, so localisation is tested; per-expert CDR gives a human reference"],
        [f"Chákṣu {cite('chaksu')}", "1,345, three cameras", "Outlines from 5 ophthalmologists", "Not used",
         "Very large download; kept for future work"],
        [f"RIM-ONE DL {cite('rimone')}", "485", "Disc and cup segmentations", "Not used",
         "Images already cropped around the disc, so localisation cannot be tested"],
        [f"PAPILA {cite('papila')}", "488 (244 patients)", "Disc and cup outlines, clinical diagnosis",
         "Optional external check", "Only after the method is frozen on Drishti-GS1"]]
table(s, rows, 0.6, 1.65, 12.1, col_w=[2.2, 2.1, 2.9, 1.7, 3.2], size=13, row_h=0.8)
text(s, 0.6, 6.3, 12.1, 0.5, f"Official server unreachable: we used a Kaggle mirror {cite('kaggle')}; its ground "
     "truth was compared pixel by pixel with an independent copy for 10 test images (identical).",
     size=13, italic=True, color=MUTED)
footer(s)

# slide: Drishti-GS1 description (ground-truth rule read from the run config)
s = new(notes="~1 min. Challenges visible here: uneven lighting, vessels crossing the disc, blurred cup edge.")
title(s, "Dataset: Drishti-GS1", "Representative training images with the experts' disc and cup outlines (green)")
dsf = rpath(D["runs"]["dataset_figure"])
if dsf.exists():
    pic(s, dsf, 0.6, 1.8, w=8.4, name="Dataset examples")
else:
    todo(s, 0.6, 1.8, 8.4, 4.2, "both", "Dataset example figure", "run scripts\\make_figures.py")
    PENDING.append("Dataset figure (scripts/make_figures.py)")
card(s, 9.4, 1.8, 3.3, 4.3)
bullets(s, 9.65, 2.05, 2.9, 4.0, [
    f"{DS['n']} colour fundus images, about {DS['w']} × {DS['h']} px",
    f"Official split: {DS['ntr']} train ({DS['g']} glaucoma, {DS['nrm']} normal) / {DS['nte']} test",
    "4 experts drew disc and cup on every image",
    f"Ground truth = pixels marked by ≥ {round(4 * float(RUNCFG['data']['drishti']['gt_threshold']))} of 4 experts "
    f"(official definition {cite('sivaswamy2014')})",
    "Reference vCDR = mean of the 4 experts' values",
], size=14, after=7)
footer(s)

# ================================================================================ 3 LITERATURE REVIEW
# slide: the classical recipe from the surveys
s = new(notes="~1 min. Structure of classical methods as summarised in the two surveys in the reference list.")
title(s, "Literature: the classical recipe", f"Common structure of classical OD/OC methods {cite('barkana', 'almazroa_survey')}")
flow(s, [("1  Locate the disc", "Brightest region, template matching or vessel convergence; crop a region of interest"),
         ("2  Suppress vessels", "Morphological closing or inpainting so vessels do not break the boundary"),
         ("3  Threshold + clean", "Automatic threshold (e.g. Otsu), opening, hole filling, connected components"),
         ("4  Fit a shape", "Circle (Hough), ellipse or deformable model to get a smooth boundary")],
     1.75, h_body=1.6, colors=[NAVY, NAVY, NAVY, NAVY], head_size=17, body_size=14)
card(s, 0.6, 4.75, 12.1, 1.95, fill=NAVY)
text(s, 0.9, 4.92, 11.5, 0.4, f"Known pitfalls reported in the survey {cite('barkana')}", size=17, bold=True,
     font=HEAD, color=AMBER)
bullets(s, 0.9, 5.42, 11.5, 1.2, [
    "One global threshold fails when the illumination is uneven",
    "Strong vessel removal can also erase the disc boundary",
    "A bright atrophy zone around the disc (peripapillary atrophy) pulls the boundary outward",
], size=14, color=WHITE, after=4)
footer(s)

# slide: related classical methods (text from deck.yaml)
rw = D.get("related_work") or []
s = new(notes="~1.5 min. Descriptions are our own summary; the source column says where each comes from. Numbers "
              "of these papers are NOT compared with ours here because they use other data.")
title(s, "Related classical methods", "Method summaries in our own words; source of each summary in the notes")
rows = [["Work", "Method", "Same as ours", "Different"]]
for r in rw:
    rows.append([f"{REFS[REF_NO[r['ref']] - 1]['text'].split(',')[0].split(' ')[-1]} et al. {cite(r['ref'])}",
                 r["what"], r["same"], r["different"]])
table(s, rows, 0.6, 1.65, 12.1, col_w=[1.9, 4.3, 2.9, 3.0], size=12, row_h=0.6)
s.notes_slide.notes_text_frame.text += "\n" + "\n".join(f"{cite(r['ref'])}: {r['source']}" for r in rw)
footer(s)

# slide: where our approach stands (shared / added / future work)
hough_d = abl_val("disc", "disc_hough", "disc_dice")
lb_hit = abl_val("localize", "loc_brightest", "loc_hit")
s = new(notes="~1 min. What we share with the literature and what we add; numbers from our training-split runs.")
title(s, "Where our approach stands")
cols3 = [("Shared with the literature", NAVY, [
            f"Red channel for the disc {cite('barkana')}",
            f"Morphological closing against vessels {cite('septiarini', 'aquino')}",
            f"Otsu threshold + morphology {cite('otsu', 'septiarini')}",
            f"Ellipse or circle as the disc shape {cite('fitzgibbon', 'duda')}"]),
         ("What we add", AMBER, [
            "Brightness + multi-scale template localisation that also estimates the disc size"
            + (f" (brightness alone: {pct(lb_hit)} found)" if lb_hit is not None else ""),
            "Otsu only inside a circle of 2 × the estimated radius (uneven light)",
            "Canny edges filtered by direction + outlier-robust ellipse",
            (f"Cup searched in the {CUP_CH} channel, chosen on train (green is the usual choice {cite('barkana')})"
             if CUP_CH != "green" else "Separate vessel-closing sizes for disc and cup channels"),
            "Fixed train/test protocol, ablations, confidence intervals"]),
         ("Not covered (future work)", TEAL, [
            "Explicit handling of peripapillary atrophy",
            f"Cup from vessel bends {cite('joshi', 'almazroa_cup')}",
            "Deformable models (active contours, level sets)"])]
for i, (head, col, items) in enumerate(cols3):
    x = 0.6 + i * 4.1
    card(s, x, 1.6, 3.9, 0.7, fill=col)
    text(s, x + 0.25, 1.6, 3.4, 0.7, head, size=17, bold=True, font=HEAD, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    card(s, x, 2.45, 3.9, 4.25)
    bullets(s, x + 0.25, 2.65, 3.45, 3.9, items, size=14, after=8)
footer(s)

# ================================================================================ 4 METHODOLOGY
# slide: pipeline overview (7 stages, who owns which)
s = new(notes="~1.5 min. Model scheme. Nothing is trained; the two members meet at a fixed data structure "
              "(types.py), so the cup stage can be developed with the experts' disc.")
title(s, "Approach: a seven-stage classical pipeline")
st5 = B.get("stage5_short") or "threshold on green channel inside the disc (placeholder, in progress)"
if not B.get("stage5_short"):
    PENDING.append("Stage 5 one-line description (deck.yaml: member_b.stage5_short)")
flow(s, [("1  Preprocess", f"FOV mask, resize to {P['work_fov_diameter']} px FOV, contrast stretch, Gaussian smoothing"),
         ("2  Localise", "brightness map + multi-scale disc template (NCC) → centre, radius, ROI"),
         ("3  Vessels", "grayscale closing with a disk element sized from the disc radius"),
         ("4  Disc", "Otsu inside a 2r circle → opening, fill → Canny edges → robust ellipse fit"),
         ("5  Cup", st5), ("6  vCDR", "vertical extent of cup ÷ vertical extent of disc"),
         ("7  Evaluate", "Dice, IoU, boundary distance, vCDR error, Bland–Altman, ROC, time")],
     1.75, h_body=2.4, colors=[NAVY] * 4 + [AMBER] * 2 + [TEAL])
for i, (lab, col) in enumerate([("Member A (stages 1–4)", NAVY), ("Member B (stages 5–6)", AMBER),
                                ("Both (stage 7)", TEAL)]):
    x = 0.6 + i * 3.4
    d = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(5.78), Inches(0.22), Inches(0.22))
    d.fill.solid(); d.fill.fore_color.rgb = col; d.line.fill.background()
    text(s, x + 0.35, 5.72, 3.0, 0.35, lab, size=14)
text(s, 0.6, 6.3, 12.1, 0.5, f"Every parameter is chosen on the {DS['ntr']} training images only; the "
     f"{DS['nte']} test images are run once, at the end.", size=14, italic=True, color=MUTED)
footer(s)

# slide: course topics used, with the code file for each
s = new(notes="~40 s. Where each course topic appears in the code.")
title(s, "Course topics used in the pipeline")
rows = [["Course topic", "Where we use it", "Stage", "Code"],
        ["Point operations", "FOV thresholding, percentile contrast stretch (histogram equalisation compared)", "1", "preprocess.py"],
        ["Filters", "Gaussian smoothing, brightness map, template matching (normalised cross-correlation)", "1–2", "preprocess.py, localize.py"],
        ["Morphology", "Closing against vessels, opening, hole filling, connected components", "3–4", "vessels.py, disc.py"],
        ["Segmentation (thresholding)", f"Otsu threshold {cite('otsu')} inside the disc region", "4 (5)", "disc.py, cup.py"],
        ["Edge detection", f"Canny edges {cite('canny')} for the disc boundary", "4", "disc.py"],
        ["Fitting", f"Robust direct least-squares ellipse {cite('fitzgibbon')}; circular Hough {cite('duda')} compared", "4", "geometry.py, disc.py"],
        ["Region description", "Vertical extent of the masks → vCDR", "6", "measure.py"]]
table(s, rows, 0.6, 1.6, 12.1, col_w=[2.6, 6.0, 1.0, 2.5], size=13, row_h=0.6)
footer(s)

# ---- stage detail slides
# slide: stage 1 details (settings read from the run config)
s = new(notes="~1 min. Stage 1. Values are read from the configuration of the shown run.")
title(s, "Stage 1 · Preprocessing", f"{ex}: original → field-of-view mask → resized, stretched, smoothed gray")
strip(s, [(STEPS["original"], "Original image"), (STEPS["fov"], "FOV mask"),
          (STEPS["enh_gray"], "Enhanced gray (work scale)")], 1.75, 2.3, gap=0.25)
card(s, 8.2, 1.75, 4.5, 4.95)
text(s, 8.45, 1.95, 4.0, 0.4, "Settings", size=17, bold=True, font=HEAD, color=NAVY)
bullets(s, 8.45, 2.45, 4.05, 4.2, [
    f"FOV: red > {P['fov_threshold']}, largest component, holes filled"
    + (", convex hull" if P.get("fov_convex_hull") else "") + f", eroded {P['fov_erode_px']} px",
    f"Resize so the FOV is {P['work_fov_diameter']} px wide",
    f"Contrast: {P['enhance']} to percentiles {P['stretch_percentiles'][0]}–{P['stretch_percentiles'][1]} inside the FOV",
    f"Smoothing: {P['smooth']}, {P['smooth_ksize']} × {P['smooth_ksize']} px",
    "Channels kept: red and gray (disc, localisation), green (cup alternatives)",
], size=13, after=6)
card(s, 0.6, 4.75, 7.35, 1.45)
bullets(s, 0.85, 4.95, 6.9, 1.2, [
    "Same FOV width for every image → all later sizes can be fractions of it",
    "Convex hull keeps dark retina at the FOV edge inside the mask",
    f"Stretch inside the FOV only, so the black border does not affect contrast {cite('gonzalez')}",
], size=13, after=5)
footer(s)

# slide: stage 2 details
rmin, rmax = L["radius_frac"]
s = new(notes="~1 min. Stage 2. The radius of the best template is the disc size used by stages 3-4.")
title(s, "Stage 2 · Disc localisation", "Brightness cue + shape cue (template matching), combined")
strip(s, [(STEPS["bright"], "Brightness map"), (STEPS["ncc"], "Template NCC map"),
          (STEPS["combined"], "Combined score"), (STEPS["input"], "Chosen ROI")], 1.75, 1.75, gap=0.2)
card(s, 8.2, 1.75, 4.5, 4.95)
text(s, 8.45, 1.95, 4.0, 0.4, "Settings", size=17, bold=True, font=HEAD, color=NAVY)
bullets(s, 8.45, 2.45, 4.05, 4.2, [
    f"Brightness: Gaussian blur of the gray image (σ = {frac_txt(L['bright_sigma_frac'])} × mean radius)",
    f"Template: bright disk with soft edge, {L['n_scales']} radii from {frac_txt(rmin)} to {frac_txt(rmax)} × FOV width",
    f"Normalised cross-correlation at {frac_txt(L['match_downscale'])} × resolution",
    f"Score = NCC + {frac_txt(L['brightness_weight'])} × brightness; maximum = disc centre",
    f"ROI half side = {frac_txt(RO['half_size_factor'])} × radius of the best template",
], size=13, after=6)
card(s, 0.6, 4.4, 7.35, 1.6)
bullets(s, 0.85, 4.6, 6.9, 1.3, [
    "Brightness alone is fooled by bright artefacts and uneven lighting",
    "The template adds the disc's round shape and gives its size at the same time",
    f"Train: localisation hit {pct(TR['loc_hit']['mean'])} combined"
    + (f" vs {pct(lb_hit)} brightness only" if lb_hit is not None else ""),
], size=13, after=5)
footer(s)

# slide: stage 3 details (+ best closing size from the ablation CSV)
s = new(notes="~1 min. Stage 3. Closing = dilation then erosion; it fills dark structures thinner than the element.")
title(s, "Stage 3 · Vessel removal", "Grayscale closing with a disk-shaped structuring element, per channel")
strip(s, [(STEPS["red_raw"], "Red ROI"), (STEPS["red_vessels"], "Removed (closed − raw)"),
          (STEPS["closing"], "Red after closing"), (STEPS["green_raw"], "Green ROI"),
          (STEPS["green_closed"], "Green after closing")], 1.75, 1.35, gap=0.15)
card(s, 8.2, 1.75, 4.5, 4.95)
text(s, 8.45, 1.95, 4.0, 0.4, "Settings", size=17, bold=True, font=HEAD, color=NAVY)
bullets(s, 8.45, 2.45, 4.05, 4.2, [
    f"Disc channels (red, gray): diameter = {frac_txt(V['se_diameter_frac_disc'])} × disc diameter",
    (f"Final cup: closes its own raw {CUP_CH} channel, diameter = {frac_txt(CU['closing_frac'])} × disc diameter (stage 5)"
     if CU.get("closing_frac") is not None else
     f"Cup channel (green): diameter = {frac_txt(V['se_diameter_frac_cup'])} × disc diameter"),
    "Element size follows the estimated disc size, so it adapts to every image",
], size=13, after=6)
card(s, 0.6, 3.75, 7.35, 2.0)
se_tab = abl("vessels")
facts = [f"Closing is a standard way to reduce vessel interference {cite('barkana', 'septiarini')}",
         "Vessels are dark and thin, the disc is bright and wide, so closing removes vessels and keeps the disc"]
if se_tab is not None:
    facts.append(se_fact(se_tab, V["se_diameter_frac_disc"]))
bullets(s, 0.85, 3.95, 6.9, 2.7, facts, size=13, after=6)
footer(s)

# slide: stage 4 details
s = new(notes="~1.5 min. Stage 4. Plausibility check: if the refined ellipse is implausible, fall back to the "
              "ellipse of the Otsu contour; the fallback is recorded in the run's flags.")
title(s, "Stage 4 · Disc segmentation", "Otsu in a circle → clean-up → Canny edges → robust ellipse")
strip(s, [(STEPS["region"], "Otsu region (2r)"), (STEPS["otsu"], "Otsu"), (STEPS["otsu_mask"], "Open, fill, component"),
          (STEPS["canny"], "Canny edges"), (STEPS["edges"], "Edges kept"), (STEPS["disc_only"], "Ellipse (cyan)")],
      1.75, 1.85, gap=0.13)
card(s, 0.6, 4.35, 6.0, 2.35)
text(s, 0.85, 4.5, 5.5, 0.4, "Steps", size=16, bold=True, font=HEAD, color=NAVY)
bullets(s, 0.85, 4.92, 5.6, 1.75, [
    f"Otsu {cite('otsu')} on the red ROI, only inside {frac_txt(DC['otsu_region_frac'])} × radius",
    f"Opening ({frac_txt(DC['open_diameter_frac'])} × disc diameter), hole filling, component nearest the centre",
    f"Canny {cite('canny')}: high threshold = {DC['canny_high_percentile']}th percentile of gradient, low = {frac_txt(DC['canny_low_ratio'])} × high",
], size=12, after=4)
card(s, 6.75, 4.35, 5.95, 2.35)
text(s, 7.0, 4.5, 5.5, 0.4, "Ellipse fit", size=16, bold=True, font=HEAD, color=NAVY)
bullets(s, 7.0, 4.92, 5.5, 1.75, [
    f"Keep edges within {frac_txt(DC['band_frac'])} × radius of the Otsu boundary, getting darker outward",
    f"Direct least-squares ellipse {cite('fitzgibbon')}, started from the Otsu outline; outliers removed (median + 2.5 MAD)",
    f"Rejected if area differs > {frac_txt(DC['max_area_ratio'])}× from Otsu or axis ratio > {frac_txt(DC['max_axis_ratio'])}",
], size=12, after=4)
footer(s)

# slide: stages 1-4 on one image, step by step
s = new(notes=f"~1.5 min. Walk left to right. The yellow cup in the last image comes from the {CUP_WORD} method.")
lab = PIT.loc[PIT.id == ex, "label"]
lab_txt = {1: "glaucoma", 0: "normal"}.get(int(lab.iloc[0]), "") if len(lab) else ""
title(s, "Stages 1–4 on one training image", f"{ex} ({lab_txt}); intermediate outputs of the pipeline")
strip(s, [(STEPS["input"], "1  Input + found ROI"), (STEPS["combined"], "2  Template + brightness score"),
          (STEPS["roi"], "2  Cropped ROI"), (STEPS["closing"], "3  Vessels closed (red)"),
          (STEPS["otsu"], "4  Otsu in 2r circle"), (STEPS["edges"], "4  Canny edges kept"),
          (STEPS["result"], "4  Ellipse fit (cyan)")], 2.15, 1.62)
card(s, 0.6, 4.85, 12.1, 1.4)
bullets(s, 0.85, 5.05, 11.6, 1.2, [
    "Localisation: the template peak is the disc, even where the bright border or lighting would fool a brightness-only search",
    "Closing fills the dark vessels so Otsu sees one bright blob; the Otsu circle (2 × radius) keeps uneven background out",
    "Canny edges near the Otsu boundary that fall from bright to dark outward are fitted with an outlier-robust ellipse",
], size=14, after=4)
footer(s)

# slide: member B's cup method (dashed TO FILL box until deck.yaml has it)
s = new(notes="~1.5 min (member B). Cup method: channel, threshold / clustering, shape constraint, vCDR.")
title(s, "Stage 5–6: cup segmentation and vCDR")
mb = B.get("method_bullets") or []
mf = rpath(B["method_figure"]) if B.get("method_figure") else MAIN / "overlays" / f"{ex}.png"   # default: run result
if mb:
    has_fig = mf is not None and mf.exists()
    bullets(s, 0.6, 1.6, 6.5 if has_fig else 12.1, 5.0, mb, size=14 if has_fig else 17, after=6)
    if has_fig:
        card(s, 7.4, 1.6, 5.3, 5.0)
        pic_fit(s, mf, 7.6, 1.8, 4.9, 4.1, name="Cup method figure")
        text(s, 7.6, 5.95, 4.9, 0.6, f"{ex}: green = experts, cyan = our disc, yellow = our cup",
             size=12, italic=True, color=MUTED)
else:
    todo(s, 0.6, 1.6, 12.1, 5.0, "member B",
         "How the cup is found: channel used, vessel handling, threshold or k-means "
         f"{cite('ganeshbabu', 'issac')}, shape constraint, and how vCDR is measured. Add a step-by-step figure "
         "like the one for stages 1–4.", "deck.yaml: member_b.method_bullets and member_b.method_figure")
    PENDING.append("Stage 5–6 method slide (deck.yaml: member_b.method_bullets, method_figure)")
footer(s)


# ---- methods we compared (alternatives), from the ablation CSVs
# Dice difference vs the final setting -> 'tie' (|d| <= 0.005), 'worse' or 'better - recheck'
def verdict(dv):
    if dv is None:
        return ""
    if abs(dv) <= 0.005:
        return "tie"
    return "worse" if dv < 0 else "better – recheck"


# one table row per alternative: stage, name, Dice, difference, verdict
def alt_rows(spec):
    rows = []
    for stage, name, group, var, *override in spec:   # optional 5th item: verdict text that replaces the rule
        v = abl_val(group, var, "disc_dice")
        if v is None:
            continue
        dv = round(v - FINAL_DICE, 3)          # verdict uses the same rounded value that is shown
        rows.append([stage, name, f3(v), "±0.000" if dv == 0 else f"{dv:+.3f}",
                     override[0] if override else verdict(dv)])
    return rows


# slide: alternatives we compared (1/2)
hdr = ["Stage", "Alternative (one change from the final setting)", "Disc Dice", "Δ vs final", "Result"]
# stage 1 = global (preprocess.*): only its gray channel is used later, for localisation.
# "ROI" = contrast / smoothing recomputed inside the cropped disc region (roi.*), feeds stages 3-5.
CLAHE_P = abl_paired("enh_clahe", "disc_dice")
CLAHE_CUP = abl_paired("enh_clahe", "cup_dice")
clahe_sig = CLAHE_P is not None and CLAHE_P[1] > 0          # disc gain significant only if the CI excludes 0
clahe_dv = None if abl_val("enhance", "enh_clahe", "disc_dice") is None else \
    round(abl_val("enhance", "enh_clahe", "disc_dice") - FINAL_DICE, 3)
clahe_verdict = ("not sig." if (clahe_dv is not None and clahe_dv > 0.005 and not clahe_sig) else verdict(clahe_dv)) + " *"
spec_a = [("1", "Histogram equalisation (whole image)", "preprocess", "pre_equalize"),
          ("1", "CLAHE (whole image)", "preprocess", "pre_clahe"),
          ("1", "No contrast enhancement (whole image)", "preprocess", "pre_none"),
          ("ROI", "Histogram equalisation inside the disc crop", "enhance", "enh_equalize"),
          ("ROI", "CLAHE inside the disc crop", "enhance", "enh_clahe", *([clahe_verdict] if CLAHE_P else [])),
          ("ROI", "No contrast enhancement inside the crop", "enhance", "enh_none"),
          ("ROI", "Median instead of Gaussian inside the crop", "enhance", "smooth_median"),
          ("2", "Localise by brightness only", "localize", "loc_brightest"),
          ("2", "Localise by template only", "localize", "loc_template"),
          ("4", "Otsu on the whole ROI (no 2r circle)", "illumination", "baseline"),
          ("4", "Background subtraction instead of the circle", "illumination", "bg_subtract"),
          ("4", "Smaller Otsu circle (1.5r)", "illumination", "otsu_prior_1.5"),
          ("4", "Background subtraction + 2r circle", "illumination", "bg_subtract+prior_2.0")]
rows_a = alt_rows(spec_a)
s = new(notes="~1 min. 'tie' = difference of at most 0.005 Dice, well inside the 95 % confidence interval of the "
              "final setting; we then keep the simpler / already chosen option.")
title(s, "Other methods we compared (1/2)",
      f"Train split, disc Dice of the final setting {f3(FINAL_DICE)} (95 % CI {f3(disc_d['ci95_low'])}–{f3(disc_d['ci95_high'])}); tie = |Δ| ≤ 0.005")
if rows_a:
    table(s, [hdr] + rows_a, 0.6, 1.6, 12.1, col_w=[0.9, 6.6, 1.5, 1.5, 1.6], size=12, row_h=0.335)
    if CLAHE_P is not None and CLAHE_CUP is not None:
        text(s, 0.6, 6.45, 12.1, 0.4,
             f"* CLAHE in the crop, paired over the same images: disc {CLAHE_P[0]:+.3f} (95 % CI {CLAHE_P[1]:+.3f} to "
             f"{CLAHE_P[2]:+.3f}), cup Dice {CLAHE_CUP[0]:+.3f} (CI {CLAHE_CUP[1]:+.3f} to {CLAHE_CUP[2]:+.3f}, "
             f"{CUP_WORD}), so the stretch is kept.", size=11, italic=True, color=MUTED)
else:
    todo(s, 0.6, 1.75, 12.1, 4.9, "member A", "Alternatives table", "run scripts\\ablate.py --split train")
footer(s)

# slide: alternatives we compared (2/2) + closing-size bar chart
spec_b = [("4", "First hand-set edge values (band 0.3, Canny p90) †", "sensitivity_before_tuning", "final"),
          ("3", "No vessel removal", "disc", "disc_no_vessel_removal"),
          ("4", "Gray instead of red channel", "disc", "disc_channel_gray"),
          ("4", "Otsu mask only (no ellipse)", "disc", "disc_otsu_only"),
          ("4", "Ellipse fitted to the Otsu outline (no Canny)", "disc", "disc_contour_ellipse"),
          ("4", f"Circular Hough transform {cite('duda')}", "disc", "disc_hough")]
rows_b = alt_rows(spec_b)
s = new(notes="~1 min. Left: size of the closing element for the disc channels (fraction of disc diameter).")
title(s, "Other methods we compared (2/2)", "Train split; one change at a time")
if se_tab is not None:
    se = se_tab[se_tab.variant.str.startswith("se_disc")].copy()
    se["f"] = se.variant.str.replace("se_disc_", "").astype(float)
    se = se.sort_values("f")
    chosen = list(se.f).index(V["se_diameter_frac_disc"]) if V["se_diameter_frac_disc"] in list(se.f) else None
    text(s, 0.6, 1.7, 4.6, 0.4, "Stage 3: closing size (× disc diameter)", size=15, bold=True, color=NAVY)
    bar_chart(s, [f"{v:g}" for v in se.f], list(se.disc_dice.astype(float)), chosen, 0.6, 2.1, 4.6, 4.6,
              horizontal=False)
if rows_b:
    table(s, [["Stage", "Alternative", "Disc Dice", "Δ", "Result"]] + rows_b, 5.5, 1.75, 7.2,
          col_w=[0.8, 3.5, 1.1, 0.9, 0.9], size=13, row_h=0.5)
    vr = abl_val("disc", "disc_no_vessel_removal", "cup_dice")
    if vr is not None:
        text(s, 5.5, 5.35, 7.2, 1.3, [
            f"Without vessel removal: disc tie; {CUP_WORD} Dice "
            f"{f3(abl_val('disc', 'disc_canny_ellipse', 'cup_dice'))} → {f3(vr)} (the cup stage closes its own channel).",
            "† Band and Canny threshold were then chosen on train: sensitivity check + 3 × 3 grid, centre of a "
            "plateau taken (results/ablations/drishti_train_edge_grid.csv)."],
             size=12, italic=True, color=MUTED)
footer(s)

# ================================================================================ 5 EVALUATION + RESULTS
# slide: metrics and fairness rules
s = new(notes="~1 min. Metrics and evaluation protocol.")
title(s, "How we measure success")
cols = [("Segmentation", ["Dice and IoU (overlap with ground truth)", "Boundary distance in pixels (official: 24 directions)",
                          "Localisation hit: found centre inside the expert disc"]),
        ("vCDR", ["Mean absolute error vs. mean expert vCDR", "Pearson correlation",
                  f"Bland–Altman bias and limits of agreement {cite('bland')}", "Human reference: one expert vs. the others"]),
        ("Screening and cost", ["ROC / AUC of vCDR for glaucoma",
                                f"Threshold T picked on train (Youden {cite('youden')}), reused unchanged on test",
                                "Seconds per image, CPU only"])]
for i, (h, its) in enumerate(cols):
    x = 0.6 + i * 4.1
    card(s, x, 1.65, 3.9, 3.2)
    text(s, x + 0.3, 1.85, 3.3, 0.45, h, size=20, bold=True, font=HEAD, color=NAVY)
    bullets(s, x + 0.3, 2.45, 3.35, 2.3, its, size=14, after=6)
card(s, 0.6, 5.15, 12.1, 1.1, fill=NAVY)
text(s, 0.9, 5.3, 11.5, 0.85, [[("Fairness rules:  ", {"bold": True, "color": AMBER}),
                               ("failed images count as Dice 0 (never dropped) · 95 % bootstrap confidence "
                                "intervals · test split used once · every number comes from a saved run", {})]],
     size=15, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
footer(s)

# slide: disc results on the training split
nfail = TR["n_failed"]
low = PIT.sort_values("disc_dice").head(2)
s = new(notes="~1 min. Training split only. Test numbers appear on the test-set slide after the single test run.")
title(s, f"Disc results: training split ({ntr} images)", f"Final setting; {D['runs']['main']}/summary.json")
stat(s, 0.6, 1.8, 2.85, pct(TR["loc_hit"]["mean"]), "Disc found", f"{hits} / {ntr} localisation hits")
stat(s, 3.6, 1.8, 2.85, f3(disc_d["mean"]), "Disc Dice", f"95 % CI {f3(disc_d['ci95_low'])} – {f3(disc_d['ci95_high'])}")
stat(s, 6.6, 1.8, 2.85, f3(disc_i["mean"]), "Disc IoU", f"95 % CI {f3(disc_i['ci95_low'])} – {f3(disc_i['ci95_high'])}")
stat(s, 9.6, 1.8, 3.1, f"{disc_b['mean']:.1f} px", "Boundary distance", f"official, 24 directions; median {disc_b['median']:.1f} px")
card(s, 0.6, 3.85, 6.0, 2.85)
text(s, 0.85, 4.05, 5.5, 0.4, "What the numbers say", size=18, bold=True, font=HEAD, color=NAVY)
bullets(s, 0.85, 4.55, 5.55, 2.1, [
    f"Median Dice {f3(disc_d['median'])}; " + ("no image failed" if nfail == 0 else f"{nfail} images failed (scored 0)"),
    f"Lowest two images: Dice {f3(low.disc_dice.iloc[0])} and {f3(low.disc_dice.iloc[1])} (see failure analysis)",
    f"Mean localisation error {TR['loc_err_px']['mean']:.1f} px from the expert disc centre",
], size=14, after=6)
card(s, 6.8, 3.85, 5.9, 2.85)
text(s, 7.05, 4.05, 5.4, 0.4, "Speed", size=18, bold=True, font=HEAD, color=NAVY)
text(s, 7.05, 4.55, 5.4, 0.9, f"{TR['time_s_mean']:.2f} s", size=40, bold=True, font=HEAD, color=AMBER)
wall = META.get("wall_time_s")
text(s, 7.05, 5.45, 5.4, 1.1, "per image, whole pipeline, CPU only, no GPU."
     + (f" All {META.get('n_images')} images took {wall:.0f} s." if wall else ""), size=14)
footer(s)

# slide: which design choices matter (bar chart)
rows = [("Equalisation inside the disc crop", "enhance", "enh_equalize"),
        ("Localise by brightness only", "localize", "loc_brightest"),
        ("Gray instead of red channel", "disc", "disc_channel_gray"),
        ("Hough circle instead of ellipse", "disc", "disc_hough"),
        ("Otsu on whole ROI (no 2r circle)", "illumination", "baseline"),
        ("Ellipse from Otsu contour only", "disc", "disc_contour_ellipse"),
        ("Otsu only, no ellipse", "disc", "disc_otsu_only"),
        ("No vessel removal", "disc", "disc_no_vessel_removal"),
        ("Final: Canny + ellipse", "disc", "disc_canny_ellipse")]
cats, vals = [], []
for lb, g, v in rows:
    x = abl_val(g, v, "disc_dice")
    if x is not None:
        cats.append(lb); vals.append(x)
if cats and cats[-1].startswith("Final"):           # lowest bar at the bottom, final setting always on top
    order = sorted(range(len(cats) - 1), key=lambda i: vals[i]) + [len(cats) - 1]
    cats, vals = [cats[i] for i in order], [vals[i] for i in order]
s = new(notes="~1.5 min. Design-choice comparison, one change at a time, train split only.")
title(s, "Which design choices matter? (disc Dice, train)",
      "One change at a time from the final setting; results/ablations/drishti_train_*.csv")
if vals:
    bar_chart(s, cats, vals, len(vals) - 1 if cats[-1].startswith("Final") else None, 0.6, 1.75, 8.2, 5.0)
    facts = []
    if lb_hit is not None:
        facts.append([("Template matching ", {"bold": True}),
                      (f"fixes the {pct(1 - lb_hit)} of images where the brightest spot is not the disc", {})])
    b_min, p_min = abl_min("baseline"), abl_min("otsu_prior_2.0")
    if b_min is not None and p_min is not None:
        facts.append([("Otsu inside 2r circle ", {"bold": True}),
                      (f"raised the worst image from {f3(b_min)} to {f3(p_min)}", {})])
    otsu_d, wins = abl_val("disc", "disc_otsu_only", "disc_dice"), abl_wins("disc_canny_ellipse", "disc_otsu_only")
    if otsu_d is not None and hough_d is not None and wins:
        facts.append([("Canny + ellipse ", {"bold": True}),
                      (f"beats Otsu alone ({f3(otsu_d)}; better on {wins[0]} / {wins[1]} images) "
                       f"and the Hough circle ({f3(hough_d)})", {})])
    facts.append([("Equalisation ", {"bold": True}), ("boosts the background and breaks Otsu", {})])
    cv_with, cv_without = abl_val("disc", "disc_canny_ellipse", "cup_dice"), abl_val("disc", "disc_no_vessel_removal", "cup_dice")
    dv_without = abl_val("disc", "disc_no_vessel_removal", "disc_dice")
    if cv_with is not None and cv_without is not None and dv_without is not None:
        if abs(cv_with - cv_without) <= 0.005 and abs(FINAL_DICE - dv_without) <= 0.005:
            facts.append([("Vessel removal (stage 3) ", {"bold": True}),
                          (f"changes very little: disc {f3(FINAL_DICE)} vs {f3(dv_without)}, "
                           f"cup {f3(cv_with)} vs {f3(cv_without)} without it", {})])
        else:
            facts.append([("Vessel removal ", {"bold": True}),
                          (f"disc Dice {f3(FINAL_DICE)} with, {f3(dv_without)} without; "
                           f"cup Dice {f3(cv_with)} with, {f3(cv_without)} without", {})])
    card(s, 9.1, 1.75, 3.6, 5.0)
    bullets(s, 9.35, 2.0, 3.15, 4.6, facts, size=13, after=6)
else:
    todo(s, 0.6, 1.75, 12.1, 5.0, "member A", "Design-choice comparison", "run scripts\\ablate.py --split train")
    PENDING.append("Disc design-choice slide (scripts/ablate.py)")
footer(s)

# slide: cup design choices (member B)
cup_abl = abl("cup")
s = new(notes="~1.5 min (member B). Cup design choices, train split only.")
title(s, "Which design choices matter for the cup? (train)",
      "One change at a time; results/ablations/drishti_train_cup.csv")
if cup_abl is not None and len(cup_abl):
    cups = cup_abl.sort_values("cup_dice")
    hl = B.get("cup_ablation_highlight")
    idx = list(cups.variant).index(hl) if hl in set(cups.variant) else None
    bar_chart(s, list(cups.variant), list(cups.cup_dice.astype(float)), idx, 0.6, 1.75, 8.2, 5.0, "Cup Dice")
    card(s, 9.1, 1.75, 3.6, 5.0)
    if B.get("cup_findings"):
        bullets(s, 9.35, 2.0, 3.15, 4.6, B["cup_findings"], size=13, after=6)
    else:
        text(s, 9.35, 2.0, 3.15, 4.6, [[("TO FILL · member B", {"bold": True, "color": AMBER})],
                                       "What each choice does (deck.yaml: member_b.cup_findings)"], size=13)
        PENDING.append("Cup design-choice explanations (deck.yaml: member_b.cup_findings)")
else:
    todo(s, 0.6, 1.75, 12.1, 5.0, "member B",
         "Cup Dice for each cup design choice (e.g. Otsu vs. k-means, k = 2 vs. 3, with / without ellipse, "
         "vessel closing size). The chart is drawn automatically from the CSV.",
         "add a \"cup\" group to scripts\\ablate.py and run it with --split train")
    PENDING.append("Cup design-choice slide (scripts/ablate.py --group cup)")
footer(s)

# slide: vCDR agreement + perfect-disc (oracle) test
s = new(notes="~1 min. Screening ROC is on the screening slide.")
title(s, "vCDR: agreement with the experts" if CUP_FINAL else "vCDR: the cup stage is now the bottleneck",
      f"{'Final' if CUP_FINAL else 'Placeholder'} cup method; train split")
agr = MAIN / "plots" / "vcdr_agreement_train.png"
if agr.exists():
    pic(s, agr, 0.6, 1.8, w=7.6, name="vCDR agreement")
text(s, 0.6, 5.0, 7.6, 0.6, f"Left: predicted vs. expert vCDR.  Right: Bland–Altman {cite('bland')} (bias "
     f"{vce['bias']:.3f}, limits {vce['loa_low']:.3f} to {vce['loa_high']:.3f}).".replace("-", "−"), size=12, color=MUTED)
stat(s, 8.6, 1.8, 2.0, f3(vce["mae"]), "vCDR MAE", f"CI {f3(vce['mae_ci95_low'])} – {f3(vce['mae_ci95_high'])}",
     color=AMBER)
stat(s, 10.75, 1.8, 1.95, f3(TR.get("inter_expert_vcdr_mae")), "Expert vs. expert", "human reference")
card(s, 8.6, 3.75, 4.1, 2.95)
text(s, 8.85, 3.92, 3.7, 0.4, "Perfect-disc test", size=17, bold=True, font=HEAD, color=NAVY)
if ORC_TR:
    text(s, 8.85, 4.35, 3.7, 0.6, "Same cup method fed the experts' disc:", size=13, color=MUTED)
    table(s, [["", "our disc", "expert disc"],
              ["Cup Dice", f3(TR["cup_dice"]["mean"]), f3(ORC_TR["cup_dice"]["mean"])],
              ["vCDR MAE", f3(vce["mae"]), f3(ORC_TR["vcdr_vs_expert"]["mae"])]], 8.85, 4.8, 3.6)
    if abs(vce["mae"] - ORC_TR["vcdr_vs_expert"]["mae"]) < 0.01:
        text(s, 8.85, 5.95, 3.7, 0.7, "→ the vCDR error comes from the cup, not from our disc", size=13,
             bold=True, color=NAVY)
else:
    text(s, 8.85, 4.35, 3.7, 1.5, "TO FILL: run with --set pipeline.disc_source=gt", size=13, color=AMBER)
    PENDING.append("Perfect-disc (oracle) run for the vCDR slide")
g = PIT.groupby("label")[["vcdr_pred", "vcdr_expert"]].mean()
if 1 in g.index:
    text(s, 0.6, 5.55, 7.6, 1.2, [[("Glaucoma eyes: ", {"bold": True}),
                                   (f"predicted {g.loc[1, 'vcdr_pred']:.2f} vs. expert {g.loc[1, 'vcdr_expert']:.2f} "
                                    f"on average (r = {vce['pearson_r']:.2f})."
                                    + ("" if CUP_FINAL else " The placeholder cup is too small in these eyes."), {})]],
         size=14)
footer(s)

# slide: failure analysis of the two lowest-Dice images
s = new(notes="~1 min. Kept as honest failures instead of tuning parameters to these images. The explanations are "
              "our reading of the step images in results/inspect.")
title(s, "Failure analysis: the two lowest disc scores",
      f"Green = expert disc and cup, cyan = our disc, yellow = {CUP_WORD}")
notes = D.get("failure_notes") or {}
for i, (_, r) in enumerate(low.iterrows()):
    x = 0.6 + i * 6.15
    card(s, x, 1.75, 5.95, 4.95)
    ov = MAIN / "overlays" / f"{r.id}.png"
    if ov.exists():
        pic_fit(s, ov, x + 0.25, 1.95, 3.3, 3.3, name=r.id)
    note = notes.get(r.id)
    if not note:
        note = "TO FILL: why this image fails (deck.yaml: failure_notes)"
        PENDING.append(f"Failure explanation for {r.id} (deck.yaml: failure_notes)")
    text(s, x + 3.7, 2.0, 2.05, 3.2, note, size=13, color=INK if notes.get(r.id) else AMBER)
    kind = {1: "glaucoma", 0: "normal"}.get(int(r.label), "")
    text(s, x + 0.25, 5.45, 5.5, 0.4, f"{r.id}  ·  Dice {f3(r.disc_dice)} ({kind})", size=15, bold=True, color=NAVY)
    text(s, x + 0.25, 5.9, 5.5, 0.7, f"vCDR: predicted {r.vcdr_pred:.2f}, experts {r.vcdr_expert:.2f}",
         size=13, color=MUTED)
footer(s)

# slide: glaucoma screening (filled only after the test run)
s = new(notes="~1 min. T is chosen on train with the Youden index and applied unchanged to test.")
title(s, "Glaucoma screening with vCDR ≥ T", "Threshold chosen on the training split, applied once to the test split")
sp = SCR.get("pipeline_vcdr")
if sp:
    stat(s, 0.6, 1.8, 2.3, f3(sp["threshold"]), "Threshold T", sp["threshold_source"])
    stat(s, 3.05, 1.8, 2.3, f3(sp["sensitivity"]), "Sensitivity", f"TP {sp['TP']}, FN {sp['FN']}")
    stat(s, 5.5, 1.8, 2.3, f3(sp["specificity"]), "Specificity", f"TN {sp['TN']}, FP {sp['FP']}")
    stat(s, 7.95, 1.8, 2.3, f3(sp.get("auc")), "AUC (test)", f"accuracy {f3(sp['accuracy'])}")
    ref = SCR.get("expert_vcdr (reference)")
    if ref:
        stat(s, 10.4, 1.8, 2.3, f3(ref.get("auc")), "Expert vCDR AUC", "same rule, experts' values")
    roc = MAIN / "plots" / "roc_test.png"
    if roc.exists():
        pic_fit(s, roc, 0.6, 3.8, 5.0, 3.0, name="ROC test")
else:
    todo(s, 0.6, 1.8, 12.1, 4.9, "both",
         "Threshold T, sensitivity, specificity, accuracy and AUC on the test split (filled automatically).",
         "run scripts\\run_pipeline.py --split all --name final, then set runs.main: results/drishti_final in deck.yaml")
    PENDING.append("Screening slide (final run with --split all)")
footer(s)

# slide: test-split results (filled only after the single test run)
s = new(notes="~1 min. The test split was run once with the final setting.")
title(s, "Final results on the test split", "Run once with the frozen pipeline")
if TE:
    tv = TE.get("vcdr_vs_expert", {})
    rows = [["metric", "mean", "95 % CI"],
            ["Disc Dice", f3(TE["disc_dice"]["mean"]), f"{f3(TE['disc_dice']['ci95_low'])} – {f3(TE['disc_dice']['ci95_high'])}"],
            ["Disc IoU", f3(TE["disc_iou"]["mean"]), f"{f3(TE['disc_iou']['ci95_low'])} – {f3(TE['disc_iou']['ci95_high'])}"],
            ["Disc boundary, 24 directions (px)", f"{TE['disc_bloc24']['mean']:.1f}", f"{TE['disc_bloc24']['ci95_low']:.1f} – {TE['disc_bloc24']['ci95_high']:.1f}"],
            ["Cup Dice", f3(TE["cup_dice"]["mean"]), f"{f3(TE['cup_dice']['ci95_low'])} – {f3(TE['cup_dice']['ci95_high'])}"],
            ["Cup boundary, 24 directions (px)", f"{TE['cup_bloc24']['mean']:.1f}", f"{TE['cup_bloc24']['ci95_low']:.1f} – {TE['cup_bloc24']['ci95_high']:.1f}"],
            ["Localisation hit", pct(TE["loc_hit"]["mean"]), ""],
            ["vCDR MAE", f3(tv.get("mae")), f"{f3(tv.get('mae_ci95_low'))} – {f3(tv.get('mae_ci95_high'))}"],
            ["vCDR MAE, expert vs. expert", f3(TE.get("inter_expert_vcdr_mae")), "human reference"],
            ["Time per image (s)", f"{TE['time_s_mean']:.2f}", ""]]
    table(s, rows, 0.6, 1.8, 8.0, col_w=[3.6, 1.8, 2.6], size=14, row_h=0.42)
    card(s, 9.0, 1.8, 3.7, 4.2)
    text(s, 9.25, 2.0, 3.2, 0.4, f"n = {TE['n']} images", size=18, bold=True, font=HEAD, color=NAVY)
    text(s, 9.25, 2.55, 3.2, 3.2, f"{TE['n_failed']} failed images (scored as Dice 0). Bias of vCDR: "
         f"{tv.get('bias', float('nan')):.3f}, Pearson r {tv.get('pearson_r', float('nan')):.2f}.", size=14)
else:
    todo(s, 0.6, 1.8, 12.1, 4.9, "both",
         "Disc and cup Dice / IoU / boundary distance, vCDR error with 95 % CI and the human reference on the "
         "51 test images (table filled automatically).",
         "only after stage 5 is final: run scripts\\run_pipeline.py --split all --name final and set runs.main")
    PENDING.append("Test-set results slide (final run with --split all)")
footer(s)

# ================================================================================ 6 COMPARISON + CONCLUSIONS
# slide: comparison with published numbers (official Drishti-GS protocol)
s = new(notes="~1 min. Only numbers copied from the papers; different data is labelled as such.")
title(s, "Comparison with published methods",
      f"Drishti-GS official protocol {cite('sivaswamy2014')}: GT = ≥3 of 4 experts, boundary in 24 directions, "
      "CDR error vs. each expert")
lit = D.get("literature") or []
hdr = ["Method", "Data", "Disc F (Dice)", "Cup F (Dice)", "Disc boundary (px)", "CDR error (avg)"]


# our TEST values (shown as 'pending' until the test run exists)
def _m(key):
    return TE[key]["mean"] if TE and key in TE else None


def _fmt(x, nd=3):
    return "pending" if not TE else ("–" if x is None else f"{x:.{nd}f}")


ours = ["Ours (classical)", f"Drishti-GS1 test, {TE['n']} images" if TE else "Drishti-GS1 test (not run yet)",
        _fmt(_m("disc_dice")), _fmt(_m("cup_dice")), _fmt(_m("disc_bloc24"), 2),
        _fmt(TE["vcdr_error_per_expert"]["avg"]["mean"] if TE and "vcdr_error_per_expert" in TE else None, 2)]
if lit:
    def _v(r, k, nd):
        x = r.get(k)
        return "–" if x is None else f"{x:.{nd}f}"
    rows = [hdr] + [[f"{r['method']} {cite(r['ref'])}", r.get("data", ""), _v(r, "disc_f", 2), _v(r, "cup_f", 2),
                     _v(r, "disc_boundary_px", 2), _v(r, "cdr_error_avg", 2)] for r in lit] + [ours]
    table(s, rows, 0.6, 1.8, 12.1, col_w=[3.3, 2.9, 1.4, 1.4, 1.6, 1.5], size=13, row_h=0.45)
    text(s, 0.6, 6.1, 12.1, 0.4,
         "Numbers of other methods are copied from the papers (table given in deck.yaml). '–' = not reported. "
         "Only rows on the Drishti-GS test set (51 images) use identical test data; other rows are a similar problem on other images. "
         "Our boundary = mean |expert distance - our distance| over the 24 directions (our reading of the official definition).",
         size=12, color=MUTED)
    if not TE:
        PENDING.append("Our row of the literature table (needs the test run)")
else:
    table(s, [hdr, ours], 0.6, 1.8, 12.1, col_w=[3.6, 3.7, 1.6, 1.6, 1.6], size=14, row_h=0.45)
    todo(s, 0.6, 3.0, 12.1, 3.7, "both",
         "Published numbers from papers that report results on the Drishti-GS1 test set (copy from the paper, with "
         f"table / page). Candidates: the Drishti-GS1 papers {cite('sivaswamy2014', 'sivaswamy2015')}; classical "
         f"methods on other data {cite('aquino', 'septiarini')} only with the label 'different data'.",
         "deck.yaml: literature")
    PENDING.append("Literature numbers (deck.yaml: literature)")
footer(s)

# slide: computing resources (from meta.json)
s = new(notes="~30 s. Hardware and versions come from meta.json saved with every run.")
title(s, "Computing resources", f"Measured during the run; {D['runs']['main']}/meta.json")
card(s, 0.6, 1.8, 7.0, 4.6, fill=NAVY)
cpu = f"{META.get('processor', '?').split(',')[0]}, {META.get('cpu_count', '?')} logical cores"
res = [("CPU", cpu), ("GPU", "used" if META.get("gpu_used") else "none used"),
       ("OS", META.get("platform", "?")),
       ("Software", f"Python {META.get('python', '?')}, OpenCV {META.get('opencv', '?')}, NumPy {META.get('numpy', '?')}"),
       ("Training", "none: no learned parameters")]
for i, (k, v) in enumerate(res):
    y = 2.1 + i * 0.8
    text(s, 0.9, y, 1.4, 0.7, k, size=15, bold=True, color=AMBER)
    text(s, 2.4, y, 5.0, 0.7, v, size=15, color=WHITE)
stat(s, 7.9, 1.8, 4.8, f"{TR['time_s_mean']:.2f} s", "Mean time per image (train)", "all stages, one CPU process",
     color=AMBER)
if ORC_TR:
    stat(s, 7.9, 3.85, 4.8, f"{ORC_TR['time_s_mean']:.2f} s", "With the experts' disc", "stages 1, 5, 6 only")
footer(s)

# slide: conclusions + still-to-do list
s = new(dark=True, notes="~45 s. Then open for questions.")
title(s, "Conclusions", dark=True)
a_items = [f"Disc found in {hits} / {ntr} training images with template matching",
           (f"Test, run once ({TE['n']} images): disc Dice {f3(TE['disc_dice']['mean'])} (train {f3(disc_d['mean'])}), "
            f"{TR['time_s_mean']:.2f} s per image on a CPU" if TE else
            f"Disc Dice {f3(disc_d['mean'])} with only classical operations, {TR['time_s_mean']:.2f} s per image on a CPU"),
           "Ablations: template matching, the Otsu circle and Canny + ellipse earn their place; "
           "vessel closing (stage 3) ties"]
m_fin, m_otsu, m_hough = (abl_val("disc", v, "vcdr_mae") for v in
                          ("disc_canny_ellipse", "disc_otsu_only", "disc_hough"))
if None not in (m_fin, m_otsu, m_hough) and m_fin < min(m_otsu, m_hough):
    a_items.append(f"Canny + ellipse also lowers the vCDR error: {f3(m_fin)} vs "
                   f"{f3(m_otsu)} (Otsu alone), {f3(m_hough)} (Hough)")
if ORC_TR and abs(vce["mae"] - ORC_TR["vcdr_vs_expert"]["mae"]) < 0.01:
    a_items.append("Perfect-disc test shows the remaining vCDR error is in the cup stage")
b_items = list(B.get("conclusions") or [])
if b_items:                                          # test findings only once the deck reads a run with the test split
    b_items += (B.get("conclusions_test") or []) if TE else ["Test-set findings: TO FILL after the single test run"]
# why classical: the teacher asks to show the advantages of classical methods; every number is read from the run
gpu = "a GPU" if META.get("gpu_used") else "no GPU"
c_items = ["No training data and no learned weights: every setting is a readable number in one config file",
           f"{TR['time_s_mean']:.2f} s per image on a CPU, {gpu}"]
if lb_hit is not None:
    c_items.append(f"Every step can be switched off and measured, e.g. disc found in {pct(TR['loc_hit']['mean'])} "
                   f"of images with template matching vs {pct(lb_hit)} with brightness only")
c_items.append("Failures have visible causes that can be traced step by step")
cols = [("Stages 1–4 (disc)", a_items, None),
        ("Stages 5–6 (cup, vCDR)", b_items, "deck.yaml: member_b.conclusions"),
        ("Why classical works here", c_items, None)]
if not B.get("conclusions"):
    PENDING.append("Member B conclusions (deck.yaml: member_b.conclusions)")
if D["github"].startswith("["):
    PENDING.append("GitHub link (deck.yaml: github)")
for i, (h, its, src) in enumerate(cols):
    x = 0.6 + i * 4.1
    card(s, x, 1.6, 3.9, 4.9, fill=DARKCARD)
    text(s, x + 0.25, 1.8, 3.4, 0.45, h, size=18, bold=True, font=HEAD, color=AMBER)
    if its:
        bullets(s, x + 0.25, 2.4, 3.45, 4.0, its, size=13, color=WHITE, after=7)
    else:
        text(s, x + 0.25, 2.4, 3.45, 4.0, [[("TO FILL · member B", {"bold": True, "color": AMBER})], src],
             size=14, color=LIGHT)
footer(s, dark=True)

# slide: code, reproducibility and future work (the teacher asks for the code at the end of the presentation)
s = new(dark=True, notes="~30 s. Code is on GitHub; every number in this talk is read from saved runs of that code.")
title(s, "Code, reproducibility and future work", dark=True)
card(s, 0.6, 1.6, 6.6, 4.9, fill=DARKCARD)
text(s, 0.85, 1.8, 6.1, 0.45, "Implementation code", size=18, bold=True, font=HEAD, color=AMBER)
text(s, 0.85, 2.35, 6.1, 0.5, D["github"], size=16, bold=True, color=WHITE)
bullets(s, 0.85, 3.0, 6.1, 3.4, [
    "src/odoc/: one file per stage (preprocess, localize, vessels, disc, cup, measure)",
    "configs/default.yaml: every parameter, with the training-split comparison that chose it",
    "scripts/run_pipeline.py runs and scores a split; scripts/ablate.py runs the design-choice comparisons",
    f"Every number on these slides is read from saved runs (main run: code version {META.get('git_commit', '?')}); "
    "none is typed by hand",
], size=13, color=WHITE, after=7)
card(s, 7.4, 1.6, 5.3, 4.9, fill=DARKCARD)
text(s, 7.65, 1.8, 4.8, 0.45, "Future work", size=18, bold=True, font=HEAD, color=AMBER)
fw = [cite_text(t) for t in D.get("future_work") or []]
if fw:
    bullets(s, 7.65, 2.4, 4.85, 4.0, fw, size=13, color=WHITE, after=7)
else:
    text(s, 7.65, 2.4, 4.85, 1.0, "TO FILL (deck.yaml: future_work)", size=14, color=AMBER)
    PENDING.append("Future work (deck.yaml: future_work)")
todo_items = [p.split(" (")[0] for p in PENDING]
if todo_items:                                       # disappears by itself once everything is filled in
    text(s, 0.6, 6.55, 12.1, 0.35, "Still to fill: " + "; ".join(todo_items), size=10, italic=True, color=AMBER)
footer(s, dark=True)

# ---- references (split over as many slides as needed)
PER = 13
chunks = [REFS[i:i + PER] for i in range(0, len(REFS), PER)]
for ci, chunk in enumerate(chunks):
    s = new(notes="† = added after the proposal: check these against the original paper before submitting.")
    title(s, "References" + (f" ({ci + 1}/{len(chunks)})" if len(chunks) > 1 else ""))
    text(s, 0.6, 1.45, 12.1, 5.2, [[(f"[{REF_NO[r['key']]}]  ", {"bold": True, "color": NAVY}),
                                    (r["text"] + (" †" if r.get("from") == "added" else ""), {})] for r in chunk],
         size=11)
    if any(r.get("from") == "added" for r in chunk):
        text(s, 0.6, 6.65, 12.1, 0.3, "† added after the proposal", size=10, italic=True, color=MUTED)
    footer(s)

# write the .pptx and list what is still a placeholder
prs.save(OUT)
print(f"saved {OUT}  ({N} slides)  numbers from {MAIN}")
if PENDING:
    print("\nStill placeholders (TO FILL):")
    for p in PENDING:
        print("  -", p)

"""Build the SHORT (about 10 minutes, 15-20 slides) presentation from saved results.

    .\\.venv\\Scripts\\python.exe presentation_short\\build_deck_short.py

Same rules as presentation/build_deck.py: every number is read from results/ or the saved run config, images
come from running our own code, and hand-written text comes from presentation/deck.yaml (one shared file, so
both decks stay consistent). Slides whose results do not exist yet are dashed "TO FILL" boxes.
Output: presentation_short/BBL588E_presentation_short.pptx (+ images in presentation_short/build/).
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
D = yaml.safe_load((ROOT / "presentation" / "deck.yaml").read_text(encoding="utf-8"))   # shared with the long deck
B = D.get("member_b") or {}
OUT = HERE / "BBL588E_presentation_short.pptx"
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

# ================================================================================ SHORT DECK (about 10 minutes)
# Same data, helpers and deck.yaml text as presentation/build_deck.py; fewer, denser slides.
# Speaker notes give the planned time per slide (total about 9:40, leaving a small buffer).
ex = D["runs"]["example_image"]
nid, gid = D["runs"]["normal_example"], D["runs"]["glaucoma_example"]
lb_hit = abl_val("localize", "loc_brightest", "loc_hit")
se_tab = abl("vessels")

# slide: title
s = new(dark=True, notes="~15 s. Introduce both members and who did which stages.")
title_img = MAIN / "overlays" / f"{ex}.png"                   # run result on the step-by-step example image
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

# slide: background + what vCDR is (merges 'background' and 'why measure the ratio' of the long deck)
s = new(notes="~40 s. Prevalence numbers from Tham et al. The two images are real training images with the "
              "experts' outlines; the vCDR values are the mean of the 4 experts.")
title(s, "Glaucoma and the cup-to-disc ratio")
stat(s, 0.6, 1.6, 2.9, "64.3 M", "people with glaucoma", f"aged 40–80, estimate for 2013 {cite('tham')}", h=1.9)
stat(s, 0.6, 3.65, 2.9, "111.8 M", "projected for 2040", f"same study {cite('tham')}", color=AMBER, h=1.9)
bullets(s, 3.8, 1.65, 3.6, 3.6, [
    [("Glaucoma ", {"bold": True}), (f"is the leading cause of irreversible blindness {cite('tham')}", {})],
    [("Nerve fibres leave the eye at the ", {}), ("optic disc", {"bold": True}), ("; its pale centre, the ", {}),
     ("optic cup", {"bold": True}), (", widens as fibres are lost", {})],
    f"The cup-to-disc ratio is a key structural sign {cite('almazroa_survey')}; manual outlining is subjective",
    [("Goal: ", {"bold": True}), ("segment disc and cup with classical image processing only", {})],
], size=14, after=7)
card(s, 3.8, 5.35, 3.6, 1.35, fill=NAVY)
text(s, 4.0, 5.45, 3.2, 1.2, [[("vCDR = D", {"bold": True}), ("cup", {"bold": True, "size": 12}),
                              (" / D", {"bold": True}), ("disc", {"bold": True, "size": 12})],
                             [("vertical diameters; larger = more suspicious", {"size": 12, "color": LIGHT})]],
     size=20, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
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

# slide: why is it hard (same as the long deck)
s = new(notes="~30 s. All images/numbers are from our own data. Challenges are those named in the survey.")
title(s, "Why is it hard to automate?", f"Difficulties named in the literature {cite('barkana')}, shown on our own images")
w4 = 2.9
items = [("Uneven illumination", "Brightness and contrast change between and within images.", [raw_view(nid), raw_view(ex)]),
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

# slide: dataset (Drishti-GS1 + one line on why it was chosen)
s = new(notes="~30 s. Why Drishti-GS1: full images (so localisation is tested), official split, 4 experts. "
              "Chákṣu too large to download, RIM-ONE DL pre-cropped, PAPILA kept for an optional external check. "
              "Official server unreachable: Kaggle mirror, ground truth checked pixel by pixel against an "
              "independent copy for 10 test images.")
title(s, "Dataset: Drishti-GS1", "Training images with the experts' disc and cup outlines (green)")
dsf = rpath(D["runs"]["dataset_figure"])
if dsf.exists():
    pic(s, dsf, 0.6, 1.8, w=8.4, name="Dataset examples")
else:
    todo(s, 0.6, 1.8, 8.4, 4.2, "both", "Dataset example figure", "run scripts\\make_figures.py")
    PENDING.append("Dataset figure (scripts/make_figures.py)")
card(s, 9.4, 1.8, 3.3, 4.9)
bullets(s, 9.65, 2.0, 2.9, 4.6, [
    f"{DS['n']} colour fundus images, about {DS['w']} × {DS['h']} px {cite('sivaswamy2015', 'sivaswamy2014')}",
    f"Official split: {DS['ntr']} train ({DS['g']} glaucoma, {DS['nrm']} normal) / {DS['nte']} test",
    f"Ground truth = pixels marked by ≥ {round(4 * float(RUNCFG['data']['drishti']['gt_threshold']))} of 4 experts "
    f"(official definition {cite('sivaswamy2014')})",
    "Reference vCDR = mean of the 4 experts",
    f"Chosen over Chákṣu {cite('chaksu')} (very large) and RIM-ONE DL {cite('rimone')} (pre-cropped): "
    f"full images + official split; PAPILA {cite('papila')} kept for an external check at the end",
], size=13, after=6)
footer(s)

# slide: literature (recipe + where we stand, merged)
s = new(notes="~40 s. Structure from the two surveys; left/middle/right columns say what we share, what we add, "
              "and what we leave as future work.")
title(s, "Literature: the classical recipe and where we stand", f"Surveys {cite('barkana', 'almazroa_survey')}")
flow(s, [("1  Locate the disc", "Brightest region, template matching or vessel convergence"),
         ("2  Suppress vessels", "Morphological closing or inpainting"),
         ("3  Threshold + clean", "Otsu, opening, hole filling, components"),
         ("4  Fit a shape", "Circle (Hough), ellipse or deformable model")],
     1.6, h_head=0.6, h_body=0.85, colors=[NAVY] * 4, head_size=15, body_size=13)
cols3 = [("Shared with the literature", NAVY, [
            f"Red channel for the disc {cite('barkana')}",
            f"Closing against vessels; Otsu + morphology {cite('septiarini', 'otsu')}",
            f"Ellipse or circle as disc shape {cite('fitzgibbon', 'duda')}"]),
         ("What we add", AMBER, [
            "Multi-scale template localisation that also gives the disc size",
            "Otsu only inside a 2r circle (uneven light)",
            "Direction-filtered Canny edges + outlier-robust ellipse",
            *([f"Cup in the {CUP_CH} channel (usually green)"] if CUP_CH != "green" else []),
            "Fixed train/test protocol, ablations, confidence intervals"]),
         ("Future work", TEAL, [
            "Peripapillary atrophy handling",
            f"Cup from vessel bends {cite('joshi', 'almazroa_cup')}",
            "Deformable models (active contours, level sets)"])]
for i, (head, col, its) in enumerate(cols3):
    x = 0.6 + i * 4.1
    card(s, x, 3.4, 3.9, 0.55, fill=col)
    text(s, x + 0.25, 3.4, 3.4, 0.55, head, size=15, bold=True, font=HEAD, color=WHITE, anchor=MSO_ANCHOR.MIDDLE)
    card(s, x, 4.05, 3.9, 2.7)
    bullets(s, x + 0.25, 4.2, 3.45, 2.5, its, size=13, after=5)
footer(s)

# slide: pipeline overview (same as the long deck)
s = new(notes="~35 s. Nothing is trained; the two members meet at a fixed data structure (types.py).")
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

# slide: stages 1-2 (preprocessing + localisation)
rmin, rmax = L["radius_frac"]
s = new(notes="~45 s. Stage 1 makes every image the same scale, so all later sizes are fractions of the FOV or "
              "disc. Stage 2: the template adds the round shape and gives the disc radius used by stages 3-4.")
title(s, "Stages 1–2 · Preprocessing and disc localisation", f"{ex} (training image), outputs of our code")
strip(s, [(STEPS["original"], "Original"), (STEPS["enh_gray"], "1 · Enhanced gray"),
          (STEPS["bright"], "2 · Brightness map"), (STEPS["ncc"], "2 · Template NCC"),
          (STEPS["input"], "2 · Chosen ROI")], 1.65, 2.25, gap=0.2)
card(s, 0.6, 4.55, 5.95, 2.2)
text(s, 0.85, 4.68, 5.5, 0.4, "Stage 1 · Preprocessing", size=16, bold=True, font=HEAD, color=NAVY)
bullets(s, 0.85, 5.1, 5.5, 1.6, [
    f"FOV mask (red > {P['fov_threshold']}, convex hull); resize so the FOV is {P['work_fov_diameter']} px wide",
    f"Contrast stretch {P['stretch_percentiles'][0]}–{P['stretch_percentiles'][1]} percentile inside the FOV; "
    f"Gaussian {P['smooth_ksize']} × {P['smooth_ksize']}",
    f"Red channel for the disc; the cup uses the {CUP_CH} channel (stage 5)",
], size=13, after=4)
card(s, 6.75, 4.55, 5.95, 2.2)
text(s, 7.0, 4.68, 5.5, 0.4, "Stage 2 · Localisation", size=16, bold=True, font=HEAD, color=NAVY)
bullets(s, 7.0, 5.1, 5.5, 1.6, [
    f"Bright-disk template at {L['n_scales']} radii ({frac_txt(rmin)}–{frac_txt(rmax)} × FOV), normalised cross-correlation",
    f"Score = NCC + {frac_txt(L['brightness_weight'])} × brightness; best radius = disc size",
    f"Train: disc found in {pct(TR['loc_hit']['mean'])}"
    + (f" (brightness only: {pct(lb_hit)})" if lb_hit is not None else ""),
], size=13, after=4)
footer(s)

# slide: stages 3-4 (vessel removal + disc segmentation)
s = new(notes="~50 s. Closing fills dark vessels thinner than the element. Otsu only inside 2r keeps uneven "
              "background out. Edges near the Otsu boundary that get darker outward are fitted with an outlier-"
              "robust ellipse; implausible fits fall back to the Otsu-contour ellipse (recorded in the flags).")
title(s, "Stages 3–4 · Vessel removal and disc segmentation", "Grayscale closing → Otsu in a circle → Canny → robust ellipse")
strip(s, [(STEPS["red_raw"], "3 · Red ROI"), (STEPS["closing"], "3 · After closing"),
          (STEPS["otsu"], "4 · Otsu in 2r circle"), (STEPS["otsu_mask"], "4 · Open, fill"),
          (STEPS["edges"], "4 · Edges kept"), (STEPS["result"], "4 · Ellipse (cyan)")], 1.65, 1.9, gap=0.14)
card(s, 0.6, 4.25, 5.0, 2.5)
text(s, 0.85, 4.38, 4.6, 0.4, "Stage 3 · Vessels", size=16, bold=True, font=HEAD, color=NAVY)
facts = [f"Closing, disk element = {frac_txt(V['se_diameter_frac_disc'])} × disc diameter (red, gray)",
         f"Standard against vessel interference {cite('barkana', 'septiarini')}"]
if se_tab is not None:                               # honest: tie or clear best (same rule as the long deck)
    se = se_tab[se_tab.variant.str.startswith("se_disc")]
    lo, hi = float(se.disc_dice.min()), float(se.disc_dice.max())
    if hi - lo <= 0.005:
        facts.append(f"Sizes compared on train tie (Dice {f3(lo)}–{f3(hi)})")
    else:
        best = se.sort_values("disc_dice").iloc[-1]
        facts.append(f"Best size on train: {best.variant.replace('se_disc_', '')} (Dice {f3(best.disc_dice)}); "
                     "larger elements blur the disc edge")
bullets(s, 0.85, 4.8, 4.55, 1.9, facts, size=12, after=4)
card(s, 5.8, 4.25, 6.9, 2.5)
text(s, 6.05, 4.38, 6.4, 0.4, "Stage 4 · Disc", size=16, bold=True, font=HEAD, color=NAVY)
bullets(s, 6.05, 4.8, 6.45, 1.9, [
    f"Otsu {cite('otsu')} on red, only inside {frac_txt(DC['otsu_region_frac'])} × radius; opening, hole filling",
    f"Canny {cite('canny')} edges in a {frac_txt(DC['band_frac'])} × radius band around the Otsu boundary, "
    "kept if darker outward (band + threshold chosen on train)",
    f"Direct least-squares ellipse {cite('fitzgibbon')}, outliers removed (median + 2.5 MAD)",
    f"Rejected if area ratio > {frac_txt(DC['max_area_ratio'])} or axis ratio > {frac_txt(DC['max_axis_ratio'])} → fallback",
], size=12, after=4)
footer(s)

# slide: member B's cup method (same as the long deck)
s = new(notes="~45 s (member B). Cup method: channel, threshold / clustering, shape constraint, vCDR.")
title(s, "Stages 5–6: cup segmentation and vCDR")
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

# slide: disc results on train (+ metrics, fairness rules and computing resources in one place)
nfail = TR["n_failed"]
low = PIT.sort_values("disc_dice").head(2)
s = new(notes="~35 s. Training split only (also used for tuning, so slightly optimistic). Failed images would count "
              "as Dice 0; CIs are 95 % bootstrap. Hardware comes from meta.json saved with the run.")
title(s, f"Disc results: training split ({ntr} images)",
      "Failed images count as Dice 0 · 95 % bootstrap CI · test split used once, at the end")
stat(s, 0.6, 1.8, 2.85, pct(TR["loc_hit"]["mean"]), "Disc found", f"{hits} / {ntr} localisation hits")
stat(s, 3.6, 1.8, 2.85, f3(disc_d["mean"]), "Disc Dice", f"95 % CI {f3(disc_d['ci95_low'])} – {f3(disc_d['ci95_high'])}")
stat(s, 6.6, 1.8, 2.85, f3(disc_i["mean"]), "Disc IoU", f"95 % CI {f3(disc_i['ci95_low'])} – {f3(disc_i['ci95_high'])}")
stat(s, 9.6, 1.8, 3.1, f"{disc_b['mean']:.1f} px", "Boundary distance", f"official, 24 directions; median {disc_b['median']:.1f} px")
card(s, 0.6, 3.85, 6.0, 2.85)
text(s, 0.85, 4.05, 5.5, 0.4, "What the numbers say", size=18, bold=True, font=HEAD, color=NAVY)
bullets(s, 0.85, 4.55, 5.55, 2.1, [
    f"Median Dice {f3(disc_d['median'])}; " + ("no image failed" if nfail == 0 else f"{nfail} images failed (scored 0)"),
    f"Lowest two images: Dice {f3(low.disc_dice.iloc[0])} and {f3(low.disc_dice.iloc[1])}",
    f"Mean localisation error {TR['loc_err_px']['mean']:.1f} px from the expert disc centre",
], size=14, after=6)
card(s, 6.8, 3.85, 5.9, 2.85, fill=NAVY)
text(s, 7.05, 4.0, 5.4, 0.4, "Speed and computing resources", size=17, bold=True, font=HEAD, color=AMBER)
text(s, 7.05, 4.45, 5.4, 0.8, f"{TR['time_s_mean']:.2f} s per image", size=30, bold=True, font=HEAD, color=WHITE)
cpu = f"{META.get('processor', '?').split(',')[0]}, {META.get('cpu_count', '?')} logical cores"
wall = META.get("wall_time_s")
bullets(s, 7.05, 5.25, 5.4, 1.4, [
    f"CPU: {cpu}; GPU: {'used' if META.get('gpu_used') else 'none'}; no training",
    f"Python {META.get('python', '?')}, OpenCV {META.get('opencv', '?')}"
    + (f"; all {META.get('n_images')} images in {wall:.0f} s" if wall else ""),
], size=12, color=WHITE, after=4)
footer(s)

# slide: which design choices matter (bar chart, same as the long deck)
hough_d = abl_val("disc", "disc_hough", "disc_dice")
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
s = new(notes="~40 s. One change at a time from the final setting, train split. Honest point: the edge band and "
              "Canny threshold were tuned on these same 50 training images (sensitivity check + 3x3 grid, centre of "
              "a plateau chosen), so train numbers are slightly optimistic; the test run is the unbiased check.")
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
    cv_with, cv_without = abl_val("disc", "disc_canny_ellipse", "cup_dice"), abl_val("disc", "disc_no_vessel_removal", "cup_dice")
    dv_without = abl_val("disc", "disc_no_vessel_removal", "disc_dice")
    if cv_with is not None and cv_without is not None and dv_without is not None:
        if abs(cv_with - cv_without) <= 0.005 and abs(disc_d["mean"] - dv_without) <= 0.005:
            facts.append([("Vessel removal (stage 3) ", {"bold": True}),
                          (f"changes very little: disc {f3(disc_d['mean'])} vs {f3(dv_without)}, "
                           f"cup {f3(cv_with)} vs {f3(cv_without)} without it", {})])
        else:
            facts.append([("Vessel removal ", {"bold": True}),
                          (f"disc Dice {f3(disc_d['mean'])} with, {f3(dv_without)} without; "
                           f"cup Dice {f3(cv_with)} with, {f3(cv_without)} without", {})])
    card(s, 9.1, 1.75, 3.6, 5.0)
    bullets(s, 9.35, 2.0, 3.15, 4.6, facts, size=13, after=6)
else:
    todo(s, 0.6, 1.75, 12.1, 5.0, "member A", "Design-choice comparison", "run scripts\\ablate.py --split train")
    PENDING.append("Disc design-choice slide (scripts/ablate.py)")
footer(s)

# slide: cup design choices (member B, same as the long deck)
cup_abl = abl("cup")
s = new(notes="~30 s (member B). Cup design choices, train split only.")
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

# slide: vCDR agreement + perfect-disc (oracle) test (same as the long deck)
s = new(notes="~30 s. The perfect-disc test feeds the experts' disc to the same cup method.")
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

# slide: failure analysis (same as the long deck)
s = new(notes="~25 s. Kept as honest failures instead of tuning parameters to these images. The explanations are "
              "our reading of the step images in results/inspect.")
title(s, "Failure analysis: the two lowest disc scores",
      f"Green = expert disc and cup, cyan = our disc, yellow = {CUP_WORD}")
fnotes = D.get("failure_notes") or {}
for i, (_, r) in enumerate(low.iterrows()):
    x = 0.6 + i * 6.15
    card(s, x, 1.75, 5.95, 4.95)
    ov = MAIN / "overlays" / f"{r.id}.png"
    if ov.exists():
        pic_fit(s, ov, x + 0.25, 1.95, 3.3, 3.3, name=r.id)
    note = fnotes.get(r.id)
    if not note:
        note = "TO FILL: why this image fails (deck.yaml: failure_notes)"
        PENDING.append(f"Failure explanation for {r.id} (deck.yaml: failure_notes)")
    text(s, x + 3.7, 2.0, 2.05, 3.2, note, size=13, color=INK if fnotes.get(r.id) else AMBER)
    kind = {1: "glaucoma", 0: "normal"}.get(int(r.label), "")
    text(s, x + 0.25, 5.45, 5.5, 0.4, f"{r.id}  ·  Dice {f3(r.disc_dice)} ({kind})", size=15, bold=True, color=NAVY)
    text(s, x + 0.25, 5.9, 5.5, 0.7, f"vCDR: predicted {r.vcdr_pred:.2f}, experts {r.vcdr_expert:.2f}",
         size=13, color=MUTED)
footer(s)

# slide: test split + screening (merged; filled only after the single test run)
s = new(notes="~35 s. Frozen pipeline run once on the 51 test images. Screening threshold T chosen on train "
              "(Youden index) and applied unchanged to test.")
title(s, "Test split and glaucoma screening", "Run once with the frozen pipeline; threshold T chosen on train")
sp = SCR.get("pipeline_vcdr")
if TE:
    tv = TE.get("vcdr_vs_expert", {})
    rows = [["metric (test)", "mean", "95 % CI"],
            ["Disc Dice", f3(TE["disc_dice"]["mean"]), f"{f3(TE['disc_dice']['ci95_low'])} – {f3(TE['disc_dice']['ci95_high'])}"],
            ["Disc IoU", f3(TE["disc_iou"]["mean"]), f"{f3(TE['disc_iou']['ci95_low'])} – {f3(TE['disc_iou']['ci95_high'])}"],
            ["Cup Dice", f3(TE["cup_dice"]["mean"]), f"{f3(TE['cup_dice']['ci95_low'])} – {f3(TE['cup_dice']['ci95_high'])}"],
            ["Localisation hit", pct(TE["loc_hit"]["mean"]), ""],
            ["vCDR MAE", f3(tv.get("mae")), f"{f3(tv.get('mae_ci95_low'))} – {f3(tv.get('mae_ci95_high'))}"],
            ["vCDR MAE, expert vs. expert", f3(TE.get("inter_expert_vcdr_mae")), "human reference"]]
    table(s, rows, 0.6, 1.8, 7.2, col_w=[3.4, 1.4, 2.4], size=14, row_h=0.45)
    text(s, 0.6, 5.1, 7.2, 0.5, f"n = {TE['n']} images, {TE['n_failed']} failed (scored as Dice 0)", size=13, color=MUTED)
    if sp:
        for i, (val, lab, sub) in enumerate([(f3(sp["threshold"]), "Threshold T", sp["threshold_source"]),
                                             (f3(sp["sensitivity"]), "Sensitivity", f"TP {sp['TP']}, FN {sp['FN']}"),
                                             (f3(sp["specificity"]), "Specificity", f"TN {sp['TN']}, FP {sp['FP']}"),
                                             (f3(sp.get("auc")), "AUC (test)", f"accuracy {f3(sp['accuracy'])}")]):
            stat(s, 8.1 + (i % 2) * 2.35, 1.8 + (i // 2) * 2.0, 2.2, val, lab, sub, h=1.85)
else:
    todo(s, 0.6, 1.8, 12.1, 4.9, "both",
         "Disc and cup Dice / IoU, vCDR error with CI and the human reference on the 51 test images; screening "
         "threshold T, sensitivity, specificity and AUC (filled automatically).",
         "only after stage 5 is final: run scripts\\run_pipeline.py --split all --name final and set runs.main")
    PENDING.append("Test-set + screening slide (final run with --split all)")
footer(s)

# slide: comparison with published methods (same as the long deck)
s = new(notes="~30 s. Only numbers copied from the papers; different data is labelled as such.")
title(s, "Comparison with published methods",
      f"Drishti-GS official protocol {cite('sivaswamy2014')}: GT = ≥3 of 4 experts, boundary in 24 directions, "
      "CDR error vs. each expert")
lit = D.get("literature") or []
hdr = ["Method", "Data", "Disc F (Dice)", "Cup F (Dice)", "Disc boundary (px)", "CDR error (avg)"]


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
    PENDING.append("Literature numbers (deck.yaml: literature)")
footer(s)

# slide: conclusions (same as the long deck)
s = new(dark=True, notes="~25 s. Then open for questions.")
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
s = new(dark=True, notes="~20 s. Code is on GitHub; every number in this talk is read from saved runs of that code.")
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

# ---- references (split over as many slides as needed; not presented, shown for completeness)
PER = 13
chunks = [REFS[i:i + PER] for i in range(0, len(REFS), PER)]
for ci, chunk in enumerate(chunks):
    s = new(notes="Not presented; for the reader. † = added after the proposal: check against the original paper.")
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

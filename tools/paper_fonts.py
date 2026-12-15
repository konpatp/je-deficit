"""One font system for every paper figure: a font choice plus one PRINTED size per text role.

Usage in a figure script (draw the figure at its printed width, so figure points = page points):
    import paper_fonts as pf
    font = pf.setup()                    # reads PAPER_FONT (heros | cmu); unset = the current family
    fig, ax = plt.subplots(figsize=(pf.COLUMN_IN, h))   # or pf.TEXT_IN for figure*
    ax.set_title("...", fontsize=pf.size("title"), fontweight=pf.weight("title"))
    ax.annotate(..., fontsize=pf.size("annotation"))
    out = pf.stem("size_guidance")       # "size_guidance_font-cmu" when PAPER_FONT=cmu
Ticks, axis labels and legends get their role sizes from rcParams, so most scripts only need setup() and figsize.
Check the result with tools/figure_fonts.py (printed sizes per figure).
"""
import dataclasses
import os
from pathlib import Path

import matplotlib
from matplotlib import font_manager

# One y-label for the main image-quality metric across every figure.
DIST_NN = "Distance to NN (DreamSim)"
DIST_NN_2LINE = DIST_NN.replace(" (", "\n(")   # the same label wrapped, for an axis shorter than the one-line label
COLUMN_IN, TEXT_IN = 237.13594 / 72.27, 496.85625 / 72.27
THREE_QUARTERS_IN = 0.75 * TEXT_IN   # a figure* at width=0.75\textwidth (Figure 6 split option)
TWO_THIRDS_IN = 0.66 * TEXT_IN   # a figure* at width=0.66\textwidth with its caption beside it (Figure 6)   # CVPR \columnwidth, \textwidth
ROW_HEIGHT_IN = 0.275 * TEXT_IN   # the shared noise-heuristics row (main.tex, \\NoiseHeuristicsRowHeight): both panels print at this height
NOISE_ROW_TOY_IN, NOISE_ROW_BARS_IN = 3.52, 2.83   # printed widths of panel (a) (tree-shaped distribution) and (b) (score comparison) at ROW_HEIGHT_IN: drawn at exactly this size, so every role font prints at scale 1
PRINTED_WIDTHS = (COLUMN_IN, TEXT_IN, TWO_THIRDS_IN, THREE_QUARTERS_IN, NOISE_ROW_TOY_IN, NOISE_ROW_BARS_IN)
DEFAULT = "cmu"   # 
_OTF = Path.home() / ".TinyTeX/texmf-dist/fonts/opentype/public"
# Fallback copies shipped with the paper (OFL). The TeX install comes first because Matplotlib orders a PDF's
# fonts by file path: one fixed path keeps the bytes independent of where the checkout lives (pixels never differ).
BUNDLED = Path(__file__).resolve().parent.parent / "figure_sources" / "fonts"
FONTS = {
    "current": dict(family=None, files=[], mathtext=None),
    # Sizes are APPARENT (x-height matched, see size()): there is no per-font scale factor.
    "heros": dict(family="TeX Gyre Heros", files=["tex-gyre/texgyreheros-regular.otf", "tex-gyre/texgyreheros-bold.otf",
                                                  "tex-gyre/texgyreheros-italic.otf", "tex-gyre/texgyreheros-bolditalic.otf"],
                  mathtext="custom"),
    "cmu": dict(family="CMU Serif", files=["cm-unicode/cmunrm.otf", "cm-unicode/cmunbx.otf", "cm-unicode/cmunti.otf",
                                           "cm-unicode/cmunbi.otf"], mathtext="cm"),   # CMU = Computer Modern: its own math (upright θ, not CMU italic's ϑ)
}
# Printed sizes in pt at scale 1 (caption is 9 pt; figure text sits just below it, one size per role).
# The paper standard (figures/STYLE.md): ticks 7, labels 8, titles 9 bold, in printed CMU points.
ROLES = {"title": 9.0, "label": 8.0, "tick": 7.0, "legend": 8.0, "annotation": 8.0, "panel": 9.0}
# Figures drawn before the 2026-12-12 standard used the earlier sizes, measured against Heros' x-height, and were then
# re-lettered to the standard (tools/lettering.py). PAPER_FONTS_SIZES=2026-11 draws them as they were drawn.
LEGACY = os.environ.get("PAPER_FONTS_SIZES") == "2026-11"
if LEGACY:
    ROLES = {"title": 8.0, "label": 7.0, "tick": 6.0, "legend": 6.5, "annotation": 6.5, "panel": 8.0}
WEIGHTS = {"title": "bold", "panel": "bold"}
_font = None


def setup(font=None, own_family=None):
    """Register the chosen font with Matplotlib and set every role size in rcParams. Returns the font key."""
    global _font
    _font = font or os.environ.get("PAPER_FONT") or DEFAULT
    spec = FONTS[_font]
    for f in spec["files"]:
        path = next((p for p in (_OTF / f, BUNDLED / Path(f).name) if p.exists()), None)
        if path is None:   # a silent fallback would draw the figure in another typeface
            raise FileNotFoundError(f"{Path(f).name}: not in {BUNDLED} or {_OTF}")
        font_manager.fontManager.addfont(str(path))
    fonts = font_manager.fontManager.ttflist   # CMU's bold is "expanded" (bx): its stretch penalty makes Matplotlib
    for i, entry in enumerate(fonts):          # pick the regular face for bold, so declare it normal-width
        if entry.name == "CMU Serif" and entry.weight >= 700 and entry.stretch != "normal":
            fonts[i] = dataclasses.replace(entry, stretch="normal")
    font_manager.fontManager._findfont_cached.cache_clear()
    if own_family and not spec["family"]:   # the paper keeps this figure's own family: size for THAT font
        matplotlib.rcParams["font.family"] = own_family
    if spec["family"]:
        matplotlib.rcParams.update({"font.family": [spec["family"], "DejaVu Sans"],   # DejaVu only for glyphs the font lacks (e.g. ★)
                                    "mathtext.fontset": spec["mathtext"]})
    matplotlib.rcParams.update({
        "font.size": size("annotation"),
        "axes.titlesize": size("title"), "axes.titleweight": weight("title"), "axes.labelsize": size("label"),
        "xtick.labelsize": size("tick"), "ytick.labelsize": size("tick"), "legend.fontsize": size("legend"),
        "figure.titlesize": size("title"), "figure.titleweight": weight("title"),
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })
    if spec["mathtext"] == "custom":
        matplotlib.rcParams.update({"mathtext.rm": spec["family"], "mathtext.it": spec["family"] + ":italic",
                                    "mathtext.bf": spec["family"] + ":bold", "mathtext.cal": "cmsy10",   # \mathcal: neither font has a calligraphic face
                                    "mathtext.fallback": "stix"})
    return _font


def family(default):
    """The active font family name, or `default` while the paper keeps each figure's own family (no PAPER_FONT)."""
    return FONTS[_font or DEFAULT]["family"] or default


# APPARENT size: a role must LOOK the same size in every figure and every font, measured as the letters'
# printed x-height on the page. ROLES are CMU-equivalent points (the paper font prints at exactly its ROLES size); any
# other font is scaled by CMU's x-height over its own, read from the font file (CMU / Computer Modern 0.431 em,
# Heros 0.524, DejaVu 0.547, Liberation 0.528).
XH_REF = 0.524 if LEGACY else 0.431
_XH = {}


def xheight(fam):
    """x-height in em of the font Matplotlib resolves for `fam` (glyph 'x' bounds from the font file; cached)."""
    if fam not in _XH:
        from fontTools.pens.boundsPen import BoundsPen
        from fontTools.ttLib import TTFont
        path = font_manager.findfont(font_manager.FontProperties(family=fam))
        font = TTFont(path, fontNumber=0); glyphs = font.getGlyphSet(); pen = BoundsPen(glyphs); glyphs["x"].draw(pen)
        _XH[fam] = pen.bounds[3] / font["head"].unitsPerEm
    return _XH[fam]


def key():
    """The active font key: "cmu" (the paper), "heros" (the option) or "current"."""
    return _font or os.environ.get("PAPER_FONT") or DEFAULT


def active_family():
    fam = FONTS[_font or DEFAULT]["family"] or matplotlib.rcParams["font.family"]
    return fam[0] if isinstance(fam, (list, tuple)) else fam


def size(role):
    """Point size that gives `role` its apparent (x-height) size in the active family."""
    return round(ROLES[role] * XH_REF / xheight(active_family()), 2)


def weight(role):
    return WEIGHTS.get(role, "normal")


OPTIONS = Path(__file__).resolve().parents[1] / "figures" / "font-options"


def out(paper_path, asset_stem=None):
    """Where a script writes its figure. Without PAPER_FONT: the paper asset path itself. With PAPER_FONT set (a font-options
    run): figures/font-options/<stem>_font-<font>.<ext>, so the paper asset is never touched by an option run."""
    paper_path = Path(paper_path)
    if not os.environ.get("PAPER_FONT"):
        return paper_path
    OPTIONS.mkdir(parents=True, exist_ok=True)
    return OPTIONS / f"{asset_stem or paper_path.stem}_font-{_font or os.environ['PAPER_FONT']}{paper_path.suffix}"


def covered_text(fig, pad_px=1.0):
    """Axis labels, tick labels and titles that run into ANOTHER axes' frame (the next row's histogram, say). The edge check
    in save() cannot see this: the text is inside the figure but hidden or cut by a neighbouring panel. Axes that are
    off (image tiles, overlays), inset or colour-bar axes of the owner, and the owner itself are ignored."""
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes = [a for a in fig.axes if a.get_visible()]
    frames = [(a, a.get_window_extent(renderer)) for a in axes if a.axison and a.patch.get_visible()]
    found = []
    for owner in axes:
        if not owner.axison:
            continue
        kids = set(owner.child_axes)
        texts = [owner.xaxis.label, owner.yaxis.label, owner.title, owner._left_title, owner._right_title,
                 *owner.get_xticklabels(), *owner.get_yticklabels()]
        for t in texts:
            if not (t.get_visible() and t.get_text().strip()):
                continue
            box = Text.get_window_extent(t, renderer)
            for other, frame in frames:
                if other is owner or other in kids or owner in set(other.child_axes) or other.get_gid() == "ignore-covered":
                    continue
                if box.x0 < frame.x1 - pad_px and box.x1 > frame.x0 + pad_px and box.y0 < frame.y1 - pad_px and box.y1 > frame.y0 + pad_px:
                    found.append(t.get_text().replace("\n", " ")[:40])
                    break
    return found


def save(fig, paper_path, *, asset_stem=None, tolerance_pt=1.0, legible=True, **kwargs):
    """Write the figure at EXACTLY its drawn size (figure points = page points; never a tight crop, which would rescale the
    text on the page). Refuses when any artist spills more than tolerance_pt past the figure edge, so a font option whose
    glyphs are wider cannot silently lose a label. Returns the path written (see out()). asset_stem names the font-option file when the script's own output name
    differs from the paper asset's (figure_sources scripts write to a temp dir under generator names)."""
    if all(abs(fig.get_figwidth() - w) > .01 for w in PRINTED_WIDTHS):
        raise ValueError(f"figure is {fig.get_figwidth():.3f} in wide; draw it at a printed width: COLUMN_IN, TWO_THIRDS_IN, THREE_QUARTERS_IN, TEXT_IN, NOISE_ROW_TOY_IN or NOISE_ROW_BARS_IN")
    fig.canvas.draw()
    box, edge = fig.get_tightbbox(fig.canvas.get_renderer()), fig.bbox_inches
    sides = dict(left=edge.x0 - box.x0, right=box.x1 - edge.x1, bottom=edge.y0 - box.y0, top=box.y1 - edge.y1)
    spill = {k: round(float(v) * 72, 1) for k, v in sides.items() if v * 72 > tolerance_pt}
    if spill:
        from matplotlib.text import Text
        edge_px = fig.bbox
        who = [t.get_text()[:30].replace("\n", " ") for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()
               and (t.get_window_extent().x1 > edge_px.x1 + 1 or t.get_window_extent().x0 < edge_px.x0 - 1
                    or t.get_window_extent().y1 > edge_px.y1 + 1 or t.get_window_extent().y0 < edge_px.y0 - 1)]
        raise ValueError(f"{Path(paper_path).name} [{_font}]: content spills past the figure edge by {spill} pt; adjust its layout; text past the edge: {who[:6]}")
    covered = covered_text(fig)
    if covered:
        raise ValueError(f"{Path(paper_path).name} [{_font}]: text covered by another axes (a wrapped label running under the next "
                         f"panel?): {covered[:6]}; give the row more space or shorten the label")
    path = out(paper_path, asset_stem)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs.setdefault("metadata", {"CreationDate": None, "ModDate": None})
    fig.savefig(path, **kwargs)
    return path


def clear_labels(ax, labels, *, move=False, air_chars=0.35, steps=(3, 6, 9, 12, 16, 20, 26, 32, 40, 48)):
    """CHECK that direct labels keep a character of air (`air_chars`) around every line, dot, link arrow and other label.
    Returns {label text: what it touches}; empty = clean. It only reports: hand-placed labels
    are never moved, and a font option that collides is fixed with a per-font offset table in the figure script.
    move=True is for a figure with no hand placements only: it relocates a colliding label to the nearest free spot up to
    48 pt away and draws a thin leader line to its anchor (leaders read as clutter in a dense scatter; avoid)."""
    import numpy as np
    from matplotlib.collections import PathCollection
    from matplotlib.lines import Line2D
    from matplotlib.text import Annotation, Text
    fig = ax.figure
    fig.canvas.draw()
    ppp = fig.dpi / 72
    grid = set(ax.get_xgridlines()) | set(ax.get_ygridlines())
    disc = []                     # (center px, radius px) of every scatter dot
    for c in ax.collections:
        if isinstance(c, PathCollection) and c.get_visible() and len(c.get_offsets()):
            xy = ax.transData.transform(np.asarray(c.get_offsets()))
            sizes = np.resize(c.get_sizes(), len(xy)) if len(c.get_sizes()) else np.full(len(xy), 36.0)
            disc += [(p, np.sqrt(sz) / 2 * ppp) for p, sz in zip(xy, sizes)]
    strokes = []                  # dense pixel polylines of every drawn line / annotation arrow
    for ln in ax.lines:
        if ln in grid or not ln.get_visible() or len(ln.get_xdata()) < 2:
            continue
        pts = ax.transData.transform(np.column_stack([ln.get_xdata(), ln.get_ydata()]).astype(float))
        strokes.append(np.vstack([np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / 2)))
                                  for a, b in zip(pts[:-1], pts[1:])]))
    for t in ax.texts:            # annotation arrows ("" text) are links between dots
        if isinstance(t, Annotation) and t.arrow_patch is not None and t.get_visible():
            path = t.arrow_patch.get_path().transformed(t.arrow_patch.get_transform())
            v = path.vertices
            if len(v) > 1:
                strokes.append(np.vstack([np.linspace(a, b, max(2, int(np.hypot(*(b - a)) / 2))) for a, b in zip(v[:-1], v[1:])]))
    renderer = fig.canvas.get_renderer()
    def box(t, pad):
        if isinstance(t, Annotation):
            t.update_positions(renderer)   # get_window_extent alone keeps the position of the last draw
        b = Text.get_window_extent(t, renderer)   # the text only (Annotation's own also spans its arrow)
        return b.x0 - pad, b.y0 - pad, b.x1 + pad, b.y1 + pad
    def clear(t, air=None, why=None):
        pad = (air_chars if air is None else air) * t.get_fontsize() * 0.55 * ppp
        x0, y0, x1, y1 = box(t, pad)
        anchor = ax.transData.transform(t.xy) if isinstance(t, Annotation) else None
        for c, r in disc:
            own = anchor is not None and np.hypot(*(c - anchor)) < 1.5   # its own dot: the label only may not cover it
            bx0, by0, bx1, by1 = box(t, 0) if own else (x0, y0, x1, y1)
            nx, ny = min(max(c[0], bx0), bx1), min(max(c[1], by0), by1)
            if np.hypot(c[0] - nx, c[1] - ny) < r:
                if why is not None: why.append(("dot", own))
                return False
        for pts in strokes:
            if ((pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)).any():
                if why is not None: why.append("line")
                return False
        for o in ax.texts:
            if o is not t and o.get_visible() and o.get_text().strip():
                b = box(o, 0)
                if x0 < b[2] and x1 > b[0] and y0 < b[3] and y1 > b[1]:
                    if why is not None: why.append("text " + o.get_text()[:12])
                    return False
        return True
    stuck = []
    if not move:
        report = {}
        for t in labels:
            why = []
            if not clear(t, None, why):
                report[t.get_text().replace("\n", " ")] = sorted({w if isinstance(w, str) else "dot" for w in why})
        return report
    for t in labels:
        if clear(t):
            continue
        dx0, dy0 = t.get_position()
        ha0, va0 = t.get_ha(), t.get_va()
        done = False
        for air in (air_chars, air_chars / 2):   # full air first; half a character for a label that is boxed in
            for r in steps:
                for ang in range(0, 360, 20):
                    dx, dy = dx0 + r * np.cos(np.radians(ang)), dy0 + r * np.sin(np.radians(ang))
                    t.set_position((dx, dy))
                    t.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
                    inner = box(t, 3 * ppp)   # keep 3 pt clear of the axes frame as well
                    if clear(t, air) and ax.get_window_extent().contains(*inner[:2]) and ax.get_window_extent().contains(*inner[2:]):
                        done = True
                        break
                if done:
                    break
            if done:
                break
        if not done:
            t.set_position((dx0, dy0)); t.set_ha(ha0); t.set_va(va0); why = []
            clear(t, air_chars, why); stuck.append(f"{t.get_text()} (blocked by {sorted(set(map(str, why)))})")
        elif np.hypot(t.get_position()[0] - dx0, t.get_position()[1] - dy0) > 10 and isinstance(t, Annotation):
            q = box(t, 0)   # leader from the label's nearest edge point to its anchor, so it cannot be read as a neighbour's
            ax_, ay_ = ax.transData.transform(t.xy)
            qx, qy = min(max(ax_, q[0]), q[2]), min(max(ay_, q[1]), q[3])
            ax.annotate("", xy=t.xy, xytext=((qx - ax_) / ppp, (qy - ay_) / ppp), textcoords="offset points",
                        arrowprops=dict(arrowstyle="-", lw=.5, color=t.get_color(), shrinkA=1, shrinkB=4), annotation_clip=False)
    return stuck


def stem(name):
    """Output stem. With PAPER_FONT set (the font-options run), outputs are options named <name>_font-<font>; the
    paper's own file is replaced only when a font is chosen."""
    return f"{name}_font-{_font}" if os.environ.get("PAPER_FONT") else name

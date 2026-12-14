"""Editable single-column Figure 6 with the completed SiT correction sweep.
Baseline source: current paper revision b491378, 2026-11-13.

Each point is one generator: x = median Jacobian energy over its noises, y = mean DreamSim distance to the nearest ImageNet
training image (lower = closer to real images). Dot area = parameter count. Solid trails = our own training runs, darker =
later checkpoint. Dashed arrows = guidance (omega) or truncation (psi) on the same weights. Hollow circle = BigGAN-deep (JE on
pixels, not comparable in x); hollow diamond = provisional GAT-B/2 (still training).
Reads the retained baseline and completed SiT measurements from one minimal JSON input.
    python figure_sources/size_guidance_correction.py --paper-only
    python figure_sources/size_guidance_correction.py --paper-only --log
Text: tools/paper_fonts.py role sizes (printed pt; model names and axis title = label, trail/arrow notes = annotation,
legend = legend, figure title = title), the figure drawn at the column width. PAPER_FONT=heros|cmu writes a font option
to figures/font-options/ instead of the paper asset.
"""
import argparse, json, os, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools")); import paper_fonts as pf
parser = argparse.ArgumentParser(description="Rebuild Figure 6 with the completed SiT K0–4 measurements")
parser.add_argument("--data", type=Path, default=HERE/"data/size-guidance-correction.json")
parser.add_argument("--output", type=Path, default=ROOT/"figures")
parser.add_argument("--paper-only", action="store_true")
parser.add_argument("--log", action="store_true")
parser.add_argument("--palette", choices=("family", "ordered", "ordered-orange"), default="ordered-orange", help="ordered / ordered-orange (SiT orange instead of green): hues run green -> blue -> purple -> red from left to right (SiT, iMF, GAT, Drifting)")
parser.add_argument("--epochs", choices=("on", "off"), default="on", help="off: no epoch labels on the training trails")
parser.add_argument("--sit-xl", choices=("on", "off"), default="off", help="on: also Jorge's SiT-XL/2 (50 steps) point")
parser.add_argument("--sit", choices=("on", "off"), default="off", help="on: add Jorge's SiT-S/2 and SiT-B/2 sampling-step trails")
parser.add_argument("--border", choices=("on", "off"), default="off", help="SiT correction dots with (on) or without (off) a border")
args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
LOG = args.log
payload = json.loads(args.data.read_text()); D = payload["baseline"]
correction = payload["correction"]
assert correction["status"] == "complete" and correction["samples"] == 10000 and correction["total_nfe"] == 100
assert sorted((p["family"], p["K"]) for p in correction["points"]) == [("sit", k) for k in range(5)]
P, PARAMS, LAB, OFF = D["points"], D["params_M"], D["labels"], D["label_offsets"]
# no BigGAN-deep in this figure (its JE is in pixels, not comparable); the data file keeps it.
P = {m: v for m, v in P.items() if not m.startswith("BigGAN")}
D["arrows"] = [a for a in D["arrows"] if not a[0].startswith("BigGAN")]
OFF.update({"iMF-XL/2": [0, 11, "center"], "GAT-S/2 (ours, 20 ep)": [9, 14, "left"], "GAT-B/2": [12, -3, "left"], "Drifting-L": [0, -13, "center"], "GAT-XL/2": [9, -9, "left"]})
# Per-font hand placement. CMU's wider glyphs make a few names touch a trail, so only those names get their own offset (still next
# to their own dot, never moved across another series); the paper font and Heros use the offsets above.
FONT_KEY = os.environ.get("PAPER_FONT") or "current"   # "current" = the paper asset (DejaVu Sans)
OFF_FONT = {"cmu": {"iMF-B/2": [-12, 0, "right"], "iMF-XL/2": [14, -6, "left"]},
            "current": {"iMF-B/2": [-10, -7, "right"], "iMF-XL/2": [14, -6, "left"]},
            "heros": {"iMF-B/2": [-10, -7, "right"], "iMF-XL/2": [14, -6, "left"]}}
OFF.update(OFF_FONT.get(FONT_KEY, {}))
# With Jorge's SiT trails: a taller figure and these placements.
OFF_SIT = {"iMF-B/2": [-10, 5, "right"], "iMF-XL/2": [-36, 0, "right"], "GAT-B/2": [12, 2, "left"],
           "Drifting-B": [-10, 4, "right"], "Drifting-L": [11, -3, "left"], "GAT-XL/2": [12, -16, "left"]}
if args.sit == "on": OFF.update(OFF_SIT)
# "4 corrections" on ONE line, above-right of its dot, where the plot is empty (never split "4" from
# "corrections"; to the right it would reach the truncation dot). Same in every font.
K_OFF_FONT = {f: {4: (5, 9, "left")} for f in ("current", "heros", "cmu")}
K_OFF_SIT = {0: (-4, 8, "right"), 4: (0, -15, "center")}   # "4 corrections" under its dot; the SiT-XL/2 name sits to its right   # with Jorge's SiT: "no correction" left of its dot
K_TEXT_FONT = {}
# Labels say CFG, not ω / ψ; the caption gives the values (iMF ω = 8, GAT-XL/2 ψ = 0.3).
SHORT_TRAIN = {"our run, ω 1\nepoch 40 → 160": ("epoch 40→160", (6, 0, "left")), "our run, ω 8\nepoch 40 → 160": ("CFG\nepoch 40→160", (-6, 0, "right"))}
C = {"iMF": "#6639ba", "GAT": "#cf222e", "BigGAN": "#bc4c00", "Drifting": "#57ab5a"}   # the brighter green of the noise-selection figure
DARK = {"iMF": "#2e1461", "GAT": "#6e0b14"}
if args.palette.startswith("ordered"):   # left to right on the JE axis: SiT green, iMF blue, GAT purple, Drifting red
    C.update({"iMF": "#0969da", "GAT": "#8250df", "Drifting": "#cf222e"}); DARK.update({"iMF": "#0a3069", "GAT": "#3e1f79"})
S = 0.45  # dot-area scale for single-column width
def dot_area(params_m):   # ONE size rule for every series: area ~ sqrt(parameters), so the largest models stop crowding the plot
    return S * (8 + 4.5 * params_m ** 0.5)
area = lambda m: dot_area(next(v for k, v in PARAMS.items() if m == k or m.startswith(k.split(" (")[0] + ",")))
fam = lambda m: next(f for f in C if m.startswith(f))
mix = lambda a, b, t: tuple((1 - t) * x + t * y for x, y in zip(to_rgb(a), to_rgb(b)))
GUIDE = dict(lw=0.8, ls=(0, (3, 4)))
pf.setup(); FS, FA, FL, FT = pf.size("label"), pf.size("annotation"), pf.size("legend"), pf.size("title")   # printed pt per role
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(pf.TWO_THIRDS_IN if args.sit == "on" else pf.COLUMN_IN, 3.9 if args.sit == "on" else 3.5))
# Presentation steps: 1 iMF-B/2 training longer; 2 + GAT-S/2 training longer; 3 + larger models
# (iMF-XL/2, GAT-B/2, GAT-XL/2, Drifting-B/L); 4 + guidance. BigGAN is left out of every step (kept in the paper).
STEP = {}   # artist -> step it first appears in (None: paper only)
KEY = {}   # artist -> model it belongs to (step 4 fades everything that is not part of a guidance pair)
GUIDED = {"iMF-B/2", "iMF-XL/2", "GAT-XL/2"}
def tag(arts, k, model=None):
    for a in (arts if isinstance(arts, (list, tuple)) else [arts]): STEP[a] = k; KEY[a] = model
for t in D["train"]:
    f, m, pts = t["family"], t["model"], t["points"]
    k_t = 2 if m.startswith("GAT") else (4 if "ω 8" in t["label"] else 1)
    n0 = set(ax.get_children())
    ax.plot([p[0] for p in pts], [p[1] for p in pts], "-", color=C[f], lw=1.0, zorder=1)
    for k, (x, y, e) in enumerate(pts):
        u = k / (len(pts) - 1)
        ax.scatter([x], [y], s=area(m), color=mix(C[f], DARK[f], u), alpha=.35 + .65 * u, edgecolor="none", zorder=2)
    txt, (dx, dy, ha) = SHORT_TRAIN.get(t["label"], (t["label"], (6, 0, "left")))
    if m.startswith("GAT"): dy += 4   # clear of the iMF-B/2 name below it (wider in a serif font option)
    if args.epochs == "off": txt = ""   # no epoch labels; the CFG trail is named by its own "CFG" arrow label   # option: trails without epoch labels
    ax.annotate(txt, pts[0][:2], xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=FA, color=DARK[f])
    tag([c for c in ax.get_children() if c not in n0], k_t, "guided-trail" if k_t == 4 else m + " trail")
for a, b, txt in D["arrows"]:
    n0 = set(ax.get_children())
    ax.annotate("", P[b], P[a], arrowprops=dict(arrowstyle="-", color=C[fam(a)], **GUIDE, shrinkA=4, shrinkB=4), zorder=2)   # plain dashed link, no arrowhead
    txt = "ψ 0.4" if a.startswith("BigGAN") else ("truncation" if a.startswith("GAT") else "CFG")   # GAT-XL/2 ψ 0.3 is truncation
    lab = ("BigGAN-deep (pixel JE), " + txt) if a.startswith("BigGAN") else txt
    ax.annotate(lab, P[b], xytext=(-6, -1) if a.startswith("BigGAN") else (6, -2), ha="right" if a.startswith("BigGAN") else "left", textcoords="offset points", fontsize=FA, color=C[fam(a)], va="center")
    tag([c for c in ax.get_children() if c not in n0], None if a.startswith("BigGAN") else 4, "guidance")
POINT_STEP = lambda m: None if m.startswith("BigGAN") else (4 if ("ω" in m or "ψ" in m) else (1 if m == "iMF-B/2" else (2 if m.startswith("GAT-S") else 3)))
# A model dot that ends its training trail takes the trail's darkest colour, so the latest epoch reads darkest
#.
TRAIL_END = {t["model"] for t in D["train"] if t["model"] in P and abs(t["points"][-1][0] - P[t["model"]][0]) < 1e-9}
for m, (x, y) in P.items():
    n0 = set(ax.get_children())
    f = fam(m); prov = m == D["provisional"]["model"]; hollow = m.startswith("BigGAN") or prov
    ax.scatter([x], [y], s=area(m), marker="D" if prov else "o", color="white" if hollow else (DARK[f] if m in TRAIL_END else C[f]), edgecolor=C[f] if hollow else "none", linewidth=1.0 if hollow else 0,   # filled dots borderless, so the same model size draws the same size
                 zorder=3)
    if m in LAB:
        dx, dy, ha = OFF.get(m, (-8, 6, "right"))
        ax.annotate(LAB[m], (x, y), xytext=(dx * .7, dy * .8), textcoords="offset points", ha=ha, fontsize=FS, fontweight="bold", color=C[f])
    tag([c for c in ax.get_children() if c not in n0], POINT_STEP(m), m)
# CORRECTION TRAIL: edit its color, K-label offsets and marker size here.
CORRECTION_COLOR = {"ordered": "#1a7f37", "ordered-orange": "#d97a00"}.get(args.palette, "#0969da")
pts = sorted(correction["points"], key=lambda p:p["K"])
xx = [p["JE_median"] for p in pts]; yy = [p["DreamSim_NN_mean"] for p in pts]
n0 = set(ax.get_children())
ax.plot(xx, yy, color=CORRECTION_COLOR, **GUIDE, dash_capstyle="round", zorder=4)   # round dash ends, like the guidance arrows   # dashed: correction counts as guidance
for p in pts:
    color = mix({"ordered": "#dafbe1", "ordered-orange": "#fff1c2"}.get(args.palette, "#dbeafe"), CORRECTION_COLOR, .35+.65*p["K"]/4)
    ax.scatter(p["JE_median"], p["DreamSim_NN_mean"], s=dot_area(p["active_parameters"]/1e6),
               color=color, edgecolor=CORRECTION_COLOR if args.border == "on" else "none", linewidth=.6 if args.border == "on" else 0, zorder=5)
for k,offset in [(0,(0,8,"center")),(4,(8,-1,"left"))]:   # K=0 label above its dot: clear of the y axis and the iMF trail
    dx,dy,ha=(K_OFF_SIT if args.sit == "on" else K_OFF_FONT.get(FONT_KEY, {})).get(k, K_OFF_FONT.get(FONT_KEY, {}).get(k, offset))
    ax.annotate("no correction" if k == 0 else K_TEXT_FONT.get(FONT_KEY, {}).get(k, f"{k} corrections"), (xx[k],yy[k]), xytext=(dx,dy), textcoords="offset points", ha=ha, va="bottom" if k == 0 else ("bottom" if k == 4 else "center"), linespacing=1.0,
                fontsize=FA, color=CORRECTION_COLOR)
ax.annotate("SiT-XL/2", (xx[3], yy[3]) if args.sit == "on" else (xx[2], yy[2]), xytext=(8, 15) if args.sit == "on" else (-14, -2), textcoords="offset points", ha="left" if args.sit == "on" else "right", va="center",
            fontsize=FS, fontweight="bold", color=CORRECTION_COLOR)
# Keep the user's existing slide reveals unchanged: this new trail is paper-only.
tag([c for c in ax.get_children() if c not in n0], None, "correction")
# JORGE'S SiT (option --sit on, SiT-S/2 and SiT-B/2 sampling-step trails (Euler 5 -> 50 steps, no guidance),
# same JE units (median per latent dim) and DreamSim as every other point. Rows without a median (shards not yet readable)
# are skipped; figure_sources/data/sit-jorge.json keeps all 16.
if args.sit == "on":
    J = json.loads((Path(__file__).resolve().parent / "data" / "sit-jorge.json").read_text())
    for m, (dx, dy, ha) in [("SiT-S/2", (6, 6, "left")), ("SiT-B/2", (-6, -7, "right"))]:
        r = sorted([r for r in J["rows"] if r["model"] == m and r["cfg"] == 1.0 and r["je_median"]], key=lambda r: r["steps"])
        if not r: continue
        n0 = set(ax.get_children())
        ax.plot([q["je_median"] for q in r], [q["dreamsim_nn_mean"] for q in r], color=CORRECTION_COLOR, **GUIDE, dash_capstyle="round", zorder=1)   # dashed: sampling steps are an inference choice
        for k, q in enumerate(r):
            u = k / (len(r) - 1)
            ax.scatter(q["je_median"], q["dreamsim_nn_mean"], s=dot_area(J["params_M"][m]),
                       color=mix("#fff1c2", CORRECTION_COLOR, .35 + .65 * u), edgecolor="none", zorder=2)
        ax.annotate(m, (r[-1]["je_median"], r[-1]["dreamsim_nn_mean"]), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    va="center", fontsize=FS, fontweight="bold", color=CORRECTION_COLOR)
        if m == "SiT-S/2":
            ax.annotate(f"steps {r[0]['steps']}→{r[-1]['steps']}", (r[0]["je_median"], r[0]["dreamsim_nn_mean"]), xytext=(7, 0),
                        textcoords="offset points", ha="left", va="center", fontsize=FA, color=CORRECTION_COLOR)
        tag([c for c in ax.get_children() if c not in n0], None, m + " steps")
    # CFG trail: SiT-B/2 at 20 steps, CFG 1 -> 1.5 -> 2 -> 3 -> 4 (dashed: an inference trick); SiT-XL/2 at 50 steps
    n0 = set(ax.get_children())
    g = sorted([r for r in J["rows"] if r["model"] == "SiT-B/2" and r["steps"] == 20], key=lambda r: r["cfg"])
    ax.plot([q["je_median"] for q in g], [q["dreamsim_nn_mean"] for q in g], color=CORRECTION_COLOR, **GUIDE, dash_capstyle="round", zorder=1)
    for k, q in enumerate(g[1:]):
        ax.scatter(q["je_median"], q["dreamsim_nn_mean"], s=dot_area(J["params_M"]["SiT-B/2"]),
                   color=mix("#fff1c2", CORRECTION_COLOR, .5 + .5 * (k + 1) / (len(g) - 1)), edgecolor="none", zorder=2)
    ax.annotate("CFG", (g[-1]["je_median"], g[-1]["dreamsim_nn_mean"]), xytext=(7, 0), textcoords="offset points",
                ha="left", va="center", fontsize=FA, color=CORRECTION_COLOR)
    if args.sit_xl == "on":   # Jorge's SiT-XL/2 point: off in the paper until its scale is reconciled with the other SiT-XL/2 measurement (median JE 1.04 vs 3.72)
        xl = next(r for r in J["rows"] if r["model"] == "SiT-XL/2")
        ax.scatter(xl["je_median"], xl["dreamsim_nn_mean"], s=dot_area(J["params_M"]["SiT-XL/2"]), color=CORRECTION_COLOR,
                   edgecolor="none", zorder=2)
        ax.annotate("SiT-XL/2\n50 steps", (xl["je_median"], xl["dreamsim_nn_mean"]), xytext=(8, -9), textcoords="offset points",
                    ha="left", va="center", fontsize=FA, color=CORRECTION_COLOR, linespacing=1.0)
    tag([c for c in ax.get_children() if c not in n0], None, "SiT CFG + XL")
ax.set_xscale("log"); ax.grid(alpha=.25, lw=.5); ax.set_xlim(0.12 if args.sit == "on" else 1.15, 700 if args.sit == "on" else 420)
if LOG:
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
    lim = ax.get_ylim(); ax.set_yscale("log"); ax.set_ylim(lim)
    ax.yaxis.set_major_locator(FixedLocator([.26, .28, .30, .34, .38, .42])); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))
    ax.yaxis.set_minor_locator(NullLocator())
ax.set_xlabel("Jacobian energy (median, log)")
fig.suptitle("Training, size, guidance & correction", x=.13, y=.985, ha="left", fontweight="bold", fontsize=FT)
ax.set_title(pf.DIST_NN + " (lower = closer)" + (", log" if LOG else ""), loc="left", x={"cmu": -0.045}.get(FONT_KEY, 0),   # CMU's wider subtitle starts a little left of the axes so it stays inside the figure
              fontsize=FS, fontweight="normal", color="#424a53")   # a subtitle: regular weight (the title role is bold)
h = [Line2D([], [], color="#57606a", lw=1.0, marker="o", ms=3, label="training longer (darker = later)"),
     Line2D([], [], color="#57606a", **GUIDE, label="inference tricks")]
# one size entry, no numbers: a small and a large dot, "dot size: model size"
from matplotlib.legend_handler import HandlerTuple
SIZE_KEY = (Line2D([], [], ls="", marker="o", color="#8c959f", ms=dot_area(30) ** .5),
            Line2D([], [], ls="", marker="o", color="#8c959f", ms=dot_area(600) ** .5))
h += [SIZE_KEY]
baseline_handles = h.copy()
# (no separate correction legend entry: the trail is labelled on the plot and counts as an inference trick)
paper_legend = fig.legend(handles=h, labels=[x.get_label() if not isinstance(x, tuple) else "model size" for x in h], handler_map={tuple: HandlerTuple(ndivide=None, pad=.6)}, loc="lower center", frameon=False, fontsize=FL, ncol=2, columnspacing=1.0, handlelength=1.8, bbox_to_anchor=(.53, 0))
fig.subplots_adjust(left=.13, right=.98, top=.87, bottom=.235)
if args.sit == "on":   # the subtitle would run past the column edge: it becomes the y-axis label
    ax.set_title("", loc="left"); ax.set_ylabel(pf.DIST_NN, fontsize=FS)
    fig.subplots_adjust(left=.11, right=.98, top=.93, bottom=.24)
# Collision CHECK only.
touching = pf.clear_labels(ax, [t for t in ax.texts if t.get_text().strip()])
if touching: print("labels touching a line, dot or label:", touching)
stem = ("size_guidance_log" if LOG else "size_guidance") + ("_border" if args.border == "on" else "") + ("_noepochs" if args.epochs == "off" else "") + {"ordered": "_ordered", "family": "_family"}.get(args.palette, "")
stem += "_sit" if args.sit == "on" else ""
if os.environ.get("PAPER_FONT"):   # a font option: only the paper figure, into figures/font-options/
    if stem == "size_guidance": pf.save(fig, args.output/f"{stem}.pdf", asset_stem=stem)
    sys.exit(0)
pf.save(fig, args.output/f"{stem}.pdf"); fig.savefig(args.output/f"{stem}.svg"); fig.savefig(args.output/f"{stem}.png", dpi=300)
if not LOG and not args.paper_only and args.border == "off" and args.palette == "ordered-orange" and args.epochs == "on":
    paper_legend.remove()
    fig._suptitle.set_text("Train longer, larger model & guidance")
    fig.set_size_inches(pf.COLUMN_IN,3.55); fig.subplots_adjust(bottom=.24)
    fig.legend(handles=baseline_handles, loc="lower center", frameon=False, fontsize=FL, ncol=2,
               columnspacing=1.0, handlelength=1.8, bbox_to_anchor=(.53,0))
    for k in (1, 2, 3, 4):
        for a, first in STEP.items():
            a.set_visible(first is not None and first <= k)
            rel = KEY[a] == "guidance" or KEY[a] in GUIDED or any(KEY[a].startswith(g + ",") for g in GUIDED)
            trail = isinstance(KEY[a], str) and KEY[a].endswith(" trail")
            # step 3 (larger models) fades the training-longer trails; step 4 fades what guidance does not touch
            a.set_alpha(.15 if (k == 3 and trail) or (k == 4 and not rel) else None)
        fig.savefig(args.output/f"{stem}_step{k}.pdf")
    for a in STEP: a.set_visible(True)
print("wrote", stem)

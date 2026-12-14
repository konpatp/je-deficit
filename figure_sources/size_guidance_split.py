"""Figure 6 as TWO side-by-side panels, in two designs. Same data as size_guidance_correction.py
(size-guidance-correction.json + sit-jorge.json); the paper asset is unchanged.

x = median Jacobian energy (log), y = mean DreamSim distance to the nearest ImageNet training image (lower = closer to real
images); both panels share the y axis. Dot area = parameter count (one sqrt rule).

Design A, "by intervention":  left = training longer & model size (no guidance), right = inference tricks (every trick starts
                              from its base model).
Design B, "by family":        left = SiT (many inference tricks, room for more), right = the other generators (iMF, GAT, Drifting).

VISUAL LANGUAGE (owned once, here; the legend explains it):
  colour      model family  (SiT orange, iMF blue, GAT purple, Drifting red)
  line        one solid style for every trail; a trail's identity is its name + tag label, and each dot of an inference-trick trail
              carries its setting value (omega, sampling steps, K, psi, epoch) as a small label
  darkness    later / stronger / more steps along a trail
  dot area    model size    (dot_area, area ~ sqrt(parameters))

    python figure_sources/size_guidance_split.py --output DIR      # writes <stem>.pdf/.png/.svg for the 4 outputs below
Outputs: size_guidance_by_intervention and size_guidance_by_family (full text width, panels side by side), and *_stacked (ONE
column wide = half a page, panels stacked, each with its own x range). A width is drawn only if LABELS has a table for it.
Text: tools/paper_fonts.py role sizes (CMU Serif at apparent sizes); labels are hand-placed (LABELS), with no leader lines.
"""
import argparse, json, os, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as effects
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
from matplotlib.legend_handler import HandlerTuple

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "tools")); import paper_fonts as pf

FAMILY = {"SiT": "#d97a00", "iMF": "#0969da", "GAT": "#8250df", "Drifting": "#cf222e"}     # colour = model family
FAMILY_DARK = {"SiT": "#7a3f00", "iMF": "#0a3069", "GAT": "#3e1f79", "Drifting": "#6e0b14"}
TRAIN_LABEL = "training longer"   # the one line-style key entry: the top panel's trails are checkpoints of one model
S = 0.5


def dot_area(params_m):                      # ONE size rule for every series (as size_guidance_correction.py)
    return S * (8 + 4.5 * params_m ** 0.5)


mix = lambda a, b, t: tuple((1 - t) * x + t * y for x, y in zip(to_rgb(a), to_rgb(b)))


def ramp(family, u):
    """Light (start) to dark (later / stronger) in the family's hue."""
    return mix(mix(FAMILY[family], "#ffffff", .62), FAMILY_DARK[family], u) if u < .5 else mix(FAMILY[family], FAMILY_DARK[family], (u - .5) * 2)


def load(data_path):
    payload = json.loads(data_path.read_text()); B = payload["baseline"]; P = B["points"]; PM = B["params_M"]
    corr = sorted(payload["correction"]["points"], key=lambda p: p["K"])
    J = json.loads((HERE / "data/sit-jorge.json").read_text())
    jr = lambda m, **kw: sorted([r for r in J["rows"] if r["model"] == m and all(r[k] == v for k, v in kw.items())],
                                key=lambda r: r.get("steps", 0) if "cfg" in kw and kw["cfg"] == 1.0 else r["cfg"])
    # Every non-SiT dot is measured on ONE noise standard: the 10,000-noise set, sample < 10 per class (size_guidance_k10.py);
    # SiT dots and the SiT-XL correction trail are already on 10,000 noises.
    K = json.loads((HERE / "data/k10-measurements.json").read_text())
    P.update({n: v for n, v in K["points"].items() if n in P})
    P["GAT-S/2 (ours, 20 ep)"] = K["points"]["GAT-S/2 epoch 20"]; P["GAT-B/2"] = K["points"]["GAT-B/2 epoch 20"]
    pt = lambda m: tuple(P[m])
    train = {t["label"].split("\n")[0]: t for t in B["train"]}
    S_ = []
    add = lambda **k: S_.append(k)
    # --- models (base points) and training-longer trails
    add(name="iMF-B/2", fam="iMF", kind="train", pts=[tuple(p[:2]) for p in K["trails"]["iMF-B/2 ours ω 1"]], params=PM["iMF-B/2"], base=pt("iMF-B/2"))
    add(name="iMF-XL/2", fam="iMF", kind="base", pts=[pt("iMF-XL/2")], params=PM["iMF-XL/2"])
    add(name="GAT-S/2", fam="GAT", kind="train", pts=[tuple(p[:2]) for p in K["trails"]["GAT-S/2"]], params=PM["GAT-S/2 (ours, 20 ep)"])
    # GAT-B/2 gets a training trail like GAT-S/2: JE on the style code, epochs 4-20 (every 10,000 steps); its 20-epoch end IS the usual GAT-B/2 point
    add(name="GAT-B/2", fam="GAT", kind="train", pts=[tuple(p[:2]) for p in K["trails"]["GAT-B/2"]], params=PM["GAT-B/2"])
    add(name="GAT-XL/2", fam="GAT", kind="base", pts=[pt("GAT-XL/2")], params=PM["GAT-XL/2"])
    add(name="Drifting-B", fam="Drifting", kind="base", pts=[pt("Drifting-B")], params=PM["Drifting-B"])
    add(name="Drifting-L", fam="Drifting", kind="base", pts=[pt("Drifting-L")], params=PM["Drifting-L"])
    # SiT base models = the 50-step point of Jorge's step trails; SiT-XL/2 = the K = 0 point of the correction trail
    for m in ("SiT-S/2", "SiT-B/2"):
        r50 = next(r for r in J["rows"] if r["model"] == m and r["steps"] == 50 and r["cfg"] == 1.0 and "cfg" not in r["run"])
        training = json.loads((HERE / "data/sit-training.json").read_text())
        checkpoints = sorted([r for r in training["rows"] if r["model"] == m], key=lambda r: r["checkpoint_step"])
        add(name=m, fam="SiT", kind="train",
            pts=[(r["je_median"], r["dreamsim_nn_mean"]) for r in checkpoints] + [(r50["je_median"], r50["dreamsim_nn_mean"])],
            params=J["params_M"][m])
    add(name="SiT-XL/2", fam="SiT", kind="base", pts=[(corr[0]["JE_median"], corr[0]["DreamSim_NN_mean"])],
        params=corr[0]["active_parameters"] / 1e6)
    # --- inference tricks (each starts at its base point, first dot = base)
    add(name="iMF-B/2", fam="iMF", kind="cfg", pts=[pt("iMF-B/2"), pt("iMF-B/2, ω 8")], params=PM["iMF-B/2"], tag="CFG", vals=["CFG 1", "8"])
    add(name="iMF-XL/2", fam="iMF", kind="cfg", pts=[pt("iMF-XL/2"), pt("iMF-XL/2, ω 8")], params=PM["iMF-XL/2"], tag="CFG", vals=["CFG 1", "8"])
    add(name="GAT-XL/2", fam="GAT", kind="truncation", pts=[pt("GAT-XL/2"), pt("GAT-XL/2, ψ 0.3")], params=PM["GAT-XL/2"], tag="truncation ψ", vals=["1", "0.3"])
    add(name="SiT-XL/2", fam="SiT", kind="correction", pts=[(p["JE_median"], p["DreamSim_NN_mean"]) for p in corr],
        params=[p["active_parameters"] / 1e6 for p in corr], tag="correction K", vals=["0"] + [f'{p["K"]:g}' for p in corr[1:]])
    for m in ("SiT-S/2", "SiT-B/2"):
        r = sorted([r for r in J["rows"] if r["model"] == m and r["cfg"] == 1.0 and r["je_median"] and "cfg" not in r["run"]],
                   key=lambda r: r["steps"])
        add(name=m, fam="SiT", kind="steps", pts=[(q["je_median"], q["dreamsim_nn_mean"]) for q in r], params=J["params_M"][m],
            tag="sampling steps", vals=[f'{r[0]["steps"]:g}', f'{r[1]["steps"]:g}', None, None, f'{r[4]["steps"]:g}'])   # the 20- and 25-step dots land within a few points of the 50-step one: only the endpoint is labelled
    # Released XL CFG is a different checkpoint/cohort from the correction pair.
    # Draw only this sweep's five measured points, with no link to another trail.
    xl = json.loads((HERE / "data/sit-xl-cfg.json").read_text())
    xg = sorted(xl["rows"], key=lambda row: row["cfg"])
    add(name="SiT-XL/2", fam="SiT", kind="cfg",
        pts=[(q["JE_median"], q["DreamSim_NN_mean"]) for q in xg],
        params=xl["params_M"], tag="CFG (released)", vals=["CFG 1"] + [f'{q["cfg"]:g}' for q in xg[1:]])
    return S_


# which series each panel shows, per design: (kind filter) and its SiT / not-SiT split
PANELS = {
    "intervention": [("Training longer & model size", lambda s: s["kind"] in ("base", "train")),
                     ("Inference tricks", lambda s: s["kind"] in ("cfg", "truncation", "correction", "steps"))],
    "family": [("SiT", lambda s: s["fam"] == "SiT"),
               ("iMF, GAT and Drifting", lambda s: s["fam"] != "SiT")],
}
# Direct labels, hand-placed per (design, width, panel title): key -> (dx, dy, ha, dot index) in points from that dot.
from size_guidance_split_labels import LABELS, XLIMS, YLIM, WIDTH_RATIOS, STACK_HEIGHT, YLIM_STACK, STACK_RATIO   # replaced below once placements are final


KEY_COLS = 3   # a key is three entries wide: a column is only 3.3 in


def panel_key(series):
    """(handle, label) entries of the key for exactly the series drawn: the solid "training longer" line when the panel's trails are
    checkpoints, the 'darker' ramp (worded by what darkens) and the dot-size scale. Derived from the data, so a panel's key cannot
    list an encoding it does not draw or miss one it does. Inference-trick trails need no line entry: they are named and their dots carry values."""
    kinds = {x["kind"] for x in series} - {"base"}
    trained = kinds <= {"train"}
    entries = [(Line2D([], [], color="#57606a", lw=1.2), TRAIN_LABEL)] if trained else []
    dark = "later" if trained else "stronger"
    ramp_dots = tuple(Line2D([], [], ls="", marker="o", color=ramp("GAT", u), ms=3.4) for u in (0, 1))
    size_dots = tuple(Line2D([], [], ls="", marker="o", color="#8c959f", ms=dot_area(m) ** .5) for m in (30, 600))
    return entries + [(ramp_dots, "darker = " + dark), (size_dots, "model size")]


def draw_panel(ax, series, labels, fs, fa, parts):
    """Draw one panel; `parts` collects (artist, series name, series kind) so reveal steps can hide whole series."""
    for s in series:
        fam, kind = s["fam"], s["kind"]
        pts = s["pts"]; params = s["params"] if isinstance(s["params"], list) else [s["params"]] * len(pts)
        if len(pts) > 1:
            parts += [(a, s["name"], kind) for a in ax.plot([p[0] for p in pts], [p[1] for p in pts], color=FAMILY[fam], lw=1.0 if kind == "train" else (1.1 if kind == "correction" else .9),
                    ls=(0, (3.0, 1.8)) if kind == "correction" else "-", dash_capstyle="round", solid_capstyle="round", zorder=1)]   # the SiT-XL/2 correction trail is dashed, the released-CFG trail solid: two same-hue trails side by side stay distinguishable
        for k, p in enumerate(pts):
            n_ramp = len(pts) + ("base" in s)      # a trail with a separately drawn released checkpoint ends its ramp at that dot
            u = k / (n_ramp - 1) if n_ramp > 1 else None
            if kind == "base":
                c = FAMILY[fam]
            elif kind == "steps":
                c = ramp(fam, u)                       # darker = more steps
            else:
                c = ramp(fam, u)
            parts.append((ax.scatter([p[0]], [p[1]], s=dot_area(params[k]), color=c, edgecolor="none", zorder=3 if kind == "base" else 2 + 1 / (1 + dot_area(params[k]) / 10)),   # smaller dots on top: a coincident small dot (GAT-S/2 epoch 20 under GAT-B/2 epoch 8) is never hidden
 s["name"], kind))
        if kind == "train" and "base" in s:            # the released checkpoint of the same model, drawn on its own
            parts.append((ax.scatter([s["base"][0]], [s["base"][1]], s=dot_area(s["params"]), color=ramp(fam, 1), edgecolor="none", zorder=3), s["name"], kind))
    for key, (dx, dy, ha, *rest) in labels.items():    # key "name|kind" = the series' tag (CFG ω, steps ...); "name|kind#n" = its bold name; "name|kind@i" = the value of its i-th dot
        value = "@" in key; bold = key.endswith("#n"); link = key.endswith("#link")   # "#link": an empty label whose leader joins a shared name to a second trail
        name, kind = key.split("#")[0].split("@")[0].split("|")
        s = next(x for x in series if x["name"] == name and x["kind"] == kind)
        at = int(key.split("@")[1]) if value else rest[0]
        p = s["pts"][at]
        txt = s["vals"][at] if value else "" if link else s.get("tag") if not bold else name
        c = FAMILY_DARK[s["fam"]] if not (bold or link) else FAMILY[s["fam"]]
        leader = dict(arrowstyle="-", lw=.5, color=c, shrinkA=1, shrinkB=4, relpos=(0, .5)) if "leader" in rest else None   # a thin leader where no free spot touches the trail
        t = ax.annotate(txt, p, xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=fs if bold else fa,
                        fontweight="bold" if bold else "normal", color=c, zorder=6, arrowprops=leader)
        parts.append((t, name, kind))
        t.set_path_effects([effects.withStroke(linewidth=1.8, foreground="white")])   # white halo: a label may cross a faint grid line or dash


def render(design, width_key, series, labels_for, out, xlims, ylim):
    # User-approved compact stacked layout; preserve legacy/full-width views.
    if design == 'intervention' and width_key == 'col':
        from matplotlib import font_manager
        from size_guidance_compact import render as compact_render
        for font in (HERE/'fonts').glob('*.otf'):
            font_manager.fontManager.addfont(str(font))
        original_roles = pf.ROLES
        with plt.rc_context():
            pf.ROLES = {role: .90*size for role,size in original_roles.items()}
            try:
                pf.setup()
                return compact_render(series,labels_for,FAMILY,FAMILY_DARK,pf)
            finally:
                pf.ROLES = original_roles
    # Portable bundle: use the retained manuscript fonts.
    from matplotlib import font_manager
    for font in (HERE / "fonts").glob("*.otf"):
        font_manager.fontManager.addfont(str(font))
    pf.setup()
    FS, FA, FL, FT = pf.size("label"), pf.size("annotation"), pf.size("legend"), pf.size("title")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    stacked = width_key == "col"      # one column wide, panels stacked (half page)
    width = pf.COLUMN_IN if stacked else (pf.THREE_QUARTERS_IN if width_key == "w75" else pf.TEXT_IN)
    H = STACK_HEIGHT[design] if stacked else 3.9
    ROW, XB, TITLE, GAP = .185, .40, .30, .12   # stacked layout, inches: one key row, tick + x-label block, title, space under a key
    if stacked:   # each panel is self-contained: its own y label and a key under it listing ONLY that panel's encodings
        fig = plt.figure(figsize=(width, H))
        picks = [pick for _, pick in PANELS[design]]
        keys = [panel_key([s for s in series if pick(s)]) for pick in picks]
        rows = [-(-len(k) // KEY_COLS) for k in keys]
        ax_total = H - .03 - sum(TITLE + XB + r * ROW + GAP for r in rows) + GAP
        axes, top = [], H - .03
        for r, share in zip(rows, STACK_RATIO[design]):     # the axes share the page height by STACK_RATIO
            ax_h = ax_total * share / sum(STACK_RATIO[design]); y0 = top - TITLE - ax_h
            axes.append(fig.add_axes([.155, y0 / H, .835, ax_h / H]))  # keep the shared DreamSim y label inside the PDF edge
            top = y0 - XB - r * ROW - GAP
    else:
        fig, axes = plt.subplots(1, 2, figsize=(width, H), sharey=True, gridspec_kw={"width_ratios": WIDTH_RATIOS.get((design, width_key), (1, 1))})
    fig._parts = {}
    for i, (ax, (title, pick), xl) in enumerate(zip(axes, PANELS[design], xlims)):
        fig._parts[i] = []
        draw_panel(ax, [s for s in series if pick(s)], labels_for[title], FS, FA, fig._parts[i])
        ax.set_xscale("log"); ax.set_xlim(*xl); ax.set_ylim(*(YLIM_STACK[design][i] if stacked else ylim)); ax.grid(alpha=.25, lw=.5)
        ax.set_title(title, loc="left", fontsize=FT, fontweight="bold")
        ax.set_xlabel("Jacobian energy (median, log)")
        if stacked:
            ax.set_ylabel(pf.DIST_NN)
            ax.legend(*zip(*keys[i]), loc="upper left", ncol=KEY_COLS, bbox_to_anchor=(-.175, 0), frameon=False, fontsize=FL, columnspacing=.8,
                      handlelength=1.8, handletextpad=.5, borderpad=0, handler_map={tuple: HandlerTuple(ndivide=None, pad=.5)},
                      bbox_transform=ax.transAxes + ScaledTranslation(0, -XB - .02, fig.dpi_scale_trans))
    if not stacked:   # side by side: the panels share the y axis and ONE key
        axes[0].set_ylabel(pf.DIST_NN)
        handles, labels = zip(*panel_key(series))
        fig.legend(handles, labels, loc="lower center", ncol=4 if width_key == "full" else 3, bbox_to_anchor=(.5, 0), frameon=False, fontsize=FL,
                   columnspacing=1.2, handlelength=2.4, handler_map={tuple: HandlerTuple(ndivide=None, pad=.5)})
        fig.subplots_adjust(left=.085 if width_key == "full" else .11, right=.99, top=.93, bottom=.27 if width_key == "full" else .33, wspace=.06)
    touching = pf.clear_labels(axes[0], [t for t in axes[0].texts if t.get_text().strip()]); touching.update(
        pf.clear_labels(axes[1], [t for t in axes[1].texts if t.get_text().strip()]))
    if touching: print(f"[{design} {width_key}] labels touching:", touching)
    return fig


# Presentation reveal steps of the stacked design A.
# Same frame at every step (hidden parts keep their place); the last step is the paper figure. Step of each lower-panel series:
REVEAL_A = {("SiT-S/2", "steps"): 2, ("SiT-B/2", "steps"): 2, ("SiT-XL/2", "cfg"): 2, # 2: SiT trails
            ("iMF-B/2", "cfg"): 3, ("iMF-XL/2", "cfg"): 3,                 # 3: + iMF CFG
            ("GAT-XL/2", "truncation"): 4, ("SiT-XL/2", "correction"): 4}                              # 4: + truncation, corrections


def reveal_steps(fig, out_stem, directory):
    top, bottom = fig.axes[0], fig.axes[1]
    assert {(n, k) for _, n, k in fig._parts[1]} == set(REVEAL_A), "REVEAL_A must cover exactly the lower panel's series"
    for k in (1, 2, 3, 4):
        bottom.set_visible(k >= 2)            # step 1: the top panel only
        for decoration in getattr(fig, "_compact_bottom_decoration", []):
            decoration.set_visible(k >= 2)
        for artist, name, kind in fig._parts[1]:
            artist.set_visible(REVEAL_A[(name, kind)] <= k)
        fig.savefig(directory / f"{out_stem}_step{k}.pdf", metadata={"CreationDate": None, "ModDate": None}); print("wrote", f"{out_stem}_step{k}")
    bottom.set_visible(True)
    for decoration in getattr(fig, "_compact_bottom_decoration", []):
        decoration.set_visible(True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=HERE / "data/size-guidance-correction.json")
    ap.add_argument("--output", type=Path, default=ROOT / "figures")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    series = load(args.data)
    L = LABELS
    for design, stem in (("intervention", "size_guidance_by_intervention"), ("family", "size_guidance_by_family")):
        for width_key, suffix in (("full", ""), ("col", "_stacked")):
            if (design, width_key) not in LABELS:   # a width with no hand-placed labels is not drawn
                continue
            name = stem + suffix
            if args.only and name not in args.only:
                continue
            fig = render(design, width_key, series, L[(design, width_key)], args.output, XLIMS.get((design, width_key), XLIMS[design]), YLIM)
            if os.environ.get("SPLIT_DEBUG"):   # layout iteration: PNG only, no gate (the real run is gated by pf.save)
                fig.savefig(args.output / f"{name}.png", dpi=220); plt.close(fig); continue
            if os.environ.get("PAPER_FONT"):
                pf.save(fig, args.output / f"{name}.pdf", asset_stem=name)
            else:
                pf.save(fig, args.output / f"{name}.pdf"); fig.savefig(args.output / f"{name}.png", dpi=300)
                fig.savefig(args.output / f"{name}.svg")
                if design == "intervention" and suffix: reveal_steps(fig, name, args.output)
            plt.close(fig); print("wrote", name)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE)); main()

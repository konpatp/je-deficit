"""Appendix figure `figures/drift_codes.pdf`:
Drifting's discrete codes carry the stretch. Single column, Figure 6 style. Reads only data/ (copied from
lipschitz-diffusion out/paper-plan/ns-drift: ds-sens-drift-{b,l}/summary.json, ns-drift-{b,l}/perceptual-by-{joint,noise}.csv,
per-image noise/code JE of the 100,000 pairs per model).
(a) the codes set the image: DreamSim distance between two images that share codes vs share the noise (crossed design).
(b) the codes carry the stretch: per-image JE of the noise part vs the code part.
(c) so selection must use the joint energy: DreamSim to nearest training image per decile, ranked by joint vs noise-only JE.
    python3 figures/drift-codes/build_drift_codes.py          # paper asset
    PAPER_FONT=heros|cmu python3 figures/drift-codes/build_drift_codes.py   # font option -> figures/font-options/
Text sizes come from tools/paper_fonts.py (printed pt per role; the figure is drawn at its printed column width)."""
import csv, json, os, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; ROOT = HERE.parents[1]; D = HERE / "data"
sys.path.insert(0, str(ROOT / "tools")); import paper_fonts as pf
C = {"b": "#57ab5a", "l": "#1a7f37"}; NAME = {"b": "Drifting-B", "l": "Drifting-L"}
plt.rcdefaults(); pf.setup(); plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(pf.COLUMN_IN, 4.3)); gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], width_ratios=[1.3, 1], hspace=.8, wspace=.45)
# (a)
ax = fig.add_subplot(gs[0, 0]); w = .46
for i, m in enumerate("bl"):
    s = json.loads((D / f"sensitivity_{m}.json").read_text())
    v = [s["dreamsim_distance_noise_differs_codes_shared"], s["dreamsim_distance_codes_differ_noise_shared"]]
    b = ax.bar(np.arange(2) + (i - .5) * w, v, w, color=C[m], label=NAME[m])
    for x, y in zip(np.arange(2) + (i - .5) * w, v): ax.text(x, y + .01, f"{y:.2f}", ha="center", fontsize=pf.size("annotation"))
ax.set_xticks([0, 1]); ax.set_xticklabels(["new\nnoise", "new\ncodes"]); ax.set_ylim(0, .72)
ax.set_title("(a) codes set\nthe image", loc="left"); ax.set_ylabel("DreamSim distance\nafter resampling")
# (b)
ax = fig.add_subplot(gs[0, 1])
allv = np.concatenate([np.load(D / f"je_parts_{m}.npz")[k] for m in "bl" for k in ("noise", "code")])
bins = np.logspace(*np.log10(np.percentile(allv[allv > 0], [.2, 99.8])), 50)
for m in "bl":
    z = np.load(D / f"je_parts_{m}.npz")
    for k, ls in (("noise", ":"), ("code", "-")):
        ax.hist(z[k], bins=bins, histtype="step", lw=1.2, color=C[m], ls=ls)
ax.set_ylim(0, ax.get_ylim()[1] * 1.18)   # headroom so the "noise" / "codes" names clear the histogram peaks
ax.set_xscale("log"); ax.set_yticks([]); ax.set_xlabel("per-image JE (log)")
ax.text(.05, .92, "noise", transform=ax.transAxes, fontsize=pf.size("annotation"), color="#57606a"); ax.text(.66, .92, "codes", transform=ax.transAxes, fontsize=pf.size("annotation"), color="#57606a")
ax.set_title("(b) JE per\npart", loc="left")
# (c)
ax = fig.add_subplot(gs[1, :])
x = np.arange(1, 11)
for m in "bl":
    for k, ls, lab in (("joint", "-", "ranked by joint JE"), ("noise", "--", "by noise JE only")):
        y = [float(r["dreamsim_nn"]) for r in csv.DictReader(open(D / f"buckets_by_{k}_{m}.csv")) if r["bucket"].isdigit()]
        ax.plot(x, y, "o" + ls, color=C[m], ms=2.4, lw=1.2, label=f"{NAME[m]}, {lab}")
ax.set_xticks([1, 5, 10]); ax.set_xlabel("JE decile within class (1 = lowest-JE noises)"); ax.set_ylabel(pf.DIST_NN + " ↓"); ax.grid(alpha=.25, lw=.5)
ax.set_title("(c) so noise selection\nmust use the joint energy", loc="left")   # two lines: the title role is 8 pt bold
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], color="#57606a", lw=1.2, label="ranked by joint JE"), Line2D([], [], color="#57606a", lw=1.2, ls="--", label="ranked by noise JE only")],
          frameon=False, loc="lower right", handlelength=2.2)
fig.legend(handles=[Line2D([], [], color=C[m], lw=4, label=NAME[m]) for m in "bl"], loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(.55, 1.0))
fig.subplots_adjust(left=.19, right=.95, top=.85, bottom=.11)
pf.save(fig, ROOT / "figures" / "drift_codes.pdf")
if not os.environ.get("PAPER_FONT"): fig.savefig(HERE / "drift_codes.png", dpi=300)
print("ok")

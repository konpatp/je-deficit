"""JE_Delta illustration: a one-step generator x = z - u_theta(z) starts as the identity
map (u = 0, J = I); training adds a non-trivial Jacobian. JE_Delta = ||J_K - J_0||_F^2 / d = ||J - I||_F^2 / d counts only what
training added. Schematic matrices (d = 12), not a measured Jacobian.
    python figures/je-delta/build_je_delta.py  -> figures/je-delta/je_delta.{pdf,png}"""
import sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE.parents[1] / "tools")); import paper_fonts as pf
pf.setup()
d = 12; rng = np.random.default_rng(3)
J0 = np.eye(d)
# trained: identity plus a learned part with structure (low-rank stretch along a few directions + local mixing)
U = rng.normal(size=(d, 2)); V = rng.normal(size=(d, 2))
learned = 0.9 * U @ V.T / np.sqrt(d) + 0.35 * (np.eye(d, k=1) - np.eye(d, k=-1)) + 0.15 * rng.normal(size=(d, d))
JK = J0 + learned
fig, axes = plt.subplots(1, 3, figsize=(pf.COLUMN_IN, 1.62))   # drawn at the printed width: every font prints at its paper size
lim = np.abs(np.r_[JK.ravel(), learned.ravel()]).max()
panels = [(J0, r"$J_{\theta_0}(z) = I$", "start: copies\nthe noise"),
          (JK, r"$J_{\theta_K}(z)$", "after training"),
          (JK - J0, r"$J_{\theta_K}(z) - I$", "how far training\nmoved it")]
for ax, (M, title, sub) in zip(axes, panels):
    ax.imshow(M, cmap="RdBu_r", vmin=-lim, vmax=lim, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([]); [s.set_color("#8c959f") for s in ax.spines.values()]
    ax.set_title(title, fontsize=pf.size("label"), pad=5)
    ax.text(.5, -.06, sub, transform=ax.transAxes, ha="center", va="top", fontsize=pf.size("annotation"), color="#57606a", linespacing=1.1)
fig.text(.5, .02, r"$\mathrm{JE}_\Delta = \|J_{\theta_K} - J_{\theta_0}\|_F^2/d = \|J - I\|_F^2/d$",
         ha="center", va="bottom", fontsize=pf.size("label"))
fig.subplots_adjust(left=.01, right=.99, top=.84, bottom=.36, wspace=.12)
pf.save(fig, HERE / "je_delta.pdf"); fig.savefig(HERE / "je_delta.png", dpi=300); print("wrote je_delta")

#!/usr/bin/env python3
"""
Corrected Figure 2 for Technical_Perspective_NaturalSelection_ERM.md

Metric: regime trajectory τ = log( (N̂e/Ne*)_ep20 / (N̂e/Ne*)_ep2 )
        τ > 0: ratio grew → selection-dominant sustained → low gen gap
        τ < 0: ratio fell → threshold crossing → high gen gap

Data from evograd_cifar10_experiments.py, SEED=42, n_train=50K,
Adam lr=1e-3, 20 epochs. Ratios printed at metric_epochs={2, 20}.
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
import os

matplotlib.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
})

SAVE_DIR = os.path.join(
    os.path.dirname(__file__), "figures"
)
os.makedirs(SAVE_DIR, exist_ok=True)

# ── Data collected from terminal output of evograd_cifar10_experiments.py ──
# Columns: (label_noise, ratio_ep2, ratio_ep20, val_loss_ep20)
# val_loss = validation cross-entropy at epoch 20
DATA = [
    (0.00,  3.460,  10.995, 1.193),
    (0.10,  9.368,  10.222, 1.400),
    (0.20, 21.093,  10.848, 1.468),
    (0.40, 43.154,   0.419, 1.904),
    (0.60, 49.297,   2.153, 1.905),
]

# ── Compute τ ───────────────────────────────────────────────────────────────
def compute_tau(r2, r20):
    return float(np.log(r20 / r2))

complete = [(n, r2, r20, g) for n, r2, r20, g in DATA
            if r2 is not None and r20 is not None and g is not None]

if len(complete) < len(DATA):
    print(f"WARNING: only {len(complete)}/{len(DATA)} rows complete. "
          "Edit DATA above with missing values then re-run.")

noise_arr   = np.array([d[0] for d in complete])
tau_arr     = np.array([compute_tau(d[1], d[2]) for d in complete])
gap_arr     = np.array([d[3] for d in complete])

r_val, p_val = pearsonr(tau_arr, gap_arr)

print(f"\nData used ({len(complete)} conditions):")
print(f"  {'η':>5}  {'ratio ep2':>11}  {'ratio ep20':>11}  "
      f"{'τ':>7}  {'val loss':>9}")
for row, t, g in zip(complete, tau_arr, gap_arr):
    n, r2, r20, _ = row
    print(f"  {n*100:4.0f}%  {r2:11.3f}  {r20:11.3f}  "
          f"{t:+7.3f}  {g:9.4f}")
print(f"\nPearson r(τ, val_loss) = {r_val:.4f},  p = {p_val:.4f}")

# ── Plot ────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(5.8, 4.6))

sc = ax.scatter(tau_arr, gap_arr,
                c=noise_arr, cmap="YlOrRd",
                s=110, zorder=5,
                vmin=0.0, vmax=0.60,
                edgecolors="k", linewidths=0.7)

for (n, r2, r20, g), t in zip(complete, tau_arr):
    ax.annotate(f"  {n*100:.0f}%",
                xy=(t, g), xytext=(4, 3),
                textcoords="offset points",
                fontsize=8.5, color="k")

# OLS regression line
z = np.polyfit(tau_arr, gap_arr, 1)
x_lo = tau_arr.min() - 0.35
x_hi = tau_arr.max() + 0.25
x_line = np.linspace(x_lo, x_hi, 200)
ax.plot(x_line, np.poly1d(z)(x_line), "k--", lw=1.3, alpha=0.75,
        label=f"OLS fit")

ax.axvline(0, color="0.55", lw=0.9, ls=":", zorder=2)

ax.set_xlabel(
    r"Regime trajectory  "
    r"$\tau = \log\!\left("
    r"\frac{(\hat{N}_e/N_e^*)_{\mathrm{ep.20}}}"
    r"{(\hat{N}_e/N_e^*)_{\mathrm{ep.2}}}"
    r"\right)$",
    labelpad=6
)
ax.set_ylabel("Validation loss at epoch 20  (cross-entropy, nats)")

ax.set_title(
    f"$\\hat{{N}}_e/N_e^*$ trajectory predicts validation loss\n"
    f"Pearson $r = {r_val:.3f}$,  $p = {p_val:.3f}$  ($n = {len(complete)}$)",
    pad=8
)

cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
cbar.set_label("Label noise $\\eta$", labelpad=4)
cbar.set_ticks([0.0, 0.10, 0.20, 0.40, 0.60])
cbar.ax.set_yticklabels(["0%", "10%", "20%", "40%", "60%"])

ax.legend(loc="upper right", framealpha=0.85)
ax.grid(True, lw=0.4, alpha=0.4)

plt.tight_layout()

for ext in ("pdf", "png"):
    fpath = os.path.join(SAVE_DIR, f"figure2_h2_vs_gengap.{ext}")
    fig.savefig(fpath, dpi=200, bbox_inches="tight")
    print(f"Saved: {fpath}")

plt.close(fig)
print("Done.")

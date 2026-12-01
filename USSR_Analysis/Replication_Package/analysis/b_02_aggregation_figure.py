# ==============================================================================
# b_02_aggregation_figure.py
# Figure: detection rate of the republic-level test vs the Union-level statistics across spillover strengths.
# Saved as PNG/PDF with title and notes drawn on, and as a Word copy with title and notes as text (as in s1_03).
# Run after b_01_aggregation_experiment.py.
#
# Michael Nahhas, 2026-10-10; notes and Word copy added 2026-10-15; note text cleaned 2026-12-01
# ==============================================================================

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import analysis_functions as af
import common

OUTDIR = common.OUT / "bridge"
INK, MUTED = "#0b0b0b", "#52514e"

d = pd.read_csv(common.OUT / "bridge" / "SIMULATIONS_aggregation_experiment.csv")
C = sorted(d.c.unique()); null = d[d.c == 0]
S = {"rep_z": "Republic-level spillover test", "agg_ac1": "Aggregate autocorrelation", "csd_ac1_trend": "Rising autocorrelation (CSD)",
     "csd_var_trend": "Rising variance (CSD)", "agg_persistence": "Aggregate self-excitation", "agg_fano": "Aggregate dispersion",
     "pairwise_sync": "Same-week synchrony", "sync_change": "Rising synchrony"}
pw = {k: [float(np.mean(d[d.c == c][k] > np.quantile(null[k], .95))) for c in C] for k in S}
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.axvspan(C[1], C[2], color="#ecebe7", lw=0, zorder=0)
ax.text((C[1] + C[2]) / 2, 0.36, "Range\nestimated\nfrom the\ndata", ha="center", va="center", fontsize=7.5, color="#52514e")
ax.axhline(0.05, color="#8a8984", lw=0.8, ls=(0, (3, 3)), zorder=1)
ax.text(0.004, 0.015, "5% false-positive rate", va="center", fontsize=7.5, color="#52514e")
for k in S:
    if k != "rep_z":
        ax.plot(C, pw[k], color="#b5b3ad", lw=1.4, marker="o", ms=3.5, zorder=2)
ax.plot(C, pw["rep_z"], color="#2a78d6", lw=2.2, marker="o", ms=5, zorder=3, mec="white", mew=1.2)
x_lab = C[-1] + 0.004
ax.text(x_lab, pw["rep_z"][-1], "  Republic-level spillover test", va="center", fontsize=8, color="#0b0b0b", fontweight="bold")
for k in ["agg_fano", "csd_var_trend"]:
    ax.text(x_lab, pw[k][-1], "  " + S[k], va="center", fontsize=7.5, color="#52514e")
ax.text(C[2] + 0.013, 0.50, "Other Union-level and synchrony\nstatistics (5 more, gray)", fontsize=7.5, color="#52514e", va="center")
ax.set_xticks(C, ["None"] + [f"{c:.2f}" for c in C[1:-1]] + [f"{C[-1]:.2f}\n(2x estimate)"]); ax.set_xlim(-0.01, C[-1] + 0.012)
ax.set_ylim(0, 1.05); ax.set_ylabel("Detection rate"); ax.set_xlabel("Strength of neighbor-to-neighbor spillover in simulated histories")
ax.grid(axis="y", color="#e3e2de", lw=0.6); ax.set_axisbelow(True)
fig.tight_layout(); fig.subplots_adjust(right=0.70)

TITLE = "Aggregation experiment: spillover visible at the republic level, invisible in Union aggregates"
n = d.groupby("c").size()
NOTE = ("Notes: Detection rate = share of simulated weekly histories (1987–1991) in which a statistic exceeds its own 95th "
        "percentile in the histories without spillover, so every statistic has a 5% false-positive rate at zero spillover. "
        "Histories are simulated from the republic-week negative binomial model fitted to the Beissinger demonstrations "
        "(own lags 1–2, republic and week fixed effects), with the neighbor-to-neighbor coefficient held at "
        f"0, {C[1]:.3f} (estimate with co-reported events removed), {C[2]:.3f} (main estimate), and {C[3]:.3f} (twice the "
        f"main estimate); {', '.join(str(n[c]) for c in C)} histories. The shaded band marks the range estimated from the "
        "data. Blue: the republic-level spillover test (Stage 2). Gray: seven Union-level and cross-republic statistics "
        "(lag-1 autocorrelation, rising autocorrelation, rising variance, self-excitation, dispersion, same-week synchrony, "
        "rising synchrony). Week effects are refit at each spillover strength, so every history follows the observed "
        "Union-wide path, and the RSFSR, which has no regional neighbors, keeps its observed series; the unpinned check (Table 6, Panel C) relaxes both.\n"
        "Source: Author's calculations using Beissinger (2002).")
# Word version first: plain figure, with the title and notes as Word text
fig.savefig(OUTDIR / "FIGURE_aggregation_experiment_plain.png", dpi=300, bbox_inches="tight")
af.figure_docx(str(OUTDIR / "FIGURE_aggregation_experiment_plain.png"), TITLE, NOTE.split("\n"), str(OUTDIR / "FIGURE_aggregation_experiment.docx"))
os.remove(OUTDIR / "FIGURE_aggregation_experiment_plain.png")
# Standalone PNG/PDF with title and notes drawn on
fig.suptitle(TITLE, x=0.01, ha="left", fontsize=10, color=INK, y=1.02)
fig.text(0.01, -0.01, NOTE, fontsize=7, color=MUTED, ha="left", va="top", wrap=True)   # below the axes, never over them
for ext in ("png", "pdf"):
    fig.savefig(OUTDIR / f"FIGURE_aggregation_experiment.{ext}", dpi=300, bbox_inches="tight")
plt.close(fig)
pd.DataFrame(pw, index=[round(c, 3) for c in C]).T.rename(index=S).to_csv(common.OUT / "bridge" / "FIGURE_aggregation_experiment_data.csv")
print("saved output/bridge/FIGURE_aggregation_experiment.png/.pdf/.docx")

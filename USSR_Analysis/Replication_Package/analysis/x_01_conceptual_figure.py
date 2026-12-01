# ==============================================================================
# x_01_conceptual_figure.py
# Paper Figure 1 (conceptual; no data are estimated): the rimless wheel, a rim forming, and the rim formed with the
# hub detached. Spokes are the 15 union republics placed by their regional grouping; lateral ties are the real
# within-region pairs used in Stage 2 (common.REGNB).
#
# Michael Nahhas, 2026-10-28. Run: python x_01_conceptual_figure.py   (seconds)
# ==============================================================================

import numpy as np
from matplotlib.lines import Line2D

import analysis_functions as af
import common

OUTDIR = common.OUT / "concept"
OUTDIR.mkdir(parents=True, exist_ok=True)
plt = af.fig_style()

GROUPS = [("Baltic", ["Estonia", "Latvia", "Lithuania"]), ("West", ["Belorussia", "Ukraine", "Moldavia"]),
          ("Caucasus", ["Georgia", "Armenia", "Azerbaidzhan"]),
          ("Central Asia", ["Kazakhstan", "Uzbekistan", "Kirgizia", "Tadzhikistan", "Turkmenia"]), ("RSFSR", ["RSFSR"])]
ABBR = {"Estonia": "EST", "Latvia": "LAT", "Lithuania": "LIT", "Belorussia": "BEL", "Ukraine": "UKR", "Moldavia": "MOL",
        "Georgia": "GEO", "Armenia": "ARM", "Azerbaidzhan": "AZE", "Kazakhstan": "KAZ", "Uzbekistan": "UZB",
        "Kirgizia": "KIR", "Tadzhikistan": "TAJ", "Turkmenia": "TUR", "RSFSR": "RSFSR"}
COL = dict(zip([g for g, _ in GROUPS], af.SERIES + [af.MUTED]))

# Angles: republics evenly spaced, with a gap between regions
order = [(g, r) for g, rs in GROUPS for r in rs]
gap, step = 0.5, 1.0
pos, a = {}, 0.0
for i, (g, r) in enumerate(order):
    if i and order[i - 1][0] != g:
        a += gap
    pos[r] = a; a += step
total = a
theta = {r: np.pi / 2 - 2 * np.pi * v / total for r, v in pos.items()}
XY = {r: (np.cos(t), np.sin(t)) for r, t in theta.items()}
region = {r: g for g, rs in GROUPS for r in rs}
pairs = [(rs[i], rs[i + 1]) for _, rs in GROUPS for i in range(len(rs) - 1)]   # drawn along the rim, schematically

# Panel states: hub-tie style per region, lateral-tie style per region
PANELS = [
    ("(a) Rimless wheel", {g: (1.6, "-") for g in COL}, {}),
    ("(b) Rim forming", {**{g: (1.6, "-") for g in COL}, "Baltic": (0.6, (0, (1, 2))), "Caucasus": (1.1, "-"),
                         "West": (1.1, "-")},
     {"Baltic": (1.6, "-"), "Caucasus": (0.9, (0, (3, 2))), "West": (0.9, (0, (3, 2)))}),
    ("(c) Rim formed, hub detached", {**{g: (0.6, (0, (1, 2))) for g in COL}, "RSFSR": (1.1, "-")},
     {g: (1.6, "-") for g in ["Baltic", "West", "Caucasus", "Central Asia"]}),
]

fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.9))
for ax, (title, hub, lat) in zip(axes, PANELS):
    ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-1.45, 1.45); ax.set_ylim(-1.95, 1.35)
    for r, (x, y) in XY.items():                                         # hub ties
        lw, ls = hub[region[r]]
        ax.plot([0, x], [0, y], color=af.MUTED, lw=lw, ls=ls, zorder=1, alpha=0.9)
    for a_, b_ in pairs:                                                 # lateral ties (within region)
        g = region[a_]
        if g in lat:
            lw, ls = lat[g]
            (x1, y1), (x2, y2) = XY[a_], XY[b_]
            t1, t2 = theta[a_], theta[b_]
            tt = np.linspace(t1, t2, 30)
            ax.plot(1.04 * np.cos(tt), 1.04 * np.sin(tt), color=COL[g], lw=lw + 0.6, ls=ls, zorder=2, solid_capstyle="round")
    for r, (x, y) in XY.items():
        ax.plot(x, y, "o", ms=6.5, color=COL[region[r]], mec="white", mew=0.8, zorder=3)
        ax.text(1.2 * x, 1.2 * y, ABBR[r], fontsize=5.6, ha="center", va="center", color=af.INK)
    ax.plot(0, 0, "o", ms=13, color=af.INK, zorder=4)
    ax.text(0, -0.2, "Moscow", fontsize=6.5, ha="center", va="top", color=af.INK, zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_title(title, loc="left", color=af.INK, fontsize=8.5)
    ax.text(0, -1.9, "Hub's aggregate view: rising unrest,\nno warning signature", fontsize=6.3, ha="center",
            va="bottom", color=af.MUTED, style="italic")

h = [Line2D([], [], marker="o", ls="", color=COL[g], label=g) for g, _ in GROUPS]
h += [Line2D([], [], color=af.MUTED, lw=1.6, label="Hub-spoke tie"),
      Line2D([], [], color=af.MUTED, lw=0.6, ls=(0, (1, 2)), label="Weakened hub tie"),
      Line2D([], [], color=af.SERIES[0], lw=1.6, label="Lateral tie (rim)"),
      Line2D([], [], color=af.SERIES[0], lw=0.9, ls=(0, (3, 2)), label="Lateral tie forming")]
fig.legend(handles=h, frameon=False, fontsize=6.5, ncol=5, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.tight_layout(rect=(0, 0.13, 1, 1))
af.save_figure(fig, OUTDIR, "FIGURE_rimless_wheel", "Rim formation in a rimless wheel",
               "Notes: Conceptual illustration; nothing is estimated. Spokes are the 15 union republics, placed and colored "
               "by the regional grouping used in Stage 2; lateral ties are drawn schematically along the rim within each region. (a) The "
               "rimless wheel: each republic is tied to the hub and not to the others (Motyl 2001; Nexon and Wright 2007). "
               "(b) A rim begins to form: lateral ties appear first in the Baltic and then elsewhere, and the hub's ties "
               "to those republics weaken. (c) The rim is formed: republics are tied to one another and the hub's ties "
               "have weakened; the RSFSR, outside the regional grouping, keeps its tie. In every panel the hub's "
               "aggregate view registers rising unrest but no early-warning signature (Stages 1 and 3).", y=1.08)

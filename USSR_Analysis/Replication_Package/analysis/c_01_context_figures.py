# ==============================================================================
# c_01_context_figures.py
# Section 2.2 context figures (no data are estimated).
#   Figure 1: the USSR as a rimless wheel -- the 15 union republics placed and colored by the Stage 2 regional
#             grouping, styled to match the rim-formation figure (x_01_conceptual_figure.py, paper Figure 4).
#   Figure 2: exit routes and observation windows, 1985-1991.
# Dates are hard-coded from Table A5 (declarations), Table C6 notes (bloc transitions) and the Section 2.3 windows.
# Michael Nahhas, 2026-11-06. Run: python c_01_context_figures.py   (seconds)
# ==============================================================================
import numpy as np
from datetime import date as d
from matplotlib.lines import Line2D
import matplotlib.dates as md
import analysis_functions as af
import common

OUTDIR = common.OUT / "concept"
OUTDIR.mkdir(parents=True, exist_ok=True)
plt = af.fig_style()

# ---- Figure 1: rimless wheel (same groups, order, angles and colors as x_01) ----
GROUPS = [("Baltic", ["Estonia", "Latvia", "Lithuania"]), ("West", ["Belorussia", "Ukraine", "Moldavia"]),
          ("Caucasus", ["Georgia", "Armenia", "Azerbaijan"]),
          ("Central Asia", ["Kazakhstan", "Uzbekistan", "Kirghizia", "Tajikistan", "Turkmenistan"]), ("RSFSR", ["RSFSR"])]
COL = dict(zip([g for g, _ in GROUPS], af.SERIES + [af.MUTED]))
order = [(g, r) for g, rs in GROUPS for r in rs]
gap, step = 0.5, 1.0
pos, a = {}, 0.0
for i, (g, r) in enumerate(order):
    if i and order[i - 1][0] != g:
        a += gap
    pos[r] = a; a += step
total = a
theta = {r: np.pi / 2 - 2 * np.pi * v / total for r, v in pos.items()}
region = {r: g for g, rs in GROUPS for r in rs}

fig, ax = plt.subplots(figsize=(5.8, 5.0))
ax.set_aspect("equal"); ax.axis("off"); ax.set_xlim(-2.55, 2.55); ax.set_ylim(-1.55, 1.45)
for r, t in theta.items():
    ax.plot([0, np.cos(t)], [0, np.sin(t)], color=af.MUTED, lw=1.6, zorder=1, alpha=0.9)
for g, rs in GROUPS:
    for u, v in zip(rs[:-1], rs[1:]):
        tt = np.linspace(theta[u], theta[v], 40)
        ax.plot(1.04 * np.cos(tt), 1.04 * np.sin(tt), color=COL[g], lw=0.9, ls=(0, (1, 2)), zorder=2)
for r, t in theta.items():
    x, y = np.cos(t), np.sin(t)
    ax.plot(x, y, "o", ms=7.5, color=COL[region[r]], mec="white", mew=0.8, zorder=3)
    c = x; ha = "left" if c > 0.3 else ("right" if c < -0.3 else "center")
    rr = 1.13 if ha != "center" else 1.2
    ax.text(rr * x, rr * y, r, fontsize=7, ha=ha, va="center", color=af.INK)
ax.plot(0, 0, "o", ms=16, color=af.INK, zorder=4)
ax.text(0, -0.2, "Moscow", fontsize=7.5, ha="center", va="top", color=af.INK, zorder=5,
        bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
for g, rs in GROUPS:                                                   # region names beside each region
    if g == "RSFSR":
        continue
    tm = np.mean([theta[r] for r in rs])
    cx = np.cos(tm); side = "left" if cx > 0.5 else ("right" if cx < -0.5 else "center")
    xx = np.sign(cx) * 1.72 if side != "center" else 1.55 * cx
    ax.text(xx, 1.5 * np.sin(tm), g, fontsize=9.5, ha=side, va="center", color=COL[g], style="italic")
h = [Line2D([], [], color=af.MUTED, lw=1.6, label="Hub-spoke tie"),
      Line2D([], [], color=af.MUTED, lw=0.9, ls=(0, (1, 2)), label="Latent tie within a region")]
fig.legend(handles=h, frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 0.0))
fig.suptitle("The USSR as a rimless wheel", x=0.01, ha="left", fontsize=10, color=af.INK)
fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.08)
fig.savefig(OUTDIR / "FIGURE_1_hub_spoke.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Figure 2: timeline ----
fig, ax = plt.subplots(figsize=(7.5, 4.3))
lanes = {"Legal channel (SWB)": (d(1985, 1, 1), d(1991, 12, 25)),
         "Domestic channel (Beissinger)": (d(1987, 1, 1), d(1991, 12, 25)),
         "Bloc channel (Francisco)": (d(1985, 1, 1), d(1989, 11, 9))}
lab_x = md.date2num(d(1984, 12, 1))
for i, (k, (s, e)) in enumerate(lanes.items()):
    ax.barh(i + 2, (e - s).days, left=md.date2num(s), height=0.38, color=af.GRID, edgecolor="none")
    ax.text(lab_x, i + 2, k, ha="right", va="center", color=af.INK)
bloc = [d(1989, 6, 4), d(1989, 10, 23), d(1989, 11, 9), d(1989, 11, 10), d(1989, 11, 17), d(1989, 12, 22)]
dec = [d(1988, 11, 16), d(1989, 5, 18), d(1989, 7, 28), d(1989, 9, 23), d(1990, 3, 9), d(1990, 6, 12), d(1990, 6, 20),
       d(1990, 6, 23), d(1990, 7, 16), d(1990, 7, 27), d(1990, 8, 22), d(1990, 8, 23), d(1990, 8, 24), d(1990, 10, 25),
       d(1990, 12, 15)]
for yv, lab, ts in [(1.0, "Bloc transitions", bloc), (0.1, "Sovereignty declarations", dec)]:
    ax.text(lab_x, yv, lab, ha="right", va="center", color=af.INK)
    for t in ts:
        ax.plot([md.date2num(t)] * 2, [yv - 0.18, yv + 0.18], color=af.SERIES[0], lw=1.6)
ev = [(d(1985, 3, 11), "Gorbachev takes office\n(11 Mar 1985)", -1.0, "left"),
      (d(1987, 6, 14), "Riga demonstration\n(14 Jun 1987)", -1.9, "center"),
      (d(1988, 11, 16), "Estonia declares\n(16 Nov 1988)", -1.0, "center"),
      (d(1989, 11, 9), "Berlin Wall\n(9 Nov 1989)", -1.9, "right"),
      (d(1990, 6, 12), "RSFSR declares\n(12 Jun 1990)", -1.0, "center"),
      (d(1991, 8, 19), "August coup\n(19–21 Aug 1991)", -1.9, "right"),
      (d(1991, 12, 26), "Gorbachev resigns (25 Dec 1991);\nUSSR dissolved (26 Dec 1991)", -2.8, "right")]
for t, l, lv, ha in ev:
    x = md.date2num(t)
    ax.plot([x, x], [lv + 0.1, 4.4], color=af.MUTED, lw=0.6, ls=(0, (2, 2)), zorder=0)
    ax.text(x - (4 if ha == "right" else 0), lv, l, ha=ha, va="bottom", fontsize=7.5, color=af.INK)
ax.set_ylim(-3.65, 4.5); ax.set_xlim(md.date2num(d(1985, 1, 1)) - 60, md.date2num(d(1992, 1, 1)) + 60)
ax.set_yticks([]); ax.invert_yaxis(); ax.grid(False)
ax.xaxis.set_major_locator(md.YearLocator()); ax.xaxis.set_major_formatter(md.DateFormatter("%Y"))
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
fig.suptitle("Exit routes and observation windows, 1985\u20131991", x=0.01, ha="left", fontsize=10, color=af.INK)
fig.subplots_adjust(left=0.26, right=0.97, top=0.93, bottom=0.08)
fig.savefig(OUTDIR / "FIGURE_2_timeline.png", dpi=300, bbox_inches="tight"); plt.close(fig)

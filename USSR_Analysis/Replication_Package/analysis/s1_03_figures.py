# ==============================================================================
# s1_03_figures.py
# Stage 1: Figures 1-3 and A1. Run after s1_01 and s1_02.
#
# Michael Nahhas, 2026-10-05 (notebook); converted to a script 2026-10-10; 2026-10-25: bloc channel = Francisco
# bloc-state protest (common.BLOC_COL)
# Run from any folder: python s1_03_figures.py
# ==============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import analysis_functions as af
import common

pd.set_option("display.width", 200, "display.max_columns", 30)
SEED = common.SEED
OUTDIR = common.OUT / "stage1"
df = common.load_daily()

## 0. Setup ##
import matplotlib.pyplot as plt
import matplotlib.dates as mdates


conf = pd.read_csv(f"{OUTDIR}/RESULTS_aggregate_tests.csv")          # written by 01
P = dict(zip(conf.test.str[:2], conf.p))

# Style: paper figures, recessive grid, one color per channel (validated categorical slots 1-3)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e2de", "grid.linewidth": 0.6, "axes.edgecolor": "#52514e",
                     "xtick.color": "#52514e", "ytick.color": "#52514e", "lines.linewidth": 1.4})
COL = {"domestic": "#2a78d6", "legal": "#eb6834", "bloc": "#1baf7a"}
INK, MUTED, BAND = "#0b0b0b", "#52514e", "#cfcdc6"
PER_YEAR = 365.25
SOURCE = ("Source: Author's calculations using Beissinger (2002) and the Cline Center Historical Phoenix Event Data, v1.3.0, "
          "BBC Summary of World Broadcasts (Althaus et al., 2020), and the European Protest and Coercion Data, 1980-1995 (Francisco, n.d.).")
EVENTS = [("1989-04-09", "Tbilisi"), ("1989-11-09", "Berlin Wall"), ("1990-03-04", "1990 republic elections"),
          ("1991-01-13", "Vilnius"), ("1991-08-19", "August coup")]

def mark_events(ax, label=True):
    for d, name in EVENTS:
        ax.axvline(pd.Timestamp(d), color=MUTED, lw=0.7, ls=":", zorder=0)
        if label:
            ax.text(pd.Timestamp(d), 1.01, name, transform=ax.get_xaxis_transform(), rotation=90,
                    va="bottom", ha="center", fontsize=7, color=MUTED)

def save(fig, name, note, title, y=1.02):
    # Word version first: plain figure, with the title and notes as Word text
    fig.savefig(f"{OUTDIR}/{name}_plain.png", dpi=300, bbox_inches="tight")
    af.figure_docx(f"{OUTDIR}/{name}_plain.png", title, note.split("\n"), f"{OUTDIR}/{name}.docx")
    os.remove(f"{OUTDIR}/{name}_plain.png")
    # Standalone PNG/PDF with title and notes drawn on
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK, y=y)
    fig.text(0.01, -0.01, note, fontsize=7, color=MUTED, ha="left", va="top", wrap=True)   # below the axes, never over them
    fig.savefig(f"{OUTDIR}/{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{OUTDIR}/{name}.pdf", bbox_inches="tight")
    plt.close(fig)

# Residuals exactly as in 01
d = df.loc["1985-01-01":"1991-12-25"]
idx = d.index
vol = d["swb_volume"].to_numpy(dtype=float, copy=True)
expo = np.where(vol > 0, vol / vol[vol > 0].mean(), 0.0)
spans = {"domestic": idx >= "1987-01-01", "legal": np.ones(len(idx), bool), "bloc": idx <= "1989-11-09"}
cols = {"domestic": "beis_domestic_n", "legal": "swb_legal_all_n", "bloc": common.BLOC_COL}
R = {}
for k, c in cols.items():
    y = d[c].to_numpy(dtype=float, copy=True); y[~spans[k]] = np.nan
    R[k] = af.resid(y, expo if k == "legal" else np.ones(len(idx)), 60)

## 1. Figure 1: the three channels, 1985-1991 ##
m = df.loc["1985-01-01":"1991-12-25"]
ok = m["swb_volume"] > 0
monthly_swb = m[ok].resample("MS")[["swb_legal_all_n", "swb_volume"]].sum()
legal_rate = 1000 * monthly_swb["swb_legal_all_n"] / monthly_swb["swb_volume"]
bloc_rate = m.loc[:"1989-11-09", common.BLOC_COL].resample("MS").mean()
dom = m.loc["1987-01-01":, "beis_domestic_n"].resample("MS").mean()

fig, axes = plt.subplots(3, 1, figsize=(6.5, 6.2), sharex=True)
panels = [(axes[0], dom, "domestic", "Domestic mobilization (Beissinger)", "Events per day"),
          (axes[1], legal_rate, "legal", "Center-republic legal (SWB)", "Per 1,000 SWB events"),
          (axes[2], bloc_rate, "bloc", "Bloc-state protest (Francisco), to 9 Nov 1989", "New episodes per day")]
for i, (ax, s, k, title, ylab) in enumerate(panels):
    ax.plot(s.index, s.values, color=COL[k], lw=1.5, drawstyle="steps-mid")
    ax.set_title(title, loc="left", color=INK)
    ax.set_ylabel(ylab)
    ax.set_ylim(bottom=0)
    mark_events(ax, label=(i == 0))
axes[2].xaxis.set_major_locator(mdates.YearLocator())
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[2].set_xlim(pd.Timestamp("1985-01-01"), pd.Timestamp("1991-12-31"))
TITLE, TITLE_Y = "Figure 1. The three channels, monthly, 1985-1991", 1.02
fig.tight_layout(rect=(0, 0, 1, 1))
save(fig, "FIGURE_1_channels", "Notes: Monthly means of daily values. Center-republic legal per 1,000 SWB events coded that month (days with no SWB "
     "output excluded). Domestic mobilization = demonstrations + violence aimed at the state, available from 1987. "
     "Bloc-state protest = new protest and exit episodes in the six Warsaw Pact states (November 1989: 1-9 Nov). "
     "The 1990 republic elections line marks 4 March 1990 (main first round in Russia and Ukraine); other republics voted Feb-Dec 1990.\n" + SOURCE, TITLE, y=TITLE_Y)

## 2. Figure 2: H1, rolling correlation by channel pair vs surrogate band ##
WIN = 180
pairs = [("domestic", "legal", True, "Domestic mobilization - center-republic legal"),
         ("domestic", "bloc", False, "Domestic mobilization - bloc-state protest"),
         ("bloc", "legal", True, "Bloc-state protest - center-republic legal")]
rng = np.random.default_rng(SEED)
offs = lambda: rng.choice([-1, 1], 199) * rng.integers(30, 91, 199)
S = {k: af.shift_in(R[k], spans[k], offs()) for k in R}       # same draw order as 01
win_end = idx[WIN - 1:]
h1 = pd.read_csv(f"{OUTDIR}/RESULTS_H1_pairs.csv")

fig, axes = plt.subplots(3, 1, figsize=(6.5, 6.2), sharex=True)
for ax, (a, b, lag, title) in zip(axes, pairs):
    obs = af.pair_corr(R[a], R[b], WIN, lag)[0]
    sur = af.pair_corr(S[a], S[b], WIN, lag)
    lo, hi = np.nanpercentile(sur, [2.5, 97.5], axis=0)
    ax.fill_between(win_end, lo, hi, color=BAND, alpha=0.6, lw=0, label="95% surrogate band")
    ax.plot(win_end, obs, color=INK, lw=1.3, label="Observed")
    sl = h1.loc[h1.pair == f"{a}-{b}", "slope"].iloc[0] * PER_YEAR
    ax.set_title(f"{title}  (slope {sl:+.4f} per year)", loc="left", color=INK)
    ax.set_ylabel("Rolling correlation")
    ax.axhline(0, color=MUTED, lw=0.6)
    mark_events(ax, label=False)
axes[0].legend(loc="upper left", frameon=False, fontsize=8)
axes[2].xaxis.set_major_locator(mdates.YearLocator())
axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
axes[2].set_xlim(pd.Timestamp("1985-06-01"), pd.Timestamp("1991-12-31"))
TITLE, TITLE_Y = f"Figure 2. Synchrony test (H1): no rise in coupling (p = {P['H1']:.3f})", 1.0
fig.tight_layout(rect=(0, 0, 1, 1))
save(fig, "FIGURE_2_synchrony", "Notes: 180-day rolling Pearson correlation of channel residuals, plotted at the window's end date. Pairs with "
     "the SWB legal channel take the maximum over SWB lags of 0-3 days. Band = 2.5th-97.5th percentile of 199 small-shift surrogates "
     "(each channel shifted 30-90 days). Dotted lines: Tbilisi, Berlin Wall, 1990 republic elections, Vilnius, August coup.\n" + SOURCE, TITLE, y=TITLE_Y)

## 3. Figure 3: H2 branching ratio by half-year; H3 rolling autocorrelation ##
# Takes a few seconds for H2's two fits.
b = df.loc["1987-01-01":"1991-12-31"]
seg = af.half_year_segments(b.index)
tau, f1, f2, note = af.criticality_tau(b["beis_demos_n"].to_numpy(dtype=float, copy=True), seg, 10,
                                       np.random.default_rng(SEED))     # same first fit as 01
labels = [f"H1\n{y}" if h == 1 else "H2" for y in range(1987, 1992) for h in (1, 2)]

mb = idx <= "1989-11-09"
rb = R["bloc"][mb]
ac = af.roll_ac1(rb, WIN)
# AR(1) surrogate band, generated exactly as in the H3 test
rng = np.random.default_rng(SEED)
phi, sd = af.ar1_fit(rb); mean = np.nanmean(rb); miss = ~np.isfinite(rb)
e = rng.standard_normal((199, len(rb))) * sd * np.sqrt(1 - phi ** 2)
z = np.empty((199, len(rb))); z[:, 0] = rng.standard_normal(199) * sd
for t in range(1, len(rb)):
    z[:, t] = phi * z[:, t - 1] + e[:, t]
z = np.clip(z + mean, -3, 3); z[:, miss] = np.nan
acs = af.roll_ac1(z, WIN)
lo, hi = np.nanpercentile(acs, [2.5, 97.5], axis=0)
we = idx[mb][WIN - 1:]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1, 1.25]})
ax1.plot(range(10), f2["n"], color=COL["domestic"], marker="o", ms=5, lw=1.0)
ax1.axhline(f1["n"][0], color=MUTED, ls="--", lw=0.9)
ax1.text(9.3, f1["n"][0], f"overall {f1['n'][0]:.2f}", fontsize=7, color=MUTED, va="bottom", ha="right")
ax1.set_xticks(range(10)); ax1.set_xticklabels(labels, fontsize=7)
ax1.set_ylim(-0.03, 1.03); ax1.set_ylabel("Branching ratio")
ax1.set_title(f"(a) H2: τ = {tau:+.3f}, p = {P['H2']:.3f}", loc="left", color=INK)

ax2.fill_between(we, lo, hi, color=BAND, alpha=0.6, lw=0, label="95% AR(1) surrogate band")
ax2.plot(we, ac, color=COL["bloc"], lw=1.3, label="Observed")
ax2.axhline(0, color=MUTED, lw=0.6)
ax2.set_ylabel("Rolling lag-1 autocorrelation")
ax2.xaxis.set_major_locator(mdates.YearLocator()); ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
ax2.set_title(f"(b) H3: bloc-state protest, p = {P['H3']:.3f}", loc="left", color=INK)
ax2.legend(loc="lower left", frameon=False, fontsize=7)
TITLE, TITLE_Y = "Figure 3. Secondary tests: no rising self-excitation (H2) and no slowing (H3)", 1.02
fig.tight_layout(rect=(0, 0, 1, 1))
save(fig, "FIGURE_3_secondary", "Notes: (a) Branching ratio (follow-on demonstrations per demonstration) by calendar half-year from a "
     "discrete-time Hawkes model with a 10-df spline background; dashed = whole-period ratio. Half-year estimates are weakly "
     "identified. (b) 180-day rolling lag-1 autocorrelation of bloc-state protest residuals, 1985 - 9 Nov 1989, at window end; "
     "band from 199 constant-coefficient AR(1) surrogates.\n" + SOURCE, TITLE, y=TITLE_Y)
if note: print("H2 fallback used:", note)

## 4. Figure B1: null distributions (Appendix B) ##
# Reruns the three tests with the same seed, so the distributions are the ones behind the p-values.
# Takes a few minutes (H2 bootstrap).
pairs3 = [("domestic", "legal", True), ("domestic", "bloc", False), ("bloc", "legal", True)]
t1 = af.synchrony_test(R, spans, pairs3, win=180, n_sur=199, rng=np.random.default_rng(SEED))
t2 = af.criticality_test(b["beis_demos_n"].to_numpy(dtype=float, copy=True), b.index, df=10, n_boot=199,
                         rng=np.random.default_rng(SEED))
t3 = af.bloc_slowing_test(rb, win=180, n_sur=199, rng=np.random.default_rng(SEED))

fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.4))
for ax, (title, t, scale, xl) in zip(axes, [("Synchrony", t1, PER_YEAR, "Mean slope (per year)"),
                                            ("Self-excitation", t2, 1, "Kendall's τ"),
                                            ("Bloc slowing", t3, PER_YEAR, "AC1 slope (per year)")]):
    null = (t["surrogates"] if "surrogates" in t else t["bootstrap"]) * scale
    ax.hist(null, bins=25, color=BAND, edgecolor="white", linewidth=0.5)
    ax.axvline(t["statistic"] * scale, color=INK, lw=1.5)
    ax.set_title(f"{title}\np = {t['p']:.3f}", loc="left", color=INK)
    ax.set_xlabel(xl); ax.set_yticks([])
    ax.xaxis.set_major_locator(plt.MaxNLocator(4))
axes[0].set_ylabel("Null replicates")
TITLE, TITLE_Y = "Figure B1. Null distributions and observed statistics", 1.08
fig.tight_layout(rect=(0, 0, 1, 1))
save(fig, "FIGURE_A1_null_distributions", "Notes: Gray = 199 surrogate (synchrony, bloc slowing) or parametric-bootstrap (self-excitation) replicates; black line = "
     "observed statistic. One-sided p = (1 + replicates ≥ observed) / 200.\n" + SOURCE, TITLE, y=TITLE_Y)
print("p-values reproduce 01:", round(t1["p"], 3), round(t2["p"], 3), round(t3["p"], 3))

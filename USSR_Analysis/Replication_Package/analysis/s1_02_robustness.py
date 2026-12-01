# ==============================================================================
# s1_02_robustness.py
# Stage 1: robustness checks (settings grid, large demonstrations, background df, second observer,
# restricted domestic series, legal contention, placebos, hard-event share); Tables 3 and A1.
#
# Michael Nahhas, 2026-10-05 (notebook); converted to a script 2026-10-10; hard-event comparison group fixed 2026-10-12;
# 2026-10-25: bloc channel = Francisco bloc-state protest (common.BLOC_COL); P1 = bloc slowing test on the Western
# controls (Francisco has no Polish coverage before 1984, so the Poland 1979-81 placebo cannot use it)
# Run from any folder: python s1_02_robustness.py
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


rows = []                                   # one row per check, saved at the end


def synchrony(start, end, cols, volume_col, dom_from="1987-01-01", bloc_to="1989-11-09",
              lags=(True, False, True), win=180, bw=60):
    """Synchrony test on any set of three channel columns. cols = (domestic, legal, bloc).
    SWB and NYT+WSJ columns (swb_, nytwsj_) are analyzed relative to the source's daily output; Beissinger and
    Francisco columns have no exposure. lags = lag search for (domestic-legal, domestic-bloc, bloc-legal)."""
    d = df.loc[start:end]
    idx = d.index
    vol = d[volume_col].to_numpy(dtype=float, copy=True)
    expo = np.where(vol > 0, vol / vol[vol > 0].mean(), 0.0)
    spans = {"domestic": idx >= dom_from, "legal": np.ones(len(idx), bool), "bloc": idx <= bloc_to}
    R = {}
    for k, c in zip(["domestic", "legal", "bloc"], cols):
        y = d[c].to_numpy(dtype=float, copy=True)
        y[~spans[k]] = np.nan
        e = expo if c.startswith(("swb_", "nytwsj_")) else np.ones(len(idx))
        R[k] = af.resid(y, e, bw)
    pairs = [("domestic", "legal", lags[0]), ("domestic", "bloc", lags[1]), ("bloc", "legal", lags[2])]
    return af.synchrony_test(R, spans, pairs, win=win, n_sur=199, rng=np.random.default_rng(SEED))


PRIMARY = ("beis_domestic_n", "swb_legal_all_n", common.BLOC_COL)

## 1. Settings grid (synchrony) ##
grid = []
for win in (120, 180, 365):
    for bw in (30, 60, 120):
        out = synchrony("1985-01-01", "1991-12-25", PRIMARY, "swb_volume", win=win, bw=bw)
        grid.append(dict(window=win, smoothing=bw, statistic=out["statistic"], p=out["p"],
                         pairs_dropped=int(out["detail"]["dropped"].sum())))
grid = pd.DataFrame(grid)
print(grid.pivot(index="window", columns="smoothing", values="p").round(3))
rows += [dict(check=f"Grid w{g.window} s{g.smoothing}", statistic=g.statistic, p=g.p) for g in grid.itertuples()]

## 2. R1 and R3 (H2 must also pass these) ##
# Takes several minutes (three runs of 199 bootstrap refits).
b = df.loc["1987-01-01":"1991-12-31"]
r_checks = [("R1 large demonstrations (df 10)", "beis_demos_large_n", 10),
            ("R3 background df 6", "beis_demos_n", 6),
            ("R3 background df 15", "beis_demos_n", 15)]
for name, col, dfree in r_checks:
    out = af.criticality_test(b[col].to_numpy(dtype=float, copy=True), b.index, df=dfree, n_boot=199,
                              rng=np.random.default_rng(SEED))
    print(f"{name}: tau = {out['statistic']:.3f}, p = {out['p']:.3f}, fallback: {out['note'] or 'none'}")
    rows.append(dict(check=name, statistic=out["statistic"], p=out["p"]))

## 3. Second observer: NYT + WSJ in place of SWB (legal channel; the bloc channel is already Francisco) ##
out = synchrony("1985-01-01", "1991-12-25", ("beis_domestic_n", "nytwsj_legal_all_n", common.BLOC_COL), "nytwsj_volume")
print(out["detail"].round(6))
print(f"Second observer: statistic {out['statistic']:.3e}, p = {out['p']:.3f}")
rows.append(dict(check="Second observer (NYT+WSJ)", statistic=out["statistic"], p=out["p"]))

## 4. Restricted Phoenix domestic series in place of Beissinger ##
# Domestic and legal both come from SWB (lag 0); bloc-legal keeps its lag search. Domestic span kept from 1987.
out = synchrony("1985-01-01", "1991-12-25", ("swb_domestic_restricted_n", "swb_legal_all_n", common.BLOC_COL),
                "swb_volume", lags=(False, False, True))
print(out["detail"].round(6))
print(f"Restricted domestic: statistic {out['statistic']:.3e}, p = {out['p']:.3f}")
rows.append(dict(check="Restricted Phoenix domestic", statistic=out["statistic"], p=out["p"]))

## 5. Legal contention (war of laws) ##
d = df.loc["1985-01-01":"1991-12-25"]
out = af.legal_contention(d["swb_legal_all_n"].to_numpy(dtype=float, copy=True), d["swb_volume"].to_numpy(dtype=float, copy=True),
                          d.index, B=999, rng=np.random.default_rng(SEED))
print(f"Rate ratio 1990-91 vs 1985-89 = {out['rate_ratio']:.3f}, p = {out['p']:.3f} "
      f"({out['months_pre']} vs {out['months_post']} months)")
rows.append(dict(check="Legal contention (rate ratio)", statistic=out["rate_ratio"], p=out["p"]))

## 6. Placebos ##
# P1: the bloc slowing test on the three Western controls (FRG, Netherlands, Austria), same source, coding and window
d = df.loc["1985-01-01":"1989-11-09"]
r = af.resid(d[common.CONTROL_COL].to_numpy(dtype=float, copy=True), np.ones(len(d)), 60)
p1 = af.bloc_slowing_test(r, win=180, n_sur=199, rng=np.random.default_rng(SEED))
print(f"P1 Western controls 1985-89: AC1 slope {p1['statistic']:.3e}, p = {p1['p']:.3f}")
rows.append(dict(check="Placebo P1 (bloc slowing test, Western controls 1985-89)", statistic=p1["statistic"], p=p1["p"]))

# P2: synchrony in the quiet period, restricted domestic + legal + bloc, lag 0, all spans full. Starts 1980, when
# Francisco's coverage begins (Poland from 1984).
p2 = synchrony("1980-01-01", "1984-12-31", ("swb_domestic_restricted_n", "swb_legal_all_n", common.BLOC_COL),
               "swb_volume", dom_from="1980-01-01", bloc_to="1984-12-31", lags=(False, False, False))
print(p2["detail"].round(6))
print(f"P2 quiet period 1980-84: statistic {p2['statistic']:.3e}, p = {p2['p']:.3f}")
rows.append(dict(check="Placebo P2 (synchrony, 1980-84)", statistic=p2["statistic"], p=p2["p"]))

## 7. Hard-event share check ##
# Soviet channels (pooled) vs all other events SWB coded that day, by month, 1985-01 to 1991-12.
# All-country counts come from the build (swb_volume = all SWB events; swb_world_hard_n = all SWB hard events).
w = df.loc["1985-01-01":"1991-12-25", ["swb_volume", "swb_world_hard_n"]].fillna(0)
world = pd.DataFrame({"all": w["swb_volume"], "hard": w["swb_world_hard_n"]}).groupby(w.index.to_period("M")).sum()

d = df.loc["1985-01-01":"1991-12-25"]
soviet = d[["swb_pooled_all_n", "swb_pooled_hard_n"]].groupby(d.index.to_period("M")).sum()
m = soviet.index.intersection(world.index)
# Comparison group: all other SWB events (all-country totals minus the Soviet channel events), so the two groups do not overlap
world = world.loc[m].assign(all=world.loc[m, "all"] - soviet.loc[m, "swb_pooled_all_n"],
                            hard=world.loc[m, "hard"] - soviet.loc[m, "swb_pooled_hard_n"])
share = pd.DataFrame({"soviet_share": soviet.loc[m, "swb_pooled_hard_n"] / soviet.loc[m, "swb_pooled_all_n"],
                      "world_share": world.loc[m, "hard"] / world.loc[m, "all"]})
print(share.groupby(share.index.year).mean().round(3))

month = np.array([p.year * 12 + p.month for p in m])
out = af.hard_share_check(month, soviet.loc[m, "swb_pooled_hard_n"].values, soviet.loc[m, "swb_pooled_all_n"].values,
                          world.loc[m, "hard"].values, world.loc[m, "all"].values)
print({k: (round(float(v), 4) if not isinstance(v, (bool, np.bool_)) else bool(v)) for k, v in out.items()})
print("FLAG: Soviet hard share falls faster than in other SWB events" if out["flag"] else "No flag")
rows.append(dict(check="Hard-event share (Soviet minus other-events trend)", statistic=out["difference"], p=out["p_one_sided"]))

## 8. Summary ##
robust = pd.DataFrame(rows)
print(robust.to_string(index=False))
robust.to_csv(f"{OUTDIR}/RESULTS_robustness.csv", index=False, lineterminator="\n")

## 9. Paper tables ##

PER_YEAR = 365.25
SOURCE = ("Sources: Author's calculations using Beissinger's (2002) data on Soviet demonstrations and mass violent events, "
          "1987-1992, and the Cline Center Historical Phoenix Event Data, v1.3.0, BBC Summary of World Broadcasts, "
          "New York Times and Wall Street Journal (Althaus et al., 2020), and the European Protest and Coercion Data, 1980-1995 (Francisco, n.d.).")
check = lambda ok: "✓" if ok else "✗"

conf = pd.read_csv(f"{OUTDIR}/RESULTS_aggregate_tests.csv")          # written by 01
h1_supported = bool(conf.loc[conf.test.str.startswith("H1"), "supported"].iloc[0])
h2_supported = bool(conf.loc[conf.test.str.startswith("H2"), "supported"].iloc[0])
r = robust.set_index("check")

def same_as(p, rule, supported):
    ok = (p <= rule) == supported
    return f"Same verdict as {'primary' if rule == 0.02 else 'H2'} {check(ok)}"

grid_rows = r[r.index.str.startswith("Grid")]
spec = [
    ("Settings", "Settings grid (9 cells)", "Window 120/180/365 × smoothing 30/60/120 days",
     f"{grid_rows.statistic.min() * PER_YEAR:+.4f} to {grid_rows.statistic.max() * PER_YEAR:+.4f}",
     f"{grid_rows.p.min():.3f}-{grid_rows.p.max():.3f}",
     f"{int(((grid_rows.p <= 0.02) == h1_supported).sum())}/9 same verdict as primary {check(((grid_rows.p <= 0.02) == h1_supported).all())}"),
]
for name, purpose in [("R1 large demonstrations (df 10)", "H2 on demonstrations with 4,000+ participants"),
                      ("R3 background df 6", "H2 with a less flexible background"),
                      ("R3 background df 15", "H2 with a more flexible background")]:
    spec.append(("Settings", name.replace(" (df 10)", ""), purpose, f"τ = {r.loc[name, 'statistic']:+.3f}",
                 af.fmt_p(r.loc[name, "p"]), same_as(r.loc[name, "p"], 0.05, h2_supported)))
for name, purpose in [("Second observer (NYT+WSJ)", "Synchrony with NYT + WSJ in place of SWB for the legal channel"),
                      ("Restricted Phoenix domestic", "Synchrony with SWB movement-conflict events located in the USSR in place of Beissinger")]:
    spec.append(("Source and measure", name, purpose, f"{r.loc[name, 'statistic'] * PER_YEAR:+.4f}",
                 af.fmt_p(r.loc[name, "p"]), same_as(r.loc[name, "p"], 0.02, h1_supported)))
hs = r.loc["Hard-event share (Soviet minus other-events trend)"]
spec.append(("Source and measure", "Hard-event share", "Does the Soviet hard-event share fall faster than the share in SWB's other events?",
             f"{hs.statistic:+.3f} (logit per year)", af.fmt_p(hs.p), f"No reporting-dilution flag {check(hs.p > 0.05)}"))
lc = r.loc["Legal contention (rate ratio)"]
spec.append(("Channel validity", "Legal contention", "Rate of center-republic legal events, 1990-91 vs 1985-89",
             f"Rate ratio = {lc.statistic:.2f}", af.fmt_p(lc.p), f"Channel captures the war of laws {check(lc.p <= 0.05)}"))
for name, short, purpose in [("Placebo P1 (bloc slowing test, Western controls 1985-89)", "Placebo P1",
                              "Bloc slowing test on Western protest (FRG, Netherlands, Austria), 1 Jan 1985 - 9 Nov 1989"),
                             ("Placebo P2 (synchrony, 1980-84)", "Placebo P2", "Synchrony in the quiet period, 1980-1984")]:
    spec.append(("False positives", short, purpose, f"{r.loc[name, 'statistic'] * PER_YEAR:+.4f}",
                 af.fmt_p(r.loc[name, "p"]), f"No false signal {check(r.loc[name, 'p'] > 0.05)}"))

t3 = pd.DataFrame(spec, columns=["Panel", "Check", "What it tests", "Estimate", "p", "Outcome"])
notes3 = [
    "Notes: Robustness checks are reported but do not change any verdict, except R1 and R3, which H2 must also pass. "
    "Synchrony and slowing estimates are slopes of 180-day rolling statistics, per year. One-sided p-values from 199 "
    "surrogates or bootstrap replicates, except legal contention (999 month-block bootstrap replicates, so the smallest "
    "attainable p is 0.001) and the hard-event share (quasi-binomial logistic regression with an overdispersion correction).",
    "✓ = the check came out as stated in the Outcome column; ✗ = it did not.",
    "* p < 0.05, ** p < 0.01, *** p < 0.001.",
    "Legal contention: events per 1,000 SWB events; SWB daily output is the exposure, so changes in SWB's volume do not enter the ratio.",
    SOURCE]
af.paper_table(t3, "Table 3. Robustness checks", notes3, f"{OUTDIR}/TABLE_3_robustness")

# Appendix table: full settings grid
ga = grid_rows.copy()
ga["Window (days)"] = ga.index.str.extract(r"w(\d+)", expand=False).values
ga["Smoothing (days)"] = ga.index.str.extract(r"s(\d+)", expand=False).values
ta = pd.DataFrame({"Window (days)": ga["Window (days)"], "Smoothing (days)": ga["Smoothing (days)"],
                   "Synchrony statistic (per year)": [f"{s * PER_YEAR:+.4f}" for s in ga.statistic],
                   "p": [af.fmt_p(p) for p in ga.p],
                   "Same verdict as primary": [check((p <= 0.02) == h1_supported) for p in ga.p]}).reset_index(drop=True)
notesA = ["Notes: The primary specification is a 180-day window with 60-day smoothing. Decision rule p ≤ 0.02 in every cell; "
          "199 small-shift surrogates per cell.", SOURCE]
af.paper_table(ta, "Table A1. Synchrony test across the settings grid", notesA, f"{OUTDIR}/TABLE_A1_settings_grid")
print("Saved Tables 3 and A1 (.docx) to output/stage1")

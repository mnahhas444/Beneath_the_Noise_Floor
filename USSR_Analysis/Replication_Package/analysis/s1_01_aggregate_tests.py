# ==============================================================================
# s1_01_aggregate_tests.py
# Stage 1: aggregate tests (H1 synchrony, H2 self-excitation, H3 bloc slowing); Tables 1-2.
#
# Michael Nahhas, 2026-10-05 (notebook); converted to a script 2026-10-10; Table 1 note updated 2026-10-12;
# 2026-10-25: bloc channel = Francisco bloc-state protest and exit episodes (common.BLOC_COL), in H1 and H3
# Run from any folder: python s1_01_aggregate_tests.py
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

## 1. Residuals ##
# Daily index 1985-01-01 to 1991-12-25. Domestic from 1987-01-01; bloc to 1989-11-09.
d = df.loc["1985-01-01":"1991-12-25"]
idx = d.index

vol = d["swb_volume"].to_numpy(dtype=float, copy=True)
exposure = np.where(vol > 0, vol / vol[vol > 0].mean(), 0.0)      # SWB output scaled to mean 1

spans = {
    "domestic": (idx >= "1987-01-01"),
    "legal": np.ones(len(idx), bool),
    "bloc": (idx <= "1989-11-09"),
}
y = {
    "domestic": d["beis_domestic_n"].to_numpy(dtype=float, copy=True),
    "legal": d["swb_legal_all_n"].to_numpy(dtype=float, copy=True),
    "bloc": d[common.BLOC_COL].to_numpy(dtype=float, copy=True),
}
for k in y:
    y[k][~spans[k]] = np.nan

R = {
    "domestic": af.resid(y["domestic"], np.ones(len(idx)), 60),
    "legal": af.resid(y["legal"], exposure, 60),
    "bloc": af.resid(y["bloc"], np.ones(len(idx)), 60),          # Francisco: not an SWB series, no exposure
}

# Raw rows: counts and residuals for two weeks in each channel's window
check = pd.DataFrame({"swb_volume": vol, **{f"{k}_n": y[k] for k in y}, **{f"{k}_resid": R[k] for k in R}}, index=idx)
print(check.loc["1988-02-15":"1988-02-28"].round(2))
print("\nValid days:", {k: int(np.isfinite(R[k]).sum()) for k in R})
print("Share of residuals at the cap (|r| = 3):", {k: round(float(np.nanmean(np.abs(R[k]) >= 3)), 3) for k in R})

## 2. H1: synchrony (primary) ##
# Lag search (0-3 days) wherever an SWB series meets one dated by event day (SWB publication lag): domestic-legal and
# bloc-legal (bloc day t vs SWB day t + l). Beissinger and Francisco are both dated by event day: no lag search.
pairs = [("domestic", "legal", True), ("domestic", "bloc", False), ("bloc", "legal", True)]
h1 = af.synchrony_test(R, spans, pairs, win=180, n_sur=199, rng=np.random.default_rng(SEED))

print(h1["detail"].round(6))
print(f"\nH1 statistic (mean slope per window step): {h1['statistic']:.3e}")
print(f"H1 p = {h1['p']:.3f}  ({h1['n_valid_surrogates']} surrogates)")
print("H1 SUPPORTED" if h1["p"] <= 0.02 else "H1 NOT SUPPORTED", "(rule: p <= 0.02)")

## 3. H2: mobilization criticality (secondary) ##
# Takes a few minutes (199 bootstrap refits).
b = df.loc["1987-01-01":"1991-12-31"]
h2 = af.criticality_test(b["beis_demos_n"].values.astype(float), b.index, df=10, n_boot=199,
                         rng=np.random.default_rng(SEED))

seg_labels = [f"{yr}H{h}" for yr in range(1987, 1992) for h in (1, 2)]
print(pd.Series(h2["n_segments"], index=seg_labels, name="branching ratio").round(3))
print(f"\nOverall branching ratio {h2['n_overall']:.3f}, decay {h2['beta']}, fallback: {h2['note'] or 'none'}")
print(f"H2 Kendall tau = {h2['statistic']:.3f}, p = {h2['p']:.3f}")

## 4. H3: bloc slowing (secondary) ##
m = (idx <= "1989-11-09")
h3 = af.bloc_slowing_test(R["bloc"][m], win=180, n_sur=199, rng=np.random.default_rng(SEED))

print(f"Whole-window AR(1) coefficient {h3['phi']:.3f}, residual SD {h3['sd']:.3f}")
print(f"H3 statistic (AC1 slope per window step): {h3['statistic']:.3e}")
print(f"H3 p = {h3['p']:.3f}")

## 5. Holm correction and summary ##
holm = af.holm(h2["p"], h3["p"])
summary = pd.DataFrame([
    dict(test="H1 synchrony (primary)", statistic=h1["statistic"], p=h1["p"], rule="p <= 0.02", supported=h1["p"] <= 0.02),
    dict(test="H2 criticality", statistic=h2["statistic"], p=h2["p"], rule="Holm, alpha 0.05; also R1 and R3", supported=holm["H2"]),
    dict(test="H3 bloc slowing", statistic=h3["statistic"], p=h3["p"], rule="Holm, alpha 0.05", supported=holm["H3"]),
])
print(summary.to_string(index=False))
print("\nH2 support is provisional until the R1 and R3 checks are run (s1_02_robustness.py).")

summary.to_csv(f"{OUTDIR}/RESULTS_aggregate_tests.csv", index=False, lineterminator="\n")
h1["detail"].to_csv(f"{OUTDIR}/RESULTS_H1_pairs.csv", index=False, lineterminator="\n")

## 6. Paper tables ##

PER_YEAR = 365.25          # rolling-statistic slopes are per day; shown per year
SOURCE = ("Sources: Author's calculations using Beissinger's (2002) data on Soviet demonstrations and mass violent events, "
          "1987-1992, the Cline Center Historical Phoenix Event Data, v1.3.0, BBC Summary of World Broadcasts "
          "(Althaus et al., 2020), and the European Protest and Coercion Data, 1980-1995 (Francisco, n.d.).")
check = lambda ok: "✓" if ok else "✗"

# Table 1: aggregate tests
t1 = pd.DataFrame([
    {"Hypothesis": "H1 Synchrony (primary)",
     "Series and window": "Domestic mobilization, center-republic legal, bloc-state protest; each pair over its overlap, 1985-1991",
     "Test statistic": "Mean slope of 180-day rolling correlation (per year)",
     "Estimate": f"{h1['statistic'] * PER_YEAR:+.4f}", "p": af.fmt_p(h1["p"]),
     "Decision rule": "p ≤ 0.02", "Supported": check(h1["p"] <= 0.02)},
    {"Hypothesis": "H2 Mobilization criticality",
     "Series and window": "Beissinger demonstrations, 1987-1991 (ten half-years)",
     "Test statistic": "Kendall's τ, branching ratio against half-year",
     "Estimate": f"{h2['statistic']:+.3f}", "p": af.fmt_p(h2["p"]),
     "Decision rule": "Holm (α = 0.05); must also hold under R1 and R3", "Supported": check(holm["H2"])},
    {"Hypothesis": "H3 Bloc slowing",
     "Series and window": "Bloc-state protest (six Warsaw Pact states), 1 Jan 1985 - 9 Nov 1989",
     "Test statistic": "Slope of 180-day rolling lag-1 autocorrelation (per year)",
     "Estimate": f"{h3['statistic'] * PER_YEAR:+.4f}", "p": af.fmt_p(h3["p"]),
     "Decision rule": "Holm (α = 0.05)", "Supported": check(holm["H3"])},
])
cal_file = OUTDIR / "RESULTS_threshold_calibration.csv"          # written by s1_00
h3_file = OUTDIR / "RESULTS_H3_calibration.csv"                  # written by s1_00
h3_note = ""
if h3_file.exists():
    c3 = pd.read_csv(h3_file).set_index("scenario")["reject_p_le_0_05"]
    h3_note = (f" H3 (simulation, p ≤ 0.05): false alarms {c3.iloc[0]:.1%} with constant memory; power "
               f"{c3.iloc[1]:.0%} for moderate and {c3.iloc[2]:.0%} for strong slowing.")
if cal_file.exists():
    cal = pd.read_csv(cal_file).set_index("scenario")["reject_p_le_0_02"]
    nulls = cal[cal.index.str.startswith("Null")]
    cal_note = (f"In the simulation calibration (s1_00), the p ≤ 0.02 rule raises false alarms in "
                f"{nulls.drop('Null: constant coupling (0.3)').min():.1%}-{nulls.drop('Null: constant coupling (0.3)').max():.1%} "
                f"of datasets with independent channels, shared SWB reporting drift, or channels slowing separately, but in "
                f"{cal['Null: constant coupling (0.3)']:.0%} when the channels are coupled at a constant level; power is "
                f"{cal['Power: coupling rising 0 -> 0.3']:.0%} for coupling rising to 0.3 and {cal['Power: coupling rising 0 -> 0.6']:.0%} for 0.6." + h3_note)
else:
    cal_note = "Run s1_00_threshold_calibration.py first for the calibration of the p ≤ 0.02 rule."
notes1 = [
    "Notes: One-sided p-values, computed as (1 + number of null replicates ≥ observed) / (1 + 199). "
    "H1: 199 surrogates, each channel circularly shifted 30-90 days within its own span, any two channels at least "
    "30 days apart. H2: 199-replicate parametric bootstrap under a constant branching ratio. "
    "H3: 199 constant-coefficient AR(1) surrogates.",
    "✓ = supported and ✗ = not supported under the decision rule fixed before the analysis. " + cal_note +
    " H2 and H3 are Holm-corrected as a family (α = 0.05).",
    "* p < 0.05, ** p < 0.01, *** p < 0.001 (conventional levels, shown for reference; decisions follow the fixed rules).",
    "Residuals: SWB channels relative to a 60-day smoothed rate scaled by SWB's daily output; Beissinger and Francisco "
    "relative to a 60-day smoothed mean; all capped at ±3. Bloc-state protest: new protest and exit episodes in the GDR, "
    "Poland, Hungary, Czechoslovakia, Bulgaria and Romania (each ongoing event counted once, on its first day).",
    SOURCE]
af.paper_table(t1, "Table 1. Aggregate tests of early-warning signatures before the Soviet collapse",
                            notes1, f"{OUTDIR}/TABLE_1_aggregate_tests")

# Table 2: synchrony by channel pair (descriptive detail behind H1)
names = {"domestic-legal": "Domestic mobilization - center-republic legal",
         "domestic-bloc": "Domestic mobilization - bloc-state protest",
         "bloc-legal": "Bloc-state protest - center-republic legal"}
windows = {"domestic-legal": "1 Jan 1987 - 25 Dec 1991", "domestic-bloc": "1 Jan 1987 - 9 Nov 1989",
           "bloc-legal": "1 Jan 1985 - 9 Nov 1989"}
det = h1["detail"]
t2 = pd.DataFrame([{"Channel pair": names[r.pair], "Window": windows[r.pair],
                    "Lag search (0-3 days)": "Yes" if r.lag_search else "No",
                    "Slope of rolling correlation (per year)": f"{r.slope * PER_YEAR:+.4f}",
                    "Windows": f"{r.windows:,}", "Skipped": f"{r.skipped_share:.0%}",
                    "In average": check(not r.dropped)} for r in det.itertuples()])
notes2 = ["Notes: Descriptive detail behind H1; pair slopes are not tested individually. 180-day windows; "
          "a window is skipped if fewer than 60% of its days are valid, and a pair leaves the average if more than 20% "
          "of its windows are skipped. Lag search (pairs with the SWB legal channel): Beissinger or Francisco day t is "
          "correlated with SWB day t + l, l = 0-3, and the maximum is taken in each window, to absorb SWB's publication lag.",
          SOURCE]
af.paper_table(t2, "Table 2. Synchrony by channel pair", notes2, f"{OUTDIR}/TABLE_2_synchrony_pairs")
print("Saved Tables 1 and 2 (.docx) to output/stage1")

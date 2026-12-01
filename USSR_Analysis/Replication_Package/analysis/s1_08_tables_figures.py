# ==============================================================================
# s1_08_tables_figures.py
# Stage 1: paper tables and figures for the results that had none (built from the saved RESULTS files; nothing is
# re-estimated). Run after s1_00, s1_05, s1_06 and s1_07.
#   1. Table: simulation calibration of the synchrony test (s1_00)
#   2. Table: two-channel synchrony, shock exclusions and second observer (s1_05)
#   3. Table and figure: weekly lead-lag correlation, domestic mobilization vs centre-republic legal (s1_05)
#   4. Table and figure: power of the two-channel synchrony test by event density (s1_06)
#   5. Table: event level and dispersion by year (s1_07)
#   6. Paper tables for Stage 1 (added 26 Oct 2026): the three tests with their power and false alarms, and the
#      robustness checks (s1_00, s1_01, s1_02). These are the tables the paper's §4.1 cites.
#
# Michael Nahhas, 2026-10-15; 2026-10-25: calibration notes for the Francisco bloc channel; H3 calibration table.
# Run: python s1_08_tables_figures.py   (seconds)
# ==============================================================================

import numpy as np
import pandas as pd

import analysis_functions as af
import common

OUTDIR = common.OUT / "stage1"
R = lambda name: pd.read_csv(OUTDIR / f"RESULTS_{name}.csv")
num = af.num
plt = af.fig_style()
SOURCE = ("Sources: Author's calculations using Beissinger's (2002) data on Soviet demonstrations and mass violent events, "
          "1987-1992, and the Cline Center Historical Phoenix Event Data, v1.3.0, BBC Summary of World Broadcasts "
          "(Althaus et al., 2020).")
SOURCE_FR = SOURCE.replace("(Althaus et al., 2020).", "(Althaus et al., 2020), and the European Protest and Coercion "
                                                     "Data, 1980-1995 (Francisco, n.d.).")
SOURCE_NYT = SOURCE.replace("BBC Summary of World Broadcasts", "BBC Summary of World Broadcasts, New York Times and Wall Street Journal")
SOURCE_FIG = ("Source: Author's calculations using Beissinger (2002) and the Cline Center Historical Phoenix Event Data, v1.3.0, "
              "BBC Summary of World Broadcasts (Althaus et al., 2020).")

## 1. Calibration of the synchrony test ##
cal = R("threshold_calibration")
t = pd.DataFrame({
    "Scenario": cal.scenario.str.replace("Null: ", "").str.replace("Power: ", "").str.replace("->", "→"),
    "Kind": np.where(cal.scenario.str.startswith("Null"), "False alarms (no rising coupling)", "Power (rising coupling)"),
    "Simulated datasets": cal.datasets.map("{:,}".format),
    "Rejection rate, p ≤ 0.02 (decision rule)": cal.reject_p_le_0_02.map(lambda x: num(x)),
    "95% interval": cal.interval_95.str.replace("-", "–"),
    "Rejection rate, p ≤ 0.05": cal.reject_p_le_0_05.map(lambda x: num(x))})
af.show_table(t, "Simulation calibration of the synchrony test", [
    "Notes: Each simulated dataset reproduces the three Stage 1 channels day by day, 1985-1991 (each over its own span): "
    "every channel matches its observed 60-day smoothed rate and its residual variance; the SWB legal channel also "
    "matches SWB's daily output and its two-day publication lag. Daily counts are Poisson around a latent AR(1) process "
    "(φ = 0.9); coupling is the share of latent variance the channels share. The synchrony test (199 small-shift "
    "surrogates) is run on every dataset, exactly as on the real data. Rejection rate = share of datasets with p at or "
    "below the threshold; Wilson 95% interval for that share. Null scenarios: independent channels; a common slow drift "
    "in reporting shared by the two press-coded event channels (legal and bloc); coupling constant at 0.3; each channel "
    "slowing on its own (AR coefficient rising 0.5 → 0.97). Power scenarios: coupling rising linearly from 0 to 0.3 or 0.6.",
    f"The constant-coupling null is not part of H1's null hypothesis (no coupling), so its "
    f"{cal.set_index('scenario').loc['Null: constant coupling (0.3)', 'reject_p_le_0_02']:.0%} rejection rate is a caution, "
    "not a size violation: rising event density alone can lift measured correlation between already-coupled channels.",
    SOURCE_FR], OUTDIR / "TABLE_synchrony_calibration")

## 1b. Calibration of the bloc slowing test (H3) ##
c3 = R("H3_calibration")
t = pd.DataFrame({
    "Scenario": c3.scenario.str.replace("H3 null: ", "").str.replace("H3 power: ", "").str.replace("->", "→"),
    "Kind": np.where(c3.scenario.str.startswith("H3 null"), "False alarms (constant memory)", "Power (rising memory)"),
    "Simulated datasets": c3.datasets.map("{:,}".format),
    "Rejection rate, p ≤ 0.05": c3.reject_p_le_0_05.map(lambda x: num(x)),
    "95% interval": c3.interval_95.str.replace("-", "–"),
    "Rejection rate, p ≤ 0.025 (Holm, smaller of two p)": c3.reject_p_le_0_025.map(lambda x: num(x))})
af.show_table(t, "Simulation calibration of the bloc slowing test", [
    "Notes: Each simulated dataset reproduces the bloc channel (new protest and exit episodes in the six Warsaw Pact "
    "states), 1 Jan 1985 - 9 Nov 1989: daily Poisson counts around the observed 60-day smoothed rate, with a latent AR(1) "
    "process scaled to the observed residual variance. Null: latent AR coefficient constant at 0.5, which reproduces the "
    "observed day-to-day memory of the bloc residuals. Power: coefficient rising linearly from 0.5 to 0.85 (moderate) or "
    "0.97 (strong) over 1985-1991, so the test window sees about the first two-thirds of the rise. The bloc slowing test (199 constant-coefficient AR(1) surrogates) is run on every dataset, "
    "exactly as on the real data. Under the Holm correction across H2 and H3, the smaller p must be ≤ 0.025.",
    "The false-alarm rate is well above 5%: the bloc channel's event rate climbs steeply in 1989, and as the rate rises "
    "the persistent part of the signal makes up more of the residual, which lifts measured autocorrelation; the "
    "constant-coefficient AR(1) surrogates do not model this. The test therefore leans toward finding slowing, so a null "
    "result is conservative, and the power figures should be read with that size in mind.",
    SOURCE_FR], OUTDIR / "TABLE_H3_calibration")

## 2. Two-channel synchrony ##
two = R("two_channel_synchrony")
t = pd.DataFrame({
    "Specification": two.specification.str.strip().str.replace("+-", "±", regex=False).str.replace(" - ", "–", regex=False)
                     .str.replace("excluding", "Excluding").str.replace(r"^(SWB|NYT\+WSJ), 1987-1990", r"\1, 1987-1990 only", regex=True),
    "Slope of rolling correlation (per year)": two.slope_per_year.map(lambda x: num(x, 4, True)),
    "p": two.p.map(af.fmt_p),
    "Mean correlation, first year": two.corr_first_year.map(lambda x: num(x)),
    "Mean correlation, last year": two.corr_last_year.map(lambda x: num(x))})
t.insert(0, "Panel", ["Primary observer (SWB)"] * 3 + ["Second observer (NYT+WSJ)"] * 2 + ["Primary observer (SWB)"])
t = t.iloc[[0, 1, 2, 5, 3, 4]].reset_index(drop=True)
af.show_table(t, "Synchrony of domestic mobilization and centre-republic legal contention, bloc channel dropped", [
    "Notes: The H1 synchrony test restricted to the two domestic channels: Beissinger demonstrations and centre-republic "
    "legal events (SWB, or NYT and WSJ as a second observer), 1987-1991. 180-day rolling correlation of the residuals, with "
    "a 0-3 day lag search for the press channel; slope per year; one-sided p from 999 small-shift surrogates. "
    "Exclusions remove ±30 days around the Vilnius events (13 January 1991) and the August coup (19 August 1991). "
    "The 1987-1990 rows stop before a break in the New York Times part of the Phoenix pipeline in 1991.",
    "These checks are exploratory; the decision rule for H1 (p ≤ 0.02) applies to the three-channel test in the main table. "
    "* p < 0.05, ** p < 0.01, *** p < 0.001.",
    SOURCE_NYT], OUTDIR / "TABLE_two_channel_synchrony")

## 3. Lead-lag profile ##
ll = R("lead_lag")
P = list(dict.fromkeys(ll.period))
wide = ll.pivot(index="lag_weeks", columns="period", values="corr")[P]
band = ll.groupby("period").band_95.first()[P]
t = pd.DataFrame({"Lag (weeks)": [f"{L:+d}" if L else "0" for L in wide.index]})
for p in P:
    t[f"{p.replace('-', '–')} (band ±{band[p]:.3f})"] = [num(v, 3, True) + ("†" if abs(v) > band[p] else "") for v in wide[p]]
NOTE_LL = ("Notes: Correlation of weekly mean residuals of domestic mobilization (Beissinger demonstrations) in week t with "
           "centre-republic legal events (SWB) in week t + lag. Positive lags: mobilization leads legal contention; negative "
           "lags: legal contention leads. Band = ±2/√(weeks), the approximate 95% band for a single correlation under "
           "independence; † marks values outside it. With 13 lags per period, about one value in twenty falls outside by chance.")
af.show_table(t, "Weekly lead-lag correlation of domestic mobilization and centre-republic legal contention",
              [NOTE_LL, SOURCE], OUTDIR / "TABLE_lead_lag")

fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.4), sharey=True)
for ax, p in zip(axes, P):
    x = wide.index.to_numpy(); y = wide[p].to_numpy()
    ax.axhspan(-band[p], band[p], color=af.BAND, lw=0, zorder=0)
    ax.axhline(0, color=af.MUTED, lw=0.8)
    ax.bar(x, y, width=0.6, color=[af.SERIES[0] if abs(v) > band[p] else "#9ec5f4" for v in y], zorder=2)
    ax.set_title(p.replace("-", "–"), loc="left", color=af.INK)
    ax.set_xticks([-6, -3, 0, 3, 6]); ax.set_xlabel("Lag (weeks)"); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Correlation")
axes[0].text(-6.4, band[P[0]] + 0.01, "95% band", fontsize=7, color=af.MUTED, va="bottom")
fig.tight_layout(w_pad=1.0)
af.save_figure(fig, OUTDIR, "FIGURE_lead_lag",
               "Weekly lead-lag correlation of domestic mobilization and centre-republic legal contention",
               NOTE_LL.replace("; † marks values outside it", "; darker bars fall outside it") + "\n" + SOURCE_FIG)

## 4. Power by event density ##
pw = R("power_by_density")
K = sorted(pw.density_k.unique()); A = sorted(pw.coupling_max.unique())
fmtk = lambda k: f"×{k:g}" + (" (observed)" if k == 1 else "")
rows = []
for a in A:
    s = pw[pw.coupling_max == a].set_index("density_k")
    rows.append({"Coupling at end of 1991": f"{a:.1f}" + (" (no coupling: false alarms)" if a == 0 else ""),
                 **{fmtk(k): f"{s.loc[k, 'reject_0_05']:.2f} ({s.loc[k, 'reject_0_02']:.2f})" for k in K}})
t = pd.DataFrame(rows)
n = int(pw.n.iloc[0])
NOTE_PW = ("Notes: Share of simulated datasets in which the two-channel synchrony test (domestic mobilization vs "
           "centre-republic legal contention, 1987-1991) rejects at p ≤ 0.05 (p ≤ 0.02 in parentheses). Each channel is "
           "simulated at its observed daily rate multiplied by the density factor (below 1: thinner data; above 1: denser), "
           "with each channel's latent scale tuned to its observed residual variance and latent coupling rising linearly "
           f"from 0 to the value shown; {n} datasets per cell, 199 surrogates each.")
af.show_table(t, "Power of the two-channel synchrony test by event density", [NOTE_PW, SOURCE],
              OUTDIR / "TABLE_power_by_density")

fig, ax = plt.subplots(figsize=(6.0, 3.2))
ax.axhline(0.05, color="#8a8984", lw=0.8, ls=(0, (3, 3)), label="5% false-alarm rate")
ax.axvline(1, color=af.MUTED, lw=0.7, ls=":")
ax.text(1.04, 0.98, "Observed density", fontsize=7, color=af.MUTED, va="top")
cols = ["#8a8984"] + af.SERIES[:3]
for a, c in zip(A, cols):
    s = pw[pw.coupling_max == a].sort_values("density_k")
    ax.plot(s.density_k, s.reject_0_05, color=c, marker="o", ms=4.5, mec="white", mew=1.0,
            label=("No coupling" if a == 0 else f"Coupling rising to {a:.1f}"), zorder=3)
    ax.text(K[-1] * 1.12, s.reject_0_05.iloc[-1], "No coupling" if a == 0 else f"to {a:.1f}", fontsize=7.5,
            color=af.INK, va="center")
ax.set_xscale("log"); ax.set_xticks(K, [f"×{k:g}" for k in K]); ax.minorticks_off()
ax.set_xlim(K[0] / 1.2, K[-1] * 1.9); ax.set_ylim(0, 1.0)
ax.set_xlabel("Event density relative to the observed data"); ax.set_ylabel("Rejection rate at p ≤ 0.05")
ax.legend(frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.8, columnspacing=1.2)
fig.tight_layout()
af.save_figure(fig, OUTDIR, "FIGURE_power_by_density", "Power of the two-channel synchrony test by event density", y=1.08, note=
               NOTE_PW.replace(" (p ≤ 0.02 in parentheses)", "") + "\n" + SOURCE_FIG)

## 5. Level and dispersion ##
ld = R("level_dispersion").set_index("channel"); yr = R("level_dispersion_by_year")
names = {"domestic": "Domestic mobilization (Beissinger)", "legal": "Centre-republic legal (SWB)"}
rows = []
for ch in ["domestic", "legal"]:
    for r in yr[yr.channel == ch].itertuples():
        rows.append({"Channel": names[ch], "Year": str(r.year), "Mean daily level": num(r.level, 2),
                     "Raw variance": num(r.raw_variance, 2), "Fano factor": num(r.fano, 2),
                     "Residual variance": num(r.residual_variance, 2)})
    rows.append({"Channel": names[ch], "Year": "Correlation with level", "Mean daily level": "",
                 "Raw variance": num(ld.loc[ch, "corr_level_raw_variance"], 2), "Fano factor": num(ld.loc[ch, "corr_level_fano"], 2),
                 "Residual variance": num(ld.loc[ch, "corr_level_residual_variance"], 2)})
t = pd.DataFrame(rows)
af.show_table(t, "Event level and dispersion in the domestic channels", [
    "Notes: Statistics over the 180-day window ending on the last day of each year. Level = mean daily count (legal events "
    "per unit of SWB daily output). Fano factor = variance / mean of daily counts. Residual variance = variance of the "
    "residuals the Stage 1 tests use (relative to a 60-day smoothed rate, capped at ±3). Correlation with level: across all "
    "180-day windows, 1985 (legal) or 1987 (domestic) to 1991. In both channels the variance, including the residual "
    "variance, rises with the event level.",
    SOURCE], OUTDIR / "TABLE_level_dispersion")


## 6. Paper tables for Stage 1: tests (with power and false alarms) and robustness ##
PER_YEAR = 365.25
agg = R("aggregate_tests").set_index("test")
pairs = R("H1_pairs").set_index("pair")
cal = R("threshold_calibration").set_index("scenario")["reject_p_le_0_02"]
c3 = R("H3_calibration").set_index("scenario")["reject_p_le_0_05"]
rob = R("robustness").set_index("check")
c2 = R("H2_calibration").set_index("scenario")
H2_POWER = c2.loc["S2 n rising 0.3 -> 0.9 (power)", "share_above_critical"]   # s1_09
H2_CRIT = c2["critical_tau"].iloc[0]
x = lambda ok: "✓" if ok else "✗"
h1, h2, h3 = agg.loc["H1 synchrony (primary)"], agg.loc["H2 criticality"], agg.loc["H3 bloc slowing"]
fa_h1 = max(cal["Null: independent channels"], cal["Null: shared reporting drift (legal and bloc)"],
            cal["Null: channels slowing separately"])
rows = [
    ("Synchrony (primary)", "Domestic mobilization, center-republic legal, bloc-state protest, 1985-1991",
     "Mean slope of 180-day rolling correlation (per year)", num(h1.statistic * PER_YEAR, 4, True), af.fmt_p(h1.p),
     "p ≤ 0.02", x(h1.supported),
     f"{cal['Power: coupling rising 0 -> 0.3']:.3f} / {cal['Power: coupling rising 0 -> 0.6']:.3f}", f"{fa_h1:.3f}ᵃ"),
    ("   Domestic - legal", "1 Jan 1987 - 25 Dec 1991", "Pair slope (per year)", num(pairs.loc["domestic-legal", "slope"] * PER_YEAR, 4, True), "", "", "", "", ""),
    ("   Domestic - bloc", "1 Jan 1987 - 9 Nov 1989", "Pair slope (per year)", num(pairs.loc["domestic-bloc", "slope"] * PER_YEAR, 4, True), "", "", "", "", ""),
    ("   Bloc - legal", "1 Jan 1985 - 9 Nov 1989", "Pair slope (per year)", num(pairs.loc["bloc-legal", "slope"] * PER_YEAR, 4, True), "", "", "", "", ""),
    ("Self-excitation", "Beissinger demonstrations, 1987-1991 (ten half-years)", "Kendall's τ, branching ratio against half-year",
     num(h2.statistic, 3, True), af.fmt_p(h2.p), "Holm (α = 0.05); must also hold in robustness checks", x(h2.supported),
     f"— / {H2_POWER:.3f}ᵇ", "—"),
    ("Bloc slowing", "Bloc-state protest, 1 Jan 1985 - 9 Nov 1989", "Slope of 180-day rolling lag-1 autocorrelation (per year)",
     num(h3.statistic * PER_YEAR, 4, True), af.fmt_p(h3.p), "Holm (α = 0.05)", x(h3.supported),
     f"{c3.iloc[1]:.3f} / {c3.iloc[2]:.3f}ᶜ", f"{c3.iloc[0]:.3f}ᶜ"),
]
t = pd.DataFrame(rows, columns=["Test", "Series and window", "Statistic", "Estimate", "p", "Decision rule", "Supported",
                                "Power (moderate / strong)", "False alarms"])
af.show_table(t, "Stage 1: aggregate early-warning tests, power and false alarms", [
    "Notes: One-sided p-values from 199 surrogates (synchrony: each channel circularly shifted 30-90 days; bloc slowing: "
    "constant-coefficient AR(1)) or a 199-replicate parametric bootstrap under a constant branching ratio (self-excitation). Pair slopes are descriptive "
    "detail behind the synchrony test and are not tested individually. Power and false alarms are rejection rates in 400 simulated datasets "
    "per scenario at the test's decision threshold (synchrony p ≤ 0.02; bloc slowing p ≤ 0.05). ✓ = supported, ✗ = not supported.",
    f"ᵃ Largest rate across three nulls without coupling (independent channels, shared reporting drift, channels slowing "
    f"separately). With the channels coupled at a constant 0.3, the rate is {cal['Null: constant coupling (0.3)']:.3f}. "
    "Synchrony power: latent coupling rising from 0 to 0.3 (moderate) or 0.6 (strong).",
    f"ᵇ Branching ratio rising from 0.3 to 0.9, in 400 simulated histories judged against a critical τ of {H2_CRIT:.3f}, the 95th "
    "percentile of τ with the ratio constant at 0.5.",
    "ᶜ Latent memory constant at 0.5 (false alarms) or rising from 0.5 to 0.85 (moderate) or 0.97 (strong). Because the "
    "test raises false alarms well above 5% on this series, the power figures overstate clean power and a null is "
    "conservative.",
    "* p < 0.05, ** p < 0.01, *** p < 0.001.",
    SOURCE_FR], OUTDIR / "TABLE_stage1_tests")

grid = rob[rob.index.str.startswith("Grid")]
r = lambda k: rob.loc[k]
rrow = lambda test, check, what, est, p, verdict: (test, check, what, est, p, verdict)
rows = [
    rrow("Synchrony", "Settings grid (9 cells)", "Window 120/180/365 days × smoothing 30/60/120 days",
         f"{grid.statistic.min() * PER_YEAR:+.4f} to {grid.statistic.max() * PER_YEAR:+.4f}", f"{grid.p.min():.3f}-{grid.p.max():.3f}",
         f"{int((grid.p > 0.02).sum())}/9 null"),
    rrow("Synchrony", "Second observer", "NYT + WSJ in place of SWB for the legal channel",
         num(r("Second observer (NYT+WSJ)").statistic * PER_YEAR, 4, True), af.fmt_p(r("Second observer (NYT+WSJ)").p), x(r("Second observer (NYT+WSJ)").p > 0.02) + " null"),
    rrow("Synchrony", "Restricted domestic series", "SWB movement-conflict events in the USSR in place of Beissinger",
         num(r("Restricted Phoenix domestic").statistic * PER_YEAR, 4, True), af.fmt_p(r("Restricted Phoenix domestic").p), x(r("Restricted Phoenix domestic").p > 0.02) + " null"),
    rrow("Synchrony", "Placebo: quiet period", "Synchrony in 1980-1984",
         num(r("Placebo P2 (synchrony, 1980-84)").statistic * PER_YEAR, 4, True), af.fmt_p(r("Placebo P2 (synchrony, 1980-84)").p), x(r("Placebo P2 (synchrony, 1980-84)").p > 0.05) + " no false signal"),
]
for k, label, what in [("R1 large demonstrations (df 10)", "Large demonstrations only", "Demonstrations with 4,000+ participants"),
                       ("R3 background df 6", "Less flexible background", "Hawkes background with 6 df (main: 10)"),
                       ("R3 background df 15", "More flexible background", "Hawkes background with 15 df")]:
    rows.append(rrow("Self-excitation", label, what, f"τ = {r(k).statistic:+.3f}", af.fmt_p(r(k).p), x(r(k).p > 0.05) + " null"))
k = "Placebo P1 (bloc slowing test, Western controls 1985-89)"
rows.append(rrow("Bloc slowing", "Placebo: Western controls", "Same test on protest in the FRG, Netherlands and Austria, 1 Jan 1985 - 9 Nov 1989",
                 num(r(k).statistic * PER_YEAR, 4, True), af.fmt_p(r(k).p), x(r(k).p > 0.05) + " no false signal"))
k = "Legal contention (rate ratio)"
rows.append(rrow("Measurement", "Legal channel validity", "Rate of center-republic legal events, 1990-91 vs 1985-89",
                 f"Rate ratio = {r(k).statistic:.2f}", af.fmt_p(r(k).p), x(r(k).p <= 0.05) + " channel registers escalation"))
k = "Hard-event share (Soviet minus other-events trend)"
rows.append(rrow("Measurement", "Hard-event share", "Does the Soviet hard-event share fall faster than in SWB's other coverage?",
                 f"{r(k).statistic:+.3f} (logit per year)", af.fmt_p(r(k).p), x(r(k).p > 0.05) + " no reporting dilution"))
t = pd.DataFrame(rows, columns=["Test", "Check", "What it tests", "Estimate", "p", "Outcome"])
af.show_table(t, "Stage 1: robustness checks", [
    "Notes: Synchrony and slowing estimates are slopes of 180-day rolling statistics, per year. One-sided p-values from 199 "
    "surrogates or bootstrap replicates, except legal channel validity (999 month-block bootstrap replicates; smallest "
    "attainable p = 0.001) and the hard-event share (quasi-binomial logistic regression with an overdispersion correction). "
    "Outcome: ✓ = the check came out as stated; ✗ = it did not. Robustness checks do not change any verdict, except that "
    "self-excitation must also hold in its three checks.",
    "* p < 0.05, ** p < 0.01, *** p < 0.001.",
    SOURCE_FR.replace("BBC Summary of World Broadcasts", "BBC Summary of World Broadcasts, New York Times and Wall Street Journal")],
    OUTDIR / "TABLE_stage1_robustness")

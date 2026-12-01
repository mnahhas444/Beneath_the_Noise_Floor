# ==============================================================================
# a_03_tables.py
# Appendix: paper tables for the appendix analyses, built from the saved RESULTS files (nothing is re-estimated).
# Run after s2_06, a_01 and a_02.
#   1. Other channels of propagation: Union-level cross-channel models and bloc protest -> western republics (s2_06)
#   2. Protest around repression episodes (s2_06)
#   3. Protest, violence and legal contention around center signals (s2_06)
#   4. Event density in the Francisco data, raw rows vs episodes (a_01)
#   5. Daily early-warning statistics in the bloc states and Western controls (a_01)
#   6. Weekly pooled test in the bloc states, with variants and Western controls (a_01)
#   7. Unit-level test in the Soviet republics: real dates, placebo dates and robustness (a_02)
#   8. Branching ratios by unit (a_02)
#   9. Calibrated pooled p-values (a_02)
#
# Michael Nahhas, 2026-10-15. Run: python a_03_tables.py   (seconds)
# ==============================================================================

import pandas as pd

import analysis_functions as af
import common

OUTDIR = common.OUT / "appendix"
R = lambda name: pd.read_csv(OUTDIR / f"RESULTS_{name}.csv")
num = af.num
S_BEIS = "Beissinger's (2002) data on Soviet demonstrations and mass violent events, 1987-1991"
S_PHX = ("the Cline Center Historical Phoenix Event Data, v1.3.0, BBC Summary of World Broadcasts, New York Times and "
         "Wall Street Journal (Althaus et al., 2020)")
S_FR = "the European Protest and Coercion Data, 1980-1995 (Francisco, n.d.)"
src = lambda *s: "Sources: Author's calculations using " + (", ".join(s[:-1]) + " and " + s[-1] if len(s) > 1 else s[0]) + "."
EXPL = "Exploratory analysis, designed after the Stage 1 results were known."

## 1. Other channels ##
cc = R("union_cross_channel"); bl = R("bloc_to_republics")
rows = [{"Panel": "A. Union level, weekly", "Sender → receiver": r.specification.replace("->", "→"),
         "b (lag 1)": num(r.b, 3, True), "z (lag 1)": num(r.z, 2, True), "z (lag 2)": num(r.lag2_z, 2, True),
         "Lead z": num(r.lead_z, 2, True)} for r in cc.itertuples()]
rows += [{"Panel": "B. Bloc states → Soviet republics", "Sender → receiver": r.analysis.replace("->", "→"),
          "b (lag 1)": num(r.b, 3, True), "z (lag 1)": num(r.z, 2, True), "z (lag 2)": "—", "Lead z": num(r.lead_z, 2, True)}
         for r in bl.itertuples()]
af.show_table(pd.DataFrame(rows), "Other channels of propagation", [
    "Notes: Panel A: weekly Union-wide series, 1987-1991 (bloc relations to 9 November 1989; NYT and WSJ to 1990, before "
    "a break in the New York Times part of the Phoenix pipeline). Negative binomial model of the receiver with its own "
    "lags 1-2, the sender's lags 1-2, the sender one week ahead (lead, a falsification check) and a smooth trend (natural "
    "spline, 8 df), dispersion fixed at 0.5; a press-based receiver uses the source's weekly output as exposure; HAC "
    "standard errors (4 lags). Panel B: "
    "weekly demonstrations by republic, January 1987 - June 1990, with own lags 1-2, republic and week fixed effects; b = "
    "effect of log(1 + new protest and exit episodes in the six bloc states last week) on the Baltic and western "
    "republics; dispersion fixed at 1; standard errors clustered by republic. A lead z near or above 2 means the timing cannot separate the "
    "sender's effect from common shocks.", EXPL, src(S_BEIS, S_PHX, S_FR)], OUTDIR / "TABLE_other_channels")

## 2. Repression episodes ##
rp = R("repression_episodes")
t = pd.DataFrame({"Episode": rp.episode.str.replace(r" (\d{4})-(\d\d)-(\d\d)", lambda m: f", {pd.Timestamp(m.group(0).strip()):%d %b %Y}".replace(", 0", ", "), regex=True),
                  "Target republic: weekly protest before": rp.target_before.map(lambda x: num(x, 2)),
                  "Target republic: after": rp.target_after.map(lambda x: num(x, 2)),
                  "Ratio after/before: target": rp.target_ratio.map(lambda x: num(x, 2)),
                  "Ratio: regional neighbors": rp.neighbors_ratio.map(lambda x: num(x, 2)),
                  "Ratio: rest of the Union": rp.rest_of_union_ratio.map(lambda x: num(x, 2))})
af.show_table(t, "Protest before and after repression episodes", [
    "Notes: Mean weekly demonstrations in the six weeks before and the six weeks after the week of each episode (the "
    "week itself excluded). Ratio = after / before, with the before-mean floored at 0.1. Regional neighbors: the other "
    "republics of the target's region; rest of the Union: republics outside that region. Five episodes, so descriptive "
    "only; the responses are heterogeneous.", EXPL, src(S_BEIS)], OUTDIR / "TABLE_repression_episodes")

## 3. Center signals ##
cs = R("centre_signals")
t = pd.DataFrame({"Signals": cs.signals.map(lambda x: x[0].upper() + x[1:]), "Number": cs.n.astype(str),
                  "Series": cs.series.str.replace("protest", "Demonstrations").str.replace("violence", "Mass violent events")
                  .str.replace("legal (SWB, per 1,000 events)", "Center-republic legal (SWB, per 1,000 events)", regex=False),
                  "Ratio after/before": cs.ratio.map(lambda x: num(x, 2)),
                  "Log ratio": cs.log_after_before.map(lambda x: num(x, 3, True)),
                  "Placebo mean log ratio": cs.placebo_mean.map(lambda x: num(x, 3, True)),
                  "p (two-sided)": cs.p_two_sided.map(af.fmt_p)})
af.show_table(t, "Protest, violence and legal contention around center signals", [
    "Notes: Hand-coded center signals, 1988-1991 (repression, legal concessions, legal restrictions and economic "
    "coercion). Ratio = mean daily level in the 14 days after the signal over the 14 days before (0.5 added to both), "
    "averaged in logs over signals. p: two-sided, against 999 placebo sets of the same number of random dates, "
    "mid-January 1988 - mid-November 1991. Several comparisons, so a single p below 0.05 (repression and violence) is "
    "weak evidence. * p < 0.05, ** p < 0.01, *** p < 0.001.", EXPL,
    src(S_BEIS, "the Cline Center Historical Phoenix Event Data, v1.3.0, BBC Summary of World Broadcasts (Althaus et al., "
        "2020); center signals hand-coded by the author")], OUTDIR / "TABLE_centre_signals")

## 4. Francisco density ##
fd = R("francisco_density")
order = common.BLOC + common.CONTROLS
w = fd.assign(cell=fd.rows.astype(int).map("{:,}".format) + " (" + fd.episodes.astype(int).map("{:,}".format) + ")") \
      .pivot(index="country", columns="year", values="cell").reindex(order)
t = w.reset_index().rename(columns={"country": "Country"}); t.columns = [str(c) for c in t.columns]
t.insert(1, "Group", ["Bloc state" if c in common.BLOC else "Western control" for c in t.Country])
af.show_table(t, "Event density in the Francisco data: event rows and episodes", [
    "Notes: Cells: event rows per year (all event types), with episodes in parentheses. An ongoing event is "
    "recorded on each day it continues; an episode counts it once, on its first day. Bloc states: the six Warsaw Pact "
    "states of Central and Eastern Europe; Western controls: three states that did not undergo a transition.",
    src(S_FR)], OUTDIR / "TABLE_francisco_density")

## 5. Daily statistics ##
dt = R("daily_tests_bloc_and_controls")
rows = []
for r in dt.itertuples():
    rows.append({"Series": r.series, "Group": "Western control" if r.control else ("Six bloc states" if r.series == "Bloc pooled" else "Bloc state"),
                 "Counting": "Event rows" if r.counting == "raw rows" else "Episodes", "Events": f"{int(r.events):,}",
                 "Rising AC1: AR(1) null": num(r.ac1_rising_p_AR1), "Rising variance: AR(1) null": num(r.var_rising_p_AR1),
                 "Rising AC1: Poisson null": num(r.ac1_rising_p_poisson), "Rising variance: Poisson null": num(r.var_rising_p_poisson),
                 "Rising AC1: 30-day shuffle": num(r.ac1_rising_p_shuffle), "Rising variance: 30-day shuffle": num(r.var_rising_p_shuffle)})
af.show_table(pd.DataFrame(rows), "Daily early-warning statistics in the bloc states and Western controls", [
    "Notes: One-sided p-values for a rising 180-day rolling lag-1 autocorrelation (AC1) and variance of daily counts "
    "(residuals from a 60-day smoothed rate, capped at ±3), 1985 to each state's transition (the Western controls to "
    "9 November 1989). Nulls: constant-coefficient AR(1) surrogates (499, the standard null); same-rate Poisson counts "
    "(299); days shuffled within 30-day blocks (299). The stricter nulls are run on event rows only. The standard null "
    "also flags the Western controls, which never tipped.", src(S_FR)], OUTDIR / "TABLE_daily_tests_bloc_controls")

## 6. Weekly pooled test ##
wk = R("weekly_bloc_tests")
main = wk[~wk.specification.str.startswith("Control")]
cols = [c for c in ["Poland", "GDR", "Czechoslovakia", "Bulgaria", "Hungary", "Romania"] if c in wk.columns]
t = pd.DataFrame({"Specification": main.specification.str[2:], "Pooled p": main.pooled_p_raw.map(lambda x: num(x, 3)),
                  **{c: main[c].map(lambda x: num(x, 3)) for c in cols}})
ctl = wk[wk.specification.str.startswith("Control")]
ends = ctl.specification.iloc[0].split("end dates ")[1].rstrip(")").split(", ")
t2 = pd.DataFrame({"Specification": ctl.specification.str.extract(r"Control (\w+)")[0] + " (Western control)",
                   **{pd.Timestamp(e).strftime("End %d %b %Y").replace("End 0", "End "): ctl[f"end_{i + 1}"].map(lambda x: num(x, 3))
                      for i, e in enumerate(ends)}})
NOTE_WK = ("Weekly counts from 1987 to each state's transition (Poland 4 June, Hungary 23 October, GDR 9 November, Bulgaria "
           "10 November, Czechoslovakia 17 November, Romania 22 December 1989). Unit p: one-sided test for a rising "
           "26-week rolling lag-1 autocorrelation (residuals from a 9-week smoothed rate) against 999 shuffles of weeks "
           "within 4-week blocks. Pooled p: Stouffer combination across the states with at least 65 weeks.")
af.show_table(t, "Weekly early-warning test in the bloc states: event rows, episodes and variants", [
    "Notes: " + NOTE_WK + " Main specification: protest and exit episodes. Unit p blank where a state has too few weeks "
    "after the variant's cut. Pooled p-values here are raw; their calibration against simulated null panels is in the "
    "calibration table.", src(S_FR)], OUTDIR / "TABLE_weekly_bloc_tests")
af.show_table(t2, "Weekly early-warning test in the Western controls at five fixed end dates", [
    "Notes: " + NOTE_WK.split(" Unit p")[0].replace("to each state's transition", "to each of five fixed end dates") + ". Cells: unit p for the control, episodes, with the test as in the bloc-state "
    "table.", src(S_FR)], OUTDIR / "TABLE_weekly_controls")

## 7. Republic panel ##
rp = R("republic_panel")
t = pd.DataFrame({"Resolution": rp.resolution.str.capitalize(), "Specification": rp.dates.map(lambda x: x[0].upper() + x[1:]),
                  "Republics": rp.units.astype(str), "Pooled p (raw)": rp.pooled_p_raw.map(lambda x: num(x, 4))})
af.show_table(t, "Unit-level early-warning test in the Soviet republics", [
    "Notes: Ten republics, each from January 1987 to its own declaration of sovereignty; demonstrations by republic. Weekly test as for the bloc states "
    "(26-week window, 9-week smoothing, 4-week shuffle blocks, 499 shuffles; daily: 180-day window, 60-day smoothing, "
    "30-day blocks); Stouffer pooling over republics with enough weeks. Placebo rows end the series 180-540 days early. "
    "Raw pooled p-values; the calibrated ones are in the calibration table.", EXPL, src(S_BEIS)],
    OUTDIR / "TABLE_republic_panel")

## 8. Branching ratios ##
br = R("branching_ratios")
t = pd.DataFrame({"Unit": br.unit, "Group": ["Soviet republic" if u in common.REPS else "Bloc state" for u in br.unit],
                  "Events": br.events.map("{:,}".format), "Branching ratio": br.branching.map(lambda x: num(x, 2)),
                  "Decay": br.decay.map(lambda x: num(x, 2)), "Converged": br.converged.map({True: "Yes", False: "No"})})
af.show_table(t, "Self-excitation of protest by unit", [
    "Notes: Discrete-time Hawkes model of daily events (Soviet republics: Beissinger demonstrations; bloc states: "
    "Francisco protest and exit episodes), 1987 to each unit's transition; spline background (6 df); decay chosen by "
    "likelihood. Branching ratio = expected events triggered by each event. Where the branching ratio is near zero the "
    "decay is not identified. Eight of the nine units with 100 or more events have branching ratios between 0.3 and 0.7, "
    "the range of the null settings in the calibration table.",
    src(S_BEIS, S_FR)], OUTDIR / "TABLE_branching_ratios")

## 9. Calibration ##
cal = R("unit_level_calibration")
t = pd.DataFrame({"Panel": cal.panel, "Pooled p (raw)": cal.pooled_p_raw.map(lambda x: num(x, 4)),
                  "Null branching ratio": cal.null_branching.map(lambda x: num(x, 1)), "Null decay": cal.null_decay.map(lambda x: num(x, 2)),
                  "False-positive rate of raw p ≤ 0.05": cal.false_positive_rate_at_0_05.map(lambda x: num(x, 2)),
                  "Calibrated p": cal.calibrated_p.map(lambda x: num(x, 3))})
af.show_table(t, "Calibrated pooled p-values for the unit-level early-warning test", [
    "Notes: Each null panel simulates every unit as a discrete Hawkes process with the stated branching ratio and decay "
    "and a background shaped like the unit's real 60-day smoothed rate (so event density rises as in the data, with no "
    "approach to a transition), and applies the same test and pooling; 100 null panels per setting, 199 shuffles per "
    "unit for both observed and simulated panels. Calibrated p = (1 + null panels with pooled p ≤ observed) / (1 + 100). "
    "Branching ratios estimated in the data are in the branching-ratios table.", EXPL,
    src(S_BEIS, S_FR)], OUTDIR / "TABLE_unit_level_calibration")

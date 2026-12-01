# ==============================================================================
# b_05_tables_figures.py
# Bridge: paper tables and figures, built from the saved RESULTS files (nothing is re-simulated). Run after b_01, b_03
# and b_04. (The aggregation-experiment figure is made by b_02.)
#   1. Table: aggregation experiment - detection rates and AUCs (b_01)
#   2. Table and figure: linear network aggregation - republic vs Union detection by network and shocks (b_03)
#   3. Table: linear lead-lag discriminator and false alarms from regional shocks (b_03)
#   4. Table and figure: Union-wide waves unpinned and the RSFSR left out (b_04)
#   5. Paper table for the aggregation experiment (added 26 Oct 2026): detection rates by statistic and spillover
#      strength (b_01). The table the paper's §4.3.1 cites.
#   6. Paper table for the aggregation experiment's robustness (added 26 Oct 2026): Panel A, linear network
#      aggregation; Panel B, lead-lag discriminator; Panel C, unpinned Union path and the RSFSR left out (b_03, b_04).
#      The table the paper's §4.3.2 cites.
#
# Michael Nahhas, 2026-10-15. Run: python b_05_tables_figures.py   (seconds)
# ==============================================================================

import numpy as np
import pandas as pd

import analysis_functions as af
import common

OUTDIR = common.OUT / "bridge"
R = lambda name: pd.read_csv(OUTDIR / f"RESULTS_{name}.csv")
num = af.num
plt = af.fig_style()
SOURCE = "Source: Author's calculations using Beissinger's (2002) data on Soviet demonstrations, 1987-1991."
SOURCE_FIG = "Source: Author's calculations using Beissinger (2002)."
SIM_ONLY = ("Source: Author's simulations; the networks are the real regional grouping and shared-border network of the "
            "15 Soviet republics.")

## 1. Aggregation experiment ##
ag = R("aggregation_experiment"); sc = R("aggregation_scenarios")
C = sc.spillover.tolist(); H = sc.histories.tolist()
lab_c = {1: "co-reported removed", 2: "main estimate", 3: "twice the main"}
rows = []
for r in ag.itertuples():
    rows.append({"Statistic": r.statistic.replace("Union aggregate: ", "Union: ").replace(" (Stage 2)", ""),
                 **{f"c = {C[i]:.3f} ({lab_c[i]})": f"{getattr(r, f'power_c{i}'):.2f} ({getattr(r, f'auc_c{i}'):.2f})" for i in (1, 2, 3)},
                 f"Two-sided, c = {C[2]:.3f}": num(r.power_c2_two_sided, 2),
                 "Observed value: percentile in no-spillover histories": num(r.observed_percentile_in_null, 2)})
t = pd.DataFrame(rows)
af.show_table(t, "Aggregation experiment: detection of spillover at the republic and Union levels", [
    "Notes: Cells: detection rate, with the AUC in parentheses. Detection rate = share of simulated weekly histories "
    "(1987-1991) in which the statistic exceeds its own 95th percentile in the histories without spillover (c = 0), so "
    "every statistic has a 5% false-positive rate at c = 0; AUC = probability that the statistic is larger in a random "
    "history with spillover than in a random history without it (0.5 = no separation). Two-sided: the statistic falls "
    "outside its central 95% range in the no-spillover histories, in either direction. Histories are simulated from the "
    "republic-week negative binomial model fitted to the Beissinger demonstrations, with the neighbor-to-neighbor "
    f"coefficient held at c; {', '.join(str(h) for h in H)} histories at c = {', '.join(f'{c:g}' for c in C)}. Week "
    "effects are refit at each c, so every history follows the observed Union-wide path, and the RSFSR keeps its observed "
    "series (relaxed in the unpinned table). Last column: where the statistic computed on the real data falls among "
    "the no-spillover histories.",
    "Exploratory analysis.", SOURCE], OUTDIR / "TABLE_aggregation_experiment")

## 2. Linear network aggregation ##
la = R("linear_aggregation")
Q = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.9]
SC = list(dict.fromkeys(la.scenario)); NETS = list(dict.fromkeys(la.network))
rows = []
for s in SC:
    for n in NETS:
        d = la[(la.scenario == s) & (la.network == n)].set_index("q")
        for test, col in [("Republic", "republic_power"), ("Union", "union_power")]:
            rows.append({"Shocks": s, "Network": n, "Test": test, **{f"q = {q:g}": num(d.loc[q, col], 2) for q in Q}})
t = pd.DataFrame(rows)
NOTE_LA = ("Notes: Linear system with no Soviet fitting: x[i,t] = 0.3 x[i,t-1] + c Σ_{j∈N(i)} x[j,t-1] + λ f[t] + "
           "g h[region(i),t] + e[i,t], 15 republics, 262 weeks. Spillover strength c = q (1 - 0.3)/ρ(W), so q is the share "
           "of the distance to an explosive system (q = 1). Networks: the real regional grouping (19 pairs), the real "
           "shared-border network, a random network with 19 pairs, and a dense random network (half of the 105 pairs). "
           "Shocks: none; a Union-wide AR(1) shock f (λ = 1.5) drawn anew in each history; the same Union-wide path in "
           "every history (as the aggregation experiment pins it); Union-wide plus regional AR(1) shocks h (g = 1). "
           "Republic test: t-statistic on the neighbor term in a two-way (republic and week) within regression. Union test: "
           "lag-1 autocorrelation of the demeaned Union sum. Each test is judged against its own 95th percentile at q = 0 "
           "(5% false positives); 1,000 histories per cell.")
af.show_table(t, "Linear network aggregation: detection of spillover at the republic and Union levels",
              [NOTE_LA + " Cells: detection rate.", "Exploratory analysis.", SIM_ONLY], OUTDIR / "TABLE_linear_aggregation")

fig, axes = plt.subplots(2, 2, figsize=(6.5, 4.8), sharex=True, sharey=True)
for ax, s in zip(axes.flat, SC):
    for n, c in zip(NETS, af.SERIES):
        d = la[(la.scenario == s) & (la.network == n)].sort_values("q")
        ax.plot(d.q, d.republic_power, color=c, lw=1.8)
        ax.plot(d.q, d.union_power, color=c, lw=1.4, ls=(0, (3, 2)))
    ax.axhline(0.05, color="#8a8984", lw=0.7, ls=":")
    ax.set_title(s, loc="left", color=af.INK, fontsize=8.5)
    ax.set_ylim(0, 1.03); ax.set_xlim(0, 0.9)
fig.supxlabel("Spillover strength q (share of the explosive threshold)", fontsize=9, y=0.0)
for ax in axes[:, 0]:
    ax.set_ylabel("Detection rate")
from matplotlib.lines import Line2D
h = [Line2D([], [], color=c, lw=1.8, label=n[0].upper() + n[1:] + " network") for n, c in zip(NETS, af.SERIES)]
h += [Line2D([], [], color=af.MUTED, lw=1.8, label="Republic test (solid)"),
      Line2D([], [], color=af.MUTED, lw=1.4, ls=(0, (3, 2)), label="Union test (dashed)")]
fig.legend(handles=h, frameon=False, fontsize=7.5, ncol=3, loc="lower left", bbox_to_anchor=(0.06, 0.98))
fig.tight_layout(rect=(0, 0, 1, 0.98))
af.save_figure(fig, OUTDIR, "FIGURE_linear_aggregation",
               "Linear network aggregation: republic-level and Union-level detection of spillover",
               NOTE_LA.replace("Notes: ", "Notes: Solid lines: republic test; dashed lines: Union test; dotted line: 5% "
                               "false-positive rate. ") + "\n" + SIM_ONLY, y=1.1)

## 3. Lead-lag discriminator ##
ll = R("linear_leadlag")
rows = []
for r in ll.itertuples():
    fa = pd.notna(r.false_alarm_rate)
    rows.append({"Case": r.case.replace("phi", "φ").replace(" .", " 0.").replace(": republic test false alarms", "").replace("(sd ", "(SD "),
                 "Mean t, neighbors last week": "—" if fa else num(r.mean_lag_t, 2, True),
                 "Mean t, neighbors next week (lead)": "—" if fa else num(r.mean_lead_t, 2, True),
                 "Share with lag t > 1.96 and lead t < 1": "—" if fa else num(r.share_lag_gt_1_96_and_lead_lt_1),
                 "Republic test false-alarm rate": num(r.false_alarm_rate) if fa else "—"})
t = pd.DataFrame(rows)
af.show_table(t, "Telling spillover from regional shocks: lead-lag check in the linear system", [
    "Notes: Linear system as in the linear aggregation table, regional network, Union-wide shocks (λ = 1.5); 1,000 "
    "histories per case. Spillover only: q = 0.15, no regional shocks. Regional shocks: one AR(1) shock per region "
    "(persistence φ), no spillover. Lag t from the model without the lead; lead t from the model with neighbors' "
    "next-week values added. Spillover shows a lag effect and no lead; persistent regional shocks show both. Last rows: "
    "share of histories in which regional shocks alone (no spillover; standard deviation as shown) push the republic test "
    "past its 95th percentile in histories without them.",
    "Exploratory analysis.", SIM_ONLY], OUTDIR / "TABLE_linear_leadlag")

## 4. Unpinned aggregation ##
up = R("unpinned_aggregation"); pw = up[up.part == "power"]
off = up[up.part == "level offset"]
SN = {"agg_ac1": "Lag-1 autocorrelation", "csd_var_trend": "Rising variance", "agg_persistence": "Self-excitation (persistence)",
      "agg_fano": "Dispersion (Fano)"}
order = [("rep_z", "Republic spillover test", "Republic level")] + \
        [(f"u15_{k}", v, "Union, 15 republics") for k, v in SN.items()] + [(f"u14_{k}", v, "Union, RSFSR left out (14)") for k, v in SN.items()]
cs = sorted(off.c.astype(float))
rows = []
for key, name, level in order:
    r = {"Level": level, "Statistic": name}
    for mode, ml in [("pinned", "Pinned"), ("unpinned", "Unpinned")]:
        s = pw[(pw["mode"] == mode) & (pw.statistic == key)]
        if len(s):
            s = s.iloc[0]
            r[f"{ml}: c = {cs[1]:.3f}"] = num(s.power_main, 2); r[f"{ml}: c = {cs[2]:.3f}"] = num(s.power_2x, 2)
            r[f"{ml}: two-sided, c = {cs[1]:.3f}"] = num(s.power_main_two_sided, 2)
        else:
            r[f"{ml}: c = {cs[1]:.3f}"] = r[f"{ml}: c = {cs[2]:.3f}"] = r[f"{ml}: two-sided, c = {cs[1]:.3f}"] = "—"
    rows.append(r)
t = pd.DataFrame(rows)
n_null = int(pw.n_null.iloc[0]); n_main = int(pw.n_main.iloc[0]); n_2x = int(pw.n_2x.iloc[0])
NOTE_UP = ("Notes: Detection rate = share of simulated histories in which the statistic exceeds its own 95th percentile in "
           "the same mode's histories without spillover (c = 0), so the false-positive rate is 5% throughout. Pinned: the "
           "aggregation experiment's simulator (week effects refit at each c, so every history follows the observed "
           "Union-wide path). Unpinned: week effects = a 13-week rolling-median trend of the fitted week effects plus the "
           "deviations around it, winsorised at the 5th and 95th percentiles and circularly shifted by a random offset in "
           "each history, plus a level offset chosen so the median total protest matches the observed total "
           f"(k = {', '.join(f'{x:+.3f}' for x in off.k)} at c = {', '.join(f'{c:g}' for c in cs)}). Union-wide waves "
           "keep their size and shape but land at different times. The RSFSR keeps its observed series in every history; "
           "'RSFSR left out' sums the other 14 republics. "
           f"{n_null} histories at c = 0, {n_main} at c = {cs[1]:.3f}, {n_2x} at c = {cs[2]:.3f}, per mode. The republic "
           "test is computed in unpinned mode only (pinned values are in the aggregation experiment table).")
af.show_table(t, "Aggregation experiment with Union-wide waves unpinned and the RSFSR left out", [
    NOTE_UP + " Two-sided: outside the central 95% range in either direction.", "Exploratory analysis.", SOURCE],
    OUTDIR / "TABLE_unpinned_aggregation")

fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.4), sharey=True)
labels = [f"{lv.replace('Union, ', '').replace('Republic level', 'Republic')}: {nm}" for _, nm, lv in order]
yy = np.arange(len(order))[::-1].astype(float); yy[1:] -= 0.5; yy[5:] -= 0.5
for ax, col, ttl in [(axes[0], "power_main", f"Main estimate (c = {cs[1]:.3f})"), (axes[1], "power_2x", f"Twice the main (c = {cs[2]:.3f})")]:
    for (key, _, _), y in zip(order, yy):
        v = {m: pw[(pw["mode"] == m) & (pw.statistic == key)][col] for m in ("pinned", "unpinned")}
        if len(v["pinned"]) and len(v["unpinned"]):
            ax.plot([v["pinned"].iloc[0], v["unpinned"].iloc[0]], [y, y], color=af.GRID, lw=2, zorder=1)
        if len(v["pinned"]):
            ax.plot(v["pinned"].iloc[0], y, "o", mfc="white", mec=af.SERIES[0], mew=1.4, ms=6, zorder=2)
        ax.plot(v["unpinned"].iloc[0], y, "o", color=af.SERIES[0], mec="white", mew=1.0, ms=6, zorder=3)
    ax.axvline(0.05, color="#8a8984", lw=0.7, ls=":")
    ax.set_xlim(0, 1.02); ax.set_title(ttl, loc="left", color=af.INK); ax.set_xlabel("Detection rate")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yy, ["Republic spillover test"] + [nm for _, nm, _ in order[1:]]); axes[0].tick_params(axis="y", length=0)
for y0, txt in [(yy[1] + 0.55, "Union, 15 republics"), (yy[5] + 0.55, "Union, RSFSR left out")]:
    axes[0].text(-0.02, y0, txt, transform=axes[0].get_yaxis_transform(), ha="right", fontsize=7.5, color=af.INK, style="italic")
h = [Line2D([], [], marker="o", ls="", mfc="white", mec=af.SERIES[0], mew=1.4, label="Pinned (observed Union-wide path)"),
     Line2D([], [], marker="o", ls="", color=af.SERIES[0], label="Unpinned (Union-wide waves shifted in time)")]
fig.legend(handles=h, frameon=False, fontsize=7.5, ncol=2, loc="lower left", bbox_to_anchor=(0.25, 0.97))
fig.tight_layout(rect=(0, 0, 1, 0.97))
af.save_figure(fig, OUTDIR, "FIGURE_unpinned_aggregation",
               "Aggregation experiment with Union-wide waves unpinned and the RSFSR left out",
               NOTE_UP.replace(" (pinned values are in the aggregation experiment table)", "") + " Dotted line: 5% "
               "false-positive rate.\n" + SOURCE_FIG, y=1.12)


## 5. Paper table: detection rates by statistic and spillover strength ##
ag = R("aggregation_experiment"); sc = R("aggregation_scenarios")
C = sc.spillover.tolist()
NAME = {"Republic-level spillover test (Stage 2)": ("Republic level", "Spillover test (Stage 2)"),
        "Union aggregate: lag-1 autocorrelation": ("Union level", "Lag-1 autocorrelation"),
        "Union aggregate: self-excitation (persistence)": ("Union level", "Self-excitation (persistence)"),
        "Union aggregate: dispersion (Fano)": ("Union level", "Dispersion (Fano factor)"),
        "Union aggregate: rising variance (CSD)": ("Union level, CSD", "Rising variance"),
        "Union aggregate: rising autocorrelation (CSD)": ("Union level, CSD", "Rising autocorrelation"),
        "Rising cross-republic synchrony": ("Cross-republic", "Rising synchrony"),
        "Cross-republic synchrony (same-week)": ("Cross-republic", "Same-week synchrony")}
pc = lambda x: f"{x:.0%}"
from decimal import Decimal, ROUND_HALF_UP
def pctl(x):                                              # percentile as an ordinal, rounded half up
    n = int((Decimal(str(x)) * 100).quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}" if n >= 1 else "below all"
rows = [(NAME[r.statistic][0], NAME[r.statistic][1], pc(r.power_c1), pc(r.power_c2), pc(r.power_c3), f"{r.auc_c2:.2f}",
         pctl(r.observed_percentile_in_null) if r.observed_percentile_in_null >= 0.01 else
         ("below all" if r.observed_percentile_in_null == 0 else f"{r.observed_percentile_in_null * 100:.1f}th"))
        for r in ag.set_index("statistic").loc[list(NAME)].reset_index().itertuples()]
t = pd.DataFrame(rows, columns=["Level", "Statistic", f"c = {C[1]:.3f} (conservative)", f"c = {C[2]:.3f} (observed)",
                                f"c = {C[3]:.3f} (double)", "AUC, observed c", "Real data: percentile among no-spillover histories"])
af.show_table(t, "Aggregation experiment: detection of spillover by statistic and spillover strength", [
    "Notes: Detection rate = share of simulated weekly histories in which the statistic exceeds its own 95th percentile in "
    f"histories without spillover (so 5% by construction when c = 0). Histories simulated from the Stage 2 republic model "
    f"with the spillover coefficient held at c and the fixed effects refit, so every history follows the observed Union-wide "
    f"path; {', '.join(f'{h}' for h in sc.histories.tolist()[1:])} histories at the three values of c and "
    f"{sc.histories.iloc[0]} without spillover. c = {C[1]:.3f}: Stage 2 estimate with co-reported events removed; "
    f"c = {C[2]:.3f}: main estimate; c = {C[3]:.3f}: twice the main estimate. Union-level statistics are computed on the sum "
    "of the 15 republics' weekly protest; CSD = the rising-trend statistics Stage 1 used. AUC = probability that a history "
    "with spillover scores higher than one without (0.5 = chance). Real data: where the statistic computed on the observed "
    "data falls among the histories without spillover; a simulation that reproduces the real Union series puts it near the "
    "middle (\"below all\" = lower than every simulated history).",
    SOURCE], OUTDIR / "TABLE_aggregation_detection")


## 6. Paper table: robustness of the aggregation gap (Panels A-C) ##
la = R("linear_aggregation"); first = la[la.first_q_republic_ge_90]
SCN = {"No common shocks": "No common shocks", "Union-wide shocks": "Union-wide shocks",
       "Union-wide + regional shocks": "Union-wide + regional shocks",
       "Union-wide shocks, same path every history": "Union-wide shocks, same path every history (pinned)"}
NET = {"regional": "Regional", "borders": "Shared borders", "random (same density)": "Random, same density",
       "dense random (half of pairs)": "Dense random"}
rows = []
for sk, sl in SCN.items():
    r = {"Shocks": sl}
    for nk, nl in NET.items():
        x = first[(first.scenario == sk) & (first.network == nk)].iloc[0]
        r[nl] = f"{x.union_power:.0%} (q = {x.q:g})"
    rows.append(r)
af.show_table(pd.DataFrame(rows), "Robustness of the aggregation gap, Panel A: linear network aggregation", [
    "Notes: Cells: Union-level detection rate at the smallest spillover strength q at which the republic-level test detects "
    "spillover in at least 90% of histories (q in parentheses; q = share of the distance to an explosive system). "
    + NOTE_LA.replace("Notes: ", ""), SIM_ONLY], OUTDIR / "TABLE_aggregation_robustness_A")

ll = R("linear_leadlag")
rows = []
for r in ll.itertuples():
    fa = pd.notna(r.false_alarm_rate)
    rows.append({"Simulated world": r.case.replace("phi", "φ").replace(" .", " 0.").replace(": republic test false alarms", "")
                 .replace("(sd ", "(SD "),
                 "Mean lag t-statistic": "—" if fa else num(r.mean_lag_t, 2, True),
                 "Mean lead t-statistic": "—" if fa else num(r.mean_lead_t, 2, True),
                 "Share resembling spillover": "—" if fa else f"{np.floor(r.share_lag_gt_1_96_and_lead_lt_1 * 100 + 0.5):.0f}%",
                 "Republic test false alarms": f"{r.false_alarm_rate:.1%}" if fa else "—"})
af.show_table(pd.DataFrame(rows), "Robustness of the aggregation gap, Panel B: telling spillover from regional shocks", [
    "Notes: Linear system as in Panel A, regional network, Union-wide shocks; 1,000 histories per row. Spillover only: "
    "q = 0.15, no regional shocks. Regional shocks: one AR(1) shock per region (persistence φ), no spillover. Lag t from the "
    "model without the lead; lead t from the model with neighbors' next-week values added. Share resembling spillover: lag "
    "t > 1.96 and lead t < 1. Last rows: share of histories in which regional shocks alone (no spillover) push the "
    "republic test past its 95th percentile in histories without them.", SIM_ONLY], OUTDIR / "TABLE_aggregation_robustness_B")

up = R("unpinned_aggregation"); pw = up[up.part == "power"].set_index(["mode", "statistic"])
cs = sorted(up[up.part == "level offset"].c.astype(float))
get = lambda m, k, col: f"{pw.loc[(m, k), col]:.0%}" if (m, k) in pw.index else "—"
rows = [("Republic level", "Spillover test (Stage 2)", f"{ag.set_index('statistic').loc['Republic-level spillover test (Stage 2)', 'power_c2']:.0%}",
         get("unpinned", "rep_z", "power_main"), f"{ag.set_index('statistic').loc['Republic-level spillover test (Stage 2)', 'power_c3']:.0%}",
         get("unpinned", "rep_z", "power_2x"))]
for pre, lv in [("u15", "Union, 15 republics"), ("u14", "Union, RSFSR left out")]:
    for k, v in SN.items():
        rows.append((lv, v, get("pinned", f"{pre}_{k}", "power_main"), get("unpinned", f"{pre}_{k}", "power_main"),
                     get("pinned", f"{pre}_{k}", "power_2x"), get("unpinned", f"{pre}_{k}", "power_2x")))
t = pd.DataFrame(rows, columns=["Level", "Statistic", f"Pinned, c = {cs[1]:.3f}", f"Unpinned, c = {cs[1]:.3f}",
                                f"Pinned, c = {cs[2]:.3f}", f"Unpinned, c = {cs[2]:.3f}"])
af.show_table(t, "Robustness of the aggregation gap, Panel C: Union-wide path unpinned and the RSFSR left out", [
    NOTE_UP + " The pinned republic-test values come from the main aggregation experiment (Table 5); the pinned Union "
    "values come from this script's own simulations (b_04: 300 histories without spillover, 200 at each c) and differ "
    "somewhat from Table 5, most for dispersion.", SOURCE],
    OUTDIR / "TABLE_aggregation_robustness_C")

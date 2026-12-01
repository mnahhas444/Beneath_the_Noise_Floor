# ==============================================================================
# s2_08_tables_figures.py
# Stage 2: paper tables and figures, built from the saved RESULTS files (nothing is re-estimated). Run after s2_01 -
# s2_07.
#   1. Table: regional protest spillover - main estimate, falsification, co-reporting, neighbor definitions (s2_01, s2_07)
#   2. Table: regional protest spillover - exclusions, periods, lag structure (s2_01)
#   3. Figure: regional protest spillover across specifications (s2_01)
#   4. Table and figure: placebo groupings of the republics (s2_07)
#   5. Table: violence propagation and within-republic escalation (s2_02)
#   6. Table: secessionist-demand diffusion between cities (s2_03)
#   7. Table: self-excitation of sovereignty declarations (s2_04)
#   8. Table and figure: declaration sequence and Russia's declaration (s2_04)
#   9. Table: out-of-sample forecast check (s2_05)
#  10. Paper table for Stage 2 (added 26 Oct 2026): Panel A, spillover estimates for protest and violence; Panel B,
#      falsification and robustness checks (s2_01, s2_02, s2_05, s2_07). The table the paper's §4.2 cites.
#
# Michael Nahhas, 2026-10-15. Run: python s2_08_tables_figures.py   (seconds)
# ==============================================================================

import re

import numpy as np
import pandas as pd

import analysis_functions as af
import common

OUTDIR = common.OUT / "stage2"
R = lambda name: pd.read_csv(OUTDIR / f"RESULTS_{name}.csv")
num = af.num
plt = af.fig_style()
SOURCE = "Source: Author's calculations using Beissinger's (2002) data on Soviet demonstrations, 1987-1991."
SOURCE_V = "Source: Author's calculations using Beissinger's (2002) data on Soviet demonstrations and mass violent events, 1987-1991."
SOURCE_FIG = "Source: Author's calculations using Beissinger (2002)."
SOURCE_DECL = ("Source: Author's coding of sovereignty declarations and of the 1990 republic legislative elections from "
               "published chronologies (dates and sources in the replication package, build/hand_coded).")
MODEL = ("Negative binomial model of weekly demonstrations by republic, February 1987 - December 1991: own protest lagged "
         "one and two weeks, republic and week fixed effects (the week effects absorb every Union-wide shock), dispersion "
         "fixed at its maximum-likelihood value (0.56), standard errors clustered by republic. b = coefficient on log(1 + "
         "neighbors' demonstrations last week). Regional neighbors: the other republics of the same region (Baltic; "
         "Caucasus; West: Belorussia, Ukraine, Moldavia; Central Asia: Kazakhstan and the four Central Asian republics); "
         "the RSFSR has no regional neighbors and is left out.")
INFER = ("With 14 clusters the clustered z overstates precision (its standard deviation is about 1.2 under the null), "
         "so inference rests on the permutation p-values: one-sided, from 100 circular time shifts of the neighbors' series. "
         "Lead z: neighbors' next-week protest added to the model as a falsification check; b and z always come from the "
         "model without it.")

sp = R("neighbor_protest_spillover")
sp["section"] = sp.section.str.strip()
row = lambda sec, spec, model="NB(0.56)": sp[(sp.section == sec) & (sp.specification == spec) & (sp.model == model)].iloc[0]
perm = {r.specification: float(re.search(r"p \(one-sided\) = ([\d.]+)", r.note).group(1))
        for r in sp[sp.section == "7 permutation"].itertuples()}
pct = lambda note: re.findall(r"percentile ([\d.]+)", note)
nobs = lambda x: f"{int(x):,}" if pd.notna(x) else "—"
pg = R("placebo_groupings")
pgs = pg[pg.part == "summary"].set_index("set")

## 1. Main spillover table ##
lead_r = row("2 falsify (simulated)", "Lead (neighbors' next week): observed z vs simulated histories")
same_r = row("2 falsify (simulated)", "Same-week neighbors: observed z vs simulated histories")
plac_r = row("2 falsify", "Placebo neighbors from a random other region (20 draws)")
same_b = row("2 falsify", "Same-week neighbors (nb0) alongside lag 1")
pl_med = plac_r.z; pl_max = re.search(r"max z ([-\d.]+)", plac_r.note).group(1)
cr = row("6 co-reporting", sp[sp.section == "6 co-reporting"].specification.iloc[0])
cr_share = re.search(r"[\d.]+%", cr.specification).group(0)


def r_(panel, spec, r, p="—", lead=True, note=""):
    return {"Panel": panel, "Specification": spec, "Model": r.model.replace("NB(0.56)", "Negative binomial"),
            "b": num(r.b, 3, True), "z": num(r.z, 2, True), "Permutation p": p,
            "Lead z": num(r.lead_z, 2, True) if lead else "—", "Republic-weeks": nobs(r.obs), "Comparison": note}


rows = [
    r_("A. Main estimate", "Regional neighbors", row("1 main", "Regional neighbors"), num(perm["Regional neighbors"])),
    r_("A. Main estimate", "Regional neighbors", row("1 main", "Regional neighbors", "Poisson")),
    {"Panel": "B. Falsification", "Specification": "Neighbors' next-week protest (lead)", "Model": "Negative binomial",
     "b": "—", "z": num(lead_r.z, 2, True), "Permutation p": "—", "Lead z": "—", "Republic-weeks": "3,598",
     "Comparison": f"Percentile {pct(lead_r.note)[0]} of no-spillover histories; {pct(lead_r.note)[1]} of histories with b = 0.159"},
    {"Panel": "B. Falsification", "Specification": "Neighbors' same-week protest, alongside last week's",
     "Model": "Negative binomial", "b": num(same_b.b, 3, True), "z": num(same_b.z, 2, True), "Permutation p": "—",
     "Lead z": "—", "Republic-weeks": nobs(same_b.obs),
     "Comparison": f"Percentile {pct(same_r.note)[0]} of no-spillover histories; {pct(same_r.note)[1]} of histories with b = 0.159"},
    {"Panel": "B. Falsification", "Specification": "Placebo neighbors: a random other region (20 draws)",
     "Model": "Negative binomial", "b": "—", "z": f"{pl_med:+.2f} (median)", "Permutation p": "—", "Lead z": "—",
     "Republic-weeks": "—", "Comparison": f"Largest z of the 20 draws {float(pl_max):+.2f}"},
    {"Panel": "B. Falsification", "Specification": "Placebo groupings: 1,000 random regroupings of the republics (s2_07)",
     "Model": "Negative binomial", "b": "—", "z": "—",
     "Permutation p": f"{pgs.loc['all', 'p_b']:.3f} (b); {pgs.loc['all', 'p_z']:.3f} (z)", "Lead z": "—", "Republic-weeks": "—",
     "Comparison": "Share of placebo groupings with b (z) at least as large as the real grouping's"},
    r_("C. Press co-reporting", f"Regional neighbors, co-reported events removed ({cr_share} of events)",
       cr, num(perm["Regional neighbors, co-reported events removed"])),
    r_("D. Neighbor definition", "Shared borders", row("3 neighbors", "Shared borders")),
    r_("D. Neighbor definition", "Shared borders", row("3 neighbors", "Shared borders", "Poisson")),
    r_("D. Neighbor definition", "Shared borders, Russia not a sender", row("3 neighbors", "Shared borders, Russia not a sender"),
       num(perm["Shared borders, Russia not a sender"])),
    r_("D. Neighbor definition", "Shared borders, Russia not a sender",
       row("3 neighbors", "Shared borders, Russia not a sender", "Poisson")),
]
t = pd.DataFrame(rows)
af.show_table(t, "Regional protest spillover between Soviet republics, 1987-1991", [
    "Notes: " + MODEL + " " + INFER,
    "Panel B: with week fixed effects the lead and same-week coefficients are not centred on zero even without spillover, "
    "so the observed z is placed in its distribution across 60 histories simulated from the fitted model with no spillover "
    "and 60 with b = 0.159. Placebo neighbors: each republic's neighbors replaced by the republics of a randomly chosen other "
    "region. Placebo groupings: the 14 republics other than the RSFSR randomly regrouped into blocs of the real sizes "
    "(3, 3, 3, 5); the real grouping excluded.",
    "Panel C: events that share a source citation with an event in a regional neighbor within 14 days are removed. The "
    "check is conservative, because it also removes real spillover reported in a single story.",
    "Panel D: neighbors are republics sharing a land border, which makes the RSFSR a neighbor of eight republics.",
    "Exploratory analysis, designed after the Stage 1 results were known.",
    SOURCE], OUTDIR / "TABLE_protest_spillover")

## 2. Sensitivity table ##
names4 = {"Leave out Baltic": "Leave out the Baltic region", "Leave out West": "Leave out the western region",
          "Leave out CAsia": "Leave out Central Asia", "1987-1990 (before 1991)": "1987-1990"}
rows = []
for sec, panel in [("4 exclusions", "A. Excluding republics"), ("4 periods", "B. Sub-periods"), ("5 lags", "C. Lag structure")]:
    for r in sp[sp.section == sec].itertuples():
        if r.specification == "Drop the Caucasus, regional neighbors":
            continue                                   # identical to dropping Armenia and Azerbaijan (see note)
        rows.append({"Panel": panel, "Specification": names4.get(r.specification, r.specification).replace("-", "–") if sec == "4 periods"
                     else names4.get(r.specification, r.specification),
                     "b": num(r.b, 3, True), "z": num(r.z, 2, True), "Lead z": num(r.lead_z, 2, True),
                     "Republic-weeks": nobs(r.obs)})
t = pd.DataFrame(rows)
af.show_table(t, "Regional protest spillover: exclusions, sub-periods and lag structure", [
    "Notes: Same model as the main estimate (regional neighbors, negative binomial). Dropping Armenia and Azerbaijan "
    "leaves Georgia with no regional neighbor, so it is the same as dropping the Caucasus; the shared-border versions of "
    "these exclusions are in the replication output (RESULTS_neighbor_protest_spillover.csv). Lags 1-4 jointly: the four "
    "neighbor lags entered together. Two-week aggregation: the model re-estimated on two-week periods. Clustered z, "
    "which overstates precision with 14 clusters; no permutation inference for these rows.",
    SOURCE], OUTDIR / "TABLE_protest_spillover_sensitivity")

## 3. Figure: spillover across specifications ##
spec = [("Main estimate", row("1 main", "Regional neighbors")),
        ("Poisson", row("1 main", "Regional neighbors", "Poisson")),
        ("Co-reported events removed", cr),
        ("Leave out the Baltic region", row("4 exclusions", "Leave out Baltic")),
        ("Leave out the western region", row("4 exclusions", "Leave out West")),
        ("Leave out Central Asia", row("4 exclusions", "Leave out CAsia")),
        ("Drop Armenia and Azerbaijan", row("4 exclusions", "Drop Armenia and Azerbaijan (Karabakh), regional neighbors")),
        ("1987–1988", row("4 periods", "1987-1988")), ("1989", row("4 periods", "1989")),
        ("1990–1991", row("4 periods", "1990-1991")),
        ("Two-week aggregation", row("5 lags", "Two-week aggregation")),
        ("Shared borders", row("3 neighbors", "Shared borders")),
        ("Shared borders, Russia not a sender", row("3 neighbors", "Shared borders, Russia not a sender"))]
groups = ["Regional neighbors"] * 11 + ["Shared borders"] * 2
fig, ax = plt.subplots(figsize=(6.5, 4.4))
y = np.arange(len(spec))[::-1].astype(float)
y[-2:] -= 0.6                                          # gap before the shared-border rows
for yi, (lab, r), g in zip(y, spec, groups):
    se = abs(r.b / r.z); c = af.SERIES[0] if g == "Regional neighbors" else af.SERIES[1]
    ax.plot([r.b - 1.96 * se, r.b + 1.96 * se], [yi, yi], color=c, lw=1.6, solid_capstyle="round")
    ax.plot(r.b, yi, "o", color=c, ms=6 if lab == "Main estimate" else 4.5, mec="white", mew=1.0, zorder=3)
ax.axvline(0, color=af.MUTED, lw=0.8)
ax.axvline(spec[0][1].b, color=af.SERIES[0], lw=0.8, ls=(0, (3, 3)), zorder=0)
ax.set_yticks(y, [s[0] for s in spec]); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
ax.set_xlabel("Spillover coefficient b (effect of log neighbors' demonstrations last week)")
ax.text(1.0, y[0] + 0.7, "Regional neighbors", color=af.INK, fontsize=8, ha="right", transform=ax.get_yaxis_transform())
ax.text(1.0, y[-2] + 0.7, "Shared borders", color=af.INK, fontsize=8, ha="right", transform=ax.get_yaxis_transform())
ax.set_ylim(y[-1] - 0.8, y[0] + 1.2)
fig.tight_layout()
af.save_figure(fig, OUTDIR, "FIGURE_protest_spillover", "Regional protest spillover across specifications",
               "Notes: Points: estimates of b; lines: ±1.96 clustered standard errors. With 14 clusters these intervals are "
               "too narrow, and the permutation p-values in the spillover table are the basis for inference (regional "
               "neighbors 0.010; co-reported events removed 0.069; shared borders without Russia as a sender 0.168). "
               "Dashed line: main estimate. " + MODEL + "\n" + SOURCE_FIG)

## 4. Placebo groupings ##
sims = pd.read_csv(OUTDIR / "SIMULATIONS_placebo_groupings.csv")
real = pg[pg.part == "real"].iloc[0]
lab = {"all": "All placebo groupings", "<= 4 real pairs kept": "Keeping at most 4 of the 19 real pairs",
       "<= 3 real pairs kept": "Keeping at most 3 of the 19 real pairs"}
rows = [{"Set": "Real grouping", "Groupings": "1", "b": num(real.b, 3, True), "b, 95th percentile": "—", "b, maximum": "—",
         "p (b)": "—", "z": num(real.z, 2, True), "z, 95th percentile": "—", "z, maximum": "—", "p (z)": "—"}]
for k, v in lab.items():
    s = pgs.loc[k]
    rows.append({"Set": v, "Groupings": f"{int(s.n):,}", "b": num(s.b_mean, 3, True), "b, 95th percentile": num(s.b_p95, 3, True),
                 "b, maximum": num(s.b_max, 3, True), "p (b)": num(s.p_b), "z": num(s.z_mean, 2, True),
                 "z, 95th percentile": num(s.z_p95, 2, True), "z, maximum": num(s.z_max, 2, True), "p (z)": num(s.p_z)})
t = pd.DataFrame(rows)
n_reach = int((sims.z >= real.z).sum())
top = pg[pg.part == "top 5 by b"]
af.show_table(t, "Placebo groupings: is the regional grouping special?", [
    "Notes: The 14 republics other than the RSFSR are randomly regrouped into blocs of the real sizes (3, 3, 3, 5) and the "
    "main spillover model is re-estimated with each placebo grouping as the neighbor definition; 1,000 distinct groupings, "
    "the real one excluded; dispersion fixed at the value from the real data. For sets of placebos, b and z are means. "
    "p = (1 + placebos at least as large as the real grouping) / (1 + placebos), one-sided. "
    f"{n_reach} of the 1,000 placebo groupings reach the real z. The rows keeping at most 4 or 3 of the 19 real "
    "within-region pairs drop placebos that largely rebuild the real regions. "
    f"The five largest placebo estimates (b = {num(top.b.min(), 3)}-{num(top.b.max(), 3)}) come from groupings that mix "
    "regions; they are listed in the replication output (RESULTS_placebo_groupings.csv). The real grouping is re-estimated "
    "here with the placebo code, which gives z = 3.29 (3.30 in the main table; same model, different numerical path).",
    "Exploratory analysis, designed after the Stage 1 results were known.",
    SOURCE], OUTDIR / "TABLE_placebo_groupings")

fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.6))
for ax, col, rv, xl in [(axes[0], "b", real.b, "Spillover coefficient b"), (axes[1], "z", real.z, "Clustered z")]:
    v = sims[col].to_numpy()
    ax.hist(v, bins=40, color="#9ec5f4", edgecolor="white", linewidth=0.5)
    ax.axvline(rv, color=af.SERIES[0], lw=2)
    p = pgs.loc["all", f"p_{col}"]
    ax.text(rv, 0.97, f"  Real grouping\n  {col} = {rv:.3f}\n  p = {p:.3f}" if col == "b" else
            f"  Real grouping\n  {col} = {rv:.2f}\n  p = {p:.3f}", transform=ax.get_xaxis_transform(),
            va="top", ha="left", fontsize=7.5, color=af.INK)
    ax.set_xlabel(xl); ax.grid(axis="x", visible=False)
axes[0].set_ylabel("Placebo groupings")
fig.tight_layout(w_pad=2)
af.save_figure(fig, OUTDIR, "FIGURE_placebo_groupings", "Placebo groupings: the regional grouping against 1,000 random regroupings",
               "Notes: Histograms: b and z from the main spillover model re-estimated with 1,000 random groupings of the 14 "
               "republics other than the RSFSR into blocs of the real sizes (3, 3, 3, 5). Line: the real regional grouping. "
               "p = (1 + placebos at least as large) / (1 + 1,000), one-sided.\n" + SOURCE_FIG)

## 5. Violence ##
vi = R("violence_spillover")
vperm = vi[vi.specification.str.contains("permutation")]
vp = float(re.search(r"p \(one-sided\) = ([\d.]+)", vperm.note.iloc[0]).group(1))
rows = []
for r in vi[~vi.specification.str.contains("permutation")].itertuples():
    within = r.analysis.startswith("Within")
    rows.append({"Panel": "B. Within-republic escalation" if within else "A. Violence spreading to neighbors",
                 "Specification": r.specification.replace("->", "→").replace(", drop Armenia and Azerbaijan", ", Armenia and Azerbaijan dropped"),
                 "Model": "Negative binomial" if r.model.startswith("NB") else "Poisson",
                 "b": num(r.b, 3, True), "z": num(r.z, 2, True),
                 "Permutation p": num(vp) if (r.specification == "Shared borders" and r.model.startswith("NB")) else "—",
                 "Lead z": num(r.lead_z, 2, True)})
t = pd.DataFrame(rows)
af.show_table(t, "Violence propagation between republics and escalation within them", [
    "Notes: Weekly Beissinger mass violent events (Panel A, and the outcome in 'demonstrations → violence') or demonstrations "
    "by republic, 1987-1991; the same model as the protest spillover (own lags 1-2, republic and week fixed effects, "
    "standard errors clustered by republic), with dispersion fixed at its maximum-likelihood value (1.03 for violence, "
    "0.56 for demonstrations). Panel A: b = coefficient on log(1 + neighbors' violent events last week). Panel B: b = "
    "coefficient on log(1 + the other event type in the same republic last week). Permutation p: one-sided, from 80 "
    "circular time shifts of the neighbors' series. Lead z: the sender series one week ahead, added as a falsification "
    "check; b and z come from the model without it.",
    "In Panel B both directions fail the lead check (lead z above 3), so no direction of escalation is claimed.",
    "Exploratory analysis, designed after the Stage 1 results were known.",
    SOURCE_V], OUTDIR / "TABLE_violence_spillover")

## 6. Secessionist diffusion ##
sd = R("secessionist_diffusion").iloc[0]
t = pd.DataFrame([{"City-months at risk": f"{int(sd.city_months):,}", "First secessionist demands": f"{int(sd.first_adoptions):,}",
                   "Odds ratio": num(sd.odds_ratio, 2), "95% interval": f"{sd.ci_low:.2f}–{sd.ci_high:.2f}",
                   "z": num(sd.z, 2, True), "Permutation p": num(sd.permutation_p),
                   "Permutation draws": str(int(sd.permutation_draws))}])
af.show_table(t, "Diffusion of secessionist demands between cities of the same republic", [
    "Notes: Discrete-time hazard (logit) of a city's first demonstration with a secessionist demand, city-months at risk, "
    "January 1987 - December 1991, with month and republic fixed effects. Odds ratio for a new adopter elsewhere in the same "
    "republic in the previous two months; 95% interval and z from standard errors clustered by republic. Permutation p: "
    "one-sided, each republic's adoption calendar shifted in time, which keeps how many cities adopt in each republic and "
    "breaks the timing link.",
    "The risk set is the cities that appear in the data at least once, which conditions on later protest; the result is "
    "suggestive at most. Exploratory analysis.",
    "Source: Author's calculations using Beissinger's (2002) data on Soviet demonstrations, 1987-1991 (demands coded by "
    "Beissinger)."], OUTDIR / "TABLE_secessionist_diffusion")

## 7. Declaration self-excitation ##
se = R("declaration_self_excitation")
se["key"] = se["sample"] + " | " + se.trend_df.astype(str)
D = sorted(se.decay.unique())
rows = []
for k in dict.fromkeys(se.key):
    s = se[se.key == k].set_index("decay")
    rows.append({"Sample": s["sample"].iloc[0], "Declarations": str(int(s.declarations.iloc[0])),
                 "Trend (spline df)": str(int(s.trend_df.iloc[0])),
                 **{f"Decay {d:g}": f"{s.loc[d, 'branching']:.2f} ({af.fmt_p(s.loc[d, 'p'])})" for d in D}})
t = pd.DataFrame(rows)
af.show_table(t, "Self-excitation of sovereignty declarations", [
    "Notes: Cells: branching ratio (share of declarations attributable to earlier declarations), with the p-value of a "
    "likelihood-ratio test (1 df) of the discrete-time Hawkes model against a trend-only Poisson model, for each fixed "
    "decay of the excitation kernel. Daily counts from 1 November 1988; smooth trend by natural spline. Declarations "
    "include union republics (SSRs) and sub-republic units (autonomous republics and regions).",
    "The clustering disappears when declarations within three days of one another are counted once, with union "
    "republics only, before the August coup, or with a more flexible trend, so it is not robust.",
    "* p < 0.05, ** p < 0.01, *** p < 0.001. Exploratory analysis.",
    SOURCE_DECL], OUTDIR / "TABLE_declaration_self_excitation")

## 8. Declaration sequence ##
sq = R("declaration_sequence"); wr = R("waiting_for_russia").iloc[0]
nice = lambda s: (s.replace("Russian SFSR", "Russia (RSFSR)").replace(" SSR", "").replace("Byelorussian", "Belarus")
                  .replace("Georgian", "Georgia").replace("Armenian", "Armenia"))
won = {"Y": "Yes", "N": "No", "PARTIAL": "Partly"}
fd = lambda d: pd.Timestamp(d).strftime("%-d %b %Y") if pd.notna(d) else "—"
try:
    fd("1990-06-12")
except ValueError:                                      # Windows strftime has no %-d
    fd = lambda d: pd.Timestamp(d).strftime("%#d %b %Y") if pd.notna(d) else "—"
t = pd.DataFrame({"Republic": sq.republic.map(nice), "National movement won 1990 election": sq.movement_won.map(won),
                  "New legislature seated": sq.seating.map(fd), "Sovereignty declaration": sq.declaration.map(fd),
                  "Days from seating to declaration": sq.days_seat_to_declaration.map(lambda x: f"{int(x):+d}"),
                  "Days after Russia's declaration": sq.days_after_russia.map(lambda x: f"{int(x):+d}" if x else "0")})
waiting = [nice(x.strip()) for x in wr.names.split(";")]
af.show_table(t, "Republic sovereignty declarations and Russia's declaration of 12 June 1990", [
    "Notes: Union republics in order of their declarations of state sovereignty. Seating: first session of the "
    "legislature elected in 1989-1990 (or the date it elected its chair, where the opening date is not known). Negative "
    "days: the declaration came first.",
    f"Waiting for Russia: {int(wr.republics)} republics ({', '.join(waiting)}) had seated their new legislatures before "
    "Russia declared and had not declared before seating; none declared before Russia. Chance of that if the delays from "
    f"seating to declaration were unrelated to Russia's date: p = {wr.p_lags_shuffled:.2f} with the observed delays "
    f"shuffled across republics; p = {wr.p_constant_hazard:.3f} under a constant declaration hazard. Their declarations "
    f"are less spread out in days after Russia (SD {wr.sd_days_from_russia:.0f}) than in days after their own seating "
    f"(SD {wr.sd_days_from_seating:.0f}). Illustrative only; exploratory analysis.",
    SOURCE_DECL], OUTDIR / "TABLE_declaration_sequence")

fig, ax = plt.subplots(figsize=(6.5, 3.8))
sq2 = sq.copy(); sq2["name"] = sq2.republic.map(nice)
sq2 = sq2.iloc[::-1].reset_index(drop=True)
RUS = pd.Timestamp("1990-06-12")
for i, r in sq2.iterrows():
    dec, seat = pd.Timestamp(r.declaration), pd.Timestamp(r.seating) if pd.notna(r.seating) else None
    wait = r["name"] in waiting
    c = af.SERIES[0] if wait else ("#8a8984" if not r["name"].startswith("Russia") else af.SERIES[1])
    if seat is not None:
        ax.plot([min(seat, dec), max(seat, dec)], [i, i], color=af.GRID if not wait else "#9ec5f4", lw=2.2, zorder=1,
                solid_capstyle="round")
        ax.plot(seat, i, marker="|", color=af.MUTED, ms=8, mew=1.4, zorder=2)
    ax.plot(dec, i, "o", color=c, ms=6, mec="white", mew=1.0, zorder=3)
ax.axvline(RUS, color=af.SERIES[1], lw=0.9, ls=(0, (3, 3)), zorder=0)
ax.text(RUS, len(sq2) - 0.2, " Russia declares,\n 12 June 1990", fontsize=7.5, color=af.INK, va="top")
ax.set_yticks(range(len(sq2)), sq2["name"]); ax.tick_params(axis="y", length=0); ax.grid(axis="y", visible=False)
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 7])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=af.SERIES[0], label="Declaration: legislature seated before Russia declared, not yet declared"),
                   Line2D([], [], marker="o", ls="", color="#8a8984", label="Declaration: other republics"),
                   Line2D([], [], marker="|", ls="", color=af.MUTED, ms=8, mew=1.4, label="New legislature seated")],
          frameon=False, fontsize=7.5, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
fig.tight_layout()
af.save_figure(fig, OUTDIR, "FIGURE_declaration_sequence", "Republic sovereignty declarations and Russia's declaration",
               "Notes: Each row is a union republic. Dot: declaration of state sovereignty; tick: first session of the "
               "legislature elected in 1989-1990; the bar joins them. Blue: the republics that had seated their new "
               "legislatures before Russia declared and had not yet declared; none declared before Russia "
               f"(p = {wr.p_lags_shuffled:.2f} with delays shuffled; p = {wr.p_constant_hazard:.3f} under a constant hazard). "
               "Illustrative only.\n" + SOURCE_DECL, y=1.03)

## 9. Forecast check ##
fc = R("forecast_check").iloc[0]
t = pd.DataFrame([{"Forecast republic-weeks": f"{int(fc.republic_weeks):,}", "Forecast weeks": str(int(fc.weeks)),
                   "Log loss, without neighbors": num(fc.log_loss_without_neighbors, 4),
                   "Log loss, with regional neighbors": num(fc.log_loss_with_neighbors, 4),
                   "Improvement per week": num(fc.improvement_per_week, 3, True), "t": num(fc.t, 2, True)}])
af.show_table(t, "Out-of-sample forecast check: do neighbors' protests improve prediction?", [
    "Notes: One-step-ahead forecasts of weekly demonstrations by republic, 1989-1991; models refit every four weeks on all "
    "earlier weeks. Baseline: own protest lagged one and two weeks, rest-of-Union protest lagged one and two weeks, republic "
    "effects. With neighbors: baseline plus regional neighbors' protest last week. Score: negative binomial log loss per "
    "republic-week (lower is better), with dispersion estimated on the training weeks only. Improvement per week: reduction "
    "in log loss summed over the 15 republics, averaged over forecast weeks; t treats each forecast week as one block.",
    "Spillover is a statement about dependence between republics, not about forecasting; the term does not improve "
    "out-of-sample prediction. Exploratory analysis.",
    SOURCE], OUTDIR / "TABLE_forecast_check")


## 10. Paper table for Stage 2: Panel A (estimates) and Panel B (falsification and robustness) ##
sp = R("neighbor_protest_spillover")
vi = R("violence_spillover")
pg = R("placebo_groupings")
fc = R("forecast_check").iloc[0]
pv = lambda note: float(re.search(r"p \(one-sided\) = ([0-9.]+)", note).group(1))
row = lambda d, sec, spec, model="NB(0.56)": d[(d.section == sec) & (d.specification == spec) & (d.model == model)].iloc[0]
perm = sp[sp.section == "7 permutation"].set_index("specification").note
dbl = lambda b: f"{2 ** b - 1:+.0%}"                     # effect of doubling neighbors' events (b is on log(1 + count))
vrow = lambda spec, model="NB(1.03)": vi[(vi.specification == spec) & (vi.model == model)].iloc[0]
vperm = vi[vi.specification.str.contains("permutation")].note.iloc[0]

m, mp = row(sp, "1 main", "Regional neighbors"), row(sp, "1 main", "Regional neighbors", "Poisson")
vb, vr = vrow("Shared borders"), vrow("Regional neighbors")
a = pd.DataFrame([
    ("Protest", "Regional neighbors", "Negative binomial", num(m.b, 3, True), num(m.z, 2), af.fmt_p(pv(perm["Regional neighbors"])), dbl(m.b), f"{int(m.obs):,}"),
    ("Protest", "Regional neighbors", "Poisson", num(mp.b, 3, True), num(mp.z, 2), "—", dbl(mp.b), f"{int(mp.obs):,}"),
    ("Violence", "Shared borders", "Negative binomial", num(vb.b, 3, True), num(vb.z, 2), af.fmt_p(pv(vperm)), dbl(vb.b), "—"),
    ("Violence", "Regional neighbors", "Negative binomial", num(vr.b, 3, True), num(vr.z, 2), "—", dbl(vr.b), "—"),
], columns=["Outcome", "Neighbors", "Model", "Spillover b", "Clustered z", "Permutation p", "Doubling neighbors' events", "Republic-weeks"])
a.insert(0, "Panel", "A. Spillover estimates")

S = lambda spec: row(sp, *spec) if isinstance(spec, tuple) else spec
sim = sp[sp.section == "2 falsify (simulated)"].set_index("specification").note
pct = lambda note: re.findall(r"percentile ([0-9.]+)", note)
lead_n, same_n = sim.iloc[0], sim.iloc[1]
g = pg[pg.part == "summary"].set_index("set").loc["all"]
pl = sp[(sp.section == "2 falsify") & sp.specification.str.startswith("Placebo")].iloc[0]
cr = row(sp, "6 co-reporting", "Co-reported events removed (23.6% of events)")
sb, sbr = row(sp, "3 neighbors", "Shared borders"), row(sp, "3 neighbors", "Shared borders, Russia not a sender")
cau, bal = row(sp, "4 exclusions", "Drop the Caucasus, regional neighbors"), row(sp, "4 exclusions", "Leave out Baltic")
wst, cas = row(sp, "4 exclusions", "Leave out West"), row(sp, "4 exclusions", "Leave out CAsia")
p1, p2, p3 = (row(sp, "4 periods", x) for x in ("1987-1988", "1989", "1990-1991"))
tw = row(sp, "5 lags", "Two-week aggregation")
L = {k: row(sp, "5 lags", f"Lags 1-4 jointly: lag {k}") for k in (1, 2, 3, 4)}
bz = lambda r: f"{r.b:+.3f} / {r.z:.2f}"
b_rows = [
    ("Falsification", "Lead: neighbors' next-week protest", f"z = {m.lead_z:+.2f}",
     f"Percentile {pct(lead_n)[0]} of no-spillover histories, {pct(lead_n)[1]} of spillover histories", "Favors spillover"),
    ("Falsification", "Same-week neighbors' protest", f"z = {row(sp, '2 falsify', 'Same-week neighbors (nb0) alongside lag 1').z:+.2f}",
     f"Percentile {pct(same_n)[0]} / {pct(same_n)[1]} (no spillover / spillover)", "More same-week co-movement than the model allows: regional common shocks"),
    ("Falsification", "Placebo neighbors from another region (20 draws)", f"median z = {pl.z:+.2f}", pl.note.split(";")[1].strip(), "No spillover from non-neighbors"),
    ("Falsification", "Placebo groupings of the republics (1,000 draws)", f"p(b) = {g.p_b:.3f}, p(z) = {g.p_z:.3f}", "Share of random groupings of the real sizes reaching the observed b or z", "Real regions stand out"),
    ("Reporting", "Co-reported events removed (23.6%)", bz(cr), f"Permutation p = {pv(perm['Regional neighbors, co-reported events removed']):.3f}", "Borderline"),
    ("Neighbor definition", "Shared borders", bz(sb), "—", "Null"),
    ("Neighbor definition", "Shared borders, Russia not a sender", bz(sbr), f"Permutation p = {pv(perm['Shared borders, Russia not a sender']):.3f}", "Null"),
    ("Exclusions", "Drop the Caucasus", bz(cau), "—", "Holds (larger)"),
    ("Exclusions", "Leave out Baltic / West / Central Asia", f"{bal.b:+.3f} / {wst.b:+.3f} / {cas.b:+.3f}", f"z = {bal.z:.2f} / {wst.z:.2f} / {cas.z:.2f}", "Holds without the Baltic or Central Asia; weaker without the West"),
    ("Periods", "1987-88 / 1989 / 1990-91", f"{p1.b:+.3f} / {p2.b:+.3f} / {p3.b:+.3f}", f"z = {p1.z:.2f} / {p2.z:.2f} / {p3.z:.2f}", "Positive in every period; largest in 1987-88"),
    ("Timing", "Lags 1-4 jointly", f"{L[1].b:+.3f} / {L[2].b:+.3f} / {L[3].b:+.3f} / {L[4].b:+.3f}", f"z = {L[1].z:.2f} / {L[2].z:.2f} / {L[3].z:.2f} / {L[4].z:.2f}", "Effect sits at a one-week lag"),
    ("Timing", "Two-week aggregation", bz(tw), "—", "Holds"),
    ("Prediction", "Out-of-sample forecast with the spillover term", f"t = {fc.t:.2f}", f"{int(fc.weeks)} forecast weeks", "No forecast gain"),
]
b = pd.DataFrame(b_rows, columns=["Check", "Specification", "Estimate", "Comparison", "Reading"])
b.insert(0, "Panel", "B. Falsification and robustness")
af.show_table(a.drop(columns="Panel"), "Stage 2: protest and violence spillover between Soviet republics (Panel A)", [
    "Notes: " + MODEL + " Violence: the same model for mass violent events (dispersion 1.03). " + INFER,
    "Doubling neighbors' events = change in a republic's expected events next week when its neighbors' events double "
    "(2^b - 1). A surge from no neighbor protests to ten raises expected protest by about "
    f"{np.exp(m.b * np.log(11)) - 1:.0%}.",
    "* p < 0.05, ** p < 0.01, *** p < 0.001.",
    SOURCE_V], OUTDIR / "TABLE_stage2_spillover_A")
af.show_table(b.drop(columns="Panel"), "Stage 2: falsification and robustness of protest spillover (Panel B)", [
    "Notes: Estimates are b / clustered z unless stated, from the Panel A protest model with one change each. Lead and "
    "same-week: observed z compared with 60 histories simulated from the fitted model without spillover and with b = 0.159 "
    "(under week fixed effects neither coefficient is centered on zero). Placebo groupings: 1,000 random partitions of the "
    "republics into groups of the real sizes. Forecast: improvement in out-of-sample log loss per week with the spillover "
    "term, 1989-1991 (157 forecast weeks). " + INFER.split(" Lead z")[0],
    SOURCE], OUTDIR / "TABLE_stage2_spillover_B")

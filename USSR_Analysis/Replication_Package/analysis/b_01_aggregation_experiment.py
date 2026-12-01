# ==============================================================================
# b_01_aggregation_experiment.py
# Bridge between Stage 1 and Stage 2: is neighbor-to-neighbor spillover of the estimated size visible in
# Union-level early-warning statistics?
#
# 1. Fit the republic panel (s2_01 model) with the neighbor coefficient held at c, for c in {0, conservative,
#    main, 2 x main}; c is taken from s2_01's results (main estimate; co-reported events removed) if available.
#    Holding c fixed and refitting the fixed effects keeps every scenario's levels and Union-wide shocks matched
#    to the real data.
# 2. Simulate weekly republic histories from each fitted model.
# 3. In every history compute (i) the Stage 2 republic-level spillover test and (ii) seven Union-level and synchrony
#    statistics of the kind Stage 1 used: aggregate lag-1 autocorrelation, rising autocorrelation, rising variance,
#    aggregate self-excitation, dispersion (Fano), same-week cross-republic synchrony, rising synchrony.
# 4. Judge every statistic against its own 95th percentile in the no-spillover histories (5% false positives) and
#    report detection rates and AUCs; also a two-sided detection rate (a shift in either direction), since spillover
#    can push some statistics down.
#
# What the experiment holds fixed: the week effects are refit in every scenario, so every history follows the
# observed Union-wide path; the question is whether local spillover of the estimated size, on top of that path,
# leaves a mark on Union-level statistics.
#
# Michael Nahhas, 2026-10-10; revised 2026-10-12 (the RSFSR, outside the regional model, keeps its observed series in
# every history; it had been simulated at the baseline republic's level). Run: python b_01_aggregation_experiment.py   (about 30-70 minutes)
# ==============================================================================

import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix

import analysis_functions as af
import common
from common import REPS, REGNB

NSIM = {0: 200, 1: 150, 2: 150, 3: 100}
CW = common.weekly(common.load_protest())
W = list(CW.index); T = len(W)


def c_values():
    main, cons = 0.159, 0.097
    f = common.OUT / "stage2" / "RESULTS_neighbor_protest_spillover.csv"
    if f.exists():
        r = pd.read_csv(f)
        main = float(r[(r.section == "1 main") & r.model.str.startswith("NB")].b.iloc[0])
        cons = float(r[r.section == "6 co-reporting"].b.iloc[0])
    return [0.0, cons, main, 2 * main]


def agg_stats(Y):
    S = Y.sum(axis=1)
    r = af.resid(S, np.ones(T), 9)
    ac = af.roll_ac1(r, 26); va = af.roll_var(r, 26)
    t = np.arange(T)
    X = np.column_stack([np.log1p(np.r_[np.nan, S[:-1]]), np.asarray(dmatrix("cr(t, df=8) - 1", {"t": t}))])   # spline spans the constant
    ok = np.isfinite(X).all(1)
    per = sm.GLM(S[ok], X[ok], family=sm.families.NegativeBinomial(alpha=0.1)).fit().params[0]
    R = np.column_stack([af.resid(Y[:, j], np.ones(T), 9) for j in range(Y.shape[1])])
    corr = lambda M: np.nanmean(np.corrcoef(M[:, M.std(0) > 0].T)[np.triu_indices((M.std(0) > 0).sum(), 1)])
    half = T // 2
    return dict(agg_ac1=np.corrcoef(r[:-1], r[1:])[0, 1], csd_ac1_trend=af.slope(ac[None])[0], csd_var_trend=af.slope(va[None])[0],
                agg_persistence=per, agg_fano=S.var() / S.mean(), pairwise_sync=corr(R), sync_change=corr(R[half:]) - corr(R[:half]))


def one(args):
    c, par, alpha, seed = args
    Y = common.simulate_panel(np.random.default_rng(seed), CW, c, par, alpha)
    b, z = common.spillover_test_fast(Y, alpha)
    return dict(c=c, **agg_stats(Y), rep_b=b, rep_z=z)


if __name__ == "__main__":
    ALPHA = common.nb_alpha(common.design(CW, REGNB))
    cs = c_values(); print("spillover values:", [round(c, 3) for c in cs], "| NB dispersion:", round(ALPHA, 3))
    obs = {**agg_stats(CW.to_numpy(float)), "rep_z": common.spillover_test_fast(CW.to_numpy(float), ALPHA)[1]}
    jobs = []
    for i, c in enumerate(cs):
        par = common.fit_fixed_c(CW, c, ALPHA)
        jobs += [(c, par, ALPHA, common.SEED + 100000 * i + s) for s in range(NSIM[i])]
    with common.pool(maxtasksperchild=3) as pool:          # workers recycled often: statsmodels fits accumulate memory
        d = pd.DataFrame(pool.map(one, jobs, chunksize=1))
    d.to_csv(common.OUT / "bridge" / "SIMULATIONS_aggregation_experiment.csv", index=False, lineterminator="\n")
    labels = {"rep_z": "Republic-level spillover test (Stage 2)", "agg_ac1": "Union aggregate: lag-1 autocorrelation",
              "csd_ac1_trend": "Union aggregate: rising autocorrelation (CSD)", "csd_var_trend": "Union aggregate: rising variance (CSD)",
              "agg_persistence": "Union aggregate: self-excitation (persistence)", "agg_fano": "Union aggregate: dispersion (Fano)",
              "pairwise_sync": "Cross-republic synchrony (same-week)", "sync_change": "Rising cross-republic synchrony"}
    null = d[d.c == 0]; rows = []
    auc = lambda x0, x1: float(np.mean(np.asarray(x1)[:, None] > np.asarray(x0)[None, :]) + 0.5 * np.mean(np.asarray(x1)[:, None] == np.asarray(x0)[None, :]))
    for k, lab in labels.items():
        crit = np.quantile(null[k], 0.95)
        r = dict(statistic=lab, false_positive=round(float(np.mean(null[k] > crit)), 3))
        for i, c in enumerate(cs[1:], start=1):
            s = d[d.c == c][k]
            r[f"power_c{i}"] = round(float(np.mean(s > crit)), 3); r[f"auc_c{i}"] = round(auc(null[k], s), 3)
        dev = np.abs(null[k] - null[k].median()); crit2 = np.quantile(dev, 0.95)          # two-sided: either direction
        r["power_c2_two_sided"] = round(float(np.mean(np.abs(d[d.c == cs[2]][k] - null[k].median()) > crit2)), 3)
        r["observed"] = round(float(obs[k]), 4); r["observed_percentile_in_null"] = round(float(np.mean(null[k] <= obs[k])), 3)
        rows.append(r)
    t = pd.DataFrame(rows)
    t.attrs["c"] = cs
    print("c1, c2, c3 =", [round(c, 3) for c in cs[1:]]); print(t.to_string(index=False))
    rec = d.groupby("c").rep_b.mean().round(3).to_dict(); print("mean estimated spillover by scenario:", rec)
    common.save(t, "bridge", "RESULTS_aggregation_experiment")
    pd.DataFrame([dict(scenario=i, spillover=round(c, 4), histories=NSIM[i], mean_estimate=rec.get(c)) for i, c in enumerate(cs)]).to_csv(
        common.OUT / "bridge" / "RESULTS_aggregation_scenarios.csv", index=False, lineterminator="\n")

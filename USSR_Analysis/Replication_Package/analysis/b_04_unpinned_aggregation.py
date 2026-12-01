# ==============================================================================
# b_04_unpinned_aggregation.py
# Bridge (robustness): b_01 refits the week fixed effects at each spillover strength c and reuses them in every
# simulated history, so every history follows the observed Union-wide path, and it holds the RSFSR at its observed
# series. Does the republic-versus-Union detection gap survive when (a) Union-wide waves vary across histories and
# (b) the RSFSR is left out of the Union total?
#
# Sections
#   1. Fitted model as in b_01 (common.fit_fixed_c) for c = 0, the main estimate and twice it (from s2_01's results);
#      dispersion = ML value from the real data.
#   2. Two modes, on separate seeds:
#        pinned   : b_01's simulator (common.simulate_panel)
#        unpinned : week effects = robust trend (13-week centred rolling median of the fitted week effects, gaps filled)
#                   + the deviations around it, winsorised at the 5th and 95th percentiles (raw deviations reach +-23 in
#                   zero-protest weeks, an artifact of the fixed effects) and circularly shifted by a random offset in
#                   [26, T-26) in each history + a level offset k. Union-wide waves keep their real size and shape but
#                   land at different times. k is set per c by bisection (12 fixed-seed histories, the same at every
#                   step; bracket [-1.5, 1.0], stop at width < .005) so the median total protest equals the observed
#                   total.
#      The RSFSR keeps its observed series in every history in both modes, as in b_01.
#   3. Statistics per history: four Union-level statistics from b_01 (lag-1 autocorrelation, rising-variance trend,
#      persistence, Fano), on all 15 republics (u15_) and on the 14 without the RSFSR (u14_); in unpinned mode also the
#      republic spillover test z. Each statistic is judged against its own 95th percentile in the c = 0 histories of
#      the same mode: one-sided power at the main estimate and twice it, two-sided power at the main estimate.
#
# Histories per mode: 300 at c = 0, 200 at the main estimate, 200 at twice it (b_01 uses 200 / 150 / 100). Histories
# run in worker processes, are saved as they finish, and are skipped on restart.
#
# Michael Nahhas, 2026-10-14 (from the 13 Oct prototype). Run: python b_04_unpinned_aggregation.py
# Runtime: about 11 minutes on 2 cores (measured in the cloud workspace); faster with more cores.
# ==============================================================================

import numpy as np
import pandas as pd

import common
from common import REPS, REGNB, NBM, ISOLATED
from b_01_aggregation_experiment import agg_stats, c_values, CW, T

NSIM = [300, 200, 200]
MODES = ["pinned", "unpinned"]
RU = REPS.index("RSFSR"); KEEP14 = [j for j in range(len(REPS)) if j != RU]
STATS = ["agg_ac1", "csd_var_trend", "agg_persistence", "agg_fano"]
OBS = CW.to_numpy(float)
SIMS = common.OUT / "bridge" / "SIMULATIONS_unpinned_aggregation.csv"


def decompose(wfe):
    """Robust trend of the fitted week effects and the winsorised deviations around it."""
    w = pd.Series(wfe).ffill().bfill()
    tr = w.rolling(13, center=True, min_periods=1).median().to_numpy()
    dev = w.to_numpy() - tr
    lo, hi = np.quantile(dev, [0.05, 0.95])
    return tr, np.clip(dev, lo, hi)


def simulate_unpinned(rng, c, par, alpha, tr, dev, k):
    """As common.simulate_panel, with week effects = trend + shifted deviations + k."""
    b0, rfe, _, b1, b2 = par; n = 1 / alpha
    w = tr + np.roll(dev, int(rng.integers(26, T - 26))) + k
    Y = np.zeros((T, len(REPS))); Y[:4] = OBS[:4]
    for t in range(4, T):
        mu = np.minimum(np.exp(b0 + rfe + w[t] + b1 * np.log1p(Y[t - 1]) + b2 * np.log1p(Y[t - 2]) + c * np.log1p(Y[t - 1] @ NBM.T)), 500)
        Y[t] = rng.negative_binomial(n, n / (n + mu))
        Y[t, ISOLATED] = OBS[t, ISOLATED]
    return Y


def calibrate_offset(c, par, alpha, tr, dev, target, n=12):
    lo, hi = -1.5, 1.0
    seeds = [common.SEED + 424242 + s for s in range(n)]
    while hi - lo >= 0.005:
        k = (lo + hi) / 2
        tot = np.median([simulate_unpinned(np.random.default_rng(s), c, par, alpha, tr, dev, k).sum() for s in seeds])
        lo, hi = (lo, k) if tot > target else (k, hi)
    return (lo + hi) / 2


def job(task):
    rng = np.random.default_rng(task["seed"])
    if task["mode"] == "pinned":
        Y = common.simulate_panel(rng, CW, task["c"], task["par"], task["alpha"])
        rz = np.nan
    else:
        Y = simulate_unpinned(rng, task["c"], task["par"], task["alpha"], task["tr"], task["dev"], task["k"])
        rz = common.spillover_test_fast(Y, task["alpha"])[1]
    out = dict(seed=task["seed"], mode=task["mode"], c=task["c"])
    a15, a14 = agg_stats(Y), agg_stats(Y[:, KEEP14])
    out.update({f"u15_{s}": a15[s] for s in STATS}); out.update({f"u14_{s}": a14[s] for s in STATS})
    out["rep_z"] = rz
    return out


if __name__ == "__main__":
    alpha = common.nb_alpha(common.design(CW, REGNB))
    cv = c_values(); cs = [0.0, cv[2], cv[3]]
    print(f"dispersion {alpha:.3f} | spillover values {[round(c, 3) for c in cs]}", flush=True)
    tasks, offsets = [], []
    for ci, c in enumerate(cs):
        par = common.fit_fixed_c(CW, c, alpha); tr, dev = decompose(par[2])
        k = calibrate_offset(c, par, alpha, tr, dev, OBS.sum())
        offsets.append(dict(part="level offset", mode="unpinned", c=round(c, 4), k=round(k, 4)))
        print(f"c = {c:.3f}: level offset k = {k:+.4f}", flush=True)
        for mi, mode in enumerate(MODES):
            tasks += [dict(seed=common.SEED + 900000 + 100000 * mi + 10000 * ci + s, mode=mode, c=c, par=par, alpha=alpha,
                           tr=tr, dev=dev, k=k) for s in range(NSIM[ci])]
    fp = (f"protest data {common.sha(common.BUILT / 'beissinger_protest_events.csv')[:16]} | histories {NSIM} | "
          f"c {[round(c, 10) for c in cs]} | alpha {alpha:.10f} | offsets {[o['k'] for o in offsets]}")
    d = common.run_tasks(job, tasks, SIMS, key="seed", timeout=900, fingerprint=fp)
    d = d[d.seed.isin([t["seed"] for t in tasks])]

    rows = []
    for mode in MODES:
        dm = d[d["mode"] == mode]
        null = dm[np.isclose(dm.c, 0)]
        for s in [c for c in d.columns if c.startswith(("u15_", "u14_"))] + ["rep_z"]:
            if dm[s].isna().all():
                continue
            crit = np.quantile(null[s], 0.95); med = null[s].median(); crit2 = np.quantile(np.abs(null[s] - med), 0.95)
            r = dict(part="power", mode=mode, statistic=s, false_positive=round(float(np.mean(null[s] > crit)), 3))
            for lab, c in [("main", cs[1]), ("2x", cs[2])]:
                x = dm[np.isclose(dm.c, c)][s]
                r[f"power_{lab}"] = round(float(np.mean(x > crit)), 3); r[f"n_{lab}"] = len(x)
            r["power_main_two_sided"] = round(float(np.mean(np.abs(dm[np.isclose(dm.c, cs[1])][s] - med) > crit2)), 3)
            r["n_null"] = len(null)
            rows.append(r)
    out = pd.concat([pd.DataFrame(rows), pd.DataFrame(offsets)], ignore_index=True)
    print(out.to_string(index=False))
    common.save(out, "bridge", "RESULTS_unpinned_aggregation")

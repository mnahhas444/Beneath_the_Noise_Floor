# ==============================================================================
# s1_09_h2_calibration.py
# Stage 1: simulation calibration of the self-excitation test (H2). Rebuilds the pre-analysis calibration (punch list
# B10: power 0.70, critical tau 0.511 at 4,736 demonstrations), whose script was not kept in this package.
#
# Design (as in the original calibration): daily histories, 1 Jan 1987 - 31 Dec 1991, at Beissinger's scale
# (4,736 demonstrations expected); background rises to a peak at the start of 1990 and falls; geometric decay
# beta = 0.8; the same two-pass fit and Kendall tau as the H2 test (af.criticality_tau, calendar half-years, df 10).
# Scenarios
#   S1 constant branching ratio 0.5 (null): its 95th percentile of tau is the critical tau
#   S2 branching ratio rising 0.3 -> 0.9 (power): share of histories with tau above the critical tau
#   S0 no excitation; S3 no excitation, overdispersed background (gamma, shape 2): false alarms at the critical tau
# The real-data test uses the bootstrap (af.criticality_test); calibrating every simulated history by its own
# bootstrap would take days, so power is judged against the critical tau, as in the original.
#
# Michael Nahhas, 2026-11-02. Run: python s1_09_h2_calibration.py [histories per scenario, default 400]
# ==============================================================================

import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

import analysis_functions as af
import common

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
EVENTS, BETA, SEED = 4736, 0.8, common.SEED
DATES = pd.date_range("1987-01-01", "1991-12-31")
T = len(DATES)
SEG = af.half_year_segments(DATES)
t = np.arange(T) / T
SHAPE = 0.05 + np.exp(-((t - 0.6) / 0.18) ** 2)            # rises, peaks at the start of 1990, falls
SCEN = {"S1 constant n = 0.5 (null)": (np.full(T, 0.5), None),
        "S2 n rising 0.3 -> 0.9 (power)": (np.linspace(0.3, 0.9, T), None),
        "S0 no excitation": (np.zeros(T), None),
        "S3 no excitation, overdispersed background": (np.zeros(T), 2.0)}


def simulate(mu, n_path, rng, overdisp=None):
    y, x = np.zeros(T), 0.0
    for k in range(T):
        if k:
            x = BETA * x + (1 - BETA) * y[k - 1]
        m = mu[k] if overdisp is None else mu[k] * rng.gamma(overdisp, 1 / overdisp)
        y[k] = rng.poisson(m + n_path[k] * x)
    return y


def one(args):
    name, rep = args
    n_path, od = SCEN[name]
    rng = np.random.default_rng([SEED, list(SCEN).index(name), rep])
    mu = SHAPE * EVENTS / np.sum(SHAPE / (1 - n_path))      # expected total about EVENTS in every scenario
    y = simulate(mu, n_path, rng, od)
    tau, f1, f2, _ = af.criticality_tau(y, SEG, 10, rng, fallback=False)
    return dict(scenario=name, rep=rep, events=int(y.sum()), n_overall=f1["n"][0], beta=f1["beta"], tau=tau)


if __name__ == "__main__":
    jobs = [(s, r) for s in SCEN for r in range(N)]
    with Pool() as p:
        rows = p.map(one, jobs, chunksize=4)
    C = pd.DataFrame(rows)
    out = common.OUT / "stage1"
    out.mkdir(parents=True, exist_ok=True)
    C.to_csv(out / "RESULTS_H2_calibration_raw.csv", index=False, lineterminator="\n")
    crit = C[C.scenario.str.startswith("S1")].tau.quantile(0.95)
    summ = []
    for s in SCEN:
        d = C[C.scenario == s]
        summ.append(dict(scenario=s, histories=len(d), mean_events=round(d.events.mean()), mean_tau=round(d.tau.mean(), 3),
                         share_above_critical=round((d.tau > crit).mean(), 3), share_above_0511=round((d.tau > 0.511).mean(), 3)))
    S = pd.DataFrame(summ)
    S["critical_tau"] = round(crit, 3)
    S.to_csv(out / "RESULTS_H2_calibration.csv", index=False, lineterminator="\n")
    print(S.to_string(index=False))

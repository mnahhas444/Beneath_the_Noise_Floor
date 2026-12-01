# ==============================================================================
# unit_ews.py
# Helpers for the unit-level early-warning checks (appendix): weekly series per country or republic, the weekly
# rising-autocorrelation statistic, a strict block-shuffle null, Stouffer pooling, and simulated null panels
# (discrete Hawkes with a rising background) used to calibrate pooled p-values.
#
# Michael Nahhas, 2026-10-10
# ==============================================================================

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one math-library thread per process (see common.py); before numpy

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.stats import norm

import analysis_functions as af

TRANSITIONS = {"Poland": "1989-06-04", "GDR": "1989-11-09", "Czechoslovakia": "1989-11-17", "Bulgaria": "1989-11-10",
               "Hungary": "1989-10-23", "Romania": "1989-12-22"}
FAKE_ENDS = ["1988-11-16", "1989-05-18", "1989-07-28", "1989-09-23", "1989-12-15"]   # control end dates


def fr_daily(fr, country, start, end, kinds=("protest", "exit"), collapsed=True):
    e = fr[(fr.country == country) & fr.kind.isin(kinds)]
    if collapsed:
        e = e[e.episode_start == 1]
    return e.groupby("date").size().reindex(pd.date_range(start, end), fill_value=0).to_numpy(float)


def to_weekly(y, start):
    return pd.Series(y, index=pd.date_range(start, periods=len(y))).resample("W").sum().to_numpy(float)


def ramp_start(w, need=4, look=8):
    c = pd.Series(w).rolling(look, min_periods=1).sum().to_numpy()
    i = np.argmax(c >= need) if (c >= need).any() else len(w)
    return max(i - look + 1, 0)


def stat(s, win=26, bw=9):
    r = af.resid(s, np.ones(len(s)), bw)
    return af.slope(af.roll_ac1(r, win)[None])[0]


def unit_p(w, rng, N=999, win=26, bw=9, blk=4):
    """One-sided p for rising AC1 against weeks shuffled within blocks of `blk` weeks."""
    o = stat(w, win, bw); S = np.empty(N)
    for j in range(N):
        z = w.copy()
        for i in range(0, len(z), blk):
            z[i:i + blk] = rng.permutation(z[i:i + blk])
        S[j] = stat(z, win, bw)
    return (1 + np.sum(S >= o)) / (N + 1)


def stouffer(ps):
    ps = np.clip(np.asarray(ps), 1e-12, 1 - 1e-12)
    return norm.sf(norm.isf(ps).sum() / np.sqrt(len(ps)))


def null_panel(profiles, n_br, beta, rng, N=199):
    """Pooled p for one simulated panel: each unit is a discrete Hawkes process with branching n_br and decay beta,
    background shaped like the unit's real 60-day smoothed daily rate. profiles: list of (start, daily counts, cut)."""
    ps = []
    for start, y, cut in profiles:
        mu = np.maximum(gaussian_filter1d(y, 60, mode="nearest") * (1 - n_br), 1e-4); o = np.zeros(len(y)); x = 0.
        for t in range(len(y)):
            if t:
                x = beta * x + (1 - beta) * o[t - 1]
            o[t] = rng.poisson(mu[t] + n_br * x)
        ps.append(unit_p(to_weekly(o, start)[cut:], rng, N))
    return stouffer(ps)

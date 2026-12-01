# ==============================================================================
# s1_06_power_by_event_density.py
# Stage 1: how detection power of the two-channel synchrony test changes with event density. Simulated
# domestic and legal channels at the observed rates times k (k < 1 = thinning, k > 1 = denser data), with latent
# coupling rising from 0 to a_max over 1987-1991.
#
# Michael Nahhas, 2026-10-09; package version 2026-10-10. 2026-10-12: each channel's latent scale is tuned to its
# observed residual variance, as in s1_00 (was a fixed 0.5 for both).
# Run: python s1_06_power_by_event_density.py [datasets per cell, default 200]   (about 20 minutes)
# ==============================================================================

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import analysis_functions as af
import common

N = int(sys.argv[1]) if len(sys.argv) > 1 else 200
df = common.load_daily()
d = df.loc["1987-01-01":"1991-12-25"]
T = len(d)
vol = d["swb_volume"].to_numpy(float); ok = vol > 0; ex = np.where(ok, vol / vol[ok].mean(), 0.0)
dom = d["beis_domestic_n"].to_numpy(float); leg = d["swb_legal_all_n"].to_numpy(float)
mu_d = gaussian_filter1d(dom, 60, mode="nearest")
rl = np.where(ok, leg / np.where(ok, ex, 1), 0)
mu_l = gaussian_filter1d(rl, 60, mode="nearest") / np.maximum(gaussian_filter1d(ok.astype(float), 60, mode="nearest"), 1e-9)
spans = {"domestic": np.ones(T, bool), "legal": np.ones(T, bool)}


def ar1(rng, phi=0.9):
    e = rng.standard_normal(T) * np.sqrt(1 - phi ** 2); x = np.empty(T); x[0] = rng.standard_normal()
    for t in range(1, T):
        x[t] = phi * x[t - 1] + e[t]
    return x


def sim_pair(rng, k, amax, sd, sl):
    a = np.linspace(0, amax, T); F = ar1(rng)
    ld = sd * (np.sqrt(a) * F + np.sqrt(1 - a) * ar1(rng)); ll = sl * (np.sqrt(a) * F + np.sqrt(1 - a) * ar1(rng))
    yd = rng.poisson(k * mu_d * np.exp(ld - sd ** 2 / 2)).astype(float)
    yl = rng.poisson(k * mu_l * ex * np.exp(ll - sl ** 2 / 2)).astype(float); yl[~ok] = np.nan
    return yd, yl


def tune(rng):
    """Latent scale per channel so the simulated residual variance (no coupling, observed density) matches the data."""
    obs = {"domestic": np.nanvar(af.resid(dom, np.ones(T), 60)), "legal": np.nanvar(af.resid(np.where(ok, leg, np.nan), ex, 60))}
    grid = np.arange(0.0, 2.51, 0.05); out = {}
    for j, ch in enumerate(["domestic", "legal"]):
        v = [np.mean([np.nanvar(af.resid(sim_pair(rng, 1, 0, s, s)[j], ex if j else np.ones(T), 60)) for _ in range(3)]) for s in grid]
        out[ch] = float(grid[np.argmin(np.abs(np.array(v) - obs[ch]))])
    return out


def one(args):
    k, amax, seed, sd, sl = args
    rng = np.random.default_rng(seed)
    yd, yl = sim_pair(rng, k, amax, sd, sl)
    R = {"domestic": af.resid(yd, np.ones(T), 60), "legal": af.resid(yl, ex, 60)}
    return k, amax, af.synchrony_test(R, spans, [("domestic", "legal", True)], n_sur=199, rng=rng)["p"]


if __name__ == "__main__":
    sig = tune(np.random.default_rng(common.SEED)); print("latent scale by channel:", sig)
    K = [0.25, 0.5, 1, 2, 4]; A = [0.0, 0.2, 0.4, 0.6]
    jobs = [(k, a, common.SEED + 100000 * i + 1000 * j + r, sig["domestic"], sig["legal"])
            for i, k in enumerate(K) for j, a in enumerate(A) for r in range(N)]
    with common.pool(maxtasksperchild=100) as pool:
        res = pd.DataFrame(pool.map(one, jobs, chunksize=20), columns=["density_k", "coupling_max", "p"])
    t = res.groupby(["coupling_max", "density_k"]).p.agg(reject_0_05=lambda p: round((p <= 0.05).mean(), 3),
                                                         reject_0_02=lambda p: round((p <= 0.02).mean(), 3), n="size").reset_index()
    print(t.pivot(index="coupling_max", columns="density_k", values="reject_0_05"))
    common.save(t, "stage1", "RESULTS_power_by_density")

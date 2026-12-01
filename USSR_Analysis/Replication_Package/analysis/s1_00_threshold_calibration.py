# ==============================================================================
# s1_00_threshold_calibration.py
# Stage 1: simulation calibration of the synchrony test (H1). Checks the false-alarm rate of the p <= 0.02 rule
# under null scenarios and its power when coupling between the three channels rises. Also the false-alarm rate and
# power of the bloc slowing test (H3) (added 25 Oct 2026).
#
# Michael Nahhas, 2026-10-10. Rebuilt from the documented design of the original calibration (simulations that
# match each channel's observed level, dispersion and memory, SWB's daily output and publication lag; 400 datasets
# per scenario). The original calibration scripts are not part of this package, so the numbers here are the
# ones of record.
# 25 Oct 2026: the bloc channel is Francisco's bloc-state protest and exit episodes (common.BLOC_COL), not SWB bloc
# relations. It has no exposure, no publication lag and no missing days; only the legal channel is an SWB series.
#
# Simulation model, per channel k (domestic, legal, bloc), daily, 1985-01-01 to 1991-12-25 (each channel over its
# own span, exactly as in s1_01):
#   count_k(t) ~ Poisson( mu_k(t) * exp(sig_k * z_k(t) - sig_k^2 / 2) )
#   mu_k   = the channel's observed 60-day smoothed rate (times SWB daily output for the SWB legal channel)
#   z_k(t) = sqrt(a(t)) * F(t) + sqrt(1 - a(t)) * E_k(t),   F and E_k unit-variance AR(1) (phi = 0.9)
#   sig_k  = chosen so the simulated residual variance matches the observed residual variance with a = 0
#   The SWB legal channel sees the latent process 2 days late (publication lag); days with no SWB output are missing.
# Scenarios
#   null:  N1 independent channels (a = 0); N2 shared reporting drift in the two press-coded event channels, legal
#          and bloc (a common slow AR(1), phi = 0.995, multiplies both rates); N3 constant coupling (a = 0.3 throughout); N4 channels slowing
#          separately (each E_k's phi rises 0.5 -> 0.97, a = 0)
#   power: P1 coupling rising 0 -> 0.3 (moderate); P2 coupling rising 0 -> 0.6 (strong)
# H3 (bloc channel alone, 1985-01-01 to 1989-11-09, the bloc slowing test with 199 AR(1) surrogates):
#   null: latent AR(1) coefficient constant at 0.5, which reproduces the observed day-to-day memory of the bloc
#   residuals (AR(1) about 0.11 simulated vs 0.12 observed); power: rising 0.5 -> 0.85 (moderate), 0.5 -> 0.97 (strong).
#   The bloc channel's latent scale is tuned separately for H3, at constant memory 0.5.
#
# Run: python s1_00_threshold_calibration.py [datasets per scenario, default 400]   (about 30-40 minutes)
# ==============================================================================

import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import analysis_functions as af
import common

N = int(sys.argv[1]) if len(sys.argv) > 1 else 400
LAG = 2

df = common.load_daily()
d = df.loc["1985-01-01":"1991-12-25"]
idx = d.index
T = len(idx)
vol = d["swb_volume"].to_numpy(float)
ok = vol > 0
expo = np.where(ok, vol / vol[ok].mean(), 0.0)
spans = {"domestic": idx >= "1987-01-01", "legal": np.ones(T, bool), "bloc": idx <= "1989-11-09"}
cols = {"domestic": "beis_domestic_n", "legal": "swb_legal_all_n", "bloc": common.BLOC_COL}
PAIRS = [("domestic", "legal", True), ("domestic", "bloc", False), ("bloc", "legal", True)]      # as in s1_01
SWB = {"legal"}                                                                                   # SWB series


def smooth_rate(y, e, m):
    rate = np.where(m, y / np.where(m, e, 1), 0.0)
    return gaussian_filter1d(rate, 60, mode="nearest") / np.maximum(gaussian_filter1d(m.astype(float), 60, mode="nearest"), 1e-9)


MU, EXP, OBSVAR = {}, {}, {}
for k, c in cols.items():
    y = d[c].to_numpy(float).copy()
    e = expo if k in SWB else np.ones(T)
    m = spans[k] & (np.isfinite(y)) & (e > 0)
    MU[k] = smooth_rate(np.where(m, y, 0), e, m) * e
    EXP[k] = e
    y[~spans[k]] = np.nan
    OBSVAR[k] = np.nanvar(af.resid(y, e, 60))


def ar1(rng, phi):
    phi = np.broadcast_to(phi, (T,))
    x = np.empty(T); x[0] = rng.standard_normal()
    e = rng.standard_normal(T)
    for t in range(1, T):
        x[t] = phi[t] * x[t - 1] + np.sqrt(1 - phi[t] ** 2) * e[t]
    return x


def simulate(rng, scen, sig):
    a = {"P1": np.linspace(0, 0.3, T), "P2": np.linspace(0, 0.6, T), "N3": np.full(T, 0.3)}.get(scen, np.zeros(T))
    F = ar1(rng, 0.9)
    drift = ar1(rng, 0.995) * 0.3 if scen == "N2" else np.zeros(T)
    R = {}
    for k in cols:
        E = ar1(rng, np.linspace(0.5, 0.97, T) if scen == "N4" else 0.9)
        z = np.sqrt(a) * F + np.sqrt(1 - a) * E
        if k in SWB:
            z = np.r_[np.zeros(LAG), z[:-LAG]]                       # SWB reports 2 days late
        lam = MU[k] * np.exp(sig[k] * z - sig[k] ** 2 / 2) * (np.exp(drift) if k != "domestic" else 1)
        y = rng.poisson(np.maximum(lam, 0)).astype(float)
        y[~spans[k]] = np.nan
        if k in SWB:
            y[~ok] = np.nan
        R[k] = af.resid(y, EXP[k], 60)
    return R


def tune_sig(rng):
    """Pick each channel's latent scale so simulated residual variance (a = 0) matches the observed one."""
    sig = {}
    for k in cols:
        best = None
        for s in np.arange(0.0, 2.51, 0.05):
            v = np.mean([np.nanvar(simulate(rng, "N1", {**{j: 0.0 for j in cols}, k: s})[k]) for _ in range(3)])
            if best is None or abs(v - OBSVAR[k]) < best[1]:
                best = (s, abs(v - OBSVAR[k]))
        sig[k] = best[0]
    return sig


MB = idx <= "1989-11-09"
H3_SCEN = {"H3 null: constant memory (0.5)": np.full(T, 0.5),
           "H3 power: memory rising 0.5 -> 0.85 (moderate)": np.linspace(0.5, 0.85, T),
           "H3 power: memory rising 0.5 -> 0.97 (strong)": np.linspace(0.5, 0.97, T)}


def tune_sig_h3(rng):
    """Bloc latent scale at constant memory 0.5, matched to the observed residual variance (as tune_sig)."""
    best = None
    for s in np.arange(0.0, 2.51, 0.05):
        v = []
        for _ in range(3):
            z = ar1(rng, 0.5)
            y = rng.poisson(MU["bloc"] * np.exp(s * z - s * s / 2)).astype(float)
            v.append(np.nanvar(af.resid(np.where(spans["bloc"], y, np.nan), EXP["bloc"], 60)))
        if best is None or abs(np.mean(v) - OBSVAR["bloc"]) < best[1]:
            best = (s, abs(np.mean(v) - OBSVAR["bloc"]))
    return best[0]


def one_h3(args):
    """Bloc channel alone: Poisson counts around a latent AR(1) whose coefficient follows the scenario's path (over the
    whole 1985-1991 index, so the 1985 - 9 Nov 1989 window sees its first two-thirds); bloc slowing test as in s1_01."""
    scen, seed, sig = args
    rng = np.random.default_rng(seed)
    z = ar1(rng, H3_SCEN[scen])
    lam = MU["bloc"] * np.exp(sig["bloc"] * z - sig["bloc"] ** 2 / 2)
    y = rng.poisson(np.maximum(lam, 0)).astype(float)
    r = af.resid(np.where(spans["bloc"], y, np.nan), EXP["bloc"], 60)
    return scen, af.bloc_slowing_test(r[MB], win=180, n_sur=199, rng=rng)["p"]


def one(args):
    scen, seed, sig = args
    rng = np.random.default_rng(seed)
    R = simulate(rng, scen, sig)
    return scen, af.synchrony_test(R, spans, PAIRS, win=180, n_sur=199, rng=rng)["p"]


if __name__ == "__main__":
    sig = tune_sig(np.random.default_rng(common.SEED))
    print("latent scale by channel:", {k: round(v, 2) for k, v in sig.items()},
          "| observed residual variance:", {k: round(v, 2) for k, v in OBSVAR.items()})
    scen_names = {"N1": "Null: independent channels", "N2": "Null: shared reporting drift (legal and bloc)",
                  "N3": "Null: constant coupling (0.3)", "N4": "Null: channels slowing separately",
                  "P1": "Power: coupling rising 0 -> 0.3", "P2": "Power: coupling rising 0 -> 0.6"}
    jobs = [(s, common.SEED + 1000 * i + r, sig) for i, s in enumerate(scen_names) for r in range(N)]
    with common.pool(maxtasksperchild=50) as pool:
        res = pool.map(one, jobs, chunksize=10)
    out = pd.DataFrame(res, columns=["scenario", "p"])

    def wilson(k, n, z=1.96):
        p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return f"{c - h:.2f}-{c + h:.2f}"
    rows = []
    for s, name in scen_names.items():
        p = out[out.scenario == s].p
        k = int((p <= 0.02).sum())
        rows.append(dict(scenario=name, datasets=len(p), reject_p_le_0_02=round(k / len(p), 3),
                         interval_95=wilson(k, len(p)), reject_p_le_0_05=round(float((p <= 0.05).mean()), 3)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    common.save(t, "stage1", "RESULTS_threshold_calibration")

    # H3: bloc slowing test, false alarms and power
    sig3 = {"bloc": tune_sig_h3(np.random.default_rng(common.SEED + 50000))}
    print("H3 bloc latent scale (memory 0.5):", round(sig3["bloc"], 2))
    jobs = [(s, common.SEED + 50000 + 1000 * i + r, sig3) for i, s in enumerate(H3_SCEN) for r in range(N)]
    with common.pool(maxtasksperchild=50) as pool:
        res = pool.map(one_h3, jobs, chunksize=10)
    out = pd.DataFrame(res, columns=["scenario", "p"])
    rows = []
    for s in H3_SCEN:
        p = out[out.scenario == s].p
        k = int((p <= 0.05).sum())
        rows.append(dict(scenario=s, datasets=len(p), reject_p_le_0_05=round(k / len(p), 3), interval_95=wilson(k, len(p)),
                         reject_p_le_0_025=round(float((p <= 0.025).mean()), 3)))
    t = pd.DataFrame(rows)
    print(t.to_string(index=False))
    common.save(t, "stage1", "RESULTS_H3_calibration")

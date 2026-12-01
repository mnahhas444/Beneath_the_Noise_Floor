# ==============================================================================
# b_03_linear_aggregation.py
# Bridge (robustness): is the gap between republic-level and Union-level detection (b_01) a general property of
# aggregating a networked system, or an artifact of the fitted Soviet negative binomial model and of b_01 holding the
# Union-wide path fixed? A plain linear system with no Soviet fitting:
#
#   x[i,t] = a x[i,t-1] + c sum_{j in N(i)} x[j,t-1] + lam f[t] + g h[region(i),t] + e[i,t]
#
#   a = 0.3; e ~ N(0,1); f = Union-wide shock, AR(1) phi .5, unit variance; h = regional shocks, one AR(1) (phi .5)
#   per region (Baltic, Caucasus, West, Central Asia, RSFSR alone). 15 republics, 262 weeks kept after 50 burn-in.
#
# Sections
#   1. Networks W (symmetric 0/1): regional (the real grouping), borders (the real shared-border network), random with
#      the regional network's 19 edges, dense random (half of the 105 pairs). The random graphs are drawn once with a
#      fixed seed and saved. No fully connected network: under two-way fixed effects the neighbor sum (total minus
#      own) is collinear with the week effects and the own lag, so with a complete network spillover cannot be told
#      apart from a Union-wide shock at all.
#   2. Spillover strength c = q c*, c* = (1 - a) / spectral radius(W), q in {0, .05, ..., .90}; four shock scenarios
#      (none; Union-wide; Union-wide with the same path in every history, as b_01 pins it; Union-wide + regional).
#   3. Tests on each history: republic test = t-statistic on the neighbor term in a two-way within (republic and week)
#      regression of x[t] on x[t-1] and W x[t-1], republics with at least one neighbor; Union test = lag-1
#      autocorrelation of the demeaned Union sum. Each calibrated on its own q = 0 histories (95th percentile).
#   4. Lead-lag discriminator (regional network, lam = 1.5): spillover only (q = .15) vs regional shocks only
#      (phi .5, .8, 0); lag t from the model without the lead, lead t from the model with it. Plus the republic test's
#      false alarms from regional shocks alone (sd .5, 1, 2), calibrated on histories without them.
#
# 1,000 histories per cell, simulated together as one array per cell (the recursion is linear). Seeds come from
# common.SEED and the cell indices. Finished cells are saved and skipped on restart.
#
# Michael Nahhas, 2026-10-14 (from the 13 Oct prototype). Run: python b_03_linear_aggregation.py   (about 2 minutes, measured on 2 cores)
# ==============================================================================

import sys

import numpy as np
import pandas as pd

import common
from common import REPS, REG, REGNB, ADJ

NS = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
R, T, BURN, A = 15, 262, 50, 0.3
L = T + BURN
QS = [0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70, 0.90]
REGION_ID = pd.factorize(np.array([REG[r] for r in REPS]))[0]          # 5 regions; the RSFSR alone
SIMS = common.OUT / "bridge" / "SIMULATIONS_linear_aggregation.csv"


def W_from(nb):
    W = np.zeros((R, R))
    for i, r in enumerate(REPS):
        for x in nb[r]:
            W[i, REPS.index(x)] = 1
    return W


def random_graph(rng, m):
    iu = np.triu_indices(R, 1)
    sel = rng.choice(len(iu[0]), m, replace=False)
    W = np.zeros((R, R)); W[iu[0][sel], iu[1][sel]] = 1
    return W + W.T


W_REG, W_ADJ = W_from(REGNB), W_from(ADJ)
_rng_net = np.random.default_rng([common.SEED, 3, 999])
NETS = {"regional": W_REG, "borders": W_ADJ,
        "random (same density)": random_graph(_rng_net, int(np.triu(W_REG, 1).sum())),
        "dense random (half of pairs)": random_graph(_rng_net, R * (R - 1) // 4)}
SCEN = {"No common shocks": (0.0, 0.0, False), "Union-wide shocks": (1.5, 0.0, False),
        "Union-wide shocks, same path every history": (1.5, 0.0, True), "Union-wide + regional shocks": (1.5, 1.0, False)}


def ar1(rng, n_paths, n, phi):
    """AR(1) paths (n_paths x n), unit stationary variance, started at 0 (burn-in removes the start)."""
    e = rng.standard_normal((n_paths, n)) * np.sqrt(1 - phi ** 2)
    z = np.zeros((n_paths, n))
    for t in range(1, n):
        z[:, t] = phi * z[:, t - 1] + e[:, t]
    return z


def simulate(rng, W, c, lam, g, ns=NS, phi_h=0.5, fixed_f=None):
    """ns histories at once: array (ns, T, R) after burn-in."""
    f = np.broadcast_to(fixed_f, (ns, L)) if fixed_f is not None else ar1(rng, ns, L, 0.5)
    h = ar1(rng, ns * 5, L, phi_h).reshape(ns, 5, L)[:, REGION_ID, :]          # (ns, R, L)
    E = rng.standard_normal((ns, L, R))
    B = A * np.eye(R) + c * W
    X = np.zeros((ns, L, R))
    for t in range(1, L):
        X[:, t] = X[:, t - 1] @ B.T + lam * f[:, t, None] + g * h[:, :, t] + E[:, t]
    return X[:, BURN:]


def twoway(M):
    """Demean (ns, T, R) arrays by republic and by week, per history."""
    return M - M.mean(1, keepdims=True) - M.mean(2, keepdims=True) + M.mean((1, 2), keepdims=True)


def ols_t(y, Xs, j):
    """Per-history OLS of y (ns, n) on regressors Xs (list of (ns, n)), no intercept (data are demeaned); t of term j."""
    Z = np.stack(Xs, -1)                                            # (ns, n, k)
    ZZ = np.einsum("snk,snl->skl", Z, Z); Zy = np.einsum("snk,sn->sk", Z, y)
    beta = np.linalg.solve(ZZ, Zy[..., None])[..., 0]
    res = y - np.einsum("snk,sk->sn", Z, beta)
    s2 = (res ** 2).sum(1) / (y.shape[1] - Z.shape[2])
    return beta[:, j] / np.sqrt(s2 * np.linalg.inv(ZZ)[:, j, j])


def republic_t(X, W):
    keep = W.sum(1) > 0
    y = twoway(X[:, 1:]); o = twoway(X[:, :-1]); n = twoway(X[:, :-1] @ W.T)
    f = lambda M: M[:, :, keep].reshape(len(M), -1)
    return ols_t(f(y), [f(o), f(n)], 1)


def leadlag_t(X, W):
    """Rows t = 1 ... T-2: lag t (model without the lead) and lead t (model with it)."""
    keep = W.sum(1) > 0
    y = twoway(X[:, 1:-1]); o = twoway(X[:, :-2]); lag = twoway(X[:, :-2] @ W.T); lead = twoway(X[:, 2:] @ W.T)
    f = lambda M: M[:, :, keep].reshape(len(M), -1)
    return ols_t(f(y), [f(o), f(lag)], 1), ols_t(f(y), [f(o), f(lag), f(lead)], 2)


def union_ac1(X):
    S = X.sum(2); S = S - S.mean(1, keepdims=True)
    return (S[:, 1:] * S[:, :-1]).sum(1) / (S ** 2).sum(1)


def cell(block, label, **kw):
    return dict(block=block, cell=label, **kw)


if __name__ == "__main__":
    common.checkpoint(SIMS, f"histories per cell {NS} | seed {common.SEED}")
    done = set(pd.read_csv(SIMS).cell.unique()) if SIMS.exists() else set()
    print(f"{NS} histories per cell; {len(done)} cells already saved", flush=True)

    COLS = ["block", "cell", "scenario", "network", "q", "c", "g", "phi", "hist", "republic_t", "union_ac1", "lag_t", "lead_t"]

    def save_cell(rows):                                            # one fixed column set, so appended cells line up
        pd.DataFrame(rows).reindex(columns=COLS).to_csv(SIMS, mode="a", header=not SIMS.exists(), index=False, lineterminator="\n")

    ## 1-3. Power by network, shock scenario and spillover strength ##
    for si, (sname, (lam, g, pinned)) in enumerate(SCEN.items()):
        fixed = ar1(np.random.default_rng([common.SEED, 3, 500, si]), 1, L, 0.5)[0] if pinned else None
        for ni, (nname, W) in enumerate(NETS.items()):
            cstar = (1 - A) / max(abs(np.linalg.eigvals(W)))
            for qi, q in enumerate(QS):
                lab = f"{sname} | {nname} | q={q}"
                if lab in done:
                    continue
                X = simulate(np.random.default_rng([common.SEED, 3, si, ni, qi]), W, q * cstar, lam, g, fixed_f=fixed)
                rt, ua = republic_t(X, W), union_ac1(X)
                save_cell([cell("power", lab, scenario=sname, network=nname, q=q, c=q * cstar, hist=k, republic_t=rt[k], union_ac1=ua[k])
                           for k in range(NS)])
            print(f"{sname} | {nname} done", flush=True)

    ## 4. Lead-lag discriminator and regional-shock false alarms (regional network, lam = 1.5) ##
    W = W_REG; cstar = (1 - A) / max(abs(np.linalg.eigvals(W)))
    cases = [("Spillover only (q = .15)", 0.15 * cstar, 0.0, 0.5), ("Regional shocks, phi = .5", 0.0, 1.0, 0.5),
             ("Regional shocks, phi = .8", 0.0, 1.0, 0.8), ("Regional shocks, white noise", 0.0, 1.0, 0.0)]
    for k_, (lab, c, g, phi) in enumerate(cases):
        if f"leadlag | {lab}" in done:
            continue
        X = simulate(np.random.default_rng([common.SEED, 3, 700, k_]), W, c, 1.5, g, phi_h=phi)
        lag, lead = leadlag_t(X, W)
        save_cell([cell("leadlag", f"leadlag | {lab}", scenario=lab, c=c, g=g, phi=phi, hist=k, lag_t=lag[k], lead_t=lead[k]) for k in range(NS)])
    for k_, g in enumerate([0.0, 0.5, 1.0, 2.0]):
        lab = f"regional false alarms | g={g}"
        if lab in done:
            continue
        X = simulate(np.random.default_rng([common.SEED, 3, 800, k_]), W, 0.0, 1.5, g)
        rt = republic_t(X, W)
        save_cell([cell("falsealarm", lab, scenario=lab, g=g, hist=k, republic_t=rt[k]) for k in range(NS)])
    print("simulations done", flush=True)

    ## Tables ##
    d = pd.read_csv(SIMS)
    p = d[d.block == "power"]; rows = []
    for (sname, nname), g_ in p.groupby(["scenario", "network"], sort=False):
        null = g_[g_.q == 0]
        cr, cu = np.quantile(null.republic_t, 0.95), np.quantile(null.union_ac1, 0.95)
        for q, s in g_.groupby("q"):
            rows.append(dict(scenario=sname, network=nname, q=q, c=round(s.c.iloc[0], 4), histories=len(s),
                             republic_power=round(float(np.mean(s.republic_t > cr)), 3),
                             union_power=round(float(np.mean(s.union_ac1 > cu)), 3), union_ac1_mean=round(float(s.union_ac1.mean()), 3)))
    t1 = pd.DataFrame(rows)
    first = t1[t1.republic_power >= 0.9].groupby(["scenario", "network"], sort=False).first().reset_index()
    t1 = t1.merge(first[["scenario", "network", "q"]].assign(first_q_republic_ge_90=True), on=["scenario", "network", "q"], how="left")
    t1["first_q_republic_ge_90"] = t1.first_q_republic_ge_90.fillna(False)
    print(first[["scenario", "network", "q", "republic_power", "union_power"]].to_string(index=False))
    common.save(t1, "bridge", "RESULTS_linear_aggregation")

    ll = d[d.block == "leadlag"]; rows = []
    for lab, s in ll.groupby("scenario", sort=False):
        rows.append(dict(case=lab, histories=len(s), mean_lag_t=round(s.lag_t.mean(), 2), mean_lead_t=round(s.lead_t.mean(), 2),
                         share_lag_gt_1_96_and_lead_lt_1=round(float(np.mean((s.lag_t > 1.96) & (s.lead_t < 1))), 3)))
    fa = d[d.block == "falsealarm"]; crit = np.quantile(fa[fa.g == 0].republic_t, 0.95)
    for g, s in fa[fa.g > 0].groupby("g"):
        rows.append(dict(case=f"Regional shocks alone (sd {g}), no spillover: republic test false alarms", histories=len(s),
                         false_alarm_rate=round(float(np.mean(s.republic_t > crit)), 3)))
    t2 = pd.DataFrame(rows); print(t2.to_string(index=False))
    common.save(t2, "bridge", "RESULTS_linear_leadlag")
    edges = [dict(network=n, i=REPS[i], j=REPS[j]) for n, W in NETS.items() for i in range(R) for j in range(i + 1, R) if W[i, j]]
    common.save(pd.DataFrame(edges), "bridge", "RESULTS_linear_networks")

# ==============================================================================
# s2_03_secessionist_diffusion.py
# Stage 2, supporting: are cities more likely to raise secessionist demands for the first time when another city
# in the same republic has just done so? Discrete-time hazard (logit), city-months at risk, Jan 1987 - Dec 1991,
# month and republic fixed effects; "recent" = a new adopter in the same republic in the previous two months.
# Inference: standard errors clustered by republic, and a permutation test that shifts each republic's adoption
# calendar in time (keeps how many cities adopt in each republic, breaks the timing link).
#
# Michael Nahhas, 2026-10-10. Run: python s2_03_secessionist_diffusion.py   (about 10 minutes)
# ==============================================================================


import numpy as np
import pandas as pd
import statsmodels.api as sm

import common

p = common.load_protest()
M = pd.period_range("1987-01", "1991-12", freq="M"); mi = {m: i for i, m in enumerate(M)}
sec = p[p.SECFLAG.eq("Y")]
first = sec.groupby("PLACENAME").STARTDATE.min().dt.to_period("M").map(mi)
rep = p.groupby("PLACENAME").REPUBLIC.agg(lambda s: s.mode().iloc[0])
R = sorted(rep.unique()); ri = {r: i for i, r in enumerate(R)}
newby = np.zeros((len(R), len(M)))
for u, f in first.items():
    newby[ri[rep[u]], f] += 1
Mo, Rp, Ev, Self = [], [], [], []
for u in p.PLACENAME.unique():
    f = first.get(u, None)
    for m in range(len(M)):
        if f is not None and m > f:
            break
        Mo.append(m); Rp.append(ri[rep[u]]); Ev.append(int(f is not None and m == f)); Self.append(f if f is not None else -99)
Mo, Rp, Ev, Self = map(np.array, (Mo, Rp, Ev, Self))
XFE = pd.get_dummies(pd.DataFrame({"m": Mo.astype(str), "r": Rp.astype(str)}), drop_first=True).astype(float).to_numpy()


def recent(nb):
    rc = np.zeros(len(Mo))
    for k in (1, 2):
        ok = Mo - k >= 0
        rc[ok] += nb[Rp[ok], Mo[ok] - k]
        rc[ok & (Self == Mo - k)] -= 1          # own adoption does not count
    return (rc > 0).astype(float)


def fit_once(nb, cluster=False):
    X = np.column_stack([np.ones(len(Mo)), recent(nb), XFE])
    m = sm.GLM(Ev, X, family=sm.families.Binomial())
    return m.fit(cov_type="cluster", cov_kwds={"groups": Rp}) if cluster else m.fit()


def logit_coef(x, iters=100, ridge=1e-6):
    """Coefficient on `x` in a logit of Ev on [1, x, fixed effects], by plain IRLS (light on memory)."""
    X = np.column_stack([np.ones(len(Mo)), x, XFE]); b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = np.clip(X @ b, -30, 30); p = 1 / (1 + np.exp(-eta)); w = p * (1 - p) + 1e-10
        H = X.T @ (w[:, None] * X) + ridge * np.eye(X.shape[1]); step = np.linalg.solve(H, X.T @ (Ev - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b[1]


def shifted(seed):
    rng = np.random.default_rng(seed)
    nb = np.vstack([np.roll(newby[i], int(rng.integers(6, len(M) - 6))) for i in range(len(R))])
    return logit_coef(recent(nb))


if __name__ == "__main__":
    m = fit_once(newby, cluster=True)
    b, se = m.params[1], m.bse[1]
    print(f"cities at risk: {len(np.unique(Rp))} republics, {len(Mo)} city-months, {Ev.sum()} first adoptions")
    print(f"recent adoption in own republic: OR {np.exp(b):.2f} (95% {np.exp(b - 1.96 * se):.2f}-{np.exp(b + 1.96 * se):.2f}), z {b / se:.2f}")
    print(f"check: IRLS coefficient {logit_coef(recent(newby)):.4f} vs statsmodels {b:.4f}")
    with common.pool() as pool:
        null = np.array(pool.map(shifted, [common.SEED + i for i in range(120)]))
    pperm = (1 + np.sum(null >= b)) / (1 + len(null))
    print(f"calendar-shift permutation: p = {pperm:.3f} (null mean OR {np.exp(null.mean()):.2f}, {len(null)} shifts)")
    common.save(pd.DataFrame([dict(city_months=len(Mo), first_adoptions=int(Ev.sum()), odds_ratio=round(np.exp(b), 3),
                                   ci_low=round(np.exp(b - 1.96 * se), 3), ci_high=round(np.exp(b + 1.96 * se), 3), z=round(b / se, 2),
                                   permutation_p=round(pperm, 3), permutation_draws=len(null))]),
                "stage2", "RESULTS_secessionist_diffusion")

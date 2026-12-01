# ==============================================================================
# s2_01_neighbor_protest_spillover.py
# Stage 2, principal finding: does protest in a republic's neighbors last week raise its protest this week?
# Weekly Beissinger demonstrations by republic, 1987 - 1991. Negative binomial model with own lags 1-2,
# republic fixed effects and week fixed effects (which absorb every Union-wide shock), standard errors clustered by
# republic. The estimate (b, z) always comes from the model WITHOUT the falsification lead; the lead is fitted
# separately (column lead_z), because adding it raises the z of the main term even when there is no spillover.
#
# Sections
#   1. Main estimate (regional neighbors; dispersion estimated by maximum likelihood) and Poisson version
#   2. Falsification: neighbors' NEXT-week protest (lead), same-week protest, placebo neighbor regions; the lead and
#      same-week coefficients are not centred on zero under week fixed effects, so they are compared with simulated
#      histories from the fitted model with no spillover and with the estimated spillover
#   3. Neighbor definitions: shared borders, with and without Russia as a sender
#   4. Exclusions and periods: Armenia+Azerbaijan (Karabakh), Caucasus, each region in turn, sub-periods
#   5. Lag structure (lags 1-4) and two-week aggregation
#   6. Press co-reporting check: drop events that share a source citation with a neighbor's event within 14 days
#   7. Permutation inference: neighbors' series circularly shifted in time (100 shifts each: regional neighbors,
#      shared borders without Russia as a sender, regional neighbors with co-reported events removed)
#
# Michael Nahhas, 2026-10-10; revised 2026-10-12; 2026-10-14 faster (same results).
# Run: python s2_01_neighbor_protest_spillover.py
# ==============================================================================

import re
from collections import defaultdict

import numpy as np
import pandas as pd

import common
from common import REPS, REG, REGNB, ADJ, ADJ_NR, design, fit

P = common.load_protest()
CW = common.weekly(P)
rows = []


def rec(section, label, d, family=None):
    """b and z from the model without the lead; lead_z from the same model with the lead added (if d has it)."""
    fam = ALPHA if family is None else family
    m = fit(d, "nb1", fam)
    z = m.params.nb1 / m.bse.nb1
    zl = np.nan
    if "nblead" in d:
        ml = fit(d, "nb1+nblead", fam); zl = ml.params.nblead / ml.bse.nblead
    rows.append(dict(section=section, specification=label, model="Poisson" if fam == "poisson" else f"NB({fam:.2f})",
                     b=round(m.params.nb1, 3), z=round(z, 2), lead_z=round(zl, 2), obs=int(m.nobs)))
    print(f"{section:14s} {label:48s} b={m.params.nb1:+.3f} z={z:+.1f} lead z={zl:+.1f}", flush=True)
    return m


def coreport_flags(P):
    """True for events that share a source citation with an event in a regional neighbor within 14 days."""
    def keys(r):
        out = set()
        for c in ["SOURCE1", "SOURCE2", "SOURCE3"]:
            for part in str(r[c]).split(";"):
                k = re.split(r",\s*pp?\.", part.strip())[0].strip().lower()
                if k and k != "nan" and len(k) > 6:
                    out.add(k)
        return out
    Pk = P.reset_index(drop=True)
    ks = Pk.apply(keys, axis=1)
    flag = np.zeros(len(Pk), bool); byk = defaultdict(list)
    for i, (kk, rep, dt) in enumerate(zip(ks, Pk.REPUBLIC, Pk.STARTDATE)):
        for k in kk:
            byk[k].append((i, rep, dt))
    for lst in byk.values():
        for i, ri, di in lst:
            for j, rj, dj in lst:
                if i != j and ri != rj and REG.get(ri) == REG.get(rj) and abs((di - dj).days) <= 14:
                    flag[i] = True
    return Pk, flag


def same_week(C, d):
    """Adds neighbors' same-week protest (nb0) to a design built from panel C (columns in REPS order)."""
    d = d.copy()
    pos = {str(x): k for k, x in enumerate(C.index)}
    nbs = C[REPS].to_numpy(float) @ common.NBM.T              # weeks x republics: regional neighbors' summed protest
    d["nb0"] = np.log1p(nbs[d.w.map(pos).to_numpy(), [REPS.index(r) for r in d.rep]])
    return d


def shift_coef(args):
    """One time-shift permutation draw: senders' series rolled by k weeks; returns the neighbor coefficient."""
    label, C, nbname, k, alpha = args
    NB = {"regions": REGNB, "adjNR": ADJ_NR}[nbname]
    d = design(C, NB, shift={r: k for r in REPS}, lead=False)
    return label, fit(d, "nb1", alpha, cluster=False).params["nb1"]


def cal_job(args):
    """One simulated history from the fitted model (spillover c): z of the lead and of the same-week term."""
    c, par, alpha, seed = args
    Y = pd.DataFrame(common.simulate_panel(np.random.default_rng(seed), CW, c, par, alpha), index=CW.index, columns=REPS)
    d = design(Y, REGNB)
    ml = fit(d, "nb1+nblead", alpha); ms = fit(same_week(Y, d), "nb1+nb0", alpha)
    return dict(c=c, lead_z=ml.params.nblead / ml.bse.nblead, same_week_z=ms.params.nb0 / ms.bse.nb0)


if __name__ == "__main__":
    ## 1. Main estimate ##
    d0 = design(CW, REGNB)
    ALPHA = common.nb_alpha(d0)
    print(f"NB dispersion (ML): {ALPHA:.3f}")
    main = rec("1 main", "Regional neighbors", d0)
    rec("1 main", "Regional neighbors", d0, family="poisson")
    b_main = main.params.nb1

    ## 2. Falsification ##
    msw = fit(same_week(CW, d0), "nb1+nb0", ALPHA)
    z_sw = msw.params.nb0 / msw.bse.nb0
    rows.append(dict(section="2 falsify", specification="Same-week neighbors (nb0) alongside lag 1", model=f"NB({ALPHA:.2f})",
                     b=round(msw.params.nb0, 3), z=round(z_sw, 2), lead_z=np.nan, obs=int(msw.nobs)))
    print(rows[-1])
    rng = np.random.default_rng(common.SEED); regs = sorted(set(REG.values())); zs = []
    for _ in range(20):
        pick = {r: rng.choice([g for g in regs if g != REG[r]]) for r in REPS}
        NBp = {r: [x for x in REPS if REG[x] == pick[r]] for r in REPS}
        mp = fit(design(CW, NBp, lead=False), "nb1", ALPHA); zs.append(mp.params.nb1 / mp.bse.nb1)
    rows.append(dict(section="2 falsify", specification="Placebo neighbors from a random other region (20 draws)",
                     model=f"NB({ALPHA:.2f})", b=np.nan, z=round(float(np.median(zs)), 2), lead_z=np.nan, obs=np.nan,
                     note=f"median z; max z {max(zs):.2f}; share z >= main {np.mean(np.array(zs) >= main.params.nb1 / main.bse.nb1):.2f}"))
    print(rows[-1])
    # What the lead and same-week coefficients look like in histories simulated from the fitted model
    NCAL = 60
    jobs = []
    for i, c in enumerate([0.0, b_main]):
        par = common.fit_fixed_c(CW, c, ALPHA)
        jobs += [(c, par, ALPHA, common.SEED + 500000 + 100000 * i + s) for s in range(NCAL)]
    with common.pool(maxtasksperchild=10) as pool:
        cal = pd.DataFrame(pool.map(cal_job, jobs))
    z_lead = rows[0]["lead_z"]
    for col, obs_z, lab in [("lead_z", z_lead, "Lead (neighbors' next week)"), ("same_week_z", z_sw, "Same-week neighbors")]:
        g0, g1 = cal[cal.c == 0][col], cal[cal.c > 0][col]
        rows.append(dict(section="2 falsify (simulated)", specification=f"{lab}: observed z vs simulated histories", model=f"NB({ALPHA:.2f})",
                         b=np.nan, z=round(obs_z, 2), lead_z=np.nan, obs=np.nan,
                         note=(f"no spillover: mean z {g0.mean():+.2f} (sd {g0.std():.2f}), observed at percentile {np.mean(g0 <= obs_z):.2f}; "
                               f"spillover {b_main:.3f}: mean z {g1.mean():+.2f} (sd {g1.std():.2f}), percentile {np.mean(g1 <= obs_z):.2f}; "
                               f"{NCAL} histories each")))
        print(rows[-1])

    ## 3. Neighbor definitions ##
    for lab, NB in [("Shared borders", ADJ), ("Shared borders, Russia not a sender", ADJ_NR)]:
        dd = design(CW, NB)
        rec("3 neighbors", lab, dd); rec("3 neighbors", lab, dd, family="poisson")

    ## 4. Exclusions and periods ##
    # With regional neighbors, dropping Armenia and Azerbaijan also removes Georgia (its only regional neighbors),
    # so it equals leaving out the Caucasus. With shared borders the two exclusions differ.
    for NB, nbl in [(REGNB, "regional neighbors"), (ADJ, "shared borders")]:
        for drop, lab in [(["Armenia", "Azerbaidzhan"], "drop Armenia and Azerbaijan (Karabakh)"),
                          (["Armenia", "Azerbaidzhan", "Georgia"], "drop the Caucasus")]:
            rec("4 exclusions", f"{lab[0].upper()}{lab[1:]}, {nbl}", design(CW, NB, reps=[r for r in REPS if r not in drop]))
    for reg in ["Baltic", "West", "CAsia"]:
        rec("4 exclusions", f"Leave out {reg}", design(CW, REGNB, reps=[r for r in REPS if REG[r] != reg]))
    for a, b, lab in [("1987", "1988-12-31", "1987-1988"), ("1989", "1989-12-31", "1989"), ("1990", "1991-12-31", "1990-1991"),
                      ("1987", "1990-12-31", "1987-1990 (before 1991)")]:
        rec("4 periods", lab, d0[(d0.w >= a) & (d0.w <= b + " 23:59")])

    ## 5. Lags and aggregation ##
    dl = design(CW, REGNB, lags=(1, 2, 3, 4), lead=False)
    m = fit(dl, "nb1+nb2+nb3+nb4", ALPHA)
    for L in (1, 2, 3, 4):
        rows.append(dict(section="5 lags", specification=f"Lags 1-4 jointly: lag {L}", model=f"NB({ALPHA:.2f})",
                         b=round(m.params[f"nb{L}"], 3), z=round(m.params[f"nb{L}"] / m.bse[f"nb{L}"], 2), lead_z=np.nan, obs=int(m.nobs)))
    C2 = CW.groupby(np.arange(len(CW)) // 2).sum()
    C2.index = CW.index[::2][: len(C2)]
    rec("5 lags", "Two-week aggregation", design(C2, REGNB))

    ## 6. Press co-reporting check ##
    Pk, flag = coreport_flags(P)
    print(f"events sharing a citation with a regional neighbor's event within 14 days: {flag.sum()} of {len(Pk)}")
    CWcr = common.weekly(Pk[~flag])
    rec("6 co-reporting", f"Co-reported events removed ({flag.mean():.1%} of events)", design(CWcr, REGNB))

    ## 7. Permutation inference ##
    T = len(CW); rng = np.random.default_rng(common.SEED + 7)
    sets = [("Regional neighbors", CW, "regions"), ("Shared borders, Russia not a sender", CW, "adjNR"),
            ("Regional neighbors, co-reported events removed", CWcr, "regions")]
    jobs = [(lab, C, nb, int(k), ALPHA) for lab, C, nb in sets for k in rng.integers(26, T - 26, 100)]
    with common.pool(maxtasksperchild=10) as pool:
        res = pd.DataFrame(pool.map(shift_coef, jobs), columns=["set", "b"])
    for lab, C, nb in sets:
        obs = fit(design(C, {"regions": REGNB, "adjNR": ADJ_NR}[nb], lead=False), "nb1", ALPHA).params.nb1
        null = res[res.set == lab].b
        p = (1 + np.sum(null >= obs)) / (1 + len(null))
        rows.append(dict(section="7 permutation", specification=lab, model=f"NB({ALPHA:.2f})", b=round(obs, 3),
                         z=np.nan, lead_z=np.nan, obs=np.nan,
                         note=f"time-shift p (one-sided) = {p:.3f}; null mean {null.mean():+.3f}, sd {null.std():.3f}, max {null.max():+.3f}; {len(null)} shifts"))
        print(rows[-1])
    common.save(pd.DataFrame(rows), "stage2", "RESULTS_neighbor_protest_spillover")

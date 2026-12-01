# ==============================================================================
# s2_02_violence_spillover.py
# Stage 2, supporting: does mass violence spread between neighboring republics, and do demonstrations and violence
# drive each other within a republic? Weekly Beissinger mass violent events and demonstrations by republic,
# 1987 - 1991; same model as s2_01 (own lags, republic and week fixed effects, clustered by republic).
#
# b and z always come from models without the falsification lead; lead_z from the same model with the lead added.
#
# Michael Nahhas, 2026-10-10; revised 2026-10-12. Run: python s2_02_violence_spillover.py   (about 10 minutes)
# ==============================================================================


import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import common
from common import REPS, REGNB, ADJ, ADJ_NR, design, fit

V = common.weekly(common.load_violent())
D = common.weekly(common.load_protest())
rows = []


def shift_coef(args):
    k, alpha = args
    d = design(V, ADJ, shift={r: k for r in REPS}, lead=False)
    return fit(d, "nb1", alpha, cluster=False).params["nb1"]


if __name__ == "__main__":
    print("violent events by republic:", V.sum().astype(int).to_dict())
    d0 = design(V, REGNB)
    ALPHA = common.nb_alpha(d0)
    print(f"NB dispersion (ML): {ALPHA:.3f}")
    def spread(lab, d, fam):
        m = fit(d, "nb1", fam); ml = fit(d, "nb1+nblead", fam)
        rows.append(dict(analysis="Violence spreads to neighbors", specification=lab,
                         model="Poisson" if fam == "poisson" else f"NB({fam:.2f})", b=round(m.params.nb1, 3),
                         z=round(m.params.nb1 / m.bse.nb1, 2), lead_z=round(ml.params.nblead / ml.bse.nblead, 2)))
        print(rows[-1])

    for lab, NB in [("Regional neighbors", REGNB), ("Shared borders", ADJ), ("Shared borders, Russia not a sender", ADJ_NR)]:
        for fam in [ALPHA, "poisson"]:
            spread(lab, design(V, NB), fam)
    reps = [r for r in REPS if r not in ("Armenia", "Azerbaidzhan")]
    for lab, NB in [("Regional neighbors, drop Armenia and Azerbaijan", REGNB), ("Shared borders, drop Armenia and Azerbaijan", ADJ)]:
        spread(lab, design(V, NB, reps=reps), ALPHA)

    # Within-republic escalation (demonstrations <-> violence), lag 1 with a lead as falsification
    W = D.index; recs = []
    for r in REPS:
        for i in range(2, len(W) - 1):
            recs.append(dict(rep=r, w=str(W[i]), dem=D[r].iloc[i], vio=V[r].iloc[i],
                             dem1=np.log1p(D[r].iloc[i - 1]), dem2=np.log1p(D[r].iloc[i - 2]), vio1=np.log1p(V[r].iloc[i - 1]),
                             vio2=np.log1p(V[r].iloc[i - 2]), demlead=np.log1p(D[r].iloc[i + 1]), violead=np.log1p(V[r].iloc[i + 1])))
    e = pd.DataFrame(recs)
    ALPHA_D = common.nb_alpha(design(D, REGNB))          # demonstrations' own dispersion, for the demonstrations equation
    for f, x, lead, a, lab in [("vio ~ vio1+vio2+dem1+dem2", "dem1", "demlead", ALPHA, "Demonstrations -> violence (same republic)"),
                               ("dem ~ dem1+dem2+vio1+vio2", "vio1", "violead", ALPHA_D, "Violence -> demonstrations (same republic)")]:
        cl = dict(cov_type="cluster", cov_kwds={"groups": pd.factorize(e.rep)[0]})
        m = smf.glm(f + "+C(rep)+C(w)", data=e, family=sm.families.NegativeBinomial(alpha=a)).fit(**cl)
        ml = smf.glm(f + f"+{lead}+C(rep)+C(w)", data=e, family=sm.families.NegativeBinomial(alpha=a)).fit(**cl)
        rows.append(dict(analysis="Within-republic escalation", specification=lab, model=f"NB({a:.2f})", b=round(m.params[x], 3),
                         z=round(m.params[x] / m.bse[x], 2), lead_z=round(ml.params[lead] / ml.bse[lead], 2)))
        print(rows[-1])

    # Permutation inference (shared borders): senders' series circularly shifted in time
    obs = fit(design(V, ADJ, lead=False), "nb1", ALPHA).params.nb1
    ks = [int(k) for k in np.random.default_rng(common.SEED + 2).integers(26, len(V) - 26, 80)]
    with common.pool(maxtasksperchild=10) as pool:
        null = np.array(pool.map(shift_coef, [(k, ALPHA) for k in ks]))
    p = (1 + np.sum(null >= obs)) / (1 + len(null))
    rows.append(dict(analysis="Violence spreads to neighbors", specification="Shared borders: time-shift permutation", model=f"NB({ALPHA:.2f})",
                     b=round(obs, 3), z=np.nan, lead_z=np.nan, note=f"p (one-sided) = {p:.3f}; null mean {null.mean():+.3f}, max {null.max():+.3f}; {len(null)} shifts"))
    print(rows[-1])
    common.save(pd.DataFrame(rows), "stage2", "RESULTS_violence_spillover")

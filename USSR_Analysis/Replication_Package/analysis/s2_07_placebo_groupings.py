# ==============================================================================
# s2_07_placebo_groupings.py
# Stage 2 (exploratory), falsification: is the regional grouping special, or would any grouping of the republics into
# blocs of the same sizes show spillover as strong? A structural placebo, complementing s2_01's time-shift
# permutation (which asks whether the timing is special) and its cruder "random other region" placebo (20 draws).
#
# Sections
#   1. Real grouping: Baltic (3), Caucasus (3), West (3), Central Asia (5); the RSFSR has no regional neighbors and is
#      left out of the regression, as in s2_01. Model = the s2_01 headline: negative binomial, own lags 1-2, neighbors'
#      lag-1 protest, republic and week fixed effects, clustered by republic, dispersion fixed at the ML value from the
#      real data. Should reproduce b = .159, z = 3.30.
#   2. 1,000 distinct placebo groupings: the 14 non-Russian republics randomly permuted and cut into groups of 3, 3, 3
#      and 5 (the RSFSR stays alone). Each draw records b, z, the number of the 19 real within-region pairs the placebo
#      keeps together (shared_pairs) and the grouping. Draws are run in worker processes, saved as they finish, and
#      skipped on restart (resume).
#   3. Inference: p(b) = (1 + #{placebo b >= real b}) / (1 + N), same for z; for all draws and for placebos keeping at
#      most 4 or 3 real pairs; placebo mean, SD, 95th percentile and max; mean b and z by shared_pairs; top 5 by b.
#
# Michael Nahhas, 2026-10-14 (from the 13 Oct prototype). Run: python s2_07_placebo_groupings.py [draws, default 1000]
# Runtime: about 15 minutes on 2 cores (measured in the cloud workspace); faster with more cores.
# ==============================================================================

import itertools
import sys

import numpy as np
import pandas as pd

import common
from common import REPS, REG, REGNB

N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
CW = common.weekly(common.load_protest())
Y = CW.to_numpy(float)
SIZES = [3, 3, 3, 5]
OTHERS = [r for r in REPS if r != "RSFSR"]
REAL_PAIRS = {frozenset((r, x)) for r in REPS for x in REGNB[r]}
REAL = [[r for r in REPS if REG[r] == g] for g in ["Baltic", "Caucasus", "West", "CAsia"]]
SIMS = common.OUT / "stage2" / "SIMULATIONS_placebo_groupings.csv"


def canonical(groups):
    return " | ".join(sorted(",".join(sorted(g)) for g in groups))


def grouping(seed):
    perm = list(np.random.default_rng(seed).permutation(OTHERS))
    out, i = [], 0
    for s in SIZES:
        out.append(sorted(perm[i:i + s])); i += s
    return out


def job(task):
    groups = [g.split(",") for g in task["groups"].split(" | ")]
    b, z = common.spillover_test_matrix(Y, task["alpha"], common.neighbor_matrix(groups))
    pairs = {frozenset(p) for g in groups for p in itertools.combinations(g, 2)}
    return dict(seed=task["seed"], b=b, z=z, shared_pairs=len(pairs & REAL_PAIRS), groups=task["groups"])


if __name__ == "__main__":
    ALPHA = common.nb_alpha(common.design(CW, REGNB))
    rb, rz = common.spillover_test_matrix(Y, ALPHA, common.neighbor_matrix(REAL))
    print(f"NB dispersion (ML, real data): {ALPHA:.3f} | real grouping: b {rb:.3f} z {rz:.2f} | real within-region pairs {len(REAL_PAIRS)}", flush=True)

    ## 2. Placebo groupings: N distinct, deterministic seeds, the real grouping excluded ##
    seen, tasks, seed = {canonical(REAL)}, [], common.SEED + 700000
    while len(tasks) < N:
        g = grouping(seed); key = canonical(g)
        if key not in seen:
            seen.add(key); tasks.append(dict(seed=seed, groups=key, alpha=ALPHA))
        seed += 1
    fp = f"protest data {common.sha(common.BUILT / 'beissinger_protest_events.csv')[:16]} | draws {N} | alpha {ALPHA:.10f}"
    d = common.run_tasks(job, tasks, SIMS, key="seed", timeout=900, fingerprint=fp)
    d = d[d.seed.isin([t["seed"] for t in tasks])]

    ## 3. Inference ##
    rows = [dict(part="real", set="real grouping", n=1, b=rb, z=rz)]
    for lab, s in [("all", d), ("<= 4 real pairs kept", d[d.shared_pairs <= 4]), ("<= 3 real pairs kept", d[d.shared_pairs <= 3])]:
        rows.append(dict(part="summary", set=lab, n=len(s), b_mean=s.b.mean(), b_sd=s.b.std(), b_p95=s.b.quantile(.95), b_max=s.b.max(),
                         p_b=(1 + (s.b >= rb).sum()) / (1 + len(s)), z_mean=s.z.mean(), z_sd=s.z.std(), z_p95=s.z.quantile(.95),
                         z_max=s.z.max(), p_z=(1 + (s.z >= rz).sum()) / (1 + len(s))))
    for k, s in d.groupby("shared_pairs"):
        rows.append(dict(part="by shared pairs", set=f"{k} real pairs kept", n=len(s), b_mean=s.b.mean(), z_mean=s.z.mean()))
    for t in d.nlargest(5, "b").itertuples():
        rows.append(dict(part="top 5 by b", set=t.groups, n=1, b=t.b, z=t.z, shared_pairs=t.shared_pairs))
    out = pd.DataFrame(rows)
    num = out.select_dtypes("number").columns.drop("n")
    out[num] = out[num].round(4)
    print(out.to_string(index=False))
    print(f"placebos reaching the real z: {(d.z >= rz).sum()} of {len(d)}")
    common.save(out, "stage2", "RESULTS_placebo_groupings")

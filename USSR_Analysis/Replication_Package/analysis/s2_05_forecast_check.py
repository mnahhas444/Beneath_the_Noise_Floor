# ==============================================================================
# s2_05_forecast_check.py
# Stage 2: does neighbors' protest improve out-of-sample prediction? One-step-ahead forecasts, 1989-1991, refit
# every 4 weeks on all earlier weeks. Baseline: own lags 1-2, rest-of-Union protest lags 1-2, republic effects.
# Full: baseline + regional neighbors' protest last week. Score: negative binomial log loss per republic-week.
# Each model's dispersion is estimated by maximum likelihood on the training weeks only (no look-ahead). The
# t-statistic treats each forecast week (all 15 republics) as one block.
#
# Michael Nahhas, 2026-10-10; revised 2026-10-12 (training-only dispersion; week blocks). Run: python s2_05_forecast_check.py
# ==============================================================================

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.stats import nbinom

import common
from common import REPS, REGNB

CW = common.weekly(common.load_protest())
tot = CW.sum(axis=1); rows = []
for r in REPS:
    for i in range(4, len(CW)):
        rows.append(dict(rep=r, i=i, y=CW[r].iloc[i], own1=np.log1p(CW[r].iloc[i - 1]), own2=np.log1p(CW[r].iloc[i - 2]),
                         tot1=np.log1p(tot.iloc[i - 1] - CW[r].iloc[i - 1]), tot2=np.log1p(tot.iloc[i - 2] - CW[r].iloc[i - 2]),
                         nb1=np.log1p(CW[REGNB[r]].iloc[i - 1].sum()) if REGNB[r] else 0.))
d = pd.DataFrame(rows)
base = "y ~ own1+own2+tot1+tot2+C(rep)"; full = base + "+nb1"
start = d.i[CW.index[d.i] >= pd.Timestamp("1989-01-01")].min()
L0, L1, WK = [], [], []
for T0 in range(start, len(CW), 4):
    tr = d[d.i < T0]; te = d[(d.i >= T0) & (d.i < T0 + 4)]
    for f, store in [(base, L0), (full, L1)]:
        m = smf.negativebinomial(f, data=tr).fit(disp=0, maxiter=500)        # NB2, dispersion by ML on training weeks
        alpha = float(m.params["alpha"]); n = 1 / alpha
        mu = m.predict(te)
        store.extend(list(-nbinom.logpmf(te.y, n, n / (n + mu))))
    WK.extend(list(te.i))
L0, L1 = np.array(L0), np.array(L1); diff = L0 - L1
blocks = pd.Series(diff).groupby(np.array(WK)).sum().to_numpy()          # one block per forecast week
t = blocks.mean() / (blocks.std(ddof=1) / np.sqrt(len(blocks)))
out = pd.DataFrame([dict(republic_weeks=len(L0), log_loss_without_neighbors=round(L0.mean(), 4), log_loss_with_neighbors=round(L1.mean(), 4),
                         improvement_per_week=round(blocks.mean(), 3), t=round(t, 2), weeks=len(blocks))])
print(out.T)
common.save(out, "stage2", "RESULTS_forecast_check")

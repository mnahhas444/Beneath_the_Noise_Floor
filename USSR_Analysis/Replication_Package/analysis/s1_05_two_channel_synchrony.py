# ==============================================================================
# s1_05_two_channel_synchrony.py
# Stage 1 follow-up: synchrony with the bloc channel dropped (domestic mobilization vs centre-republic legal),
# shock exclusions (Vilnius, August coup), the second observer with and without the 1991 NYT pipeline break,
# and the weekly lead-lag profile.
#
# Michael Nahhas, 2026-10-09; package version 2026-10-10
# ==============================================================================

import numpy as np
import pandas as pd

import analysis_functions as af
import common

df = common.load_daily()
d = df.loc["1985-01-01":"1991-12-25"]
idx = d.index
vol = d["swb_volume"].to_numpy(float); ex = np.where(vol > 0, vol / vol[vol > 0].mean(), 0.0)
nv = d["nytwsj_volume"].to_numpy(float); nex = np.where(nv > 0, nv / nv[nv > 0].mean(), 0.0)
dom = d["beis_domestic_n"].to_numpy(float).copy(); dom[idx < "1987-01-01"] = np.nan
leg = d["swb_legal_all_n"].to_numpy(float).copy(); leg[vol <= 0] = np.nan
nleg = d["nytwsj_legal_all_n"].to_numpy(float).copy(); nleg[nv <= 0] = np.nan
R = {"domestic": af.resid(dom, np.ones(len(idx)), 60), "legal": af.resid(leg, ex, 60)}
RN = {"domestic": R["domestic"], "legal": af.resid(nleg, nex, 60)}
spans = {"domestic": idx >= "1987-01-01", "legal": np.ones(len(idx), bool)}
rows = []


def run(Rs, sp, label):
    o = af.synchrony_test(Rs, sp, [("domestic", "legal", True)], n_sur=999, rng=np.random.default_rng(common.SEED))
    rc = pd.Series(af.pair_corr(Rs["domestic"], Rs["legal"], 180, True)[0], index=idx[179:]).dropna()
    rows.append(dict(specification=label, slope_per_year=round(o["statistic"] * 365, 4), p=round(o["p"], 3),
                     corr_first_year=round(rc.iloc[:365].mean(), 3), corr_last_year=round(rc.iloc[-365:].mean(), 3)))
    print(rows[-1])


def drop(Rs, a, b):
    m = (idx >= a) & (idx <= b)
    return {k: np.where(m, np.nan, v) for k, v in Rs.items()}


run(R, spans, "Domestic - legal (SWB)")
R2 = drop(R, "1990-12-14", "1991-02-12"); run(R2, spans, "  excluding Vilnius +-30 days")
run(drop(R2, "1991-07-20", "1991-09-18"), spans, "  excluding Vilnius and August coup +-30 days")
run(RN, spans, "Domestic - legal (NYT+WSJ)")
cut = idx >= "1991-01-01"
sp2 = {"domestic": (idx >= "1987-01-01") & ~cut, "legal": ~cut}
run({k: np.where(cut, np.nan, v) for k, v in RN.items()}, sp2, "  NYT+WSJ, 1987-1990 (before NYT pipeline break)")
run({k: np.where(cut, np.nan, v) for k, v in R.items()}, sp2, "  SWB, 1987-1990")
common.save(pd.DataFrame(rows), "stage1", "RESULTS_two_channel_synchrony")

# Lead-lag, weekly mean residuals, 1987-1991 (L > 0: domestic leads legal by L weeks)
w = pd.DataFrame({"dom": R["domestic"], "leg": R["legal"]}, index=idx).loc["1987":].resample("W").mean()
ll = []
for a, b in [("1987", "1991"), ("1987", "1989"), ("1990", "1991")]:
    ww = w.loc[a:b]
    for L in range(-6, 7):
        ll.append(dict(period=f"{a}-{b}", lag_weeks=L, corr=round(ww.dom.corr(ww.leg.shift(-L)), 3),
                       band_95=round(2 / np.sqrt(len(ww)), 3)))
ll = pd.DataFrame(ll)
print(ll.pivot(index="lag_weeks", columns="period", values="corr"))
common.save(ll, "stage1", "RESULTS_lead_lag")

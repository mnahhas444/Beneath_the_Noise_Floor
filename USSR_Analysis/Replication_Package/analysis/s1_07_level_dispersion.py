# ==============================================================================
# s1_07_level_dispersion.py
# Stage 1 diagnostic: does residual variance simply follow the event level? Correlation across 180-day windows
# between the level and (raw variance, Fano factor, Pearson-residual variance), domestic and legal channels.
#
# Michael Nahhas, 2026-10-09; package version 2026-10-10
# ==============================================================================

import numpy as np
import pandas as pd

import analysis_functions as af
import common

df = common.load_daily()
d = df.loc["1985-01-01":"1991-12-25"]; idx = d.index
vol = d["swb_volume"].to_numpy(float); ex = np.where(vol > 0, vol / vol[vol > 0].mean(), 0.)
dom = d["beis_domestic_n"].to_numpy(float).copy(); dom[idx < "1987-01-01"] = np.nan
leg = d["swb_legal_all_n"].to_numpy(float).copy(); leg[vol <= 0] = np.nan
W = 180; rows, yearly = [], []
for name, y, e in [("domestic", dom, np.ones(len(idx))), ("legal", leg, ex)]:
    r = af.resid(y, e, 60); v = af.roll_var(r, W)
    s = pd.Series(y, index=idx)
    lvl = (pd.Series(y / np.where(e > 0, e, np.nan), index=idx).rolling(W, min_periods=108).mean()).iloc[W - 1:].values
    fano = (s.rolling(W, min_periods=108).var() / s.rolling(W, min_periods=108).mean()).iloc[W - 1:].values
    rawv = s.rolling(W, min_periods=108).var().iloc[W - 1:].values
    m = np.isfinite(v) & np.isfinite(lvl) & np.isfinite(fano)
    c = lambda a, b: round(np.corrcoef(a[m], b[m])[0, 1], 2)
    rows.append(dict(channel=name, corr_level_raw_variance=c(lvl, rawv), corr_level_fano=c(lvl, fano), corr_level_residual_variance=c(lvl, v)))
    yr = pd.DataFrame({"level": lvl, "raw_variance": rawv, "fano": fano, "residual_variance": v}, index=idx[W - 1:]).resample("YE").last().round(2).dropna(how="all")
    yr.insert(0, "channel", name); yr.insert(1, "year", yr.index.year); yearly.append(yr)
t = pd.DataFrame(rows); print(t.to_string(index=False))
common.save(t, "stage1", "RESULTS_level_dispersion")
common.save(pd.concat(yearly), "stage1", "RESULTS_level_dispersion_by_year")

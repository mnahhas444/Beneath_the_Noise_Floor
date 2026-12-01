# ==============================================================================
# s1_04_csu_check.py
# Appendix: critical speeding up check (variance and autocorrelation both declining); Table A2.
#
# Michael Nahhas, 2026-10-05 (notebook); converted to a script 2026-10-10; 2026-10-25: bloc channel = Francisco
# bloc-state protest (common.BLOC_COL)
# Run from any folder: python s1_04_csu_check.py
# ==============================================================================

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import analysis_functions as af
import common

pd.set_option("display.width", 200, "display.max_columns", 30)
SEED = common.SEED
OUTDIR = common.OUT / "stage1"
df = common.load_daily()

## 0. Setup ##


# Residuals exactly as in s1_01
d = df.loc["1985-01-01":"1991-12-25"]
idx = d.index
vol = d["swb_volume"].to_numpy(dtype=float, copy=True)
expo = np.where(vol > 0, vol / vol[vol > 0].mean(), 0.0)
spans = {"domestic": idx >= "1987-01-01", "legal": np.ones(len(idx), bool), "bloc": idx <= "1989-11-09"}
cols = {"domestic": "beis_domestic_n", "legal": "swb_legal_all_n", "bloc": common.BLOC_COL}
R = {}
for k, c in cols.items():
    y = d[c].to_numpy(dtype=float, copy=True); y[~spans[k]] = np.nan
    R[k] = af.resid(y, expo if k == "legal" else np.ones(len(idx)), 60)[spans[k]]   # each channel over its own window

## 1. CSU check by channel ##
PER_YEAR = 365.25
rows = []
for k, name, window in [("domestic", "Domestic mobilization", "1 Jan 1987 - 25 Dec 1991"),
                        ("legal", "Center-republic legal", "1 Jan 1985 - 25 Dec 1991"),
                        ("bloc", "Bloc-state protest", "1 Jan 1985 - 9 Nov 1989")]:
    out = af.csu_check(R[k], win=180, n_sur=199, rng=np.random.default_rng(SEED))
    rows.append(dict(channel=name, window=window, **out))
csu = pd.DataFrame(rows)
csu["holm_supported"] = af.holm_many(csu["p_channel"].tolist())
print(csu.round(4).to_string(index=False))
csu.to_csv(f"{OUTDIR}/RESULTS_csu_check.csv", index=False, lineterminator="\n")

## 2. Paper table (appendix) ##
check = lambda ok: "✓" if ok else "✗"
t = pd.DataFrame({
    "Channel": csu["channel"], "Window": csu["window"],
    "Variance slope (per year)": [f"{v * PER_YEAR:+.4f}" for v in csu["var_slope"]],
    "p (decline)": [af.fmt_p(p) for p in csu["p_var"]],
    "AC1 slope (per year)": [f"{v * PER_YEAR:+.4f}" for v in csu["ac1_slope"]],
    "p (decline) ": [af.fmt_p(p) for p in csu["p_ac1"]],
    "CSU indicated": [check(x) for x in csu["holm_supported"]]})
notes = [
    "Notes: Appendix check, specified before it was run, after the main results were known. "
    "Critical speeding up (CSU) is indicated only if rolling variance and rolling lag-1 autocorrelation both decline: "
    "channel p = max of the two one-sided p-values, Holm-corrected across the three channels (α = 0.05).",
    "180-day windows (≥60% valid days); residuals as in the main tests. One-sided p for a decline, "
    "(1 + surrogates ≤ observed) / 200, against 199 constant-coefficient AR(1) surrogates per channel.",
    "* p < 0.05, ** p < 0.01, *** p < 0.001.",
    "Sources: Author's calculations using Beissinger (2002) and the Cline Center Historical Phoenix Event Data, v1.3.0, "
    "BBC Summary of World Broadcasts (Althaus et al., 2020), and the European Protest and Coercion Data, 1980-1995 (Francisco, n.d.)."]
af.paper_table(t, "Table A2. Check for critical speeding up", notes, f"{OUTDIR}/TABLE_A2_csu_check")

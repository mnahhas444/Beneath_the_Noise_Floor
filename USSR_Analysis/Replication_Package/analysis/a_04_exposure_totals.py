# ==============================================================================
# a_04_exposure_totals.py
# Table 2 exposure counts: all Phoenix events coded from SWB and from NYT + WSJ, all countries,
# 1 January 1985 - 25 December 1991 (the Stage 1 window). Every other count in Table 2 is in a RESULTS file.
# Michael Nahhas, 2026-11-14. Run: python a_04_exposure_totals.py   (seconds)
# ==============================================================================
import pandas as pd
import common

d = common.load_daily().loc["1985-01-01":"1991-12-25"]
out = pd.DataFrame([dict(series="Phoenix, SWB: all-country daily output", window="1985-01-01 to 1991-12-25",
                         events=int(d["swb_volume"].sum())),
                    dict(series="Phoenix, NYT and WSJ: all-country daily output", window="1985-01-01 to 1991-12-25",
                         events=int(d["nytwsj_volume"].sum()))])
print(out.to_string(index=False))
common.save(out, "appendix", "RESULTS_table2_exposure_totals")

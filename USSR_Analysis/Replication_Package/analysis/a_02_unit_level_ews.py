# ==============================================================================
# a_02_unit_level_ews.py
# Appendix: unit-level early-warning test (rising week-to-week autocorrelation before each unit's own transition),
# pooled across units, with placebo dates and calibration against simulated null panels.
#   1. Soviet republics (Beissinger demonstrations), daily and weekly, real and placebo (-1 year) dates
#   2. Republic panel robustness (window, detrending, blocks, Lithuania date, early cut-offs, leave-one-out,
#      two-week aggregation, placebo shifts)
#   3. Branching ratio of each unit (Hawkes fit), to choose the realistic null setting
#   4. Calibrated pooled p-values: bloc states (episodes; main and protest-only), republics, and the pooled
#      16-unit panel, under several null settings (branching 0-0.7; decay 0.9 or 0.97)
#
# Michael Nahhas, 2026-10-10; 2026-10-12: observed and simulated unit p-values use the same number of shuffles
# in the calibration. Run: python a_02_unit_level_ews.py [null panels per setting, default 100]
# (about 60-90 minutes; the calibration in section 4 is most of it)
# ==============================================================================

import sys

import numpy as np
import pandas as pd

import analysis_functions as af
import common
import unit_ews as u

NP = int(sys.argv[1]) if len(sys.argv) > 1 else 100
P = common.load_protest(); fr = common.load_francisco()
RT = {"Lithuania": "1989-05-18", "Latvia": "1989-07-28", "Azerbaidzhan": "1989-09-23", "Georgia": "1990-03-09", "RSFSR": "1990-06-12",
      "Uzbekistan": "1990-06-20", "Moldavia": "1990-06-23", "Ukraine": "1990-07-16", "Armenia": "1990-08-23", "Estonia": "1988-11-16"}


def rep_daily(r, end, start="1987-01-01"):
    return P[P.REPUBLIC == r].groupby("STARTDATE").size().reindex(pd.date_range(start, end), fill_value=0).to_numpy(float)


def rep_panel(dates=RT, shift=0, weekly=True, win=26, bw=9, blk=4, drop=None, freq="W", seed=common.SEED, n=499):
    rng = np.random.default_rng(seed); ps = {}
    for r, dt in dates.items():
        if r == drop:
            continue
        end = pd.Timestamp(dt) - pd.Timedelta(days=shift)
        y = pd.Series(rep_daily(r, end), index=pd.date_range("1987-01-01", end))
        if weekly:
            s = y.resample(freq).sum().to_numpy(float)
        else:
            s = y.to_numpy(float); win, bw, blk = 180, 60, 30
        if len(s) < win * 2.5:
            continue
        ps[r] = u.unit_p(s, rng, n, win, bw, blk)
    return u.stouffer(list(ps.values())), ps


def null_job(args):
    profiles, n_br, beta, seed = args
    return u.null_panel(profiles, n_br, beta, np.random.default_rng(seed))


if __name__ == "__main__":
    ## 1. Republic panel, daily and weekly, real and placebo ##
    rows = []
    for weekly in (False, True):
        for shift, lab in [(0, "real dates"), (365, "placebo: 1 year earlier")]:
            p, ps = rep_panel(shift=shift, weekly=weekly)
            rows.append(dict(panel="Republics", resolution="weekly" if weekly else "daily", dates=lab, units=len(ps), pooled_p_raw=round(p, 4)))
            print(rows[-1], flush=True)
    ## 2. Republic robustness ##
    grid = [("window 20 weeks", dict(win=20)), ("window 36 weeks", dict(win=36)), ("detrend 6 weeks", dict(bw=6)), ("detrend 13 weeks", dict(bw=13)),
            ("8-week shuffle blocks", dict(blk=8)), ("Lithuania dated 26 May 1989", dict(dates={**RT, "Lithuania": "1989-05-26"})),
            ("end 30 days early", dict(shift=30)), ("end 90 days early", dict(shift=90)),
            *[(f"leave out {r}", dict(drop=r)) for r in ["Lithuania", "Azerbaidzhan", "Georgia", "RSFSR", "Ukraine"]],
            ("two-week aggregation", dict(freq="2W", win=13, bw=5, blk=2)),
            *[(f"placebo: {s} days earlier", dict(shift=s)) for s in (180, 270, 365, 540)]]
    for lab, kw in grid:
        p, ps = rep_panel(**kw)
        rows.append(dict(panel="Republics", resolution="weekly", dates=lab, units=len(ps), pooled_p_raw=round(p, 4))); print(rows[-1], flush=True)
    common.save(pd.DataFrame(rows), "appendix", "RESULTS_republic_panel")

    ## 3. Branching ratios ##
    units = [(r, rep_daily(r, dt)) for r, dt in RT.items()]
    units += [(c, u.fr_daily(fr, c, "1987-01-01", dt)) for c, dt in u.TRANSITIONS.items()]
    br = []
    for name, y in units:
        f = af.hawkes_fit(y, df=6, n_starts=3, rng=np.random.default_rng(0))
        br.append(dict(unit=name, events=int(y.sum()), branching=round(float(f["n"][0]), 2), decay=f["beta"], converged=f["converged"]))
    br = pd.DataFrame(br); print(br.to_string(index=False))
    print("event-weighted mean branching:", round(np.average(br.branching, weights=br.events), 2), "| median:", br.branching.median())
    common.save(br, "appendix", "RESULTS_branching_ratios")

    ## 4. Calibration of pooled p-values ##
    bloc_prof = [("1987-01-01", u.fr_daily(fr, c, "1987-01-01", dt), 0) for c, dt in u.TRANSITIONS.items()]
    bloc_prot = [("1987-01-01", u.fr_daily(fr, c, "1987-01-01", dt, kinds=("protest",)), 0) for c, dt in u.TRANSITIONS.items()]
    rep_prof = [("1987-01-01", rep_daily(r, dt), 0) for r, dt in RT.items() if len(rep_daily(r, dt)) // 7 >= 65]
    # Observed unit p-values here use the same number of shuffles as the simulated panels (199), so observed and null
    # pooled p-values are on the same footing (the raw p-values above use 499 or 999 shuffles).
    NS = 199
    rng = np.random.default_rng(common.SEED)
    obs = {}
    rp, rps = rep_panel(n=NS); obs["Republics (weekly)"] = (rp, rep_prof)
    bps = [u.unit_p(u.to_weekly(y, s), rng, NS) for s, y, _ in bloc_prof]
    obs["Bloc states, episodes (main)"] = (u.stouffer(bps), bloc_prof)
    bh = u.stouffer([u.unit_p(u.to_weekly(y, s), rng, NS) for s, y, _ in bloc_prot]); obs["Bloc states, protest only"] = (bh, bloc_prot)
    obs["Pooled 16 units (republics + bloc episodes)"] = (u.stouffer(list(rps.values()) + bps), rep_prof + bloc_prof)
    settings = [(0.0, 0.9), (0.3, 0.9), (0.5, 0.9), (0.7, 0.9), (0.5, 0.97)]
    cal = []
    for name, (p_obs, prof) in obs.items():
        jobs = [(prof, n, b, common.SEED + 10000 * i + j) for i, (n, b) in enumerate(settings) for j in range(NP)]
        with common.pool(maxtasksperchild=5) as pool:
            res = np.array(pool.map(null_job, jobs)).reshape(len(settings), NP)
        for (n, b), a in zip(settings, res):
            cal.append(dict(panel=name, pooled_p_raw=round(p_obs, 4), null_branching=n, null_decay=b, null_panels=NP,
                            false_positive_rate_at_0_05=round(float(np.mean(a <= 0.05)), 3),
                            calibrated_p=round((1 + np.sum(a <= p_obs)) / (1 + NP), 3)))
            print(cal[-1], flush=True)
    common.save(pd.DataFrame(cal), "appendix", "RESULTS_unit_level_calibration")

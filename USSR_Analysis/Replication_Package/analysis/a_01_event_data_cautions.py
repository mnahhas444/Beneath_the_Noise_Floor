# ==============================================================================
# a_01_event_data_cautions.py
# Appendix: two cautions for early-warning statistics on protest event data, using Francisco's bloc states and three
# Western controls that never tipped (FRG, Netherlands, Austria).
#   1. Event density by country and year, raw rows vs episodes (ongoing events counted once).
#   2. Daily rising variance / autocorrelation against a constant AR(1) null (the standard null): bloc states vs
#      controls, raw rows and episodes.
#   3. The same statistics against stricter nulls (same-rate Poisson; days shuffled within 30-day blocks), raw rows.
#   4. Weekly rising autocorrelation, pooled over the six bloc states (block-shuffle null, Stouffer pooling):
#      raw rows vs episodes, with fixed variants (later start, alternative dates, earlier cut-offs, exit events,
#      the coercion series) and the Western controls.
#
# Michael Nahhas, 2026-10-10. Run: python a_01_event_data_cautions.py   (about 15 minutes)
# ==============================================================================

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

import analysis_functions as af
import common
import unit_ews as u

fr = common.load_francisco()
ALL = common.BLOC + common.CONTROLS

## 1. Density ##
m = fr[(fr.date >= "1985-01-01") & (fr.date <= "1989-12-31")]
dens = pd.concat([m.groupby(["country", m.date.dt.year]).size().rename("rows"),
                  m[m.episode_start == 1].groupby(["country", m.date.dt.year]).size().rename("episodes")], axis=1).fillna(0).astype(int).reset_index()
dens.columns = ["country", "year", "rows", "episodes"]
print(dens.pivot(index="country", columns="year", values="rows"))
common.save(dens, "appendix", "RESULTS_francisco_density")

## 2-3. Daily statistics against the AR(1) null and stricter nulls ##
ENDS = {**{c: d for c, d in u.TRANSITIONS.items()}, "FRG": "1989-11-09", "Netherlands": "1989-11-09", "Austria": "1989-11-09"}
cases = [("Bloc pooled", common.BLOC, "1989-11-09")] + [(c, [c], ENDS[c]) for c in ALL]
rows = []
for collapsed in (False, True):
    for lab, cs, end in cases:
        y = sum(u.fr_daily(fr, c, "1985-01-01", end, collapsed=collapsed) for c in cs)
        r = af.resid(y, np.ones(len(y)), 60)
        h = af.bloc_slowing_test(r, n_sur=499, rng=np.random.default_rng(common.SEED))
        c = af.csu_check(r, n_sur=499, rng=np.random.default_rng(common.SEED))
        rec = dict(series=lab, control=lab in common.CONTROLS, counting="episodes" if collapsed else "raw rows", events=int(y.sum()),
                   ac1_rising_p_AR1=round(h["p"], 3), var_rising_p_AR1=round(min(1 - c["p_var"] + 1 / 500, 1), 3))
        if not collapsed:      # stricter nulls
            rng = np.random.default_rng(common.SEED)
            st = lambda s: (af.slope(af.roll_ac1(af.resid(s, np.ones(len(s)), 60))[None])[0], af.slope(af.roll_var(af.resid(s, np.ones(len(s)), 60))[None])[0])
            ac, va = st(y); mu = gaussian_filter1d(y, 60, mode="nearest")
            Pn = np.array([st(rng.poisson(mu).astype(float)) for _ in range(299)])
            Bn = []
            for _ in range(299):
                z = y.copy()
                for i in range(0, len(z), 30):
                    z[i:i + 30] = rng.permutation(z[i:i + 30])
                Bn.append(st(z))
            Bn = np.array(Bn); pp = lambda S, o: round((1 + np.sum(S >= o)) / (1 + len(S)), 3)
            rec.update(ac1_rising_p_poisson=pp(Pn[:, 0], ac), var_rising_p_poisson=pp(Pn[:, 1], va),
                       ac1_rising_p_shuffle=pp(Bn[:, 0], ac), var_rising_p_shuffle=pp(Bn[:, 1], va))
        rows.append(rec); print(rec, flush=True)
common.save(pd.DataFrame(rows), "appendix", "RESULTS_daily_tests_bloc_and_controls")

## 4. Weekly pooled test, raw rows vs episodes, fixed variants ##
PE = ("protest", "exit")


def pooled(kinds=PE, dates=u.TRANSITIONS, trunc=0, ramp=False, collapsed=True, seed=common.SEED):
    rng = np.random.default_rng(seed); ps = {}
    for c, dt in dates.items():
        end = pd.Timestamp(dt) - pd.Timedelta(weeks=trunc)
        w = u.to_weekly(u.fr_daily(fr, c, "1987-01-01", end, kinds, collapsed), "1987-01-01")
        cut = u.ramp_start(w) if ramp else 0; w = w[cut:]
        ps[c] = u.unit_p(w, rng) if len(w) >= 65 else np.nan
    v = [p for p in ps.values() if np.isfinite(p)]
    return u.stouffer(v), ps


specs = [("A Raw rows (each day of an ongoing event counted)", dict(collapsed=False)),
         ("B Episodes (main)", dict()),
         ("C Episodes, start at first sustained activity", dict(ramp=True)),
         ("D Episodes, Poland dated 6 Feb 1989 (Round Table)", dict(dates={**u.TRANSITIONS, "Poland": "1989-02-06"})),
         ("E Episodes, Hungary dated 2 May 1989 (border)", dict(dates={**u.TRANSITIONS, "Hungary": "1989-05-02"})),
         ("F Episodes, end 4 weeks before transition", dict(trunc=4)),
         ("G Episodes, end 8 weeks before transition", dict(trunc=8)),
         ("H Episodes, protest only (exit events removed)", dict(kinds=("protest",))),
         ("I Episodes, coercion series", dict(kinds=("coercion",)))]
wk = []
for lab, kw in specs:
    p, ps = pooled(**kw)
    wk.append(dict(specification=lab, pooled_p_raw=round(p, 4), **{c: (round(v, 3) if np.isfinite(v) else None) for c, v in ps.items()}))
    print(wk[-1], flush=True)
rng = np.random.default_rng(common.SEED)
for c in common.CONTROLS:
    ps = [u.unit_p(u.to_weekly(u.fr_daily(fr, c, "1987-01-01", e), "1987-01-01"), rng) for e in u.FAKE_ENDS]
    wk.append(dict(specification=f"Control {c} (episodes; end dates {', '.join(u.FAKE_ENDS)})", pooled_p_raw=None,
                   **{f"end_{i + 1}": round(p, 3) for i, p in enumerate(ps)}))
    print(wk[-1], flush=True)
common.save(pd.DataFrame(wk), "appendix", "RESULTS_weekly_bloc_tests")

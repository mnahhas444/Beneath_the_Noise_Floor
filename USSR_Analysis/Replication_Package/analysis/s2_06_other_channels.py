# ==============================================================================
# s2_06_other_channels.py
# Appendix to Stage 2: other places a cascade could show up.
#   1. Union-level cross-channel propagation (weekly): protest, violence, centre-republic legal (SWB and NYT+WSJ),
#      bloc relations; own lags + smooth trend; lead as falsification.
#   2. Repression episodes: protest 6 weeks before vs after, in the target republic, its regional neighbors and the
#      rest of the Union.
#   3. Bloc protest (Francisco, episode starts) one week earlier -> protest in the western republics (Baltic and
#      West), week fixed effects; lead as falsification.
#   4. Centre signals (hand-coded): 14-day after/before ratios against 999 placebo date sets.
#
# Michael Nahhas, 2026-10-10. Run: python s2_06_other_channels.py
# ==============================================================================

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

import common
from common import REPS, REG, REGNB

warnings.filterwarnings("ignore")
df = common.load_daily().loc["1987-01-01":"1991-12-25"]

## 1. Union-level cross-channel propagation ##
Wk = lambda s: s.resample("W-MON", label="left", closed="left").sum(min_count=1)
w = pd.DataFrame({"dom": Wk(df.beis_demos_n), "viol": Wk(df.beis_violent_n), "legal": Wk(df.swb_legal_all_n), "bloc": Wk(df.swb_bloc_all_n),
                  "swbvol": Wk(df.swb_volume), "nlegal": Wk(df.nytwsj_legal_all_n), "nvol": Wk(df.nytwsj_volume)})
w = w[w.swbvol > 0].copy(); w["t"] = np.arange(len(w))
for c in ["dom", "viol", "legal", "bloc", "nlegal"]:
    for k in (1, 2):
        w[f"{c}_l{k}"] = np.log1p(w[c].shift(k))
    w[f"{c}_lead"] = np.log1p(w[c].shift(-1))
rows = []


def cross(y, x, offset=None, end=None, label=""):
    d = (w if end is None else w[w.index <= end]).dropna(subset=[f"{x}_lead", f"{y}_l2", f"{x}_l2"])
    f = f"{y} ~ {y}_l1 + {y}_l2 + {x}_l1 + {x}_l2 + {x}_lead + cr(t, df=8) - 1"
    m = smf.glm(f, data=d, family=sm.families.NegativeBinomial(alpha=0.5), offset=np.log(d[offset]) if offset else None).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    z = lambda v: round(m.params[v] / m.bse[v], 2)
    rows.append(dict(analysis="Union cross-channel", specification=label, b=round(m.params[f"{x}_l1"], 3), z=z(f"{x}_l1"), lag2_z=z(f"{x}_l2"), lead_z=z(f"{x}_lead")))
    print(rows[-1])


cross("legal", "dom", offset="swbvol", label="Protest -> legal (SWB)")
cross("dom", "legal", label="Legal (SWB) -> protest")
cross("nlegal", "dom", offset="nvol", end="1990-12-31", label="Protest -> legal (NYT+WSJ, to 1990)")
cross("dom", "nlegal", end="1990-12-31", label="Legal (NYT+WSJ) -> protest (to 1990)")
cross("viol", "dom", label="Demonstrations -> violence")
cross("dom", "viol", label="Violence -> demonstrations")
cross("bloc", "dom", offset="swbvol", end="1989-11-09", label="Protest -> bloc relations (to the Wall)")
cross("dom", "bloc", end="1989-11-09", label="Bloc relations -> protest (to the Wall)")
cross("legal", "bloc", offset="swbvol", end="1989-11-09", label="Bloc relations -> legal (to the Wall)")
common.save(pd.DataFrame(rows), "appendix", "RESULTS_union_cross_channel")

## 2. Repression episodes ##
CR = common.weekly(common.load_protest())
EP = {"Tbilisi 1989-04-09": ("Georgia", "1989-04-09"), "Baku 1990-01-19": ("Azerbaidzhan", "1990-01-19"),
      "Dushanbe 1990-02-12": ("Tadzhikistan", "1990-02-12"), "Vilnius 1991-01-13": ("Lithuania", "1991-01-13"),
      "Riga 1991-01-20": ("Latvia", "1991-01-20")}
rep = []
for k, (r, dt) in EP.items():
    i = CR.index.get_indexer([pd.Timestamp(dt)], method="pad")[0]
    nb = REGNB[r]; oth = [x for x in REPS if REG[x] != REG[r]]
    pre = lambda cols: CR[cols].iloc[i - 6:i].sum(axis=1).mean() if isinstance(cols, list) else CR[cols].iloc[i - 6:i].mean()
    post = lambda cols: CR[cols].iloc[i + 1:i + 7].sum(axis=1).mean() if isinstance(cols, list) else CR[cols].iloc[i + 1:i + 7].mean()
    rep.append(dict(episode=k, target_before=round(pre(r), 2), target_after=round(post(r), 2), target_ratio=round(post(r) / max(pre(r), .1), 2),
                    neighbors_ratio=round(post(nb) / max(pre(nb), .1), 2), rest_of_union_ratio=round(post(oth) / max(pre(oth), .1), 2)))
rep = pd.DataFrame(rep); print(rep.to_string(index=False))
common.save(rep, "appendix", "RESULTS_repression_episodes")

## 3. Bloc protest -> western republics ##
fr = common.load_francisco()
bl = fr[fr.country.isin(common.BLOC) & fr.kind.isin(["protest", "exit"]) & (fr.episode_start == 1)]
b = bl.groupby("date").size().reindex(pd.date_range("1987-01-01", "1990-12-31"), fill_value=0).resample("W-MON", label="left", closed="left").sum()
bw = b.reindex(CR.index).fillna(0)
recs = []
for r in REPS:
    for i in range(2, len(CR) - 1):
        if CR.index[i] > pd.Timestamp("1990-06-30"):
            break
        recs.append(dict(rep=r, w=str(CR.index[i]), y=CR[r].iloc[i], own1=np.log1p(CR[r].iloc[i - 1]), own2=np.log1p(CR[r].iloc[i - 2]),
                         west=int(REG[r] in ("Baltic", "West")), bloc1=np.log1p(bw.iloc[i - 1]), blead=np.log1p(bw.iloc[i + 1])))
dd = pd.DataFrame(recs)
m = smf.glm("y ~ own1+own2+west:bloc1+west:blead+C(rep)+C(w)", data=dd, family=sm.families.NegativeBinomial(alpha=1.0)).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(dd.rep)[0]})
bres = pd.DataFrame([dict(analysis="Bloc protest -> western republics, Jan 1987 - Jun 1990", b=round(m.params["west:bloc1"], 3),
                          z=round(m.params["west:bloc1"] / m.bse["west:bloc1"], 2), lead_z=round(m.params["west:blead"] / m.bse["west:blead"], 2))])
print(bres.to_string(index=False))
common.save(bres, "appendix", "RESULTS_bloc_to_republics")

## 4. Centre signals ##
cs = common.load_hand("centre_signals"); cs["date"] = pd.to_datetime(cs["date"]); cs = cs[cs.date <= "1991-12-01"]
vol = df.swb_volume.where(df.swb_volume > 0)
S = {"protest": df.beis_demos_n, "violence": df.beis_violent_n, "legal (SWB, per 1,000 events)": 1000 * df.swb_legal_all_n / vol}


def eff(s, dates, h=14):
    return np.nanmean([np.log((s.loc[t + pd.Timedelta(days=1):t + pd.Timedelta(days=h)].mean() + .5) /
                              (s.loc[t - pd.Timedelta(days=h):t - pd.Timedelta(days=1)].mean() + .5)) for t in dates])


rng = np.random.default_rng(common.SEED); pool = df.loc["1988-01-15":"1991-11-15"].index; sig = []
groups = {"all signals": cs, "repression": cs[cs.type == "repression"], "concessions": cs[cs.type == "legal_concession"],
          "restrictions/coercion": cs[cs.type.isin(["legal_restriction", "economic_coercion"])]}
for g, gd in groups.items():
    for k, s in S.items():
        o = eff(s, gd.date); pl = np.array([eff(s, rng.choice(pool, len(gd), replace=False)) for _ in range(999)])
        p = (1 + np.sum(np.abs(pl - pl.mean()) >= abs(o - pl.mean()))) / 1000
        sig.append(dict(signals=g, n=len(gd), series=k, log_after_before=round(o, 3), ratio=round(np.exp(o), 2), placebo_mean=round(pl.mean(), 3), p_two_sided=round(p, 3)))
sig = pd.DataFrame(sig); print(sig.to_string(index=False))
common.save(sig, "appendix", "RESULTS_centre_signals")

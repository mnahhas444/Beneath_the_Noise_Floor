# ==============================================================================
# s2_04_sovereignty_declarations.py
# Stage 2: (1) Do sovereignty declarations self-excite beyond a smooth trend? Discrete-time Hawkes model vs a
# trend-only Poisson model, with the audits (more flexible trend; declarations within 3 days collapsed into one;
# union republics only; sub-republic units only; before the August coup). (2) The declaration sequence relative
# to each republic's new legislature and to Russia's declaration (12 June 1990).
#
# Michael Nahhas, 2026-10-10; waiting-for-Russia selection revised 2026-10-12. Run: python s2_04_sovereignty_declarations.py
# ==============================================================================

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln
from scipy.stats import chi2

import analysis_functions as af
import common

sv = common.load_hand("sovereignty_declarations"); sv["date"] = pd.to_datetime(sv["date"])
el = common.load_hand("republic_elections_1990")
rows = []


def hawkes_vs_trend(dates, label, df=4, end=None):
    end = end or dates.max()
    y = pd.Series(1, index=pd.DatetimeIndex(dates)).groupby(level=0).sum().reindex(pd.date_range("1988-11-01", end), fill_value=0).to_numpy(float)
    B = af.spline_basis(len(y), df)
    nll = lambda p: -(y * np.log(af.softplus(B @ p) + 1e-9) - af.softplus(B @ p) - gammaln(y + 1)).sum()
    r0 = min((minimize(nll, np.random.default_rng(s).normal(-3, .5, df), method="L-BFGS-B") for s in range(8)), key=lambda r: r.fun)
    for beta in [0.5, 0.8, 0.9, 0.97]:
        f = af.hawkes_fit(y, df=df, beta_fixed=beta, n_starts=8, rng=np.random.default_rng(0))
        L = max(2 * (r0.fun - f["nll"]), 0)
        rows.append(dict(sample=label, declarations=len(dates), trend_df=df, decay=beta, branching=round(float(f["n"][0]), 3),
                         LR=round(L, 2), p=round(chi2.sf(L, 1), 4)))
    print(pd.DataFrame(rows[-4:]).to_string(index=False))


D = sv.date
hawkes_vs_trend(D, "All declarations")
for df in (6, 8):
    hawkes_vs_trend(D, "All declarations, more flexible trend", df=df)
s = D.sort_values().reset_index(drop=True); keep = [s.iloc[0]]
for x in s.iloc[1:]:
    if (x - keep[-1]).days > 3:
        keep.append(x)
hawkes_vs_trend(pd.Series(keep), "Declarations within 3 days collapsed into one")
hawkes_vs_trend(sv[sv.level == "SSR"].date, "Union republics (SSRs) only")
hawkes_vs_trend(sv[sv.level != "SSR"].date, "Sub-republic units only")
hawkes_vs_trend(D[D <= "1991-08-18"], "Before the August coup", end=pd.Timestamp("1991-08-18"))
common.save(pd.DataFrame(rows), "stage2", "RESULTS_declaration_self_excitation")

# Declaration sequence: seating of the new legislature -> declaration; position relative to Russia
ssr = sv[sv.level == "SSR"].sort_values("date")
name = {"Estonia": "Estonian", "Latvia": "Latvian", "Lithuania": "Lithuanian", "Georgia": "Georgian", "Armenia": "Armenian",
        "Azerbaijan": "Azerbaijan", "Ukraine": "Ukrainian", "Belarus": "Byelorussian", "Moldova": "Moldavian", "Russia": "Russian",
        "Kazakhstan": "Kazakh", "Uzbekistan": "Uzbek", "Kyrgyzstan": "Kirghiz", "Tajikistan": "Tajik", "Turkmenistan": "Turkmen"}
RUS = pd.Timestamp("1990-06-12")
seq = []
for _, e in el.iterrows():
    k = name.get(e.republic, e.republic); m = ssr[ssr.entity.str.contains(k, case=False)]
    if len(m):
        seat = pd.to_datetime(e.anchor_seating, errors="coerce"); dec = m.date.iloc[0]
        seq.append(dict(republic=e.republic, movement_won=e.movement_won, seating=seat.date() if pd.notna(seat) else None,
                        declaration=dec.date(), days_seat_to_declaration=(dec - seat).days if pd.notna(seat) else None,
                        days_after_russia=(dec - RUS).days))
seq = pd.DataFrame(seq).sort_values("declaration")
print(seq.to_string(index=False))
common.save(seq, "stage2", "RESULTS_declaration_sequence")

# Republics whose new legislature sat before Russia declared and that had not declared before it sat: chance that none
# of them declares before Russia. (The set is chosen on seating and on not having declared before seating, not on the
# outcome; the Baltic republics, Georgia and Azerbaijan had declared before their new legislatures sat.)
seated = pd.to_datetime(seq.seating)
w = seq[seq.seating.notna() & (seated < RUS) & (pd.to_datetime(seq.declaration) > seated) & ~seq.republic.str.startswith("Russia")].copy()
print("republics in the waiting-for-Russia check:", list(w.republic), "| declared before Russia:", int((pd.to_datetime(w.declaration) < RUS).sum()))
pre = (RUS - pd.to_datetime(w.seating)).dt.days.to_numpy(); lag = w.days_seat_to_declaration.to_numpy(float)
rng = np.random.default_rng(common.SEED)
p_shuffle = np.mean([np.all(rng.permutation(lag) > pre) for _ in range(200000)])
p_exp = float(np.exp(-pre.sum() / lag.mean()))
out = pd.DataFrame([dict(republics=len(w), names="; ".join(w.republic), p_lags_shuffled=round(p_shuffle, 3),
                         p_constant_hazard=round(p_exp, 4), sd_days_from_seating=round(lag.std(ddof=1), 1),
                         sd_days_from_russia=round(w.days_after_russia.std(ddof=1), 1))])
print(out.T)
common.save(out, "stage2", "RESULTS_waiting_for_russia")

# ==============================================================================
# common.py
# Shared paths, data loaders, neighbor definitions and panel-model helpers for every analysis script.
#
# Michael Nahhas, 2026-10-10; updated 2026-10-12 (week of 1 Jan 1987 kept; all 15 republics in the simulation fit);
# 2026-10-14 (speed: one math-library thread per process, all cores in worker pools, vectorized panel construction and
# simulation with identical results; checkpointed task runner and robustness helpers for s2_07, b_03, b_04)
#
# Folder layout this file assumes (relative to the Writing_Sample folder):
#   Data/Data_Sources/                                raw source files (see README_REPLICATION.md there)
#   USSR_Analysis/Replication_Package/build/output/     built data (run the three build scripts first)
#   USSR_Analysis/Replication_Package/build/hand_coded/ hand-coded dates (declarations, elections, centre signals)
#   USSR_Analysis/Replication_Package/analysis/         this folder
#   USSR_Analysis/Replication_Package/output/           results (stage1, stage2, bridge, appendix, logs)
# ==============================================================================

import os

# One math-library thread per process, set before numpy is imported. The simulation scripts run several worker
# processes; with multithreaded BLAS/MKL on top, the processes fight over the same cores and run several times slower.
# Spawned workers inherit these settings.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import gc
import hashlib
import multiprocessing
import time
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

HERE = Path(__file__).resolve().parent            # Replication_Package/analysis
PKG = HERE.parent                                  # Replication_Package
BUILD = PKG / "build"
BUILT = BUILD / "output"
HAND = BUILD / "hand_coded"
OUT = PKG / "output"
SEED = 20261005

for sub in ("stage1", "stage2", "bridge", "appendix"):
    (OUT / sub).mkdir(parents=True, exist_ok=True)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


## 1. Loaders ##

# Stage 1 bloc channel (from 25 Oct 2026): new protest and exit episodes in the six Warsaw Pact states, Francisco's
# European Protest and Coercion Data (each ongoing event counted once, on its first day). Replaces the SWB bloc-relations
# series (swb_bloc_all_n), which is still in the daily panel. CONTROL_COL: the same count for the three Western controls.
BLOC_COL = "fr_bloc_n"
CONTROL_COL = "fr_controls_n"


def francisco_daily(countries, index, fr=None, kinds=("protest", "exit")):
    """Daily count of new Francisco episodes (episode_start == 1) of the given kinds, summed over countries, on a daily
    index. Days outside Francisco's coverage (1980-1995) are missing. Same rule as unit_ews.fr_daily(collapsed=True)."""
    fr = load_francisco() if fr is None else fr
    e = fr[fr.country.isin(countries) & fr.kind.isin(kinds) & (fr.episode_start == 1)]
    y = e.groupby("date").size().reindex(index, fill_value=0).astype(float)
    y[(index < "1980-01-01") | (index > "1995-12-31")] = np.nan
    return y


def load_daily():
    """USSR daily panel, 1979-1991 (build_ussr_daily.py), with the Francisco bloc and control columns added."""
    path = BUILT / "USSR_daily_1979_1991.csv"
    print(f"data: {path.name} sha256 {sha(path)[:12]}")
    df = pd.read_csv(path, index_col="date", parse_dates=True)
    fpath = BUILT / "francisco_events.csv"
    print(f"data: {fpath.name} sha256 {sha(fpath)[:12]}")
    fr = load_francisco()
    add = pd.DataFrame({BLOC_COL: francisco_daily(BLOC, df.index, fr).to_numpy(),
                        CONTROL_COL: francisco_daily(CONTROLS, df.index, fr).to_numpy()}, index=df.index)
    return pd.concat([df, add], axis=1)


def load_protest():
    """Beissinger demonstrations, one row per event, 1987-1991 (build_beissinger_events.py)."""
    return pd.read_csv(BUILT / "beissinger_protest_events.csv", parse_dates=["STARTDATE"])


def load_violent():
    """Beissinger mass violent events, one row per event, 1987-1991."""
    return pd.read_csv(BUILT / "beissinger_violent_events.csv", parse_dates=["STARTDATE"])


def load_francisco():
    """Francisco protest and coercion events (build_francisco.py)."""
    return pd.read_csv(BUILT / "francisco_events.csv", parse_dates=["date"], keep_default_na=False,
                       na_values={"date": [""]})


def load_hand(name):
    return pd.read_csv(HAND / f"{name}.csv")


## 2. Republics and neighbors ##

REPS = ["Estonia", "Latvia", "Lithuania", "Belorussia", "Ukraine", "Moldavia", "RSFSR", "Georgia", "Armenia",
        "Azerbaidzhan", "Kazakhstan", "Uzbekistan", "Kirgizia", "Tadzhikistan", "Turkmenia"]

# Regional groups (the primary neighbor definition)
REG = {"Estonia": "Baltic", "Latvia": "Baltic", "Lithuania": "Baltic", "Georgia": "Caucasus", "Armenia": "Caucasus",
       "Azerbaidzhan": "Caucasus", "Ukraine": "West", "Belorussia": "West", "Moldavia": "West", "RSFSR": "Russia",
       "Kazakhstan": "CAsia", "Uzbekistan": "CAsia", "Kirgizia": "CAsia", "Tadzhikistan": "CAsia", "Turkmenia": "CAsia"}
REGNB = {r: [x for x in REPS if REG[x] == REG[r] and x != r] for r in REPS}

# Shared land borders (robustness)
ADJ = {"Estonia": ["Latvia", "RSFSR"], "Latvia": ["Estonia", "Lithuania", "Belorussia", "RSFSR"],
       "Lithuania": ["Latvia", "Belorussia", "RSFSR"], "Belorussia": ["Lithuania", "Latvia", "RSFSR", "Ukraine"],
       "Ukraine": ["Belorussia", "RSFSR", "Moldavia"], "Moldavia": ["Ukraine"],
       "RSFSR": ["Estonia", "Latvia", "Lithuania", "Belorussia", "Ukraine", "Georgia", "Azerbaidzhan", "Kazakhstan"],
       "Georgia": ["RSFSR", "Armenia", "Azerbaidzhan"], "Armenia": ["Georgia", "Azerbaidzhan"],
       "Azerbaidzhan": ["RSFSR", "Georgia", "Armenia"], "Kazakhstan": ["RSFSR", "Uzbekistan", "Kirgizia", "Turkmenia"],
       "Uzbekistan": ["Kazakhstan", "Kirgizia", "Tadzhikistan", "Turkmenia"],
       "Kirgizia": ["Kazakhstan", "Uzbekistan", "Tadzhikistan"], "Tadzhikistan": ["Uzbekistan", "Kirgizia"],
       "Turkmenia": ["Kazakhstan", "Uzbekistan"]}
ADJ_NR = {r: [x for x in v if x != "RSFSR"] for r, v in ADJ.items()}   # borders, Russia not a sender

BLOC = ["GDR", "Poland", "Hungary", "Czechoslovakia", "Bulgaria", "Romania"]
CONTROLS = ["FRG", "Netherlands", "Austria"]


## 3. Weekly republic panels ##

def weekly(events, freq="W-MON", date_col="STARTDATE"):
    """Weekly counts by republic (columns REPS), weeks starting Monday, 29 Dec 1986 - 30 Dec 1991. The first week
    holds only 1-4 Jan 1987 (the data start on 1 Jan) and enters the models only as a lag."""
    x = events.copy()
    x["w"] = x[date_col].dt.to_period(freq.split("-")[0] if freq.startswith("W") else freq).dt.start_time
    idx = pd.date_range("1986-12-29", "1991-12-30", freq=freq)
    return x.groupby(["REPUBLIC", "w"]).size().unstack(0).reindex(idx).fillna(0).reindex(columns=REPS, fill_value=0)


def design(C, NB, lags=(1,), reps=REPS, lead=True, shift=None, keep_isolated=False):
    """Long panel for the spillover model: own lags 1-2, neighbors' lagged protest (and next week's, as a
    falsification lead). shift = {republic: weeks} circularly shifts the sender series (permutation tests).
    Republics without neighbors are left out unless keep_isolated (then their neighbor terms are 0).
    Rows: republics in `reps` order, weeks i = 4 ... T-2. (Vectorized 14 Oct 2026; same rows and values as the
    original loop.)"""
    T = len(C)
    Cv = C.to_numpy(float)
    S = Cv if shift is None else np.column_stack([np.roll(Cv[:, j], shift[c]) for j, c in enumerate(C.columns)])
    col = {c: j for j, c in enumerate(C.columns)}
    i = np.arange(4, T - 1)
    wstr = np.array([str(x) for x in C.index[i]], dtype=object)
    parts = []
    for r in reps:
        nb = [x for x in NB[r] if x in reps]
        if not nb and not keep_isolated:
            continue
        y = Cv[:, col[r]]
        d = {"rep": np.full(len(i), r, dtype=object), "w": wstr, "y": y[i], "own1": np.log1p(y[i - 1]), "own2": np.log1p(y[i - 2])}
        nbsum = S[:, [col[x] for x in nb]].sum(axis=1) if nb else np.zeros(T)
        for L in lags:
            d[f"nb{L}"] = np.log1p(nbsum[i - L])
        if lead:
            d["nblead"] = np.log1p(nbsum[i + 1])
        parts.append(pd.DataFrame(d))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def fit(d, terms, family="poisson", cluster=True):
    """y ~ own1 + own2 + terms + republic FE + week FE. family = 'poisson' or an NB dispersion alpha."""
    gc.collect()        # fitted models hold large arrays in reference cycles; collect them before the next fit
    fam = sm.families.Poisson() if family == "poisson" else sm.families.NegativeBinomial(alpha=family)
    m = smf.glm(f"y ~ own1+own2+{terms}+C(rep)+C(w)", data=d, family=fam)
    return m.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d.rep)[0]}) if cluster else m.fit()


def nb_alpha(d, terms="nb1"):
    """NB2 dispersion by maximum likelihood, with the same fixed effects."""
    X = pd.get_dummies(d[["rep", "w"]], drop_first=True).astype(float)
    for t in ["own1", "own2"] + terms.split("+"):
        X[t] = d[t]
    m = sm.NegativeBinomial(d.y, sm.add_constant(X)).fit(method="lbfgs", maxiter=3000, disp=0)
    return float(m.params["alpha"])


# Vectorized version of design() + fit() for simulations (regional neighbors, lag 1, no lead)
NBM = np.zeros((len(REPS), len(REPS)))
for _i, _r in enumerate(REPS):
    for _x in REGNB[_r]:
        NBM[_i, REPS.index(_x)] = 1


def spillover_test_fast(Y, alpha):
    """Y: weeks x republics array. Returns (b, z) for neighbors' lagged protest; identical to fit(design(...))."""
    gc.collect()        # as in fit(): free earlier fits before building the next design
    T, R = Y.shape
    t = np.arange(4, T - 1)
    yv = Y[t].T.ravel(); o1 = np.log1p(Y[t - 1]).T.ravel(); o2 = np.log1p(Y[t - 2]).T.ravel()
    n1 = np.log1p(Y[t - 1] @ NBM.T).T.ravel()
    rep = np.repeat(np.arange(R), len(t)); wk = np.tile(np.arange(len(t)), R)
    keep = NBM.sum(axis=1)[rep] > 0
    Xr = np.zeros((len(yv), R - 1)); Xr[np.arange(len(yv))[rep > 0], rep[rep > 0] - 1] = 1
    Xr = Xr[:, [j for j in range(R - 1) if NBM.sum(axis=1)[j + 1] > 0]]
    Xw = np.zeros((len(yv), len(t) - 1)); Xw[np.arange(len(yv))[wk > 0], wk[wk > 0] - 1] = 1
    X = np.column_stack([np.ones(keep.sum()), o1[keep], o2[keep], n1[keep], Xr[keep], Xw[keep]])
    m = sm.GLM(yv[keep], X, family=sm.families.NegativeBinomial(alpha=alpha)).fit(
        cov_type="cluster", cov_kwds={"groups": rep[keep]})
    return m.params[3], m.params[3] / m.bse[3]


# Simulated republic histories from the fitted spillover model (falsification calibration in s2_01; bridge in b_01)
NBIDX = [[REPS.index(x) for x in REGNB[r]] for r in REPS]


def fit_fixed_c(panel, c, alpha):
    """Intercept, republic effects, week effects and own-lag coefficients of the regional spillover model with the
    neighbor coefficient held at c. All 15 republics are fitted (the RSFSR, which has no regional neighbors, with a
    neighbor term of 0), so every republic is simulated at its own level."""
    D = design(panel, REGNB, lead=False, keep_isolated=True)          # (not named C: patsy's C() must stay visible)
    m = smf.glm("y ~ own1+own2+C(rep)+C(w)", data=D, family=sm.families.NegativeBinomial(alpha=alpha), offset=c * D.nb1).fit()
    pr = m.params
    rfe = np.array([pr.get(f"C(rep)[T.{r}]", 0.0) for r in REPS])          # baseline republic: effect 0
    weeks = set(D.w)                                                          # first model week is the baseline
    wfe = pd.Series([pr.get(f"C(w)[T.{w}]", 0.0) if str(w) in weeks else np.nan for w in panel.index]).ffill().to_numpy()
    return pr.Intercept, rfe, wfe, pr.own1, pr.own2


ISOLATED = [i for i, r in enumerate(REPS) if not REGNB[r]]          # the RSFSR: no regional neighbors


def simulate_panel(rng, panel, c, par, alpha):
    """One weekly history (weeks x republics) from the fitted model; the first 4 weeks are the observed ones.
    Republics with no regional neighbors (the RSFSR) neither send nor receive spillover in this model, so they keep
    their observed series in every history: the common own-lag slopes fit the RSFSR poorly (simulated, it overshoots
    its real volume by about 60% with three times the spread), and the RSFSR is a third of all protest."""
    b0, rfe, wfe, b1, b2 = par; n = 1 / alpha; T = len(panel)
    obs = panel.to_numpy(float)
    Y = np.zeros((T, len(REPS))); Y[:4] = obs[:4]
    for t in range(4, T):
        nb = Y[t - 1] @ NBM.T                                  # neighbors' summed counts (exact: integer counts)
        mu = np.minimum(np.exp(b0 + rfe + wfe[t] + b1 * np.log1p(Y[t - 1]) + b2 * np.log1p(Y[t - 2]) + c * np.log1p(nb)), 500)
        Y[t] = rng.negative_binomial(n, n / (n + mu))
        Y[t, ISOLATED] = obs[t, ISOLATED]
    return Y


def save(df, sub, name):
    path = OUT / sub / f"{name}.csv"
    df.to_csv(path, index=False, lineterminator="\n")
    print(f"saved {path.relative_to(PKG)}")


def n_workers():
    """Worker processes: all cores but one (at least 2). Override with the environment variable USSR_WORKERS."""
    return int(os.environ.get("USSR_WORKERS", max(2, (os.cpu_count() or 2) - 1)))


def pool(n=None, **kw):
    """Worker pool for the simulation scripts. Uses 'spawn' (Windows' only start method) on every platform so the
    package behaves the same on Windows, macOS and Linux; worker code must therefore sit under `if __name__ == "__main__"`.
    Every task carries its own seed, so results do not depend on the number of workers."""
    return multiprocessing.get_context("spawn").Pool(n or n_workers(), **kw)


## 4. Robustness helpers (s2_07, b_03, b_04) ##

def _append(rows, out_csv):
    """Append result rows to out_csv, lined up with the columns already in the file."""
    d = pd.DataFrame(rows)
    if out_csv.exists() and out_csv.stat().st_size > 0:
        d = d.reindex(columns=pd.read_csv(out_csv, nrows=0).columns)
        d.to_csv(out_csv, mode="a", header=False, index=False, lineterminator="\n")
    else:
        d.to_csv(out_csv, index=False, lineterminator="\n")


def checkpoint(out_csv, fingerprint):
    """Resume guard: keep out_csv only if it was written for the same inputs and settings (`fingerprint`, a string
    such as the input data's checksum plus the run settings); otherwise remove it so the run starts fresh."""
    out_csv = Path(out_csv); fp = out_csv.with_suffix(".fingerprint.txt")
    if out_csv.exists() and (not fp.exists() or fp.read_text() != fingerprint):
        print(f"{out_csv.name}: written for other inputs or settings; starting fresh", flush=True)
        out_csv.unlink()
    fp.write_text(fingerprint)


def run_tasks(fn, tasks, out_csv, key="seed", timeout=900, log_every=50, maxtasksperchild=50, retries=1, fingerprint=None):
    """Run fn(task) for each task (a dict holding `key`) in a worker pool and append each result row (a dict) to
    out_csv as it arrives. On restart, tasks whose key is already in out_csv are skipped (resume). If no task finishes
    for `timeout` seconds, the pool is stopped, the unfinished tasks are logged and retried (`retries` times), and any
    that fail again are logged as failed with their key; a failed task never hangs the run. At the end the file is
    rewritten sorted by key, so its content does not depend on completion order. With `fingerprint`, results saved for
    other inputs or settings are discarded first (see checkpoint). Returns the full results table."""
    out_csv = Path(out_csv)
    if fingerprint is not None:
        checkpoint(out_csv, fingerprint)
    done = set(pd.read_csv(out_csv)[key]) if out_csv.exists() and out_csv.stat().st_size > 0 else set()
    todo = [t for t in tasks if t[key] not in done]
    print(f"{len(tasks)} tasks, {len(done)} already done, {len(todo)} to run, {n_workers()} workers", flush=True)
    t0, n_done, failed = time.time(), 0, []
    for attempt in range(retries + 1):
        if not todo:
            break
        stalled, buf = [], []
        p = pool(maxtasksperchild=maxtasksperchild)
        try:
            pending = {i: (t, p.apply_async(fn, (t,))) for i, t in enumerate(todo)}
            last = time.time()
            while pending:
                ready = [i for i, (_, r) in pending.items() if r.ready()]
                for i in ready:
                    t, r = pending.pop(i)
                    try:
                        buf.append(r.get())
                    except Exception as e:                                   # noqa: BLE001 (log and retry)
                        print(f"task {key}={t[key]} raised {type(e).__name__}: {e}", flush=True)
                        stalled.append(t)
                    n_done += 1
                    if n_done % log_every == 0:
                        print(f"  {n_done}/{len(tasks) - len(done)} done ({(time.time() - t0) / 60:.1f} min)", flush=True)
                if len(buf) >= log_every or (buf and not pending):
                    _append(buf, out_csv); buf = []
                if ready:
                    last = time.time()
                elif time.time() - last > timeout:
                    stalled += [t for t, _ in pending.values()]
                    print(f"no task finished for {timeout} s; stopping the pool with {len(pending)} unfinished: "
                          f"{key} = {[t[key] for t, _ in pending.values()][:20]}", flush=True)
                    break
                else:
                    time.sleep(0.2)
        finally:
            if buf:
                _append(buf, out_csv)
            p.terminate(); p.join()
        todo = stalled
        if todo and attempt < retries:
            print(f"retrying {len(todo)} task(s)", flush=True)
    failed = todo
    if failed:
        print(f"FAILED after retry: {key} = {[t[key] for t in failed]}", flush=True)
    d = pd.read_csv(out_csv).drop_duplicates(subset=[key]).sort_values(key).reset_index(drop=True)
    d.to_csv(out_csv, index=False, lineterminator="\n")
    print(f"finished in {(time.time() - t0) / 60:.1f} min; {len(d)} results in {out_csv.name}", flush=True)
    return d


def neighbor_matrix(groups):
    """15 x 15 0/1 matrix: republics in the same group are neighbors (groups: lists of republic names)."""
    M = np.zeros((len(REPS), len(REPS)))
    for g in groups:
        for a in g:
            for b in g:
                if a != b:
                    M[REPS.index(a), REPS.index(b)] = 1
    return M


def spillover_test_matrix(Y, alpha, M):
    """spillover_test_fast() for any neighbor matrix M (weeks x republics counts Y): NB GLM of y on own lags 1-2,
    neighbors' lagged protest, republic and week fixed effects, standard errors clustered by republic; republics
    without neighbors are left out. With M = NBM it equals spillover_test_fast(). Returns (b, z)."""
    gc.collect()
    T, R = Y.shape
    t = np.arange(4, T - 1)
    yv = Y[t].T.ravel(); o1 = np.log1p(Y[t - 1]).T.ravel(); o2 = np.log1p(Y[t - 2]).T.ravel()
    n1 = np.log1p(Y[t - 1] @ M.T).T.ravel()
    rep = np.repeat(np.arange(R), len(t)); wk = np.tile(np.arange(len(t)), R)
    keep = M.sum(axis=1)[rep] > 0
    Xr = np.zeros((len(yv), R - 1)); Xr[np.arange(len(yv))[rep > 0], rep[rep > 0] - 1] = 1
    Xr = Xr[:, [j for j in range(R - 1) if M.sum(axis=1)[j + 1] > 0]]
    Xw = np.zeros((len(yv), len(t) - 1)); Xw[np.arange(len(yv))[wk > 0], wk[wk > 0] - 1] = 1
    X = np.column_stack([np.ones(keep.sum()), o1[keep], o2[keep], n1[keep], Xr[keep], Xw[keep]])
    m = sm.GLM(yv[keep], X, family=sm.families.NegativeBinomial(alpha=alpha)).fit(
        cov_type="cluster", cov_kwds={"groups": rep[keep]})
    return m.params[3], m.params[3] / m.bse[3]

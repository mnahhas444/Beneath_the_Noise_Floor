# ==============================================================================
# analysis_functions.py
# Functions for the Stage 1 aggregate tests (H1 synchrony, H2 self-excitation, H3 bloc slowing) and their
# robustness checks. The residual, rolling-correlation,
# slope and surrogate functions are the same ones used in the calibration and power
# simulations, so the p <= 0.02 threshold applies to exactly this implementation.
#
# Michael Nahhas, 2026-10-05; updated 2026-10-10 and 2026-10-12 (surrogate offsets kept apart)
# ==============================================================================

import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")          # one math-library thread per process (see common.py); before numpy

import warnings
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize
from scipy.special import expit, gammaln
from scipy.stats import kendalltau
from patsy import dmatrix

warnings.filterwarnings("ignore", message="All-NaN slice encountered")


## 1. Residuals ##

def resid(y, exposure, bw=60, cap=3.0):
    """Residual around a smoothed rate. For SWB channels the exposure is SWB daily output
    (scaled to mean 1); for Beissinger it is 1, which gives a Pearson residual around a
    smoothed mean. Smoothing is a Gaussian kernel with sigma = bw days. Missing days stay missing."""
    m = np.isfinite(y) & (exposure > 0)
    rate = np.where(m, y / np.where(m, exposure, 1.0), 0.0)
    a = gaussian_filter1d(rate, bw, mode="nearest")
    w = gaussian_filter1d(m.astype(float), bw, mode="nearest")
    expected = a / np.maximum(w, 1e-9) * exposure + 1e-9
    r = (y - expected) / np.sqrt(expected)
    r[~m] = np.nan
    return np.clip(r, -cap, cap)


## 2. Rolling statistics ##

def roll_corr(X, Y, win=180, min_valid=0.6):
    """Rolling Pearson correlation over windows of `win` days (rows = series). Windows with fewer
    than min_valid * win days valid in both series are missing."""
    m = np.isfinite(X) & np.isfinite(Y)
    x, y, mf = np.where(m, X, 0.0), np.where(m, Y, 0.0), m.astype(float)
    c = lambda a: np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(a, 1)], 1)
    w = lambda C: C[:, win:] - C[:, :-win]
    n, sx, sy = w(c(mf)), w(c(x)), w(c(y))
    sxx, syy, sxy = w(c(x * x)), w(c(y * y)), w(c(x * y))
    cov = sxy - sx * sy / np.maximum(n, 1)
    vx = sxx - sx ** 2 / np.maximum(n, 1)
    vy = syy - sy ** 2 / np.maximum(n, 1)
    r = cov / np.sqrt(np.maximum(vx * vy, 1e-12))
    r[n < min_valid * win] = np.nan
    return r


def slope(Rc):
    """OLS slope of each row on time (window index), using non-missing windows only."""
    t = np.arange(Rc.shape[1], dtype=float)[None, :]
    m = np.isfinite(Rc)
    n = m.sum(1)
    tm = np.where(m, t, 0.0).sum(1) / np.maximum(n, 1)
    rm = np.where(m, Rc, 0.0).sum(1) / np.maximum(n, 1)
    num = np.where(m, (t - tm[:, None]) * (Rc - rm[:, None]), 0.0).sum(1)
    den = np.where(m, (t - tm[:, None]) ** 2, 0.0).sum(1)
    return num / np.maximum(den, 1e-12)


def lead(r, l):
    """Value at t + l aligned to t (1-D or 2-D)."""
    if l == 0:
        return r
    pad = np.full(r.shape[:-1] + (l,), np.nan)
    return np.concatenate([r[..., l:], pad], -1)


def shift_in(r, span, offsets):
    """Circularly shift the series within its own span, once per offset (small-shift surrogates)."""
    i = np.where(span)[0]
    seg = r[i]
    out = np.full((len(offsets), len(r)), np.nan)
    for j, o in enumerate(offsets):
        out[j, i] = np.roll(seg, o)
    return out


## 3. H1: synchrony ##

def pair_corr(xa, xb, win, lag_search):
    """Rolling correlation for one pair. With lag_search, Beissinger day t is correlated with
    SWB day t+l for l = 0-3 and the maximum is taken in each window."""
    if xa.ndim == 1:
        xa, xb = xa[None], xb[None]
    if lag_search:
        with np.errstate(all="ignore"):
            return np.nanmax(np.stack([roll_corr(xa, lead(xb, l), win) for l in range(4)]), 0)
    return roll_corr(xa, xb, win)


def skipped_share(rc, start, end):
    """Share of windows skipped among windows lying inside [start, end) (window index positions)."""
    seg = rc[start:end]
    return float(np.mean(~np.isfinite(seg))) if len(seg) else 1.0


def surrogate_offsets(rng, keys, n, lo=30, hi=90):
    """Circular-shift offsets for each channel, n draws: each offset is +-lo..hi days, and within a draw any two
    channels are at least lo days apart. (Independent draws let about 1 surrogate in 18 leave two channels within
    3 days of each other, i.e. effectively unshifted, which made the null too generous.)"""
    O = {k: np.empty(n, int) for k in keys}
    for j in range(n):
        drawn = []
        for k in keys:
            while True:
                o = int(rng.choice([-1, 1]) * rng.integers(lo, hi + 1))
                if all(abs(o - x) >= lo for x in drawn):
                    break
            drawn.append(o)
            O[k][j] = o
    return O


def synchrony_test(R, spans, pairs, win=180, n_sur=199, shift=(30, 90), rng=None, max_skip=0.2):
    """R: dict channel -> residual series (common daily index). spans: dict channel -> boolean span.
    pairs: list of (a, b, lag_search). Returns observed statistic, p, per-pair detail, surrogate stats."""
    rng = rng or np.random.default_rng()
    detail, keep = [], []
    for a, b, lag in pairs:
        rc = pair_corr(R[a], R[b], win, lag)[0]
        both = spans[a] & spans[b]
        i = np.where(both)[0]
        lo, hi = i[0], max(i[-1] - win + 2, i[0])          # windows that start and end inside the overlap
        skip = skipped_share(rc, lo, hi)
        s = slope(rc[None])[0]
        detail.append(dict(pair=f"{a}-{b}", lag_search=lag, slope=s, windows=hi - lo,
                           skipped_share=round(skip, 3), dropped=skip > max_skip))
        if skip <= max_skip:
            keep.append((a, b, lag))
    if not keep:
        return dict(statistic=np.nan, p=np.nan, detail=pd.DataFrame(detail), surrogates=None)

    observed = np.mean([d["slope"] for d in detail if not d["dropped"]])
    O = surrogate_offsets(rng, list(R), n_sur, shift[0], shift[1])
    S = {k: shift_in(R[k], spans[k], O[k]) for k in R}
    sur = np.mean([slope(pair_corr(S[a], S[b], win, lag)) for a, b, lag in keep], 0)
    sur = sur[np.isfinite(sur)]
    p = (1 + np.sum(sur >= observed)) / (1 + len(sur))
    return dict(statistic=observed, p=p, n_valid_surrogates=len(sur),
                detail=pd.DataFrame(detail), surrogates=sur)


## 4. H3: bloc slowing ##

def roll_ac1(r, win=180, min_valid=0.6):
    """Rolling lag-1 autocorrelation (1-D or 2-D, rows = series). Uses calendar-day pairs (t-1, t)
    where both days are valid; a window needs min_valid * win valid days."""
    r2 = r[None] if r.ndim == 1 else r
    x0, x1 = r2[:, :-1], r2[:, 1:]
    rc = roll_corr(x0, x1, win - 1, min_valid=0.0)            # pairs inside each window
    valid = np.isfinite(r2).astype(float)
    cs = np.concatenate([np.zeros((r2.shape[0], 1)), np.cumsum(valid, 1)], 1)
    n_days = cs[:, win:] - cs[:, :-win]                        # valid days per window
    rc[n_days < min_valid * win] = np.nan
    return rc[0] if r.ndim == 1 else rc


def ar1_fit(r):
    """AR(1) coefficient and stationary SD fitted to the whole window (valid lag-1 pairs)."""
    x0, x1 = r[:-1], r[1:]
    m = np.isfinite(x0) & np.isfinite(x1)
    phi = np.corrcoef(x0[m], x1[m])[0, 1]
    sd = np.nanstd(r)
    return float(phi), float(sd)


def bloc_slowing_test(r, win=180, n_sur=199, rng=None, cap=3.0):
    """Slope of the rolling AC1 of residual series r. Null: AR(1) surrogates with a constant
    coefficient and variance fitted to the whole window, given r's missing-day pattern and cap."""
    rng = rng or np.random.default_rng()
    ac = roll_ac1(r, win)
    observed = slope(ac[None])[0]
    phi, sd = ar1_fit(r)
    mean = np.nanmean(r)
    miss = ~np.isfinite(r)
    e = rng.standard_normal((n_sur, len(r))) * sd * np.sqrt(1 - phi ** 2)
    z = np.empty((n_sur, len(r)))
    z[:, 0] = rng.standard_normal(n_sur) * sd
    for t in range(1, len(r)):
        z[:, t] = phi * z[:, t - 1] + e[:, t]
    z = np.clip(z + mean, -cap, cap)
    z[:, miss] = np.nan
    sur = slope(roll_ac1(z, win))
    sur = sur[np.isfinite(sur)]
    p = (1 + np.sum(sur >= observed)) / (1 + len(sur))
    return dict(statistic=observed, p=p, phi=phi, sd=sd, ac1=ac, surrogates=sur)


## 5. H2: mobilization criticality (discrete-time Hawkes) ##

def spline_basis(T, df):
    t = np.arange(T) / T
    return np.asarray(dmatrix(f"cr(t, df={df}) - 1", {"t": t}))


def excitation(y, beta):
    x = np.zeros_like(y, dtype=float)
    for t in range(1, len(y)):
        x[t] = beta * x[t - 1] + (1 - beta) * y[t - 1]
    return x


def softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0)


def hawkes_fit(y, df=10, seg=None, beta_fixed=None, n_starts=3, rng=None):
    """lambda_t = mu(t) + n[seg_t] * x_t, x_t = beta x_{t-1} + (1-beta) y_{t-1};
    mu(t) = softplus(spline, df). Decay chosen by likelihood from {0.5, 0.8, 0.93} unless fixed."""
    rng = rng or np.random.default_rng(0)
    T = len(y)
    B = spline_basis(T, df)
    seg = np.zeros(T, int) if seg is None else seg
    S = seg.max() + 1
    betas = [beta_fixed] if beta_fixed else [0.5, 0.8, 0.93]
    best = None
    for beta in betas:
        x = excitation(y, beta)

        def nll(p):
            mu = softplus(B @ p[:df]) + 1e-9
            n = 0.98 * expit(p[df:df + S])
            lam = mu + n[seg] * x
            return -(np.sum(y * np.log(lam) - lam - gammaln(y + 1)))

        for _ in range(n_starts):
            p0 = np.r_[np.log(np.expm1(max(y.mean(), .05))) + rng.normal(0, .3, df), rng.normal(-1, 1, S)]
            r = minimize(nll, p0, method="L-BFGS-B")
            if best is None or r.fun < best[0]:
                best = (r.fun, beta, r.x, r.success)
    f, beta, p, ok = best
    return dict(nll=f, beta=beta, n=0.98 * expit(p[df:df + S]), mu=softplus(B @ p[:df]), converged=bool(ok))


def hawkes_simulate(mu, n_path, beta, rng):
    T = len(mu)
    y = np.zeros(T)
    x = 0.0
    for t in range(T):
        if t > 0:
            x = beta * x + (1 - beta) * y[t - 1]
        y[t] = rng.poisson(mu[t] + n_path[t] * x)
    return y


def half_year_segments(dates):
    """Segment id 0-9 for calendar half-years, Jan 1987 - Dec 1991."""
    d = pd.DatetimeIndex(dates)
    return ((d.year - d.year.min()) * 2 + (d.month > 6)).values.astype(int)


def criticality_tau(y, seg, df, rng, fallback=True):
    """Fit the single-n model (chooses decay), then the segmented model with that decay; Kendall tau
    of segment n against segment order. Non-convergence: 10 restarts, then df 6 (flagged)."""
    note = ""
    f1 = hawkes_fit(y, df=df, rng=rng)
    f2 = hawkes_fit(y, df=df, seg=seg, beta_fixed=f1["beta"], n_starts=3, rng=rng)
    if fallback and not (f1["converged"] and f2["converged"]):
        f1 = hawkes_fit(y, df=df, n_starts=10, rng=rng)
        f2 = hawkes_fit(y, df=df, seg=seg, beta_fixed=f1["beta"], n_starts=10, rng=rng)
        note = "restarts"
        if not (f1["converged"] and f2["converged"]) and df != 6:
            f1 = hawkes_fit(y, df=6, n_starts=10, rng=rng)
            f2 = hawkes_fit(y, df=6, seg=seg, beta_fixed=f1["beta"], n_starts=10, rng=rng)
            note = "df6 fallback"
    tau = kendalltau(np.arange(seg.max() + 1), f2["n"])[0]
    return tau, f1, f2, note


def criticality_test(y, dates, df=10, n_boot=199, rng=None):
    """H2. Null: parametric bootstrap under a constant branching ratio (fitted background, decay and n),
    refitting the same pipeline on each replicate. One-sided."""
    rng = rng or np.random.default_rng()
    seg = half_year_segments(dates)
    tau, f1, f2, note = criticality_tau(y, seg, df, rng)
    n_const = np.full(len(y), f1["n"][0])
    boot = np.empty(n_boot)
    for b in range(n_boot):
        yb = hawkes_simulate(f1["mu"], n_const, f1["beta"], rng)
        boot[b] = criticality_tau(yb, seg, df, rng, fallback=False)[0]
    boot = boot[np.isfinite(boot)]
    p = (1 + np.sum(boot >= tau)) / (1 + len(boot))
    return dict(statistic=tau, p=p, n_overall=f1["n"][0], beta=f1["beta"], n_segments=f2["n"],
                note=note, bootstrap=boot)


## 6. Holm correction (H2, H3) ##

def holm(p2, p3, alpha=0.05):
    ps = sorted([("H2", p2), ("H3", p3)], key=lambda x: x[1])
    out = {}
    first_ok = ps[0][1] <= alpha / 2
    out[ps[0][0]] = first_ok
    out[ps[1][0]] = first_ok and ps[1][1] <= alpha
    return out


## 7. Robustness: legal contention (rate ratio, month-block bootstrap) ##

def legal_contention(y, volume, dates, B=999, rng=None):
    """Rate ratio of legal events, 1990-91 vs 1985-89, with SWB output as exposure (equal to the
    negative binomial MLE of a period indicator with an exposure offset). One-sided p from a
    month-block bootstrap under the null: months pooled and resampled to each period."""
    rng = rng or np.random.default_rng()
    d = pd.DatetimeIndex(dates)
    obs = np.isfinite(y) & (volume > 0)
    v = np.where(obs, volume / volume[obs].mean(), 0.0)
    post = d >= "1990-01-01"
    rate = lambda m: y[m].sum() / v[m].sum()
    observed = rate(obs & post) / rate(obs & ~post)
    month = d.year * 12 + d.month
    tot = {}
    for m in np.unique(month):
        i = obs & (month == m)
        if i.any():
            tot[m] = (y[i].sum(), v[i].sum(), bool(post[i][0]))
    keys = list(tot)
    yy = np.array([tot[k][0] for k in keys]); vv = np.array([tot[k][1] for k in keys])
    n_pre = sum(not tot[k][2] for k in keys); n_post = len(keys) - n_pre
    bs = np.empty(B)
    for b in range(B):
        a = rng.integers(0, len(keys), n_pre); c = rng.integers(0, len(keys), n_post)
        bs[b] = (yy[c].sum() / vv[c].sum()) / (yy[a].sum() / vv[a].sum())
    p = (1 + np.sum(bs >= observed)) / (1 + B)
    return dict(rate_ratio=observed, p=p, months_pre=n_pre, months_post=n_post, bootstrap=bs)


## 8. Robustness: hard-event share check ##

def _logit_irls(X, k, n, iters=50):
    """Binomial logistic regression by IRLS; returns coefficients, covariance and Pearson dispersion."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        eta = X @ b
        p = expit(eta)
        w = n * p * (1 - p) + 1e-12
        z = eta + (k - n * p) / w
        b_new = np.linalg.solve(X.T @ (w[:, None] * X), X.T @ (w * z))
        if np.max(np.abs(b_new - b)) < 1e-10:
            b = b_new
            break
        b = b_new
    p = expit(X @ b)
    w = n * p * (1 - p) + 1e-12
    cov = np.linalg.inv(X.T @ (w[:, None] * X))
    disp = max(np.sum((k - n * p) ** 2 / w) / (len(k) - X.shape[1]), 1.0)   # overdispersion, never below 1
    return b, cov * disp, disp


def hard_share_check(month, soviet_hard, soviet_all, world_hard, world_all):
    """Monthly hard-event share, Soviet channels vs the same source's other events (the caller passes the comparison group). Quasi-binomial
    logistic regression with a group x time interaction; flag (one-sided) if the Soviet share falls
    significantly faster than the comparison share."""
    from scipy.stats import norm
    t = (np.asarray(month) - np.mean(month)) / 12.0            # years
    T = np.r_[t, t]
    g = np.r_[np.ones(len(t)), np.zeros(len(t))]
    X = np.column_stack([np.ones(2 * len(t)), g, T, g * T])
    k = np.r_[soviet_hard, world_hard].astype(float)
    n = np.r_[soviet_all, world_all].astype(float)
    keep = n > 0
    b, cov, disp = _logit_irls(X[keep], k[keep], n[keep])
    diff, se = b[3], np.sqrt(cov[3, 3])
    z = diff / se
    p_fall = norm.cdf(z)                                       # one-sided: Soviet trend lower than the comparison group
    return dict(soviet_trend=b[2] + b[3], world_trend=b[2], difference=diff, se=se, z=z,
                p_one_sided=p_fall, dispersion=disp, flag=p_fall <= 0.05)


## 9. Paper tables ##

def stars(p):
    """Conventional significance stars (reported alongside, not instead of, the decision rules)."""
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def fmt_p(p):
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.3f}{stars(p)}"


def _docx_doc():
    from docx import Document
    from docx.shared import Pt
    doc = Document()
    st = doc.styles["Normal"]; st.font.name = "Times New Roman"; st.font.size = Pt(11)
    return doc


def _border(cell, edges):
    """Set top/bottom borders on a table cell (booktabs style). edges: dict edge -> size in eighths of a point."""
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders"); tcPr.append(b)
    for edge, sz in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), "single"); el.set(qn("w:sz"), str(sz)); el.set(qn("w:color"), "000000")
        b.append(el)


def _notes(doc, notes):
    from docx.shared import Pt
    for n in notes:
        p = doc.add_paragraph(); r = p.add_run(n); r.font.size = Pt(9)
        p.paragraph_format.space_after = Pt(2)


def table_docx(df, title, notes, path, fit=False):
    """Word table: bold title, header row, rules above/below header and at the bottom, small notes.
    fit=True sets column widths from the content (used by the exhibit scripts; the original tables keep equal widths)."""
    from docx.shared import Pt
    doc = _docx_doc()
    cols = list(df.columns)
    if len(cols) >= 6:                                   # wide tables go landscape
        from docx.enum.section import WD_ORIENT
        sec = doc.sections[0]
        sec.orientation = WD_ORIENT.LANDSCAPE
        sec.page_width, sec.page_height = sec.page_height, sec.page_width
    t = doc.add_paragraph(); t.add_run(title).bold = True
    tab = doc.add_table(rows=1 + len(df), cols=len(cols))
    if fit:
        from docx.shared import Emu, Inches
        sec = doc.sections[0]
        usable = sec.page_width - sec.left_margin - sec.right_margin
        CH, PAD, CAP = Inches(0.075), Inches(0.16), 12          # width per character, cell padding, short-column cap
        need, extra = [], []
        for c in cols:
            body = max([len(str(v)) for v in df[c]] + [1])
            head = max(len(w) for w in str(c).replace("-", "- ").split())
            need.append(max(head * 1.15, min(body, CAP)) * CH + PAD)    # bold header text is wider
            extra.append(max(min(body, 70) - CAP, 0) + 2)                # long columns take most of the spare width
        spare = usable - sum(need)
        if spare > 0:
            need = [n + spare * e / sum(extra) for n, e in zip(need, extra)]
        need = [n * usable / sum(need) for n in need]           # fit the page exactly
        tab.autofit = False
        for j, w in enumerate(need):
            width = Emu(int(w))
            tab.columns[j].width = width
            for cell in tab.columns[j].cells:
                cell.width = width
    for j, c in enumerate(cols):
        cell = tab.rows[0].cells[j]; cell.text = ""
        run = cell.paragraphs[0].add_run(str(c)); run.bold = True; run.font.size = Pt(10)
        _border(cell, {"top": 12, "bottom": 6})
    for i, (_, row) in enumerate(df.iterrows(), start=1):
        for j, c in enumerate(cols):
            cell = tab.rows[i].cells[j]; cell.text = ""
            cell.paragraphs[0].add_run(str(row[c])).font.size = Pt(10)
            if i == len(df):
                _border(cell, {"bottom": 12})
    if fit:                                              # compact rows
        for row in tab.rows:
            for cell in row.cells:
                for par in cell.paragraphs:
                    par.paragraph_format.space_after = Pt(1); par.paragraph_format.space_before = Pt(1)
    _notes(doc, notes)
    doc.save(path)


def figure_docx(png_path, title, notes, path, width_in=6.5):
    """Word document with the figure: bold title, image, small notes."""
    from docx.shared import Inches
    doc = _docx_doc()
    t = doc.add_paragraph(); t.add_run(title).bold = True
    doc.add_picture(png_path, width=Inches(width_in))
    _notes(doc, notes)
    doc.save(path)


def paper_table(df, title, notes, path_stem):
    """Render a paper-ready table: save it as Word (.docx) and return HTML for on-screen display.
    and return the HTML. df: already-formatted strings. notes: list of footnote strings."""
    cols = list(df.columns)
    th = "".join(f'<th style="border-bottom:1px solid #000;padding:4px 10px;text-align:left">{c}</th>' for c in cols)
    body = ""
    for _, row in df.iterrows():
        tds = "".join(f'<td style="padding:3px 10px;text-align:left">{row[c]}</td>' for c in cols)
        body += f"<tr>{tds}</tr>"
    foot = "".join(f'<p style="margin:2px 0;font-size:90%">{n}</p>' for n in notes)
    html = (f'<div style="font-family:Times New Roman,serif">'
            f'<p style="margin-bottom:4px"><b>{title}</b></p>'
            f'<table style="border-collapse:collapse;border-top:2px solid #000;border-bottom:2px solid #000">'
            f'<thead><tr>{th}</tr></thead><tbody>{body}</tbody></table>{foot}</div>')
    md = f"**{title}**\n\n| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    for _, row in df.iterrows():
        md += "| " + " | ".join(str(row[c]) for c in cols) + " |\n"
    md += "\n" + "\n".join(f"_{n}_  " for n in notes) + "\n"
    table_docx(df, title, notes, f"{path_stem}.docx")       # the only file saved; HTML is for on-screen display
    return html


## 10. Appendix: critical speeding up (CSU) check ##
# Specified before it was run; reported in the appendix only.

def roll_var(r, win=180, min_valid=0.6):
    """Rolling variance (1-D or 2-D); a window needs min_valid * win valid days."""
    r2 = r[None] if r.ndim == 1 else r
    m = np.isfinite(r2)
    x = np.where(m, r2, 0.0)
    c = lambda a: np.concatenate([np.zeros((a.shape[0], 1)), np.cumsum(a, 1)], 1)
    w = lambda C: C[:, win:] - C[:, :-win]
    n, s, ss = w(c(m.astype(float))), w(c(x)), w(c(x * x))
    v = (ss - s ** 2 / np.maximum(n, 1)) / np.maximum(n - 1, 1)
    v[n < min_valid * win] = np.nan
    return v[0] if r.ndim == 1 else v


def csu_check(r, win=180, n_sur=199, rng=None, cap=3.0):
    """Slopes of rolling variance and rolling AC1 of residual series r; p for a DECLINE in each,
    against constant-coefficient AR(1) surrogates (same construction as the H3 null)."""
    rng = rng or np.random.default_rng()
    var_obs = slope(roll_var(r, win)[None])[0]
    ac_obs = slope(roll_ac1(r, win)[None])[0]
    phi, sd = ar1_fit(r)
    mean = np.nanmean(r)
    miss = ~np.isfinite(r)
    e = rng.standard_normal((n_sur, len(r))) * sd * np.sqrt(1 - phi ** 2)
    z = np.empty((n_sur, len(r)))
    z[:, 0] = rng.standard_normal(n_sur) * sd
    for t in range(1, len(r)):
        z[:, t] = phi * z[:, t - 1] + e[:, t]
    z = np.clip(z + mean, -cap, cap)
    z[:, miss] = np.nan
    var_sur = slope(roll_var(z, win))
    ac_sur = slope(roll_ac1(z, win))
    p_var = (1 + np.sum(var_sur <= var_obs)) / (1 + n_sur)
    p_ac = (1 + np.sum(ac_sur <= ac_obs)) / (1 + n_sur)
    return dict(var_slope=var_obs, ac1_slope=ac_obs, p_var=p_var, p_ac1=p_ac,
                p_channel=max(p_var, p_ac), phi=phi)


def holm_many(ps, alpha=0.05):
    """Holm step-down for a list of p-values; returns list of booleans (rejected)."""
    order = np.argsort(ps)
    out = [False] * len(ps)
    for rank, i in enumerate(order):
        if ps[i] <= alpha / (len(ps) - rank):
            out[i] = True
        else:
            break
    return out


## 11. Paper exhibits built from saved results (s1_08, s2_08, b_05, a_03) ##

# Figure style shared by the exhibit scripts (same as s1_03 and b_02): serif, recessive grid, validated categorical
# slots 1-4 in fixed order.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
INK, MUTED, GRID, BAND = "#0b0b0b", "#52514e", "#e3e2de", "#ecebe7"


def fig_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.6, "axes.edgecolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 1.6})
    return plt


def save_figure(fig, outdir, name, title, note, y=1.02):
    """Save a figure as in s1_03: a Word copy (plain figure; title and notes as Word text) and PNG/PDF with the title
    and notes drawn on. note: string, one paragraph per line."""
    import matplotlib.pyplot as plt
    plain = os.path.join(outdir, f"{name}_plain.png")
    fig.savefig(plain, dpi=300, bbox_inches="tight")
    figure_docx(plain, title, note.split("\n"), os.path.join(outdir, f"{name}.docx"))
    os.remove(plain)
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, color=INK, y=y)
    fig.text(0.01, -0.01, note, fontsize=7, color=MUTED, ha="left", va="top", wrap=True)
    fig.savefig(os.path.join(outdir, f"{name}.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(outdir, f"{name}.pdf"), bbox_inches="tight")
    plt.close(fig)
    print(f"saved {name}.png/.pdf/.docx")


def show_table(df, title, notes, path_stem):
    """Word table with content-fitted column widths (panel labels shown once per panel), plus a plain-text copy in the log."""
    df = df.copy()
    c0, c1 = df.columns[0], df.columns[1]
    same0 = df[c0] == df[c0].shift()
    if same0.any():                                    # show a repeated label in the first column (and, within it, the second) once
        same1 = same0 & (df[c1] == df[c1].shift())
        df[c1] = df[c1].where(~same1, "")
        df[c0] = df[c0].where(~same0, "")
    table_docx(df, title, notes, f"{path_stem}.docx", fit=True)
    print(f"\n{title}\n{df.to_string(index=False)}\nsaved {os.path.basename(path_stem)}.docx")


def num(x, d=3, sign=False, dash="—"):
    """Format a number for a table cell; blank/NaN -> dash."""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return dash
    if not np.isfinite(x):
        return dash
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"

# ==============================================================================
# x_02_conceptual_figure_steps.py
# Paper Figure 2 (conceptual; simulated, nothing is estimated from data): gradual resilience loss, which produces
# critical slowing down, against a decided step-down, which need not. Column (a): one basin that flattens until the
# system tips. Column (b): a staircase of equally steep basins, each drop a decision, with drops coming faster.
# Rows: the stability landscape, a simulated series, and rolling lag-1 autocorrelation of the fluctuations.
#
# Michael Nahhas, 2026-10-28. Run: python x_02_conceptual_figure_steps.py   (seconds)
# ==============================================================================

import numpy as np

import analysis_functions as af
import common

OUTDIR = common.OUT / "concept"
OUTDIR.mkdir(parents=True, exist_ok=True)
plt = af.fig_style()

SEED, T, SD, WIN = 20261028, 1000, 0.3, 200          # seed, length, noise SD, rolling window
rng = np.random.default_rng(SEED)
eps = rng.normal(0, SD, T)                            # the same shocks drive both columns

# ---- (a) gradual resilience loss: memory rises 0.2 -> 0.97, then the system tips to a lower state -------------------
T_TIP, DROP = 850, -6.0
phi_a = np.where(np.arange(T) < T_TIP, np.linspace(0.2, 0.97, T), 0.3)
lvl_a = np.where(np.arange(T) < T_TIP, 0.0, DROP)
dev_a = np.zeros(T)
for t in range(1, T):
    dev_a[t] = phi_a[t] * dev_a[t - 1] + eps[t]
y_a = lvl_a + dev_a
if T_TIP < T:                                         # a short, smooth fall to the new floor
    y_a[T_TIP:T_TIP + 15] += np.linspace(-DROP, 0, 15)

# ---- (b) decided step-down: memory fixed at 0.3; drops come at an increasing rate ----------------------------------
JUMPS = [300, 520, 670, 770, 840, 890, 925]           # accelerating decision times
STEP = DROP / len(JUMPS)
lvl_b = STEP * np.searchsorted(JUMPS, np.arange(T), side="right")
dev_b = np.zeros(T)
for t in range(1, T):
    dev_b[t] = 0.3 * dev_b[t - 1] + eps[t]
y_b = lvl_b + dev_b


def rolling_ac1(x, w):
    out = np.full(len(x), np.nan)
    for t in range(w, len(x) + 1):
        s = x[t - w:t]
        out[t - 1] = np.corrcoef(s[:-1], s[1:])[0, 1]
    return out


ac_a = rolling_ac1(dev_a[:T_TIP], WIN)                # fluctuations around the current floor, up to the tip
ac_b = rolling_ac1(dev_b, WIN)                        # fluctuations around each step's floor

fig, ax = plt.subplots(3, 2, figsize=(6.5, 5.6), gridspec_kw=dict(height_ratios=[1.0, 1.2, 0.9]))
C_A, C_B = af.SERIES[1], af.SERIES[0]

# Row 1: landscapes
x = np.linspace(-1.3, 1.3, 120)
for i, k in enumerate([1.0, 0.55, 0.25, 0.07]):      # (a) one basin flattening
    xc = 3.2 * i
    V = k * x ** 2 + (0.0 if i < 3 else -0.25 * x)
    ax[0, 0].plot(xc + x, V, color=af.INK, lw=1.2)
    bx = 0.0 if i < 3 else 0.9
    ax[0, 0].plot(xc + bx, (k * bx ** 2 - (0.25 * bx if i == 3 else 0)) + 0.12, "o", ms=6, color=C_A, zorder=3)
ax[0, 0].annotate("", xy=(3.2 * 3 + 1.4, -0.5), xytext=(3.2 * 3 + 0.95, -0.12),
                  arrowprops=dict(arrowstyle="->", color=C_A, lw=1))
ax[0, 0].set_title("(a) Gradual resilience loss", loc="left", color=af.INK, fontsize=8.5)
for i in range(4):                                    # (b) equally steep basins, each lower
    xc, base = 3.2 * i, -0.8 * i
    ax[0, 1].plot(xc + x, base + x ** 2, color=af.INK, lw=1.2)
    ax[0, 1].plot(xc, base + 0.12, "o", ms=6, color=C_B, zorder=3)
    if i < 3:
        ax[0, 1].annotate("", xy=(xc + 2.6, base - 0.5), xytext=(xc + 0.4, base + 0.3),
                          arrowprops=dict(arrowstyle="->", color=C_B, lw=1, connectionstyle="arc3,rad=-0.35"))
        ax[0, 1].text(xc + 1.6, base - 0.45, "decision", fontsize=6, ha="center", va="top", color=af.MUTED, style="italic")
ax[0, 1].set_title("(b) Decided step-down", loc="left", color=af.INK, fontsize=8.5)
for a in ax[0]:
    a.axis("off")
    a.text(0.5, -0.06, "time →", transform=a.transAxes, fontsize=6.5, ha="center", va="top", color=af.MUTED)
ax[0, 0].set_ylim(-0.7, 1.9); ax[0, 1].set_ylim(-3.0, 1.9)

# Row 2: simulated series
tt = np.arange(T)
ax[1, 0].plot(tt, y_a, color=C_A, lw=0.6)
ax[1, 0].axvline(T_TIP, color=af.MUTED, lw=0.8, ls=(0, (3, 2)))
ax[1, 0].text(T_TIP - 10, 2.2, "tipping point", fontsize=6, ha="right", color=af.MUTED)
ax[1, 1].plot(tt, y_b, color=C_B, lw=0.6)
ax[1, 1].step(tt, lvl_b, where="post", color=af.INK, lw=0.9)
for j in JUMPS:
    ax[1, 1].plot(j, 2.2, "v", ms=3.5, color=af.MUTED)
ax[1, 1].text(JUMPS[0] - 10, 2.2, "decisions", fontsize=6, ha="right", va="center", color=af.MUTED)
for a in ax[1]:
    a.set_ylim(-8, 3); a.set_xlim(0, T); a.set_ylabel("State", fontsize=7)

# Row 3: rolling AC1 of the fluctuations
ax[2, 0].plot(tt[:T_TIP], ac_a, color=C_A, lw=1.2)
ax[2, 0].axvline(T_TIP, color=af.MUTED, lw=0.8, ls=(0, (3, 2)))
ax[2, 1].plot(tt, ac_b, color=C_B, lw=1.2)
for a in ax[2]:
    a.set_ylim(0, 1); a.set_xlim(0, T); a.set_ylabel("Lag-1 autocorrelation", fontsize=7); a.set_xlabel("Time", fontsize=7)
ax[2, 0].text(40, 0.85, "rises before the tip", fontsize=6.5, color=af.MUTED)
ax[2, 1].text(40, 0.85, "no trend: each basin recovers as fast as the last", fontsize=6.5, color=af.MUTED)
for a in ax[1:].ravel():
    a.tick_params(labelsize=6.5, labelbottom=a in ax[2]); a.set_yticks(a.get_yticks())

fig.tight_layout(h_pad=1.2)
af.save_figure(fig, OUTDIR, "FIGURE_steps_vs_csd", "Gradual resilience loss and a decided step-down",
               "Notes: Conceptual illustration; series are simulated (seed fixed) and nothing is estimated from data. Both columns "
               "are driven by the same shocks. (a) One basin flattens as memory rises from 0.2 to 0.97, so the system recovers from "
               "shocks ever more slowly until it tips to a lower state; rolling lag-1 autocorrelation rises before the tip "
               "(critical slowing down; Scheffer et al. 2012). (b) The system falls through a staircase of equally steep basins "
               "(memory fixed at 0.3); each drop is a decision, and drops come at an increasing rate. Recovery within each basin "
               "never slows, so autocorrelation shows no trend, only sampling noise; the transition is driven by the jumps rather than by a loss of "
               "stability, as in noise-induced transitions (Ditlevsen and Johnsen 2010). Autocorrelation is computed on "
               "fluctuations around the current floor in a 200-step rolling window.", y=1.02)

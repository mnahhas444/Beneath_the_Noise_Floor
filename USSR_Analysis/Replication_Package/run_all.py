# ==============================================================================
# run_all.py
# Runs the replication in order (data build, then analysis) and logs each script's output to output/logs/.
# Total run time: about 1.5 hours on a 2-core machine (measured 14 Oct 2026), less with more cores; most of it in the
# simulation scripts (s2_07, b_01, b_04, s1_00, a_02, s2_01).
# Run: python run_all.py              (build + every analysis script)
#      python run_all.py s2_01 b_01   (only scripts whose names start with these prefixes)
# The notebook 00_run_replication.ipynb calls run() section by section.
# ==============================================================================

import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
ANALYSIS = HERE / "analysis"
LOGS = HERE / "output" / "logs"
# One math-library thread per process: the simulation scripts use all cores through worker processes instead
THREADS = {v: "1" for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")}

SECTIONS = {
    "build": ["build_ussr_daily.py", "build_beissinger_events.py", "build_francisco.py"],
    "stage1": ["s1_00_threshold_calibration.py", "s1_09_h2_calibration.py", "s1_01_aggregate_tests.py", "s1_02_robustness.py", "s1_03_figures.py",
               "s1_04_csu_check.py", "s1_05_two_channel_synchrony.py", "s1_06_power_by_event_density.py",
               "s1_07_level_dispersion.py"],
    "stage2": ["s2_01_neighbor_protest_spillover.py", "s2_02_violence_spillover.py", "s2_03_secessionist_diffusion.py",
               "s2_04_sovereignty_declarations.py", "s2_05_forecast_check.py", "s2_06_other_channels.py",
               "s2_07_placebo_groupings.py"],
    "bridge": ["b_01_aggregation_experiment.py", "b_02_aggregation_figure.py", "b_03_linear_aggregation.py",
               "b_04_unpinned_aggregation.py"],
    "appendix": ["a_01_event_data_cautions.py", "a_02_unit_level_ews.py"],
    # paper tables and figures built from the saved results (seconds; can be rerun on their own)
    "exhibits": ["s1_08_tables_figures.py", "s2_08_tables_figures.py", "b_05_tables_figures.py", "a_03_tables.py",
                 "x_01_conceptual_figure.py", "x_02_conceptual_figure_steps.py",
                 "c_01_context_figures.py", "a_04_exposure_totals.py"],
}
ORDER = [s for v in SECTIONS.values() for s in v]


def run(scripts):
    """Run scripts in order; one log per script in output/logs/. A failure is reported and the rest still run.
    Returns {script: (ok, minutes)}."""
    LOGS.mkdir(parents=True, exist_ok=True)
    status = {}
    for s in scripts:
        folder = BUILD if s.startswith("build_") else ANALYSIS
        t = time.time()
        print(f"{time.strftime('%H:%M')}  running {s} ...", flush=True)
        with open(LOGS / f"{s[:-3]}.log", "w", encoding="utf-8") as f:
            r = subprocess.run([sys.executable, str(folder / s)], cwd=folder, stdout=f, stderr=subprocess.STDOUT,
                               env={**THREADS, **os.environ, "PYTHONUTF8": "1"})      # UTF-8 output on Windows too
        mins = (time.time() - t) / 60
        status[s] = (r.returncode == 0, round(mins, 1))
        print(f"        {'done' if r.returncode == 0 else 'FAILED (see output/logs/' + s[:-3] + '.log)'} in {mins:.1f} min",
              flush=True)
    return status


if __name__ == "__main__":
    pick = sys.argv[1:]
    st = run([s for s in ORDER if not pick or any(s.startswith(p) for p in pick)])
    bad = [s for s, (ok, _) in st.items() if not ok]
    print("all scripts finished cleanly" if not bad else f"FAILED: {bad}")

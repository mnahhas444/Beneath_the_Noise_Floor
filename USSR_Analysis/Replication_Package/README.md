# Replication package: Cascading Instability and the Limits of Aggregate Early Warning

Michael Nahhas. Package assembled 11 October 2026; revised 12 October 2026 after a methodology audit, 14 October 2026 (three robustness checks; faster runs) and 15 October 2026 (tables and figures for every result). See the change log.

## Layout
```
Writing_Sample/
  Data/Data_Sources/              raw source files (list and checksums: README_REPLICATION.md there)
  USSR_Analysis/Replication_Package/
    00_run_replication.ipynb      runs everything, section by section, and checks key numbers
    run_all.py                    same run from the command line
    environment.yml               conda environment ussr_csd
    build/                        3 build scripts + hand_coded/; built data go to build/output/
    analysis/                     shared modules + 22 analysis scripts (18 analyses, 4 that build tables and figures)
    output/                       results: stage1/, stage2/, bridge/, appendix/, logs/
```

## Run
1. Environment (once): `conda env create -f environment.yml` (conda env `ussr_csd`: Python 3.12, pandas, numpy, scipy, statsmodels, patsy, matplotlib, xlrd, python-docx, JupyterLab).
2. Open `00_run_replication.ipynb` in JupyterLab from this folder and run §0 to §7 in order, or from Anaconda Prompt in this folder: `python run_all.py` (everything) or `python run_all.py s2_01 b_01` (selected scripts).
   Tables and figures only (seconds, once the results exist): §0 then §7 in the notebook, or `python run_all.py s1_08 s2_08 b_05 a_03`.
3. Each script writes a log to `output/logs/`. Each script also runs on its own from `analysis/` or `build/`.

Run time: about 1.5 hours on a 2-core machine (measured 14 Oct 2026; the 12 Oct run took about 6 hours on the laptop), less on a laptop with more cores; most of it in the simulation scripts. Seed 20261005 throughout (`common.SEED`); every simulation task carries its own seed, so results do not depend on the number of worker processes. The simulation scripts use every core but one (at least 2; set the environment variable `USSR_WORKERS` to override) and one math-library thread per process. The three long new scripts (s2_07, b_03, b_04) save their draws as they go: rerunning after an interruption picks up where the run stopped (saved draws are kept only if the inputs and settings are unchanged).

## Contents
### Build scripts (`build/`, outputs in `build/output/`)
| Script | Output | Used by |
|---|---|---|
| `build_ussr_daily.py` | `USSR_daily_1979_1991.csv` (daily panel: Phoenix SWB and NYT+WSJ channels, Beissinger daily counts, Mass Mobilization cross-check, hand-coded markers, flags), `CODEBOOK.csv`, `PROVENANCE_sha256.csv` | Stage 1, appendix |
| `build_beissinger_events.py` | `beissinger_protest_events.csv`, `beissinger_violent_events.csv` (event-level, 1987-1991, republic label typos fixed) | Stage 2, bridge, appendix |
| `build_francisco.py` | `francisco_events.csv` (bloc states and Western controls; action type, kind, episode start for ongoing events) | Appendix, bloc-to-republic check |

### Hand-coded inputs (`build/hand_coded/`)
| File | Contents |
|---|---|
| `actor_roles.csv` | Country role codes for the Phoenix channel assignment (core, republic, bloc, rival) |
| `sovereignty_declarations.csv` | Sovereignty declarations, with sources: the 15 union republics (declaration texts; paper Table A5), the 20 RSFSR republics (Ross, 2002, Table 2.1, after Kahn, 2000) and 8 other autonomous units (declaration texts or documentary sources) |
| `republic_elections_1990.csv` | 1990 republic election and legislature seating dates, with sources |
| `centre_signals.csv` | Dated signals from Moscow (repression, legal concessions and restrictions, coercion) |


### Shared modules (`analysis/`)
| File | Contents |
|---|---|
| `common.py` | Paths, loaders, republic lists, neighbor definitions (regions, shared borders), weekly panels, the spillover model |
| `analysis_functions.py` | Stage 1 statistics: residuals, rolling correlation and autocorrelation, surrogate nulls, Hawkes model, table export |
| `unit_ews.py` | Unit-level early-warning helpers for the appendix (weekly autocorrelation test, block-shuffle null, null panels) |

### Analysis scripts (`analysis/`) and where they enter the paper
| Script | Paper | What it produces (`output/...`) | Approx. time |
|---|---|---|---|
| `s1_00_threshold_calibration.py` | III, IV (power; Appendix) | False-alarm rate of the p <= 0.02 synchrony rule and power, by simulation; false alarms and power of the bloc slowing test (H3) | 15-60 min |
| `s1_01_aggregate_tests.py` | IV, Tables 1-2 | H1 synchrony, H2 self-excitation, H3 bloc slowing (bloc channel: Francisco bloc-state protest) | 5 min |
| `s1_02_robustness.py` | IV, Tables 3 and A1 | Settings grid, large demonstrations, background df, NYT+WSJ, restricted domestic, legal contention, placebos, hard-event share | 15 min |
| `s1_03_figures.py` | IV, Figures 1-3, A1 | Channel series, synchrony, secondary tests, null distributions | 10 min |
| `s1_04_csu_check.py` | Appendix, Table A2 | Critical speeding up check | 1 min |
| `s1_05_two_channel_synchrony.py` | IV | Synchrony without the bloc channel; Vilnius and coup exclusions; NYT pipeline break; lead-lag | 3 min |
| `s1_06_power_by_event_density.py` | IV, VI | Detection power by event density (thinning to 4x) | 20 min |
| `s1_07_level_dispersion.py` | IV (methods) | Does residual variance follow the event level? | 1 min |
| `s2_01_neighbor_protest_spillover.py` | V (principal finding), Figure 2 / Table 3 | Spillover estimate, falsification checks (calibrated by simulation), placebo regions, borders, exclusions, lags, co-reporting check, permutation p | 10 min |
| `s2_02_violence_spillover.py` | V | Violence spillover (with Karabakh exclusion), within-republic escalation, permutation p | 10 min |
| `s2_03_secessionist_diffusion.py` | V | City-level adoption of secessionist demands; permutation p | 10 min |
| `s2_04_sovereignty_declarations.py` | V | Declaration self-excitation with audits; declaration sequence; Russia threshold | 2 min |
| `s2_05_forecast_check.py` | V, VI | Out-of-sample forecast with vs without neighbors | 3 min |
| `s2_06_other_channels.py` | Appendix | Union-level cross-channel tests, repression episodes, bloc-to-republic, center signals | 5 min |
| `s2_07_placebo_groupings.py` | V (§5.3), Appendix D | Exploratory robustness: 1,000 placebo groupings of the 14 non-Russian republics into blocs of the real sizes (3, 3, 3, 5); where the real grouping's b and z fall. Outputs `RESULTS_placebo_groupings.csv`, `SIMULATIONS_placebo_groupings.csv` | 15 min |
| `b_01_aggregation_experiment.py` | VI (bridge) | Republic test vs Union-level statistics in simulated histories | 70-90 min |
| `b_02_aggregation_figure.py` | VI, figure | Detection rate by spillover strength (PNG/PDF with notes, Word copy) | <1 min |
| `b_03_linear_aggregation.py` | V (§5.6), VI (§6.1), Appendix C | Bridge robustness: the republic-vs-Union detection gap in a plain linear network system (no Soviet fitting) across four networks and four shock scenarios; lead-lag discriminator vs regional shocks. Outputs `RESULTS_linear_aggregation.csv`, `RESULTS_linear_leadlag.csv`, `RESULTS_linear_networks.csv`, `SIMULATIONS_linear_aggregation.csv` | 2 min |
| `b_04_unpinned_aggregation.py` | V (§5.6), Appendix C | Bridge robustness: b_01 with the Union-wide path pinned and unpinned (waves shifted in time), Union statistics with and without the RSFSR. Outputs `RESULTS_unpinned_aggregation.csv`, `SIMULATIONS_unpinned_aggregation.csv` | 11 min |
| `a_01_event_data_cautions.py` | Appendix | Francisco bloc states vs Western controls; ongoing-event coding; weekly pooled test variants | 15 min |
| `a_02_unit_level_ews.py` | Appendix | Republic and bloc unit-level test, placebo dates, branching ratios, calibrated pooled p-values | 60-90 min |
| `s1_08_tables_figures.py` | IV, Appendix B-C | Tables: synchrony calibration, two-channel synchrony, lead-lag, power by event density, level and dispersion. Figures: lead-lag, power by event density | seconds |
| `s2_08_tables_figures.py` | V, Appendix D | Tables: protest spillover (main and sensitivity), placebo groupings, violence, secessionist diffusion, declaration self-excitation, declaration sequence, forecast check. Figures: spillover across specifications, placebo groupings, declaration sequence | seconds |
| `b_05_tables_figures.py` | V (§5.6), Appendix C | Tables: aggregation experiment, linear aggregation, linear lead-lag, unpinned aggregation. Figures: linear aggregation, unpinned aggregation | seconds |
| `a_03_tables.py` | Appendix | Tables: other channels, repression episodes, center signals, Francisco density, daily and weekly bloc-state tests, Western controls, republic panel, branching ratios, calibration | seconds |
| `c_01_context_figures.py` | 2.2, Figures 1-2 | Hub-and-spoke schematic and timeline of exit routes and observation windows (no data estimated) | seconds |
| `a_04_exposure_totals.py` | Table 2 | All-country Phoenix event totals, SWB and NYT + WSJ, 1 Jan 1985 - 25 Dec 1991 (`appendix/RESULTS_table2_exposure_totals.csv`) | seconds |

The four table-and-figure scripts (the `exhibits` section of `run_all.py`, §7 of the notebook) read only the saved `RESULTS_*.csv` files, so they can be rerun on their own. Each table is a Word file (`TABLE_*.docx`); each figure is a PNG and a PDF with its title and notes drawn on, and a Word copy with the title and notes as text (`FIGURE_*`). They sit in the same `output/` subfolder as the results they show. New titles are unnumbered until the paper's exhibit order is settled; the Stage 1 Tables 1-3, A1-A2 and Figures 1-3, A1 keep their numbers.

Run b_01 and b_04 after s2_01: they take the spillover values (main estimate; co-reported events removed) from s2_01's results.

Times in the table are for a 2-core machine (measured 14 Oct 2026 where shown for the new scripts; others approximate) and shrink with more cores.

## Paper exhibits and their sources
Every number in the paper's tables and every figure comes from a file below (paths under `output/`). Captions and table notes are typeset in the manuscript. Figure files ending in `.docx` hold the plain figure used in the paper; the `.png`/`.pdf` copies add the title and notes.

| Paper | Source |
|---|---|
| Table 1 | No code (1977 Constitution) |
| Table 2 | Counts from the build outputs and Stage 1-2 RESULTS files; exposure totals in `appendix/RESULTS_table2_exposure_totals.csv` |
| Table 3 | `stage1/TABLE_stage1_tests.docx` |
| Table 4 | `stage1/TABLE_stage1_robustness.docx` (`stage1/RESULTS_robustness.csv`) |
| Table 5, Panels A-B | `stage2/TABLE_stage2_spillover_A.docx`, `stage2/TABLE_stage2_spillover_B.docx` |
| Table 6, Panels A-C | `bridge/TABLE_aggregation_robustness_A.docx`, `_B.docx`, `_C.docx` |
| Table 7 | `bridge/TABLE_aggregation_detection.docx` |
| Table A1 | `build/output/CODEBOOK.csv`; `appendix/RESULTS_francisco_density.csv` |
| Table A2 | `appendix/RESULTS_francisco_density.csv` |
| Tables A3-A4 | Coding rules (no numbers): `build/build_francisco.py`; neighbor sets in `analysis/common.py` |
| Table A5 | `build/hand_coded/sovereignty_declarations.csv`; `stage2/TABLE_declaration_sequence.docx` |
| Table B1 | Settings in `analysis/common.py` and the Stage 1 scripts |
| Table B2 | `stage1/TABLE_synchrony_calibration.docx` |
| Table B3 | `stage1/TABLE_2_synchrony_pairs.docx` |
| Table B4 | `stage1/RESULTS_H2_calibration.csv` |
| Table B5 | `stage1/TABLE_H3_calibration.docx` |
| Table B6 | `stage1/TABLE_A1_settings_grid.docx` |
| Table B7 | `stage1/RESULTS_power_by_density.csv` |
| Table C1 | Settings in `analysis/s2_01_neighbor_protest_spillover.py` |
| Table C2 | `stage2/RESULTS_neighbor_protest_spillover.csv` |
| Table C3 | `stage2/RESULTS_placebo_groupings.csv` |
| Table C4 | `stage2/TABLE_violence_spillover.docx` |
| Table C5 | `stage2/TABLE_forecast_check.docx` |
| Table C6 | `appendix/TABLE_unit_level_calibration.docx` |
| Table C7 | `appendix/TABLE_branching_ratios.docx` |
| Tables D1-D2 | `bridge/RESULTS_aggregation_scenarios.csv` |
| Table D3 | `bridge/RESULTS_aggregation_experiment.csv` |
| Table D4 | `bridge/RESULTS_linear_aggregation.csv` |
| Table D5 | `bridge/RESULTS_unpinned_aggregation.csv` |
| Figures 1-2 | `concept/FIGURE_1_hub_spoke.png`, `concept/FIGURE_2_timeline.png` |
| Figure 3 | `bridge/FIGURE_aggregation_experiment.png` |
| Figure 4 | `concept/FIGURE_rimless_wheel.docx` |
| Figure 5 | `concept/FIGURE_steps_vs_csd.docx` |
| Figure A1 | `stage2/FIGURE_declaration_sequence.png` |
| Figure B1 | `stage1/FIGURE_A1_null_distributions.png` |
| Figure C1 | `stage2/FIGURE_placebo_groupings.png` |

## Data references (APA)
Cited in the source lines of the tables and figures:
- Althaus, S., Bajjalieh, J., Carter, J., Peyton, B., & Shalmon, D. (2020). *Cline Center Historical Phoenix Event Data* (Version 1.3.0) [Data set]. Cline Center for Advanced Social Research, University of Illinois Urbana-Champaign. https://doi.org/10.13012/B2IDB-0647142_V3
- Beissinger, M. R. (2002). *Nationalist mobilization and the collapse of the Soviet state*. Cambridge University Press.
- Francisco, R. A. (n.d.). *European protest and coercion data, 1980-1995* [Data set]. University of Kansas.

Mass Mobilization (cross-check only) and the file list are in `Data/Data_Sources/README_REPLICATION.md`. The hand-coded files cite their own sources (`build/hand_coded/`).

## Notes
- **Stage 1 vs Stage 2.** The Stage 1 tests and their decision rules were fixed before the data were analyzed. The bloc channel's data source was changed after the first run (25 Oct 2026; see the change log); the tests, windows and decision rules did not change. Stage 2, the appendix analyses and the bridge are exploratory: they were run after the Stage 1 results were known. The paper says so throughout.
- **H2 across machines.** The half-year branching ratios in H2 are weakly identified, and the optimizer gives slightly different estimates on different machines (e.g. tau 0.111, p 0.395 on Windows; tau 0.156, p 0.340 on Linux). The verdict is the same.
- **Threshold calibration.** `s1_00` rebuilds the simulation calibration of the synchrony test from its documented design. Its output is the calibration of record for this package.
- **Spillover estimates and the lead.** b and z come from the model without neighbors' next-week protest; the lead is fitted separately as a falsification check. With week fixed effects and 14 republics, the lead and same-week coefficients are not centered on zero even without spillover, so s2_01 compares them with histories simulated from the fitted model.
- **Inference for Stage 2.** With 14 clusters the clustered z is too optimistic (its spread is about 1.2 under the null); the time-shift permutation p-values are the ones to report.
- **Robustness checks added 14 Oct (s2_07, b_03, b_04).** These are robustness checks on the exploratory Stage 2 result and on the bridge, and are labeled that way. Paper-facing notes:
  - s2_07 → §5.3: placebo groupings of the republics into blocs of the real sizes; how many reach the observed b and z, and p(b), p(z). Full table in Appendix D.
  - b_03 → §5.6 and §6.1: the detectability gap holds across sparse networks and shock structures; dense networks close it; pinning the Union path does not create it (it makes the Union statistic more sensitive). Lead-lag table in Appendix C. Caveat: in the negative binomial model with week fixed effects the lead coefficient is not centered on zero (s2_01 §2), so the linear lead-lag result is illustrative, not a direct test on the real data.
  - b_04 → §5.6, caveat 1 and the RSFSR footnote: the gap survives unpinning the Union path and leaving the RSFSR out of the Union total. Full table in Appendix C.
  - b_03 uses no fully connected network: under two-way fixed effects the neighbor sum (total minus own) is collinear with the week effects and the own lag, so complete-network spillover cannot be told apart from a Union-wide shock.
- **Speed (14 Oct).** The same models, draws, calibration rules and inference as before; faster because each process uses one math-library thread (multithreaded BLAS/MKL in several processes at once had made the 12 Oct run several times slower), pools use all cores but one, and the panel construction and simulation step are vectorized. Every existing script's output files were checked byte for byte against the previous code (same seeds and settings). Machine note: with a different number of math-library threads, MKL can change a clustered z in simulated data in the third decimal, so a rerun on the same laptop can differ from the 12 Oct run in the last printed digit of some simulation-based numbers.
- **Permutation and simulation p-values** depend on the seed and the number of draws; rerunning reproduces them exactly with the same seed and settings.
- **Data corrections made for this package:** Lithuania's sovereignty declaration dated 18 May 1989 (was 26 May; this changes only the declaration markers); Beissinger republic label typos fixed in the build.

Change log: 10 Oct 2026, Lithuania's declaration corrected to 18 May 1989; `swb_world_hard_n` added (all-country SWB hard events, for the hard-event share check, so the analysis no longer reads the raw SWB file); event-level Beissinger and Francisco builds added.

12 Oct 2026 (methodology audit; details in the project doc AUDIT_methodology_2026-10-12):
- Spillover (s2_01, s2_02): b and z from models without the lead term (the lead had inflated z: 4.47 -> about 3.3); lead and same-week checks compared with simulated histories; permutation p added for the co-reported-events-removed panel; observed and null permutation coefficients from the same model.
- Bridge (b_01) and the falsification simulations (s2_01): the RSFSR, which has no regional neighbors and so neither sends nor receives spillover in the model, keeps its observed series in every simulated history (it had been simulated at the baseline republic's level, about a seventh of its real volume; simulating it at its own level overshoots its volume by about 60%); the other 14 republics are fitted with week effects that include the RSFSR's weeks. Two-sided detection rate added; the persistence regression no longer duplicates the intercept.
- H1 surrogates (analysis_functions): any two channels at least 30 days apart in every surrogate; Table 1 note now reports the rebuilt calibration instead of the old "at or below 5%" claim.
- Weekly panel keeps the week of 1-4 January 1987.
- Francisco build: actions classed by the codebook (coercion and concession lists completed; bombings, arson, shootings etc. classed as "violence", not protest; "_e" suffixes and spelling variants merged).
- Restricted Phoenix domestic series: events located in bloc states no longer included.
- Hard-event share: comparison group is SWB's other events (the Soviet events are no longer inside it).
- Forecast check: dispersion estimated on training weeks only; one block per forecast week.
- Within-republic escalation: the demonstrations equation uses the demonstrations' own dispersion.
- Power by event density (s1_06): latent scale tuned to each channel's observed residual variance, as in s1_00.
- Unit-level calibration (a_02): observed and simulated unit p-values use the same number of shuffles.
- Waiting for Russia: republics chosen by seating date and not having declared before seating (not by declaring after Russia).

14 Oct 2026 (robustness checks from the 13 Oct analysis session; speed):
- New scripts s2_07 (placebo groupings), b_03 (linear aggregation test) and b_04 (aggregation experiment with the Union path unpinned), in run_all after s2_06 and b_02.
- common.py: one math-library thread per process (set before numpy is imported; also in analysis_functions.py, unit_ews.py and run_all.py); worker pools default to all cores but one; design(), the same-week term in s2_01 and the simulation step vectorized with identical results; memory from earlier fits freed before each fit (the old row-by-row panel builder had been doing this implicitly); new helpers: checkpointed task runner with resume, per-task stall timeout and one retry (run_tasks, checkpoint), neighbor_matrix, spillover_test_matrix.
- b_02: figure notes (design, calibration, spillover values and history counts filled in from the run) and a Word copy, as for the Stage 1 figures (15 Oct).
- Source lines in tables and figures cite the data in APA style (Beissinger, 2002; Althaus et al., 2020); README lists the full references (15 Oct).

15 Oct 2026 (tables and figures for every result):
- New scripts s1_08, s2_08, b_05 and a_03 build Word tables for every result that had none, and figures where a picture helps (lead-lag, power by event density, spillover across specifications, placebo groupings, declaration sequence, linear aggregation, unpinned aggregation), from the saved results only; `run_all.py` section `exhibits`; notebook §7.
- analysis_functions.py: figure style and save helper shared by the new scripts (same look as s1_03 and b_02); table_docx gains an optional content-fitted column width (off by default, so Tables 1-3 and A1-A2 are unchanged).
- Francisco (n.d.) added to the data references.

25 Oct 2026 (bloc channel replaced in H1 and H3):
- Stage 1 bloc channel = new protest and exit episodes in the six Warsaw Pact states (Francisco's European Protest and Coercion Data; each ongoing event counted once, on its first day), 1 Jan 1985 - 9 Nov 1989, `common.BLOC_COL` (`fr_bloc_n`, added to the daily panel by `common.load_daily()`; the built CSV is unchanged). It replaces SWB bloc relations (`swb_bloc_all_n`, still in the panel): that series is mostly scheduled diplomatic contact, timed by the calendar rather than by shocks and recovery, so it has little reversion to a baseline for slowing (H3) or shared slow dynamics (H1) to act on. Results with the SWB series (12 Oct run): H1 p .375, H3 p .890.
- Francisco has no exposure, publication lag or missing days. H1 pairs: domestic-legal (lag search 0-3 days), domestic-bloc (no lag search; both dated by event day), bloc-legal (lag search: Francisco day t vs SWB day t + l).
- s1_00: bloc channel simulated without exposure, lag or missing days; the shared-drift null (N2) now drifts the legal and bloc channels together; new H3 calibration (constant memory 0.9; memory rising 0.5 -> 0.85 and 0.5 -> 0.97), `RESULTS_H3_calibration.csv`.
- s1_02: second observer swaps NYT+WSJ in for the SWB legal channel only; restricted domestic keeps the bloc-legal lag search; placebo P1 = the bloc slowing test on the three Western controls, 1985 - 9 Nov 1989 (Francisco has no Polish coverage before 1984, so the Poland 1979-81 placebo cannot use it); placebo P2 runs 1980-84 (Francisco's coverage starts 1980).
- s1_03, s1_04, s1_08: same channel; figure and table notes and source lines updated; new table `TABLE_H3_calibration`.
- Not changed: Stage 2, the bridge and the appendix (the Union cross-channel models in s2_06 still use SWB bloc relations).

26-28 Oct 2026 (paper exhibits):
- Paper tables built from the saved results: s1_08 §6 (Stage 1 tests with power and false alarms; Stage 1 robustness), s2_08 §10 (Stage 2 spillover, Panels A and B), b_05 §5-6 (aggregation-experiment detection rates with the real-data percentile; robustness of the aggregation gap, Panels A-C).
- New script x_01_conceptual_figure.py (exhibits section): conceptual figure of the rimless wheel, rim forming and rim formed (no data estimated), output/concept/FIGURE_rimless_wheel.
- New script x_02_conceptual_figure_steps.py (exhibits section): conceptual figure contrasting gradual resilience loss (critical slowing down) with a decided step-down (no slowing), simulated with a fixed seed, nothing estimated from data; output/concept/FIGURE_steps_vs_csd.

2 Nov 2026 (H2 calibration rebuilt):
- New script s1_09_h2_calibration.py (stage 1): rebuilds the pre-analysis H2 calibration (punch list B10), whose script was not in the package. 400 simulated daily histories per scenario at 4,736 expected demonstrations, 1987-1991, background peaking at the start of 1990, decay 0.8, same two-pass fit and Kendall tau as the test. Critical tau = 95th percentile under a constant ratio of 0.5 = 0.511 (record: 0.511); power with the ratio rising 0.3 -> 0.9 = 0.692 (record: 0.70). Outputs RESULTS_H2_calibration.csv and _raw.csv. s1_08 now reads H2 power from it (Table 2 note b updated). About 10 minutes on two cores.

3 Nov 2026 (labels): paper drops the H1-H3 and R1/R3 codes. s1_08 table labels and notes now name the tests (synchrony, self-excitation, bloc slowing) and checks (large demonstrations, background flexibility). Internal result keys in the CSVs are unchanged.

6 Nov 2026 (appendix figure): s1_03 null-distribution figure relabelled for Appendix B (title "Figure B1"; panels Synchrony, Self-excitation, Bloc slowing; notes name the tests). The output file name FIGURE_A1_null_distributions is unchanged. Rerun on Windows so the self-excitation panel matches the paper's values (H2 differs by machine).

- 6 Nov 2026: added analysis/c_01_context_figures.py (Section 2.2 Figure 1, hub-and-spoke schematic; Figure 2, timeline of exit routes and observation windows). Outputs in output/concept/. Paper figures renumbered: aggregation experiment = Figure 3, rim formation = Figure 4, step-down = Figure 5.
- 6 Nov 2026 (later): c_01 restyled to the package palette (Figure 1 matches x_01 / paper Figure 4). Paper tables renumbered: new Table 1 = constitutional ladder (no code; from the 1977 Constitution); former Tables 1-6 are now Tables 2-7.
- 14 Nov 2026: c_01_context_figures.py added to the exhibits section of run_all.py (a full run now produces Figures 1-2). New a_04_exposure_totals.py (Table 2 exposure totals). Codebook label for the restricted domestic series corrected to "located in the USSR or a union republic", matching the series since 12 Oct 2026. Added the table of paper exhibits and their sources.
- 14 Nov 2026 (later): hand-coded sources revised so that none relies on Wikipedia. `sovereignty_declarations.csv` rebuilt (43 units): union-republic dates unchanged; RSFSR republics now follow Ross (2002, Table 2.1), which adds Khakassia, Karachai-Cherkessia, Mordovia and Dagestan and moves Tuva to 1 Nov 1990, Kabardino-Balkaria to 31 Jan 1991 and Adygea to 2 Jul 1991; Gagauzia dated to the proclamation of the Gagauz Republic, 19 Aug 1990 (previously the Gagauz ASSR congress, 12 Nov 1989); Yamalo-Nenets and Gorno-Badakhshan dropped (no documentary source found). `republic_elections_1990.csv`: sources and notes revised; Kyrgyzstan's first-session date cleared (unconfirmed), so seating is the chair's election, the same date as before. No election or seating anchor changed. Affects only the sub-republic and all-units declaration self-excitation rows (s2_04; not reported in the paper).
- 1 Dec 2026: b_02_aggregation_figure.py notes text cleaned (Figure 3): a stray script reference ("b_04 relaxes both") replaced with "the unpinned check (Table 6, Panel C) relaxes both"; en dashes in 1987–1991 and lags 1–2; serial comma. No result changed. Later the same day: paper Tables 6 and 7 swapped so tables are numbered in order of first mention (robustness = Table 6, detection = Table 7); crosswalk and Figure 3 note updated.

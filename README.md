# Beneath the Noise Floor

**Data and Methodology for Detecting Early Warning Signals and Lateral Cascades in the Soviet Collapse**

Michael V. Nahhas (2026). *Beneath the Noise Floor: Detecting Early Warning Signals and Lateral Cascades in the Soviet Collapse*. Working paper.

## About

This repository holds the full replication package for the paper. The paper asks whether instability that spreads between the units of a hub-and-spoke order is visible from the hub. It answers in three stages, using the collapse of the USSR (1987–1991):

1. **Stage 1. Aggregate early warning (H1).** Synchrony, self-excitation, and critical slowing down tests on Union-level daily event data. No statistically significant aggregate early-warning signal.
2. **Stage 2. Lateral propagation (H2).** A republic-week negative binomial model of Beissinger's demonstration data. Modest spillover between regionally linked republics: about a 12% rise in a republic's protest per doubling of its neighbors' protest (b = 0.159).
3. **Stage 3. The aggregation experiment (H3).** Simulations at the spillover strength estimated in Stage 2. The republic-level test detects the propagation that Union-level statistics rarely register; aggregate signals appear only at about twice that strength or in densely connected networks.

## Repository layout

```
Data/
  Data_Sources/
    README_REPLICATION.md       list of raw source files, where to get them, SHA-256 checksums
USSR_Analysis/
  Replication_Package/
    README.md                   full package documentation: every script, output, and paper exhibit
    00_run_replication.ipynb    runs everything, section by section, and checks key numbers
    run_all.py                  the same run from the command line
    environment.yml             conda environment (ussr_csd)
    build/                      build scripts and hand-coded inputs
    analysis/                   shared modules and analysis scripts
    output/                     results, tables, figures, and run logs
```

## Data

The raw source files are not included here. They are third-party datasets, and several are too large for GitHub. Download them from their original sources into `Data/Data_Sources/`. `Data/Data_Sources/README_REPLICATION.md` lists each file, its source, and its SHA-256 checksum. Each build script checks the checksums before it runs.

| Source | Used for |
|---|---|
| Beissinger, *Demonstrations and mass violent events in the USSR, 1987–1992* (Princeton University) | Domestic mobilization; republic panels (Stages 2 and 3) |
| Cline Center Historical Phoenix Event Data v1.3.0: BBC Summary of World Broadcasts, *New York Times*, *Wall Street Journal* (University of Illinois) | Legal and bloc channels; second-observer series (Stage 1) |
| Francisco, *European Protest and Coercion Data, 1980–1995* (University of Kansas) | Bloc states and Western controls |
| Mass Mobilization v16 (Clark & Regan, Harvard Dataverse) | Cross-check only |

The hand-coded inputs (sovereignty declarations, 1990 republic elections, actor roles, signals from Moscow) are included in `build/hand_coded/`, with their sources.

## Running the replication

1. Create the environment once: `conda env create -f environment.yml`
2. From `USSR_Analysis/Replication_Package/`, either open `00_run_replication.ipynb` in JupyterLab and run §0–§7 in order, or run `python run_all.py`.
3. Each script writes a log to `output/logs/`. The tables and figures alone can be rebuilt in seconds from the saved results: `python run_all.py s1_08 s2_08 b_05 a_03`.

A full run takes about 1.5–2 hours. Every simulation uses the fixed seed 20261005, so a rerun reproduces every reported number exactly.

## Citation

Nahhas, M. V. (2026). *Beneath the Noise Floor: Detecting Early Warning Signals and Lateral Cascades in the Soviet Collapse* [Working paper].

## Contact

Michael V. Nahhas ([github.com/mnahhas444](https://github.com/mnahhas444))

# Federated Intrusion Detection on 5G-NIDD (FedAvg vs. Coordinate-Wise Median)

Course project by Subhi Alloush and Bilal Abdul (Blekinge Institute of Technology).

This repository contains the report, Python experiment scripts, generated figures, and logged results for a binary intrusion detection study on the 5G-NIDD dataset. We compare weighted averaging (`FedAvg`) against coordinate-wise `median` aggregation across 10 simulated clients under three training label conditions:

- **Clean labels** (`clean`)
- **Random label errors** (`random`)
- **1-row label misalignment** (`misalignment`)

Training and validation use data from base station 1, while final evaluation runs on base station 2 (`60,000` test flows). In total there are 35 main runs (2 federated methods x 3 label conditions + 1 central baseline, across 5 paired seeds: `11, 29, 47, 71, 97`), plus a post-hoc reference check (`code/reference.py`).

> Note: `Report.pdf`, `läs_guide.pdf`, the LaTeX sources, and code comments are written in Swedish.

## Repository Structure

```text
.
├── Report.pdf            # Final IEEEtran report (Swedish)
├── läs_guide.pdf         # Reading and reproduction guide (Swedish)
├── requirements.txt      # Pinned Python dependencies (CPU, Python 3.12)
├── main.tex              # LaTeX source for Report.pdf
├── guide.tex             # LaTeX source for läs_guide.pdf
├── references.bib        # BibTeX references
├── code/
│   ├── prepare.py        # Verifies Combined.csv SHA-256, builds splits & client data
│   ├── train.py          # Runs the 35 federated/central training experiments
│   ├── plots.py          # Aggregates CSV metrics and generates figures & LaTeX table
│   ├── reference.py      # Post-hoc checks (central tree model & simple baselines)
│   └── verify_stations.py # Optional check of base-station boundary vs BTS_1/BTS_2
├── figures/              # Vector PDF figures used in the report
└── results/              # CSV/JSON metrics and generated LaTeX table (tabell_ut.tex)
```

All figures and result files used in the report are already included in `figures/` and `results/`, so you can read or recompile the report directly without downloading the dataset.

## Reproducing the Experiments

### 1. Download the Dataset

Download `Combined.csv` from the official 5G-NIDD archive on Fairdata:
- Dataset and user guide: <https://doi.org/10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361>

The scripts verify that `Combined.csv` matches this SHA-256 checksum:
```text
fa36f80859585f474504ca69eb951a079b35145537976c86b00aae3aab46ee59
```

### 2. Install Dependencies (Python 3.12, CPU)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Run the Pipeline

Run the scripts in order from the repository root:

```bash
python code/prepare.py /path/to/Combined.csv
python code/train.py
python code/plots.py
python code/reference.py
```

`prepare.py` creates `data/model_data.npz` and `data/test_seen_pattern.npy` locally (ignored by git) and writes summary files to `results/` and `figures/`. The subsequent scripts overwrite `results/` and `figures/` with the newly computed metrics and plots.

Optional base-station boundary check (requires `BTS_1.csv` and `BTS_2.csv` from the Fairdata archive):

```bash
python code/verify_stations.py /path/to/Combined.csv /path/to/BTS_1.csv /path/to/BTS_2.csv
```

## Building the Report from LaTeX

To recompile `main.tex` (or `guide.tex`) locally with `pdflatex` and `bibtex`:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

## Dataset Attribution

- **Dataset:** 5G-NIDD, Y. Siriwardhana et al., University of Oulu 5G Test Network
- **Official repository:** <https://doi.org/10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361>
- **Dataset paper:** <https://doi.org/10.1109/IEEEDATA.2025.3592888>
- **Dataset license:** Creative Commons Attribution 4.0 (CC BY 4.0) — <https://creativecommons.org/licenses/by/4.0/>

# Federated Intrusion Detection on 5G-NIDD (FedAvg vs. Coordinate-Wise Median)

Course project by **Subhi Alloush** and **Bilal Abdul** (Blekinge Institute of Technology).

This repository contains the IEEEtran report and reproducible Python experiment pipeline for a binary intrusion detection study on the **5G-NIDD** dataset. We compare weighted averaging (`FedAvg`) against coordinate-wise `median` aggregation across **10 simulated clients** under three training label conditions:

- **Clean labels** (`clean`)
- **Random label errors** (`random`)
- **1-row label misalignment** (`misalignment`)

Training and validation use traffic flows from **Base Station 1** (`80,000` train / `20,000` validation with gap buffers), while final evaluation runs strictly on **Base Station 2** (`60,000` test flows). The study executes **35 main runs** (2 federated methods × 3 label conditions + 1 central baseline, across 5 paired seeds: `11, 29, 47, 71, 97`), plus a post-hoc reference check (`code/reference.py`).

> **Note:** `Report.pdf` and inline code comments are written in Swedish. Key findings and reproduction instructions are summarized below in English.

## Key Results (Base Station 2 Test Set)

### Dataset Split

| Partition | Base Station | Benign Flows | Attack Flows | Total |
| :--- | :---: | ---: | ---: | ---: |
| Train | 1 | 45,392 | 34,608 | 80,000 |
| Validation | 1 | 10,711 | 9,289 | 20,000 |
| Test | 2 | 8,656 | 51,344 | 60,000 |

### Main Evaluation (Mean Across 5 Paired Seeds)

Under both noise conditions, 2 of 10 clients (`Client 1` and `Client 7`) received `458` mislabeled training rows (`0.57%` of all training flows; `2.81%` within the two affected clients) with identical error budgets and class balance.

| Label Condition | Method | F1 (%) | Recall (%) | False Positive Rate (%) |
| :--- | :--- | ---: | ---: | ---: |
| Clean labels | Central (MLP) | **46.0** | **30.1** | **3.4** |
| Clean labels | FedAvg | 42.2 | 27.1 | 6.1 |
| Clean labels | Median | 42.2 | 27.0 | 5.8 |
| Random errors | FedAvg | 42.2 | 27.0 | 6.0 |
| Random errors | Median | 42.2 | 27.1 | 5.8 |
| 1-row misalignment | FedAvg | 42.2 | 27.1 | 6.1 |
| 1-row misalignment | Median | 42.2 | 27.0 | 5.8 |

**Main takeaways:**
- **Small F1 difference, slightly fewer false alarms with Median:** At `458` mislabeled rows, neither aggregation rule showed a decisive F1 advantage (`+0.022` pp for Median under random noise; `-0.008` pp under misalignment), though Median consistently reduced average false positive rate by `0.18–0.29` pp.
- **Traffic-type generalization dominated overall recall:** Both federated methods detected **99.8%** of `HTTPFlood` (`7,895` flows) and **99.5–99.7%** of `SlowrateDoS` (`4,567` flows), but all 35 runs missed **100%** of the `34,814` `UDPFlood` flows on Base Station 2 (`67.8%` of all test attacks).
- **Post-hoc central tree reference:** A central `HistGradientBoostingClassifier` on the same 24 features reached **46.4% F1**, **30.3% recall**, and **1.1% FPR** on Base Station 2.

## Repository Structure

```text
.
├── Report.pdf               # Final IEEEtran report (Swedish)
├── requirements.txt         # Pinned Python dependencies (CPU, Python 3.12)
├── LICENSE                  # MIT License
└── code/
    ├── prepare.py           # Verifies Combined.csv SHA-256, builds splits & client data
    ├── train.py             # Runs the 35 federated/central training experiments
    ├── plots.py             # Aggregates CSV metrics and generates figures & LaTeX table
    ├── reference.py         # Post-hoc checks (central tree model & simple baselines)
    └── verify_stations.py   # Optional check of base-station boundary vs BTS_1/BTS_2
```

## Reproducing the Experiments

### 1. Download the Dataset

Download `Combined.csv` from the official 5G-NIDD archive on Fairdata:
- Dataset and user guide: <https://doi.org/10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361>

`code/prepare.py` verifies that `Combined.csv` matches the published SHA-256 checksum:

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

`prepare.py` creates `data/model_data.npz` and `data/test_seen_pattern.npy` locally (ignored by git) and writes summary CSVs and PDF figures to `results/` and `figures/`. The subsequent scripts populate `results/` and `figures/` with all evaluation metrics, paired differences, and vector plots.

Optional base-station boundary verification (requires `BTS_1.csv` and `BTS_2.csv` from the Fairdata archive):

```bash
python code/verify_stations.py /path/to/Combined.csv /path/to/BTS_1.csv /path/to/BTS_2.csv
```

## Dataset Attribution

- **Dataset:** 5G-NIDD, Y. Siriwardhana et al., University of Oulu 5G Test Network
- **Official repository:** <https://doi.org/10.23729/e80ac9df-d9fb-47e7-8d0d-01384a415361>
- **Dataset paper:** <https://doi.org/10.1109/IEEEDATA.2025.3592888>
- **Dataset license:** Creative Commons Attribution 4.0 (CC BY 4.0) — <https://creativecommons.org/licenses/by/4.0/>

## License

Code in this repository is licensed under the [MIT License](LICENSE).

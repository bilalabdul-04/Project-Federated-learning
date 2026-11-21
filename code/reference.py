"""Efteranalys på samma fasta urval: enkla larmregler och en central trädmodell.

Kör efter prepare.py. Referenserna ger perspektiv på huvudförsökets svaga
upptäcktsgrad. De ingår inte i de fem parade jämförelserna av aggregering.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from train import metrics

ROOT = Path(__file__).resolve().parents[1]


def main():
    with np.load(ROOT / "data/model_data.npz", allow_pickle=False) as data:
        X, y = data["X_train"], data["y_train"]
        # En enda inställning används, utan sökning över gränser eller parametrar.
        tree = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=31,
                    learning_rate=0.1, l2_regularization=1.0,
                    early_stopping=False, random_state=2026)
        tree.fit(X, y)
        # Identiska modellindata kan ha olika facit. Räkna förekomsten utan
        # att tolka en lika vektor som samma fysiska nätverkshändelse.
        overlap_rows = []
        for partition in ("train", "val", "test"):
            features = pd.DataFrame(data["X_" + partition])
            signatures = pd.util.hash_pandas_object(features, index=False)
            counts = pd.crosstab(signatures, data["y_" + partition])
            mixed = (counts[0] > 0) & (counts[1] > 0)
            overlap_rows.append(dict(split=partition, unique_patterns=len(counts),
                rows_in_mixed_patterns=int(counts.loc[mixed].to_numpy().sum()),
                minimum_errors_on_partition=int(counts.min(axis=1).sum())))
        pd.DataFrame(overlap_rows).to_csv(ROOT / "results/pattern_ambiguity.csv", index=False)
        rows = []
        for split in ("val", "test"):
            target = data["y_" + split]
            predictions = {
                "alltid_normal": np.zeros_like(target),
                "alltid_larm": np.ones_like(target),
                "centrala_trad": tree.predict(data["X_" + split]),
            }
            for name, answers in predictions.items():
                rows.append(dict(split=split, rule=name, **metrics(target, answers)))
    # Huvudförsökets resultat bevaras separat från efteranalysen.
    pd.DataFrame(rows).to_csv(ROOT / "results/reference_checks.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()

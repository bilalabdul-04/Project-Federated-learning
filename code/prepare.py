"""Prepare verified 5G-NIDD Combined.csv for a binary federated IDS study.

Run from any directory with: python code/prepare.py /path/to/Combined.csv
All analysis files are written under data/, results/ and figures/.
"""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
KNOWN_SHA = "fa36f80859585f474504ca69eb951a079b35145537976c86b00aae3aab46ee59"
NUMERIC = ["Dur", "SrcPkts", "DstPkts", "SrcBytes", "DstBytes", "sMeanPktSz",
           "dMeanPktSz", "SrcLoad", "DstLoad", "SrcLoss", "DstLoss", "SrcRate",
           "DstRate", "TcpRtt", "SynAck", "AckDat"]
SPLITS = ["train", "val", "test"]
CAPS = [80_000, 20_000, 60_000]
SEED = 2026


def inspect_raw(path):
    """Verify file checksum and compute row hashes ignoring the export index."""
    # Distributed rows contain no embedded line breaks. Offset, Seq and all
    # other original fields (including label columns) enter the signature.
    content_hash = hashlib.sha256()
    with path.open("rb") as stream:
        content_hash.update(stream.readline())
        def signatures():
            for line in stream:
                content_hash.update(line)
                record = line.split(b",", 1)[1].rstrip(b"\r\n")
                yield int.from_bytes(hashlib.blake2b(record, digest_size=8).digest(), "little")
        hashes = np.fromiter(signatures(), dtype=np.uint64)
    if content_hash.hexdigest() != KNOWN_SHA:
        raise ValueError("File SHA-256 differs from published Combined.csv. Check the file version.")
    return hashes


def make_partitions(frame):
    """Hold out BS2 for testing; insert gap buffers between train and val on BS1."""
    station = 1 + (frame["Unnamed: 0"].diff() < 0).cumsum().to_numpy()
    capture = 1 + (frame["Offset"].diff() < 0).cumsum().to_numpy()
    if len(np.unique(capture)) != 20 or (station == 1).sum() != 728316:
        raise ValueError("Capture boundaries do not match the expected archive.")
    parts = np.full(len(frame), "test", dtype="U5")
    for capture_id in np.unique(capture[station == 1]):
        ix = np.flatnonzero(capture == capture_id)
        chunks = np.array_split(ix, 20)
        parts[ix] = "train"
        # Validation windows are spread across each capture; a buffer of 10 %
        # of a chunk (at most 128 rows) on each side prevents boundary leakage.
        margin = min(128, max(1, len(ix) // 200))
        for chunk in [chunks[j] for j in (2, 7, 12, 17)]:
            parts[chunk] = "val"
            parts[chunk[0] - margin:chunk[0]] = "gap"
            parts[chunk[-1] + 1:chunk[-1] + 1 + margin] = "gap"
    return station, capture, parts


def draw_samples(frame, parts, keep):
    """Sample without replacement while preserving file order inside each split."""
    rng = np.random.default_rng(SEED)
    indexes = {}
    for name, limit in zip(SPLITS, CAPS):
        pool = np.flatnonzero((parts == name) & keep)
        chosen = np.sort(rng.choice(pool, size=min(limit, len(pool)), replace=False))
        indexes[name] = chosen
    return indexes


def transform(frame, indexes):
    """Fit all preprocessing statistics strictly on the selected training rows."""
    train = indexes["train"]
    numeric = frame[NUMERIC].to_numpy(dtype=np.float64)
    # Invalid or negative flow features become missing; log1p reduces skew.
    bad = ~np.isfinite(numeric) | (numeric < 0)
    numeric[bad] = np.nan
    np.log1p(numeric, out=numeric)
    med = np.nanmedian(numeric[train], axis=0)
    if np.any(~np.isfinite(med)):
        raise ValueError("A selected feature has no valid training values.")
    np.copyto(numeric, med, where=np.isnan(numeric))
    means = numeric[train].mean(0)
    stds = numeric[train].std(0)
    scales = np.where(stds > 0, stds, 1.0)
    # Shared scaling across clients is required when combining coordinate indices.
    protocol = frame.Proto.fillna("okänt").astype(str).to_numpy()
    categories = sorted(np.unique(protocol[train]))
    names = NUMERIC + ["Proto=" + p for p in categories] + ["Proto=annat"]
    X = {}
    for name, ix in indexes.items():
        # Unseen protocols fall into the catch-all category in validation and test.
        onehot = [protocol[ix] == p for p in categories] + [~np.isin(protocol[ix], categories)]
        X[name] = np.column_stack([(numeric[ix] - means) / scales, *onehot]).astype("float32")
        if not np.isfinite(X[name]).all():
            raise ValueError("Feature matrix contains non-finite values.")
    audit = pd.DataFrame({"feature": NUMERIC, "missing_or_invalid_raw": bad.sum(0),
                          "median_log_train": med, "mean_log_train": means, "scale_log_train": scales})
    return X, names, audit


def assign_clients(y):
    """Create ten simulated client partitions with varying attack proportions."""
    rng = np.random.default_rng(SEED + 1)
    weights = np.linspace(0.5, 1.5, 10)
    client = np.empty(len(y), dtype=np.int8)
    for value, w in [(0, weights[::-1]), (1, weights)]:
        where = np.flatnonzero(y == value)
        # Client allocation is fixed on the training set before any attack scenario.
        client[where] = rng.choice(10, size=len(where), p=w / w.sum())
    return client


def draw_plots(class_counts, clients, results, figures):
    """Save two vector figures of class and client distributions."""
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    shares = class_counts[SPLITS].div(class_counts[SPLITS].sum(axis=0), axis=1) * 100
    ax = shares.rename(columns=dict(zip(SPLITS, ["Train", "Validation", "Test"]))).plot.barh(
        figsize=(6.4, 4.1), color=["#234d68", "#78a3a4", "#ba6426"], width=0.76)
    ax.set(xlabel="Share of each sample (%)", ylabel="Traffic type")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=.22)
    plt.tight_layout()
    plt.savefig(figures / "class_distribution.pdf", bbox_inches="tight")
    plt.close()
    ax = clients[["benign", "attack"]].rename(columns={"benign": "Benign", "attack": "Attack"}).plot.bar(
        stacked=True, figsize=(5.5, 2.7), color=["#437d88", "#d18147"], rot=0)
    ax.set(xlabel="Simulated client (0–9)", ylabel="Training flows")
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(figures / "client_distribution.pdf", bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    data, results, figures = (ROOT / k for k in ["data", "results", "figures"])
    for directory in (data, results, figures):
        directory.mkdir(exist_ok=True, parents=True)
    hashes = inspect_raw(args.csv)
    metadata = ["Unnamed: 0", "Offset", "Proto", "Label", "Attack Type"]
    frame = pd.read_csv(args.csv, usecols=NUMERIC + metadata, low_memory=False)
    y = frame["Label"].map({"Benign": 0, "Malicious": 1})
    if y.isna().any() or not (y.eq(0) == frame["Attack Type"].eq("Benign")).all():
        raise ValueError("Unknown or inconsistent label column.")
    y = y.to_numpy(dtype=np.int8)
    stations, captures, parts = make_partitions(frame)
    # Exact raw duplicates within the same capture part are dropped; identical
    # legitimate packet patterns across parts are kept and measured below.
    keep = ~pd.DataFrame({"capture": captures, "hash": hashes}).duplicated().to_numpy()
    indexes = draw_samples(frame, parts, keep)
    X, names, audit = transform(frame, indexes)
    client = assign_clients(y[indexes["train"]])
    attack_type = frame["Attack Type"].astype(str).to_numpy()
    # Attack type per training row is needed to build the targeted poisoning attack.
    arrays = {"client_train": client, "attack_type_test": attack_type[indexes["test"]].astype("U"),
              "attack_type_train": attack_type[indexes["train"]].astype("U"),
              "feature_names": np.array(names)}
    for name, ix in indexes.items():
        arrays.update({f"X_{name}": X[name], f"y_{name}": y[ix], f"row_{name}": ix,
                       f"capture_{name}": captures[ix]})
    # Atomic write so downstream readers never see a partially written archive.
    temporary = data / "model_data.partial.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(data / "model_data.npz")
    counts = pd.DataFrame({"raw": frame["Attack Type"].value_counts()}).sort_index()
    for name, ix in indexes.items():
        counts[name] = pd.Series(attack_type[ix]).value_counts().reindex(counts.index, fill_value=0)
    counts.index.name = "type"
    clients = pd.crosstab(client, y[indexes["train"]]).rename(columns={0: "benign", 1: "attack"})
    clients.index.name = "client"
    counts.to_csv(results / "class_counts.csv")
    clients.to_csv(results / "client_counts.csv")
    audit.to_csv(results / "feature_audit.csv", index=False)
    pd.crosstab([stations, captures], parts, rownames=["station", "capture"]).to_csv(results / "split_counts.csv")
    train_signatures = pd.util.hash_pandas_object(pd.DataFrame(X["train"]), index=False)
    # Compare finished model feature vectors, not export row IDs.
    overlaps = {}
    for name, ix in indexes.items():
        signature = pd.util.hash_pandas_object(pd.DataFrame(X[name]), index=False)
        overlaps[name] = int(signature.isin(train_signatures).sum())
        if name == "test":
            np.save(data / "test_seen_pattern.npy", signature.isin(train_signatures).to_numpy())
    controls = {"raw_rows": len(frame), "raw_sha256": KNOWN_SHA, "raw_bytes": args.csv.stat().st_size,
                "raw_columns": len(pd.read_csv(args.csv, nrows=0).columns),
                "raw_station_counts": np.bincount(stations)[1:].tolist(),
                "capture_parts": int(captures.max()),
                "duplicate_rows_removed_within_capture": int((~keep).sum()),
                "split_pool_after_dedup": {name: int(np.sum((parts == name) & keep)) for name in [*SPLITS, "gap"]},
                "sampled": {name: len(ix) for name, ix in indexes.items()},
                "n_features": len(names), "features": names, "partition_seed": SEED, "client_seed": SEED + 1,
                "numeric_fields": NUMERIC, "client_attack_proportion": (clients.attack / clients.sum(1)).tolist(),
                "rows_with_feature_vector_seen_in_train": overlaps}
    (results / "data_summary.json").write_text(json.dumps(controls, indent=2), encoding="utf-8")
    draw_plots(counts, clients, results, figures)
    print(json.dumps(controls, indent=2), flush=True)


if __name__ == "__main__":
    main()

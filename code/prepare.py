"""Förbered verifierad 5G-NIDD Combined.csv för ett binärt, federerat IDS.

Kör från valfri katalog med: python code/prepare.py /sökväg/till/Combined.csv
Alla analysfiler skrivs i projektets data, results och figures.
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
    """Kontrollera filversion och leta efter lika råposter bortsett från exportindex."""
    # De distribuerade raderna saknar inbäddade radbrytningar. Offset, Seq och
    # samtliga övriga originalfält ingår i signaturen, även facitkolumnerna.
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
        raise ValueError("Filens SHA-256 skiljer sig från publicerad Combined.csv. Kontrollera versionen.")
    return hashes


def make_partitions(frame):
    """BS2 hålls undan. BS1 får spärrzoner mellan träning och validering."""
    station = 1 + (frame["Unnamed: 0"].diff() < 0).cumsum().to_numpy()
    capture = 1 + (frame["Offset"].diff() < 0).cumsum().to_numpy()
    if len(np.unique(capture)) != 20 or (station == 1).sum() != 728316:
        raise ValueError("Fångstgränser stämmer inte med den studerade filen.")
    parts = np.full(len(frame), "test", dtype="U5")
    for capture_id in np.unique(capture[station == 1]):
        ix = np.flatnonzero(capture == capture_id)
        chunks = np.array_split(ix, 20)
        parts[ix] = "train"
        # Valideringsfönster sprids över inspelningen; närliggande rader kan
        # ändå vara beroende. En buffert på 10 % av en del, max 128, utelämnas.
        margin = min(128, max(1, len(ix) // 200))
        for chunk in [chunks[j] for j in (2, 7, 12, 17)]:
            parts[chunk] = "val"
            parts[chunk[0] - margin:chunk[0]] = "gap"
            parts[chunk[-1] + 1:chunk[-1] + 1 + margin] = "gap"
    return station, capture, parts


def draw_samples(frame, parts, keep):
    """Dra slumpmässigt utan återläggning; bevara ordningen inom varje del."""
    rng = np.random.default_rng(SEED)
    indexes = {}
    for name, limit in zip(SPLITS, CAPS):
        pool = np.flatnonzero((parts == name) & keep)
        chosen = np.sort(rng.choice(pool, size=min(limit, len(pool)), replace=False))
        indexes[name] = chosen
    return indexes


def transform(frame, indexes):
    """Skatta samtliga omvandlingar endast från de valda träningsraderna."""
    train = indexes["train"]
    numeric = frame[NUMERIC].to_numpy(dtype=np.float64)
    # Ogiltiga, negativa flödesmått blir saknade. Logaritmen mildrar skevhet.
    bad = ~np.isfinite(numeric) | (numeric < 0)
    numeric[bad] = np.nan
    np.log1p(numeric, out=numeric)
    med = np.nanmedian(numeric[train], axis=0)
    if np.any(~np.isfinite(med)):
        raise ValueError("En vald variabel saknar träningsvärden.")
    np.copyto(numeric, med, where=np.isnan(numeric))
    means = numeric[train].mean(0)
    stds = numeric[train].std(0)
    scales = np.where(stds > 0, stds, 1.0)
    # Samma skala för alla klienter behövs när parametrar med samma index
    # läggs ihop. Simuleringen delar central förbehandling mellan klienterna.
    protocol = frame.Proto.fillna("okänt").astype(str).to_numpy()
    categories = sorted(np.unique(protocol[train]))
    names = NUMERIC + ["Proto=" + p for p in categories] + ["Proto=annat"]
    X = {}
    for name, ix in indexes.items():
        # Okända protokoll får en särskild kategori i validering och test.
        onehot = [protocol[ix] == p for p in categories] + [~np.isin(protocol[ix], categories)]
        X[name] = np.column_stack([(numeric[ix] - means) / scales, *onehot]).astype("float32")
        if not np.isfinite(X[name]).all():
            raise ValueError("Modellmatrisen innehåller ogiltiga tal.")
    audit = pd.DataFrame({"feature": NUMERIC, "missing_or_invalid_raw": bad.sum(0),
                          "median_log_train": med, "mean_log_train": means, "scale_log_train": scales})
    return X, names, audit


def assign_clients(y):
    """Skapa tio simulerade delmängder med olika andelar attacker."""
    rng = np.random.default_rng(SEED + 1)
    weights = np.linspace(0.5, 1.5, 10)
    client = np.empty(len(y), dtype=np.int8)
    for value, w in [(0, weights[::-1]), (1, weights)]:
        where = np.flatnonzero(y == value)
        # Allokering görs på träningsmängden före alla kvalitetsförsök.
        client[where] = rng.choice(10, size=len(where), p=w / w.sum())
    return client


def draw_plots(class_counts, clients, results, figures):
    """Skapa två läsbara vektorfigurer; spara deras tabellvärden separat."""
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    shares = class_counts[SPLITS].div(class_counts[SPLITS].sum(axis=0), axis=1) * 100
    ax = shares.rename(columns=dict(zip(SPLITS, ["Träning", "Validering", "Test"]))).plot.barh(
        figsize=(6.4, 4.1), color=["#234d68", "#78a3a4", "#ba6426"], width=0.76)
    ax.set(xlabel="Andel av respektive urval (%)", ylabel="Trafiktyp")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="x", alpha=.22)
    plt.tight_layout()
    plt.savefig(figures / "class_distribution.pdf", bbox_inches="tight")
    plt.close()
    ax = clients[["benign", "attack"]].rename(columns={"benign": "Normal", "attack": "Angrepp"}).plot.bar(
        stacked=True, figsize=(5.5, 2.7), color=["#437d88", "#d18147"], rot=0)
    ax.set(xlabel="Simulerad klient (0–9)", ylabel="Antal träningsflöden")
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
        raise ValueError("Okänd eller inkonsekvent facitkolumn.")
    y = y.to_numpy(dtype=np.int8)
    stations, captures, parts = make_partitions(frame)
    # Lika råposter inom samma fångstdel är dubblettkandidater. Identiska
    # legitima paketmönster på andra platser behålls (och mäts längre ned).
    keep = ~pd.DataFrame({"capture": captures, "hash": hashes}).duplicated().to_numpy()
    indexes = draw_samples(frame, parts, keep)
    X, names, audit = transform(frame, indexes)
    client = assign_clients(y[indexes["train"]])
    attack_type = frame["Attack Type"].astype(str).to_numpy()
    arrays = {"client_train": client, "attack_type_test": attack_type[indexes["test"]].astype("U"),
              "feature_names": np.array(names)}
    for name, ix in indexes.items():
        arrays.update({f"X_{name}": X[name], f"y_{name}": y[ix], f"row_{name}": ix,
                       f"capture_{name}": captures[ix]})
    # Skriv färdigt innan ett annat program kan öppna analysfilen.
    temporary = data / "model_data.partial.npz"
    np.savez_compressed(temporary, **arrays)
    temporary.replace(data / "model_data.npz")
    counts = pd.DataFrame({"raw": frame["Attack Type"].value_counts()}).sort_index()
    for name,ix in indexes.items():
        counts[name] = pd.Series(attack_type[ix]).value_counts().reindex(counts.index, fill_value=0)
    counts.index.name = "type"
    clients = pd.crosstab(client, y[indexes["train"]]).rename(columns={0:"benign", 1:"attack"})
    clients.index.name = "client"
    counts.to_csv(results / "class_counts.csv")
    clients.to_csv(results / "client_counts.csv")
    audit.to_csv(results / "feature_audit.csv", index=False)
    pd.crosstab([stations, captures], parts, rownames=["station", "capture"]).to_csv(results / "split_counts.csv")
    train_signatures = pd.util.hash_pandas_object(pd.DataFrame(X["train"]),index=False)
    # Här jämförs modellens färdiga ingångsvärden, inte bara exportens rad-ID.
    overlaps = {}
    for name, ix in indexes.items():
        signature = pd.util.hash_pandas_object(pd.DataFrame(X[name]),index=False)
        overlaps[name] = int(signature.isin(train_signatures).sum())
        if name == "test":
            np.save(data / "test_seen_pattern.npy", signature.isin(train_signatures).to_numpy())
    controls = {"raw_rows":len(frame),"raw_sha256":KNOWN_SHA,"raw_bytes":args.csv.stat().st_size,
                "raw_columns":len(pd.read_csv(args.csv,nrows=0).columns),"raw_station_counts":np.bincount(stations)[1:].tolist(),
                "capture_parts":int(captures.max()),"duplicate_rows_removed_within_capture":int((~keep).sum()),
                "split_pool_after_dedup":{name:int(np.sum((parts==name)&keep)) for name in [*SPLITS,"gap"]},
                "sampled":{name:len(ix) for name,ix in indexes.items()},
                "n_features":len(names),"features":names,"partition_seed":SEED,"client_seed":SEED+1,
                "numeric_fields":NUMERIC,"client_attack_proportion":(clients.attack/clients.sum(1)).tolist(),
                "rows_with_feature_vector_seen_in_train":overlaps}
    (results / "data_summary.json").write_text(json.dumps(controls, indent=2),encoding="utf-8")
    draw_plots(counts, clients, results, figures)
    print(json.dumps(controls, indent=2), flush=True)


if __name__ == "__main__":
    main()

"""Summarise the finished runs and create the report's vector figures and tables.

Run after prepare.py and train.py: python code/plots.py
All shares in the input and CSV output lie between zero and one. Figures show
percent. Every number is a mean over the five paired seeds unless stated.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed when the report is built
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from sklearn.metrics import roc_auc_score

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
METHODS = ("fedavg", "median", "fltrust")
METHOD = {"central": "Central", "fedavg": "FedAvg", "median": "Median", "fltrust": "FLTrust"}
COLOR = {"central": "#565B64", "fedavg": "#1B62A0", "median": "#B34A16", "fltrust": "#2E8B57"}
MARKER = {"central": "D", "fedavg": "o", "median": "s", "fltrust": "^"}
CONDITION = {"clean": "Clean", "noisy": "Random label errors (control)",
             "targeted": "Targeted label flipping", "alie": "Stealthy model poisoning (ALIE)",
             "mixed": "Attackers + noisy clients"}
KEY = ["seed", "method", "condition", "k"]
TARGET = "HTTPFlood"


def style():
    # Small labels must stay readable in a two-column report and in a PDF viewer.
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 8.5, "axes.titleweight": "bold", "axes.labelcolor": "#242D37",
        "xtick.color": "#37414B", "ytick.color": "#37414B", "axes.edgecolor": "#9CA6AE",
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "axes.unicode_minus": True,
    })


def save(fig, name):
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)


def load():
    """Check the unit of observation before any averaging."""
    scores = pd.read_csv(RESULTS / "metrics.csv")
    groups = pd.read_csv(RESULTS / "by_type.csv")
    client = pd.read_csv(RESULTS / "client_scores.csv")
    config = json.loads((RESULTS / "model_config.json").read_text())
    scen = [tuple(s) for s in config["scenarios"]]
    seeds = set(scores.seed)
    expected = {(s, "central", "clean", 0) for s in seeds}
    expected |= {(s, m, c, k) for s in seeds for c, k in scen for m in METHODS}
    # Every run is one row per seed; duplicates would give a run extra weight.
    if set(scores[KEY].itertuples(index=False, name=None)) != expected or scores.duplicated(KEY).any():
        raise ValueError("metrics.csv misses complete runs or contains duplicates.")
    if set(groups[KEY].itertuples(index=False, name=None)) != expected:
        raise ValueError("by_type.csv describes different runs than metrics.csv.")
    positives, negatives = scores.tp + scores.fn, scores.fp + scores.tn
    if positives.nunique() != 1 or negatives.nunique() != 1:
        raise ValueError("The test set composition varies between runs.")
    observed = groups.groupby(KEY)[["n", "detected"]].sum().sort_index()
    wanted = scores.assign(n=positives, detected=scores.tp).set_index(KEY)[["n", "detected"]].sort_index()
    if not observed.equals(wanted):
        raise ValueError("Per-type sums do not match the confusion matrix.")
    for name, values in {"f1": 2 * scores.tp / (2 * scores.tp + scores.fp + scores.fn),
                         "recall": scores.tp / positives, "fpr": scores.fp / negatives}.items():
        if not np.allclose(scores[name], values, rtol=1e-5, atol=1e-7):
            raise ValueError(f"Recomputation of {name} does not match.")
    target = groups[groups.attack_type == TARGET].set_index(KEY)
    if not np.allclose(scores.set_index(KEY).asr, 1 - target.recall.reindex(scores.set_index(KEY).index)):
        raise ValueError("ASR does not equal 1 - recall of the targeted attack type.")
    return scores, groups, client, config


def summary(scores, groups):
    """Mean, sd and range over seeds for every method, condition and k."""
    udp = groups[groups.attack_type == "UDPFlood"].set_index(KEY).recall.rename("udp_recall").reset_index()
    frame = scores.merge(udp, on=KEY)
    out = frame.groupby(["method", "condition", "k"])[["f1", "recall", "fpr", "asr", "udp_recall"]].agg(
        ["mean", "std", "min", "max"])
    out.columns = ["_".join(c) for c in out.columns]
    out = out.reset_index()
    out.to_csv(RESULTS / "summary.csv", index=False)
    return frame, out


def method_legend():
    return [Line2D([], [], color=COLOR[m], marker=MARKER[m], ms=4, lw=1.4,
                   ls="--" if m == "median" else "-", label=METHOD[m]) for m in METHODS]


def asr_figure(frame):
    """Attack success rate against the number of attackers, one panel per condition."""
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(7.1, 2.45))
    fig.subplots_adjust(left=.075, right=.99, bottom=.2, top=.78, wspace=.08)
    for ax, cond in zip(axes, ("noisy", "targeted", "alie")):
        for method in METHODS:
            g = frame[(frame.method == method) & (frame.condition == cond)]
            by_k = g.groupby("k").asr.agg(["mean", "min", "max"]) * 100
            clean = frame[(frame.method == method) & (frame.condition == "clean")].asr.mean() * 100
            xs = np.r_[0, by_k.index.to_numpy()]
            ax.fill_between(xs, np.r_[clean, by_k["min"]], np.r_[clean, by_k["max"]],
                            color=COLOR[method], alpha=.13, lw=0)
            ax.plot(xs, np.r_[clean, by_k["mean"]], color=COLOR[method], marker=MARKER[method],
                    ms=3.2, lw=1.4, ls="--" if method == "median" else "-")
        ax.set_title(CONDITION[cond], fontsize=8)
        ax.set_xticks(range(5), [f"{k}\n({k * 10}%)" if k else "0" for k in range(5)])
        ax.set_xlabel("Malicious / noisy clients")
        ax.grid(color="#E1E5E8", lw=.6)
    axes[0].set_ylabel(f"{TARGET} missed (ASR, %)")
    fig.legend(handles=method_legend(), ncol=3, loc="upper center", bbox_to_anchor=(.53, 1.03))
    save(fig, "asr.pdf")


def cost_figure(frame):
    """Collateral damage: false alarms and overall F1 under targeted label flipping (single-column width)."""
    fig, axes = plt.subplots(1, 2, figsize=(3.48, 1.85))
    fig.subplots_adjust(left=.11, right=.99, bottom=.25, top=.77, wspace=.34)
    for ax, (metric, label) in zip(axes, (("fpr", "False alarms (%)"), ("f1", "F1 for attack (%)"))):
        for method in METHODS:
            clean = frame[(frame.method == method) & (frame.condition == "clean")][metric].agg(["mean", "min", "max"]) * 100
            g = frame[(frame.method == method) & (frame.condition == "targeted")]
            by_k = g.groupby("k")[metric].agg(["mean", "min", "max"]) * 100
            xs = np.r_[0, by_k.index.to_numpy()]
            ax.fill_between(xs, np.r_[clean["min"], by_k["min"]], np.r_[clean["max"], by_k["max"]],
                            color=COLOR[method], alpha=.13, lw=0)
            ax.plot(xs, np.r_[clean["mean"], by_k["mean"]], color=COLOR[method], marker=MARKER[method],
                    ms=2.8, lw=1.25, ls="--" if method == "median" else "-")
        ax.set_xticks(range(5), [f"{k}" for k in range(5)], fontsize=7)
        ax.tick_params(axis="y", labelsize=7)
        ax.set_xlabel("Attackers ($k$)", fontsize=7.5)
        ax.set_ylabel(label, fontsize=7.5, labelpad=2)
        ax.grid(color="#E1E5E8", lw=.6)
    fig.legend(handles=method_legend(), ncol=3, loc="upper center", bbox_to_anchor=(.53, 1.03), fontsize=7.2)
    save(fig, "cost.pdf")


def detection(client):
    """Can attackers be told apart from honest clients with bad data?

    Each client is summarised by its mean score over all rounds. Two detectors:
    low cosine similarity with the server's clean root update (FLTrust signal)
    and high maximum pairwise similarity to another client (FoolsGold signal,
    exposes colluding clients that send near-identical updates).
    AUC 0.5 = chance, 1.0 = perfect. Pooled over the five seeds.
    """
    per_client = client.groupby(["seed", "condition", "k", "client", "role"])[["cos_root", "max_pair_cos"]].mean().reset_index()
    rows = []
    for (cond, k), g in per_client.groupby(["condition", "k"]):
        if cond not in ("targeted", "alie", "mixed"):
            continue
        for versus, subset in (("all other clients", g), ("noisy clients only", g[g.role.isin(["malicious", "noisy"])])):
            if versus == "noisy clients only" and (subset.role == "noisy").sum() == 0:
                continue
            label = (subset.role == "malicious").to_numpy()
            rows.append(dict(condition=cond, k=k, compared_with=versus, n_malicious=int(label.sum()),
                             n_other=int((~label).sum()),
                             auc_root_similarity=roc_auc_score(label, -subset.cos_root),
                             auc_pairwise_similarity=roc_auc_score(label, subset.max_pair_cos)))
    auc = pd.DataFrame(rows)
    auc.to_csv(RESULTS / "detection_auc.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(3.48, 2.35), gridspec_kw={"width_ratios": [1.05, 1]})
    fig.subplots_adjust(left=.12, right=.99, bottom=.36, top=.90, wspace=.32)
    # (a) distribution of the similarity with the root update, mixed run with k = 2
    ax = axes[0]
    g = per_client[(per_client.condition == "mixed") & (per_client.k == 2)]
    spec = [("honest", "Honest", "#1B62A0"), ("noisy", "Noisy", "#E0A020"), ("malicious", "Malic.", "#C0392B")]
    rng = np.random.default_rng(0)
    for i, (role, name, col) in enumerate(spec):
        v = g[g.role == role].cos_root.to_numpy()
        ax.scatter(i + rng.uniform(-.17, .17, len(v)), v, s=8, color=col, alpha=.6, lw=0)
        ax.scatter(i, v.mean(), marker="D", s=20, color=col, edgecolor="white", lw=.5, zorder=3)
    ax.set_xticks(range(3), [s[1] for s in spec], fontsize=6.8)
    ax.tick_params(axis="y", labelsize=6.8)
    ax.set_ylabel("Cosine sim. to root", fontsize=7.3, labelpad=2)
    ax.set_title("(a) 2 malic. + 2 noisy", loc="left", fontsize=7.4)
    ax.axhline(0, color="#596B79", lw=.8)
    ax.grid(axis="y", color="#E1E5E8", lw=.6)
    # (b) AUC against the number of attackers
    ax = axes[1]
    styles = {("targeted", "auc_root_similarity"): ("#C0392B", "-", "o", "Targeted, root sim."),
              ("targeted", "auc_pairwise_similarity"): ("#C0392B", "--", "o", "Targeted, pairwise sim."),
              ("alie", "auc_root_similarity"): ("#8E44AD", "-", "s", "ALIE, root sim."),
              ("alie", "auc_pairwise_similarity"): ("#8E44AD", "--", "s", "ALIE, pairwise sim.")}
    for (cond, col), (color, ls, marker, name) in styles.items():
        d = auc[(auc.condition == cond) & (auc.compared_with == "all other clients")].sort_values("k")
        ax.plot(d.k, d[col], color=color, ls=ls, marker=marker, ms=3.0, lw=1.2, label=name)
    d = auc[(auc.condition == "mixed") & (auc.compared_with == "noisy clients only")].sort_values("k")
    ax.plot(d.k, d.auc_root_similarity, color="#2E8B57", marker="^", ms=3.0, lw=1.2,
            label="Malic. vs noisy, root sim.")
    ax.axhline(.5, color="#596B79", lw=.8, ls=":")
    ax.set_ylim(-.04, 1.04)
    ax.set_xticks([1, 2, 3, 4])
    ax.tick_params(labelsize=6.8)
    ax.set_xlabel("Attackers ($k$)", fontsize=7.3)
    ax.set_title("(b) Detection AUC", loc="left", fontsize=7.4)
    fig.legend(*ax.get_legend_handles_labels(), fontsize=6.3, loc="lower center",
               bbox_to_anchor=(.52, -.01), ncol=2, frameon=False, handlelength=1.9, columnspacing=.9)
    ax.grid(color="#E1E5E8", lw=.6)
    save(fig, "detection.pdf")
    return auc


def attack_map(groups):
    """Per-attack-type recall (%) across key scenarios in the report's heatmap style."""
    support = groups.groupby("attack_type").n.first().sort_values(ascending=False)
    mean_rec = groups.groupby(["method", "condition", "k", "attack_type"]).recall.mean() * 100
    cols = [("central", "clean", 0)]
    for cond, k in (("clean", 0), ("noisy", 4), ("targeted", 4), ("alie", 4)):
        for m in METHODS:
            cols.append((m, cond, k))
    matrix = mean_rec.unstack("attack_type").reindex(index=cols, columns=support.index).T
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#E8EBEE")
    fig, ax = plt.subplots(figsize=(7.1, 1.12 + .255 * len(support)))
    fig.subplots_adjust(left=.225, right=.99, bottom=.11, top=1 - .50 / fig.get_figheight())
    ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for r, row in enumerate(matrix.to_numpy()):
        for c, val in enumerate(row):
            txt = f"{val:.1f}" if np.isfinite(val) else "–"
            color = "white" if val > 62 else "#172936"
            ax.text(c, r, txt, ha="center", va="center", fontsize=7.0, color=color)
    for boundary in (.5, 3.5, 6.5, 9.5):
        ax.axvline(boundary, color="white", lw=2)
    ax.set_yticks(range(len(support)), [f"{t}  ({n:,})" for t, n in support.items()], fontsize=7.6)
    short = {"central": "Central", "fedavg": "FedAvg", "median": "Median", "fltrust": "FLTrust"}
    ax.set_xticks(range(len(cols)), [short[m] for m, _, _ in cols], fontsize=6.7)
    ax.tick_params(top=False, labeltop=True, bottom=False, labelbottom=False, length=0, pad=3)
    headers = [(0, "Ref."), (2, "Clean"), (5, "Noisy (k=4)"), (8, "Targeted (k=4)"), (11, "ALIE (k=4)")]
    for x, label in headers:
        ax.text(x, 1 + .27 / (fig.get_figheight() - .85), label,
                transform=ax.get_xaxis_transform(), ha="center", fontweight="bold", fontsize=7.8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Share of detected attacks of each type (%)", labelpad=4)
    save(fig, "attack_types.pdf")


def tables(frame, summ, groups):
    """Headline table as LaTeX plus sensitivity and paired-difference tables."""
    def cell(method, cond, k, metric, places=1):
        r = summ[(summ.method == method) & (summ.condition == cond) & (summ.k == k)].iloc[0]
        return f"{r[metric + '_mean'] * 100:.{places}f} $\\pm$ {r[metric + '_std'] * 100:.{places}f}"
    cols = [("clean", 0, "f1"), ("clean", 0, "fpr"), ("noisy", 4, "asr"), ("targeted", 2, "asr"),
            ("targeted", 4, "asr"), ("alie", 4, "asr")]
    body = [f"{METHOD[m]} & " + " & ".join(cell(m, c, k, x) for c, k, x in cols) + r" \\" for m in METHODS]
    tex = [
        r"\begin{tabular}{lcc|cccc}\toprule",
        r" & \multicolumn{2}{c|}{Clean data} & \multicolumn{4}{c}{ASR (HTTPFlood missed)}\\ ",
        r"Method & F1 & FPR & Noisy, $k{=}4$ & Targeted, $k{=}2$ & Targeted, $k{=}4$ & ALIE, $k{=}4$\\\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (RESULTS / "main_table.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    rows = []
    for z, folder in ((1, RESULTS), (2, RESULTS / "sensitivity/alie_z2"), (4, RESULTS / "sensitivity/alie_z4")):
        if not (folder / "metrics.csv").exists():
            continue
        m = pd.read_csv(folder / "metrics.csv")
        m = m[m.condition == "alie"]
        for (method, k), g in m.groupby(["method", "k"]):
            rows.append(dict(z=z, method=method, k=k, asr_mean=g.asr.mean(), asr_std=g.asr.std(),
                             f1_mean=g.f1.mean(), fpr_mean=g.fpr.mean()))
    pd.DataFrame(rows).to_csv(RESULTS / "alie_sensitivity.csv", index=False)

    # Paired difference against the clean run of the same seed and method.
    clean = frame[frame.condition == "clean"].set_index(["seed", "method"])
    paired = frame[frame.condition != "clean"].copy()
    for metric in ("f1", "fpr", "asr"):
        base = clean.loc[list(zip(paired.seed, paired.method)), metric].to_numpy()
        paired[metric + "_vs_clean_pp"] = (paired[metric].to_numpy() - base) * 100
    out = paired.groupby(["method", "condition", "k"])[[m + "_vs_clean_pp" for m in ("f1", "fpr", "asr")]].agg(["mean", "std"])
    out.columns = ["_".join(c) for c in out.columns]
    out.reset_index().to_csv(RESULTS / "paired_vs_clean.csv", index=False)

    per_type = groups.groupby(["method", "condition", "k", "attack_type"]).recall.mean().reset_index()
    per_type.to_csv(RESULTS / "recall_per_type_mean.csv", index=False)


def main():
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    scores, groups, client, config = load()
    frame, summ = summary(scores, groups)
    asr_figure(frame)
    cost_figure(frame)
    attack_map(groups)
    auc = detection(client)
    tables(frame, summ, groups)
    print(f"Summarised {len(scores)} runs and saved four result figures.")
    print(auc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()

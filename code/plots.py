"""Sammanställ genomförda körningar och skapa rapportens vektorgrafik.

Kör efter prepare.py och train.py: python code/plots.py
Alla andelar i indata och CSV-utdata ligger mellan noll och ett.
Figurerna visar procent. Parskillnader visas i procentenheter.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Ingen bildskärm behövs när rapporten byggs.
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, FuncFormatter
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
FIGURES = PROJECT / "figures"
CONDITIONS = ("clean", "random", "misalignment")
METHODS = ("fedavg", "median")
CONDITION = {"clean": "Rena data", "random": "Slumpfel", "misalignment": "Radförskjutning"}
METHOD = {"central": "Central", "fedavg": "FedAvg", "median": "Median"}
COLOR = {"central": "#565B64", "fedavg": "#1B62A0", "median": "#B34A16"}
MARKER = {"central": "D", "fedavg": "o", "median": "s"}
RATE = {"f1": "F1 för angrepp", "recall": "Upptäckta angrepp", "fpr": "Falsklarm"}
KEY = ["seed", "method", "condition"]
GROUP = ["method", "condition"]
ORDER = [("central", "clean")] + [(method, cond) for cond in CONDITIONS for method in METHODS]


def decimal(number, places=1):
    """Visa svenska decimaltecken i rapporten, oberoende av operativsystemet."""
    return f"{number:.{places}f}".replace(".", ",")


def style():
    # Små etiketter ska vara läsbara både i tvåspaltsrapport och i en PDF-läsare.
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8,
        "axes.titlesize": 9, "axes.titleweight": "bold", "axes.labelcolor": "#242D37",
        "xtick.color": "#37414B", "ytick.color": "#37414B", "axes.edgecolor": "#9CA6AE",
        "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "pdf.fonttype": 42, "axes.unicode_minus": True,
    })


def load():
    """Kontrollera observationsenheten innan medelvärden och parskillnader tas."""
    scores = pd.read_csv(RESULTS / "metrics.csv")
    curves = pd.read_csv(RESULTS / "curves.csv")
    groups = pd.read_csv(RESULTS / "by_type.csv")
    seeds = set(scores["seed"])
    expected = {(seed, method, cond) for seed in seeds for method, cond in ORDER}

    # Varje rad är en körning på ett givet frö; dubbletter skulle ge den extra vikt.
    if set(scores[KEY].itertuples(index=False, name=None)) != expected or scores.duplicated(KEY).any():
        raise ValueError("Resultatfilen saknar hela körningar eller innehåller dubbla rader.")
    if curves.duplicated(KEY + ["round"]).any() or groups.duplicated(KEY + ["attack_type"]).any():
        raise ValueError("En valideringsrunda eller attacktyp förekommer två gånger i samma körning.")
    for frame in (curves, groups):
        if set(frame[KEY].itertuples(index=False, name=None)) != expected:
            raise ValueError("Innehållet i resultatfilerna beskriver olika försök.")

    # Varje metod ska bedömas på samma antal normala exempel och intrång.
    positives = scores["tp"] + scores["fn"]
    negatives = scores["fp"] + scores["tn"]
    if positives.nunique() != 1 or negatives.nunique() != 1:
        raise ValueError("Antalet exempel i testmängden varierar mellan körningarna.")
    if (groups.groupby("attack_type").n.nunique() != 1).any():
        raise ValueError("Testmängdens sammansättning varierar mellan försök.")
    observed = groups.groupby(KEY)[["n", "detected"]].sum().sort_index()
    expected_counts = scores.assign(n=positives, detected=scores.tp).set_index(KEY)[["n", "detected"]]
    if not observed.equals(expected_counts.sort_index()):
        raise ValueError("Summering per attacktyp stämmer inte med testets förväxlingsmatris.")

    # Kontrollera att de mått som blir huvudresultat stämmer med grundräkningarna.
    recomputed = {
        "f1": 2 * scores.tp / (2 * scores.tp + scores.fp + scores.fn),
        "recall": scores.tp / positives, "fpr": scores.fp / negatives,
    }
    for metric, values in recomputed.items():
        if not np.allclose(scores[metric], values, rtol=1e-5, atol=1e-7):
            raise ValueError(f"Kontrollräkningen av {metric} stämmer inte.")
    return scores, curves, groups


def tables(scores, attack_groups):
    """Separera måtten för en typisk körning från spridningen mellan körningar."""
    fields = ["accuracy", "precision", "recall", "f1", "fpr"]
    summary = scores.groupby(GROUP)[fields].agg(["mean", "std", "min", "max"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary = summary.reindex(pd.MultiIndex.from_tuples(ORDER, names=GROUP))
    summary["n_seeds"] = scores.groupby(GROUP).size()
    summary.to_csv(RESULTS / "tabell_ut.csv")

    # I den tryckta resultattabellen visas medelvärden i procent; variationen finns i figuren.
    rows = [r"\begin{tabular}{@{}llrrr@{}}", r"\hline", r"Träningsdata & Metod & F1 & Recall & Falsklarm \\", r"\hline"]
    for (method, cond), row in summary.iterrows():
        percentages = [decimal(100 * row[metric + "_mean"]) for metric in RATE]
        rows.append(" & ".join([CONDITION[cond], METHOD[method], *percentages]) + r" \\")
    rows.extend([r"\hline", r"\end{tabular}"])
    (RESULTS / "tabell_ut.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")

    # Dra bort de två metodernas värden INOM samma frö. Båda har då samma förutsättningar.
    indexed = scores.set_index(KEY)[fields]
    paired = (indexed.xs("median", level="method") - indexed.xs("fedavg", level="method")) * 100
    paired.columns = [metric + "_diff_pp" for metric in fields]
    paired = paired.reset_index().sort_values(["condition", "seed"])
    paired.to_csv(RESULTS / "parskillnader.csv", index=False)

    # En metod kan ha bäst F1 även innan träningsdata störs. Jämför därför
    # varje metod med dess EGET rena utgångsläge på exakt samma slumpfrö.
    cost_rows = []
    for seed, seed_scores in scores.groupby("seed"):
        by_scenario = seed_scores.set_index(GROUP)[fields]
        for method in METHODS:
            baseline = by_scenario.loc[(method, "clean")]
            for cond in ("random", "misalignment"):
                changes = 100 * (by_scenario.loc[(method, cond)] - baseline)
                cost_rows.append({"seed": seed, "method": method, "condition": cond,
                                  **{name + "_change_pp": changes[name] for name in fields}})
    costs = pd.DataFrame(cost_rows)
    costs.to_csv(RESULTS / "felkostnad.csv", index=False)
    # Skillnaden mellan metodernas förändringar jämför deras känslighet.
    indexed_costs = costs.set_index(KEY)
    protection = indexed_costs.xs("median", level="method") - indexed_costs.xs("fedavg", level="method")
    protection.rename(columns=lambda col: col.replace("_change_pp", "_diff_in_diff_pp")).to_csv(
        RESULTS / "robusthet.csv")

    # n för en attacktyp är antalet testexempel EN gång. Samma testmängd återkommer med varje frö.
    per_type = attack_groups.groupby(GROUP + ["attack_type"], as_index=False).agg(
        n=("n", "first"), recall_mean=("recall", "mean"),
        recall_min=("recall", "min"), recall_max=("recall", "max"),
        n_seeds=("seed", "nunique"),
    )
    per_type.to_csv(RESULTS / "per_typ_medel.csv", index=False)
    return paired, per_type


def method_legend(methods):
    return [Line2D([], [], marker=MARKER[m], color=COLOR[m], lw=1.4,
                   markersize=4.2, label=METHOD[m]) for m in methods]


def percent_ticks(axis):
    # Använd decimal komma även när Matplotlib själv väljer axelintervall.
    axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}".replace(".", ",")))


def save(fig, name):
    fig.savefig(FIGURES / name, facecolor="white", metadata={"Creator": "5G-NIDD projektanalys"})
    plt.close(fig)


def outcome(scores):
    """Tre paneler gör att F1, upptäckta angrepp och falsklarm får rätt nämnare."""
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(7.0, 2.57))
    fig.subplots_adjust(left=.165, right=.98, top=.77, bottom=.21, wspace=.14)
    levels = {"clean": 2.35, "random": 1.25, "misalignment": .15}
    for ax, (metric, title) in zip(axes, RATE.items()):
        for (method, cond), sample in scores.groupby(GROUP):
            if method == "central":
                y = 3.55
            else:
                y = levels[cond] + (.14 if method == "fedavg" else -.14)
            values = 100 * sample[metric]
            # Streckets ändar är observerade min/max över frön, inte konfidensgränser.
            ax.plot([values.min(), values.max()], [y, y], color=COLOR[method], lw=1.8)
            ax.plot([values.min(), values.max()], [y, y], ls="", marker="|", ms=6, color=COLOR[method])
            ax.plot(values.mean(), y, marker=MARKER[method], ms=4.3, color=COLOR[method])
        ax.set_title(title, pad=5)
        ax.set_xlabel("Procent")
        ax.set_ylim(-.35, 4.05)
        ax.set_xlim(-2, 102)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(length=2, labelsize=7.5)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DFE4E8", lw=.6)
        ax.axhline(2.98, color="#CAD0D5", lw=.7)
    axes[0].set_yticks([3.55, 2.35, 1.25, .15], ["Central referens", *CONDITION.values()])
    fig.legend(handles=method_legend(("central", *METHODS)), loc="upper center", ncol=3,
               bbox_to_anchor=(.54, 1.01))
    save(fig, "utfall.pdf")


def learning_curves(curves):
    """Följ utvecklingen på valideringsmängden under träningen; testdata ingår inte."""
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(7, 2.55))
    fig.subplots_adjust(left=.079, right=.982, bottom=.22, top=.76, wspace=.14)
    for ax, cond in zip(axes, CONDITIONS):
        for method in METHODS:
            group = curves[(curves.method == method) & (curves.condition == cond)]
            band = group.groupby("round").val_f1.agg(["mean", "min", "max"]).sort_index() * 100
            x = band.index.to_numpy()
            ax.fill_between(x, band["min"], band["max"], color=COLOR[method], alpha=.14, linewidth=0)
            ax.plot(x, band["mean"], lw=1.35, color=COLOR[method],
                    ls="-" if method == "fedavg" else "--",
                    marker=MARKER[method], ms=2.2, markevery=max(1, len(x) // 6))
        ax.set_title(CONDITION[cond])
        ax.set_xlabel("Träningsrunda")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.set_axisbelow(True)
        ax.grid(color="#DFE4E8", lw=.6)
    axes[0].set_ylabel("F1 på validering (%)")
    percent_ticks(axes[0].yaxis)
    fig.legend(handles=method_legend(METHODS), ncol=2, loc="upper center",
               bbox_to_anchor=(.52, 1.02))
    save(fig, "kurvor.pdf")


def attack_map(per_type):
    """Samma klassordning och skala för alla metoder gör sällsynta klasser synliga."""
    support = per_type.groupby("attack_type").n.first().sort_values(ascending=False)
    matrix = (per_type.pivot(index="attack_type", columns=GROUP, values="recall_mean")
              .reindex(index=support.index, columns=ORDER) * 100)
    # Ett saknat testunderlag får inte förvandlas till en uppmätt nolla.
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad("#E8EBEE")
    fig, ax = plt.subplots(figsize=(7, 1.22 + .31 * len(support)))
    # Lämna plats för de fullständiga engelska attacknamnen i datafilen samt n.
    fig.subplots_adjust(left=.247, right=.986, bottom=.115, top=1 - .53/fig.get_figheight())
    ax.imshow(np.ma.masked_invalid(matrix.to_numpy()), cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for r, row in enumerate(matrix.to_numpy()):
        for c, value in enumerate(row):
            label = decimal(value) if np.isfinite(value) else "–"
            color = "white" if value > 65 else "#172936"
            ax.text(c, r, label, ha="center", va="center", fontsize=8.2, color=color)
    for boundary in (.5, 2.5, 4.5):
        ax.axvline(boundary, color="white", lw=2)
    ax.set_yticks(range(len(support)), [f"{t}  ({n:,})".replace(",", " ") for t, n in support.items()])
    ax.set_xticks(range(len(ORDER)), [METHOD[m] for m, _ in ORDER])
    ax.tick_params(top=False, labeltop=True, bottom=False, labelbottom=False, length=0, pad=3)
    for x, label in zip((0, 1.5, 3.5, 5.5), ("Referens", *CONDITION.values())):
        ax.text(x, 1 + .29 / (fig.get_figheight() - .9), label,
                transform=ax.get_xaxis_transform(), ha="center", fontweight="bold", fontsize=8)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Andel upptäckta angrepp av respektive typ (%)", labelpad=5)
    save(fig, "attacktyper.pdf")


def paired_plot(paired):
    """Jämför metoderna parvis på samma data; ett lägre värde är önskvärt för falsklarm."""
    fig, axes = plt.subplots(3, 1, figsize=(3.45, 4.0), sharex=True)
    fig.subplots_adjust(left=.293, right=.965, bottom=.14, top=.932, hspace=.65)
    limit = max(0.15, np.max(abs(paired[[key + "_diff_pp" for key in RATE]].to_numpy())) * 1.10)
    for ax, (key, title) in zip(axes, RATE.items()):
        for i, cond in enumerate(CONDITIONS):
            diff = paired.loc[paired.condition == cond, key + "_diff_pp"].to_numpy()
            # Jitter i höjdled har ingen statistisk betydelse. Det skiljer överlappande frön åt.
            jitter = np.linspace(-.19, .19, len(diff)) if len(diff) > 1 else [0.]
            ax.scatter(diff, i + np.asarray(jitter), s=13, color="#7793A9", zorder=3)
            ax.scatter(np.mean(diff), i, marker="D", facecolor="#182E40",
                       edgecolor="white", linewidth=.4, s=21, zorder=4)
        ax.set_yticks(range(len(CONDITIONS)), CONDITION.values(), fontsize=7)
        ax.set_title(title, loc="left", pad=1, fontsize=8)
        ax.set_ylim(2.48, -.48)
        ax.set_xlim(-limit, limit)
        ax.axvline(0, color="#596B79", lw=1)
        ax.grid(axis="x", color="#E1E5E8", lw=.6)
        ax.tick_params(length=2)
    axes[-1].set_xlabel("Median − FedAvg (procentenheter)", fontsize=8)
    axes[-1].xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
    percent_ticks(axes[-1].xaxis)
    save(fig, "parskillnader.pdf")


def alert_value(scores):
    """Räkneexempel om basfrekvens, med fasta testuppmätta villkorliga felfrekvenser.

    Detta är inte en skattning av trafikblandningen i ett operatörsnät.
    För varje antagen andel angrepp, p, räknas först befogade larm och falsklarm
    per 10 000 flöden. Deras förhållande anger hur stor andel larm som är befogade.
    """
    assumptions = np.unique(np.r_[np.geomspace(.001, .5, 70), [.001, .01, .1, .5]])
    records = []
    for row in scores.itertuples(index=False):
        for prevalence in assumptions:
            valid = 10000 * prevalence * row.recall
            false = 10000 * (1 - prevalence) * row.fpr
            fraction = valid / (valid + false) if valid + false > 0 else np.nan
            records.append({"seed": row.seed, "method": row.method, "condition": row.condition,
                            "assumed_prevalence": prevalence, "expected_tp_per_10000": valid,
                            "expected_fp_per_10000": false, "projected_precision": fraction})
    scenarios = pd.DataFrame(records)
    scenarios.to_csv(RESULTS / "basfrekvens.csv", index=False)

    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(7, 2.58))
    fig.subplots_adjust(left=.082, right=.982, bottom=.23, top=.755, wspace=.13)
    for ax, cond in zip(axes, CONDITIONS):
        for method in METHODS:
            group = scenarios[(scenarios.method == method) & (scenarios.condition == cond)]
            band = group.groupby("assumed_prevalence").projected_precision.agg(["min", "max", "mean"]) * 100
            # Medel av frövisa beräkningar: kvoten av medelvärden kan bli annorlunda.
            xx = band.index.to_numpy() * 100
            ax.fill_between(xx, band["min"], band["max"], color=COLOR[method], alpha=.14, lw=0)
            ax.plot(xx, band["mean"], color=COLOR[method], lw=1.4, marker=MARKER[method],
                    ms=2.6, markevery=12, ls="-" if method == "fedavg" else "--")
        ax.set_xscale("log")
        ax.set_ylim(-2, 102)
        ax.set_title(CONDITION[cond])
        ax.set_xticks([.1, 1, 10, 50], ["0,1", "1", "10", "50"])
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.minorticks_off()
        ax.set_xlabel("Antagen andel angrepp (%)")
        ax.grid(color="#DFE4E8", lw=.6)
    axes[0].set_ylabel("Befogade larm (%)")
    fig.legend(handles=method_legend(METHODS), ncol=2, loc="upper center", bbox_to_anchor=(.52, 1.02))
    save(fig, "larmvarde.pdf")


def main():
    style()
    FIGURES.mkdir(parents=True, exist_ok=True)
    scores, curves, groups = load()
    paired, per_type = tables(scores, groups)
    outcome(scores)
    learning_curves(curves)
    attack_map(per_type)
    paired_plot(paired)
    alert_value(scores)
    print(f"Sammanställde {len(scores)} körningar och sparade fem resultatfigurer.")


if __name__ == "__main__":
    main()

"""Träna och utvärdera referensmodeller och två federerade regler.

Kör efter prepare.py från projektets rot med python code/train.py.
Alla ingrepp nedan simulerar fel i databehandling av en kopia av träningsfacit.
Validering och test läser alltid de ursprungliga etiketterna.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits


# Förbestämda inställningar. Fröna beskriver variation i viktstart och stickprov.
ROOT = Path(__file__).resolve().parents[1]
SEEDS = [11, 29, 47, 71, 97]
ROUNDS = 12
WIDTH = 16
STEP = 0.04
BATCH = 128
ROUND_BUDGET = 32768
QUALITY_SEED = 2026
BLOCK = 64
CLIENTS = 10
METHODS = ("fedavg", "median")
CONDITIONS = ("clean", "random", "misalignment")


def quality_controls(y, client_rows):
    """Skapa en lokal synkroniseringsstörning och en lika stor slumpkontroll."""
    rng = np.random.default_rng(QUALITY_SEED)
    # Samma två klienter för hela studien; valet beror inte på data eller utfall.
    affected = sorted(rng.choice(CLIENTS, size=2, replace=False).tolist())
    shifted = y.copy()
    random_errors = y.copy()
    for client in affected:
        rows = client_rows[client]
        # Om två tabeller har förskjutits en rad inom en leverans kopplas fel
        # facit till en del av raderna. Cirkuleringen bevarar klassantalen.
        for start in range(0, len(rows), BLOCK):
            block = rows[start:start + BLOCK]
            shifted[block] = np.roll(y[block], 1)
        # Omfördela de redan observerade etiketterna slumpmässigt inom vardera
        # ursprungsklassen. Det ger exakt samma felbudget och klassbalans.
        for original in (0, 1):
            same_class_rows = rows[y[rows] == original]
            random_errors[same_class_rows] = rng.permutation(shifted[same_class_rows])

    labels = {"clean": y, "random": random_errors, "misalignment": shifted}
    for rows in client_rows:
        assert np.sum(y[rows] != shifted[rows]) == np.sum(y[rows] != random_errors[rows])
        assert y[rows].sum() == shifted[rows].sum() == random_errors[rows].sum()
    return labels, affected


def initial_model(n_features, seed):
    """Små oberoende startvikter, samma viktstart för varje parvis jämförelse."""
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, np.sqrt(2 / n_features), (n_features, WIDTH)).astype('f')
    outgoing = rng.normal(0, np.sqrt(1 / WIDTH), WIDTH).astype('f')
    return (weights, np.zeros(WIDTH, dtype='f'), outgoing, np.zeros(1, dtype='f'))


def train_pass(model, X, y, rows):
    """En lokal eller central följd av SGD-steg för binär korsentropi."""
    # Varje klient börjar med en egen kopia av den globala modellen.
    w1, b1, w2, b2 = (p.copy() for p in model)
    for start in range(0, len(rows), BATCH):
        ids = rows[start:start + BATCH]
        features = X[ids]
        # Framåtberäkning: ReLU låter positiva signaler passera genom dolda lagret.
        hidden = np.maximum(features @ w1 + b1, 0)
        scores = hidden @ w2 + b2
        # Sannolikhet minus facit ger korsentropins derivata med avseende på logit.
        residual = (expit(scores) - y[ids]) / len(ids)
        hidden_gradient = (residual[:, None] * w2) * (hidden > 0)
        # Alla derivator avser vikterna före det aktuella steget.
        w2 -= STEP * (hidden.T @ residual)
        b2 -= STEP * residual.sum()
        w1 -= STEP * (features.T @ hidden_gradient)
        b1 -= STEP * hidden_gradient.sum(axis=0)
    return (w1, b1, w2, b2)


def combine(models, weights, method):
    """Servern kombinerar varje modellparameter separat efter en lokal omgång."""
    combined = []
    for layer_parameters in zip(*models):
        values = np.stack(layer_parameters)
        if method == "fedavg":
            # Viktningen avser antalet tillgängliga träningsrader per klient.
            pooled = np.average(values, weights=weights, axis=0)
        else:
            # För tio värden använder numpy medelvärdet av de två mittersta.
            pooled = np.median(values, axis=0)
        combined.append(pooled.astype('f'))
    return tuple(combined)


def rounds_for_seed(client_rows, seed):
    """Dra samma lokala stickprov för alla metoder i samma runda och frö."""
    client_sizes = np.array([len(rows) for rows in client_rows])
    fraction = min(1., ROUND_BUDGET / client_sizes.sum())
    quotas = np.maximum(1, np.rint(fraction * client_sizes).astype(int))
    for round_id in range(1, ROUNDS + 1):
        rng = np.random.default_rng([seed, round_id, 104])
        # Dragning utan återläggning inom en runda. Rader kan återkomma nästa runda.
        draws = [rng.choice(rows, size=count, replace=False)
                 for rows, count in zip(client_rows, quotas)]
        # Referensen tränas på exakt samma rader men kan blanda mellan klienterna.
        pooled_order = rng.permutation(np.concatenate(draws))
        yield round_id, draws, pooled_order


def logits(model, X):
    """Beräkna i block för att hålla minnesanvändningen begränsad."""
    w1, b1, w2, b2 = model
    output = np.empty(len(X), dtype='f')
    for start in range(0, len(X), 32768):
        block = X[start:start + 32768]
        output[start:start + len(block)] = np.maximum(block @ w1 + b1, 0) @ w2 + b2
    if not np.isfinite(output).all():
        raise FloatingPointError("Modellen gav ett icke-ändligt resultat")
    return output


def metrics(y, predicted):
    """Räkna förväxlingsmatris och operativa mått; larm är positiv klass."""
    tn, fp, fn, tp = np.bincount(2 * y.astype(int) + predicted.astype(int), minlength=4)
    def ratio(a, b):
        return a / b if b else 0.
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                accuracy=ratio(tn + tp, len(y)), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                fpr=ratio(fp, fp + tn))


def run_study(archive, destination):
    with np.load(archive, allow_pickle=False) as ds:
        X, Xv, Xt = [np.ascontiguousarray(ds['X_' + s], dtype='f')
                     for s in ('train', 'val', 'test')]
        y, yv, yt = [np.asarray(ds['y_' + s], dtype=np.int8)
                     for s in ('train', 'val', 'test')]
        client = ds['client_train']
        attack = ds['attack_type_test'].astype(str)
        # I äldre exporter antas att inläsaren redan sorterat i filens radordning.
        row_order = ds['row_train'] if 'row_train' in ds.files else np.arange(len(y))
    # Skilj på tidigare sedda och nya mönster utan att använda testet vid träning.
    seen = np.load(archive.with_name("test_seen_pattern.npy"), allow_pickle=False)
    assert seen.dtype == bool and seen.shape == yt.shape
    pattern_rows = []
    for matrix, truth in ((X, y), (Xv, yv), (Xt, yt)):
        assert matrix.ndim == 2 and matrix.shape == (len(truth), X.shape[1])
        assert np.array_equal(np.unique(truth), [0, 1]) and np.isfinite(matrix).all()
    assert len(client) == len(X) and len(attack) == len(yt)
    assert np.array_equal(np.unique(client), np.arange(CLIENTS))

    # Ordna de lokala träningsraderna enligt deras position i originalfilen.
    client_rows = []
    for i in range(CLIENTS):
        rows = np.flatnonzero(client == i)
        client_rows.append(rows[np.argsort(row_order[rows], kind='stable')])
    labels, affected = quality_controls(y, client_rows)
    sizes = np.array([len(rows) for rows in client_rows])
    subtypes = {t: np.flatnonzero((attack == t) & (yt == 1)) for t in np.unique(attack[yt == 1])}

    curve_rows, metric_rows, type_rows, quality_rows = [], [], [], []
    # Själva testmängden används först efter den förutbestämda sista rundan.
    cases = [('central', 'clean')] + [(m, c) for m in METHODS for c in CONDITIONS]
    for seed in SEEDS:
        for c, lab in labels.items():
            for i, rows in enumerate(client_rows):
                quality_rows.append(dict(seed=seed, client=i, condition=c, n=len(rows),
                    n_errors=int(np.sum(y[rows] != lab[rows])), fraction_attack=float(y[rows].mean())))
        for method, condition in cases:
            keys = dict(seed=seed, method=method, condition=condition)
            model = initial_model(X.shape[1], seed)
            for round_id, draws, pooled_order in rounds_for_seed(client_rows, seed):
                if method == 'central':
                    model = train_pass(model, X, y, pooled_order)
                else:
                    local = [train_pass(model, X, labels[condition], group) for group in draws]
                    model = combine(local, sizes, method)
                # Valideringen visar utvecklingen; den styr varken tröskeln eller stoppet.
                val_scores = logits(model, Xv)
                val_f1 = metrics(yv, val_scores >= 0)['f1']
                val_loss = np.logaddexp(0., val_scores) - val_scores * yv
                curve_rows.append(dict(**keys, round=round_id, val_f1=val_f1,
                                       val_loss=float(val_loss.mean(dtype=np.float64))))
            # logit >= 0 är identiskt med sannolikhet >= 0,5.
            predicted = logits(model, Xt) >= 0
            overall = metrics(yt, predicted)
            metric_rows.append(dict(**keys, **overall))
            for label, mask in (("seen", seen), ("new", ~seen)):
                pattern_rows.append(dict(**keys, pattern=label, n=int(mask.sum()),
                                         **metrics(yt[mask], predicted[mask])))
            for t, ids in subtypes.items():
                detected = int(predicted[ids].sum())
                # En begränsad tvåklassjämförelse ger dessutom F1 för en
                # angreppstyp mot alla normala exempel. Andra angrepp ingår
                # inte i nämnaren. Modellen förutsäger fortfarande bara larm.
                missed = len(ids) - detected
                denominator = 2 * detected + missed + overall['fp']
                f1_vs_benign = 2 * detected / denominator if denominator else 0.
                type_rows.append(dict(**keys, attack_type=t, n=len(ids),
                                      detected=detected, recall=detected / len(ids),
                                      f1_vs_benign=f1_vs_benign,
                                      n_benign=overall['tn'] + overall['fp'],
                                      fp_benign=overall['fp']))
            print(f"Klart: frö {seed}, {method}, {condition}", flush=True)

    # CSV innehåller både andelar och deras underliggande räkneverk för kontroll.
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in [('metrics', metric_rows), ('curves', curve_rows),
                       ('by_type', type_rows), ('patterns', pattern_rows), ('client_quality', quality_rows)]:
        pd.DataFrame(rows).to_csv(destination / (name + '.csv'), index=False)
    config = dict(seeds=SEEDS, rounds=ROUNDS, hidden_width=WIDTH, lr=STEP,
                  batch=BATCH, round_budget=ROUND_BUDGET, threshold=.5,
                  participants=CLIENTS, affected_clients=affected, block=BLOCK,
                  quality_seed=QUALITY_SEED, n_features=X.shape[1],
                  n_train=len(X), n_val=len(Xv), n_test=len(Xt),
                  n_mismatched=int(np.sum(labels['misalignment'] != y)),
                  round_draws=[len(x) for x in next(rounds_for_seed(client_rows, SEEDS[0]))[1]],
                  class_mapping={'0': 'normal', '1': 'angrepp'})
    (destination / 'model_config.json').write_text(json.dumps(config, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/model_data.npz')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    args = parser.parse_args()
    # En BLAS-tråd räcker för de små matrisprodukterna och ger reproducerbar körning.
    with threadpool_limits(limits=1):
        run_study(args.data, args.results)

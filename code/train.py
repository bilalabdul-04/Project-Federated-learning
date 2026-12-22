"""Train and evaluate a central reference and three federated aggregation rules.

Run after prepare.py from the project root with: python code/train.py

Extension of the original FedAvg-vs-median study. Besides accidental label
noise, it now simulates *deliberate* attacks on the federated 5G intrusion
detector and a modern defense:

  clean     nobody misbehaves
  noisy     k honest clients with random label errors (control: same error budget
            as the targeted attack, but errors are NOT aimed at one attack type)
  targeted  k malicious clients relabel every HTTPFlood flow as "benign"
            (targeted label flipping; the goal is that HTTPFlood goes undetected)
  alie      k malicious clients know the server uses a robust rule. They send
            an update that stays inside the spread of honest updates
            (mean + z * std, "A Little Is Enough") but points toward the poison
  mixed     k malicious (targeted) clients AND k noisy honest clients in the same
            run; used to test whether attackers can be told apart from bad data

Aggregation rules: fedavg, median (coordinate-wise), fltrust (cosine trust
scores against a small clean root dataset held by the server).

Validation and test always use the original labels.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits


# Fixed settings. Seeds describe variation in weight initialisation and sampling.
ROOT = Path(__file__).resolve().parents[1]
SEEDS = [11, 29, 47, 71, 97]
ROUNDS = 12
WIDTH = 16
STEP = 0.04
BATCH = 128
ROUND_BUDGET = 32768
QUALITY_SEED = 2026
CLIENTS = 10
METHODS = ("fedavg", "median", "fltrust")
TARGET_TYPE = "HTTPFlood"      # attack type the adversary wants to hide
N_ATTACKERS = (1, 2, 3, 4)     # 10 % ... 40 % of the clients
N_MIXED = (1, 2, 3)            # k malicious + k noisy clients in the same run
ALIE_Z = 1.0                   # default: how many std devs from the honest mean the attacker moves
ROOT_ROWS = 1000               # size of the server's clean root dataset (FLTrust)
ROOT_EPOCHS = 3                # server passes over its root data per round


def scenarios():
    """All (condition, k) pairs. k is the number of malicious or noisy clients."""
    out = [("clean", 0)]
    out += [(c, k) for c in ("noisy", "targeted", "alie") for k in N_ATTACKERS]
    out += [("mixed", k) for k in N_MIXED]
    return out


def build_scenario(condition, k, y, attack, client_rows):
    """Return training labels plus the role of every client for one scenario.

    The same fixed client order is used for every seed and every condition, so
    "k = 2" always means the same two clients and conditions are nested.
    """
    order = np.random.default_rng(QUALITY_SEED).permutation(CLIENTS).tolist()
    malicious, noisy = [], []
    if condition == "noisy":
        noisy = order[:k]
    elif condition in ("targeted", "alie"):
        malicious = order[:k]
    elif condition == "mixed":
        malicious, noisy = order[:k], order[k:2 * k]
    labels = y.copy()
    target = (attack == TARGET_TYPE) & (y == 1)
    for c in malicious:
        # Targeted label flipping: only the chosen attack type is relabelled.
        labels[client_rows[c][target[client_rows[c]]]] = 0
    for c in noisy:
        rows = client_rows[c]
        budget = int(target[rows].sum())   # same number of errors a targeted attack would cause
        rng = np.random.default_rng([QUALITY_SEED, c])
        pool = rows[y[rows] == 1]
        labels[rng.choice(pool, size=budget, replace=False)] = 0
    roles = ["malicious" if c in malicious else "noisy" if c in noisy else "honest"
             for c in range(CLIENTS)]
    return labels, roles


def initial_model(n_features, seed):
    """Small independent starting weights, identical for each paired comparison."""
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, np.sqrt(2 / n_features), (n_features, WIDTH)).astype('f')
    outgoing = rng.normal(0, np.sqrt(1 / WIDTH), WIDTH).astype('f')
    return (weights, np.zeros(WIDTH, dtype='f'), outgoing, np.zeros(1, dtype='f'))


def train_pass(model, X, y, rows):
    """One local or central sequence of SGD steps for binary cross-entropy."""
    # Every client starts from its own copy of the global model.
    w1, b1, w2, b2 = (p.copy() for p in model)
    for start in range(0, len(rows), BATCH):
        ids = rows[start:start + BATCH]
        features = X[ids]
        # Forward pass: ReLU lets positive signals through the hidden layer.
        hidden = np.maximum(features @ w1 + b1, 0)
        scores = hidden @ w2 + b2
        # Probability minus truth is the cross-entropy derivative w.r.t. the logit.
        residual = (expit(scores) - y[ids]) / len(ids)
        hidden_gradient = (residual[:, None] * w2) * (hidden > 0)
        # All derivatives refer to the weights before the current step.
        w2 -= STEP * (hidden.T @ residual)
        b2 -= STEP * residual.sum()
        w1 -= STEP * (features.T @ hidden_gradient)
        b1 -= STEP * hidden_gradient.sum(axis=0)
    return (w1, b1, w2, b2)


def flatten(model):
    return np.concatenate([p.ravel() for p in model]).astype(np.float64)


def unflatten(vector, like):
    out, pos = [], 0
    for p in like:
        out.append(vector[pos:pos + p.size].reshape(p.shape).astype('f'))
        pos += p.size
    return tuple(out)


def craft_alie(model, local, malicious, z=ALIE_Z):
    """Stealthy model poisoning ("A Little Is Enough", Baruch et al. 2019).

    The colluding attackers see the honest updates, compute their per-coordinate
    mean and standard deviation and send mean + z*std in the direction their
    poisoned update wants to go. Each coordinate then lies inside the range
    where honest clients also land, so median / trimmed rules cannot tell it apart.
    """
    base = flatten(model)
    deltas = np.stack([flatten(m) - base for m in local])
    honest = [i for i in range(len(local)) if i not in malicious]
    mu, sd = deltas[honest].mean(0), deltas[honest].std(0)
    direction = np.sign(deltas[malicious].mean(0) - mu)
    crafted = unflatten(base + mu + z * sd * direction, model)
    return [crafted if i in malicious else m for i, m in enumerate(local)]


def update_scores(model, local, root_update):
    """Per-client diagnostics from the updates (client minus global model)."""
    base = flatten(model)
    deltas = np.stack([flatten(m) - base for m in local])
    norms = np.linalg.norm(deltas, axis=1)
    unit = deltas / np.maximum(norms[:, None], 1e-12)
    cos_root = unit @ (root_update / max(np.linalg.norm(root_update), 1e-12))
    pair = unit @ unit.T
    np.fill_diagonal(pair, -np.inf)       # ignore similarity to itself
    return deltas, norms, cos_root, pair.max(axis=1)


def combine(model, local, weights, method, root_update=None):
    """Server combines the local models after one round.

    Returns the new global model and, for fltrust, the trust weights.
    """
    trust = None
    if method == "fltrust":
        # FLTrust (Cao et al., NDSS 2021): weigh each update by its cosine
        # similarity with the server's own update (negative -> 0) and rescale
        # it to the same length as the server's update.
        deltas, norms, cos_root, _ = update_scores(model, local, root_update)
        trust = np.maximum(cos_root, 0)
        scale = np.linalg.norm(root_update) / np.maximum(norms, 1e-12)
        if trust.sum() > 0:
            step = (trust[:, None] * deltas * scale[:, None]).sum(0) / trust.sum()
        else:
            step = np.zeros_like(root_update)   # no client is trusted: skip the round
        return unflatten(flatten(model) + step, model), trust
    combined = []
    for layer_parameters in zip(*local):
        values = np.stack(layer_parameters)
        if method == "fedavg":
            # Weighted by the number of training rows per client.
            pooled = np.average(values, weights=weights, axis=0)
        else:
            # With ten values numpy averages the two middle ones.
            pooled = np.median(values, axis=0)
        combined.append(pooled.astype('f'))
    return tuple(combined), trust


def rounds_for_seed(client_rows, seed):
    """Draw the same local sample for all methods in the same round and seed."""
    client_sizes = np.array([len(rows) for rows in client_rows])
    fraction = min(1., ROUND_BUDGET / client_sizes.sum())
    quotas = np.maximum(1, np.rint(fraction * client_sizes).astype(int))
    for round_id in range(1, ROUNDS + 1):
        rng = np.random.default_rng([seed, round_id, 104])
        # Draw without replacement inside a round. Rows may return next round.
        draws = [rng.choice(rows, size=count, replace=False)
                 for rows, count in zip(client_rows, quotas)]
        # The reference trains on exactly the same rows but may mix across clients.
        pooled_order = rng.permutation(np.concatenate(draws))
        yield round_id, draws, pooled_order


def logits(model, X):
    """Compute in blocks to limit memory use."""
    w1, b1, w2, b2 = model
    output = np.empty(len(X), dtype='f')
    for start in range(0, len(X), 32768):
        block = X[start:start + 32768]
        output[start:start + len(block)] = np.maximum(block @ w1 + b1, 0) @ w2 + b2
    if not np.isfinite(output).all():
        raise FloatingPointError("The model produced a non-finite result")
    return output


def metrics(y, predicted):
    """Confusion matrix and operational metrics; an alarm is the positive class."""
    tn, fp, fn, tp = np.bincount(2 * y.astype(int) + predicted.astype(int), minlength=4)
    def ratio(a, b):
        return a / b if b else 0.
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
                accuracy=ratio(tn + tp, len(y)), precision=ratio(tp, tp + fp),
                recall=ratio(tp, tp + fn), f1=ratio(2 * tp, 2 * tp + fp + fn),
                fpr=ratio(fp, fp + tn))


def load_data(archive):
    with np.load(archive, allow_pickle=False) as ds:
        X, Xv, Xt = [np.ascontiguousarray(ds['X_' + s], dtype='f') for s in ('train', 'val', 'test')]
        y, yv, yt = [np.asarray(ds['y_' + s], dtype=np.int8) for s in ('train', 'val', 'test')]
        client = ds['client_train']
        attack_test = ds['attack_type_test'].astype(str)
        if 'attack_type_train' not in ds.files:
            raise KeyError("model_data.npz has no attack_type_train; re-run code/prepare.py")
        attack_train = ds['attack_type_train'].astype(str)
        # Older exports assume the loader already sorted rows in file order.
        row_order = ds['row_train'] if 'row_train' in ds.files else np.arange(len(y))
    seen = np.load(archive.with_name("test_seen_pattern.npy"), allow_pickle=False)
    assert seen.dtype == bool and seen.shape == yt.shape
    for matrix, truth in ((X, y), (Xv, yv), (Xt, yt)):
        assert matrix.ndim == 2 and matrix.shape == (len(truth), X.shape[1])
        assert np.array_equal(np.unique(truth), [0, 1]) and np.isfinite(matrix).all()
    assert len(client) == len(X) == len(attack_train) and len(attack_test) == len(yt)
    assert np.array_equal(np.unique(client), np.arange(CLIENTS))
    # Sort each client's training rows by their position in the original file.
    client_rows = []
    for i in range(CLIENTS):
        rows = np.flatnonzero(client == i)
        client_rows.append(rows[np.argsort(row_order[rows], kind='stable')])
    return dict(X=X, Xv=Xv, Xt=Xt, y=y, yv=yv, yt=yt, attack_train=attack_train,
                attack_test=attack_test, seen=seen, client_rows=client_rows)


def run_seed(archive, seed, alie_z=ALIE_Z):
    """All runs for one seed. Returns plain lists of dict rows."""
    with threadpool_limits(limits=1):
        return _run_seed(Path(archive), seed, alie_z)


def _run_seed(archive, seed, alie_z):
    d = load_data(archive)
    X, Xv, Xt, y, yv, yt = d['X'], d['Xv'], d['Xt'], d['y'], d['yv'], d['yt']
    client_rows, seen = d['client_rows'], d['seen']
    sizes = np.array([len(rows) for rows in client_rows])
    subtypes = {t: np.flatnonzero((d['attack_test'] == t) & (yt == 1))
                for t in np.unique(d['attack_test'][yt == 1])}
    target_ids = subtypes[TARGET_TYPE]

    # The server's trusted root data comes from the validation set (still Base
    # Station 1, never test). The same rows are removed from validation for all
    # methods so that the validation curves stay comparable.
    rng = np.random.default_rng([seed, 555])
    root_ids = rng.choice(len(Xv), size=ROOT_ROWS, replace=False)
    rest = np.setdiff1d(np.arange(len(Xv)), root_ids)
    Xroot, yroot = Xv[root_ids], yv[root_ids]
    Xval, yval = Xv[rest], yv[rest]

    metric_rows, curve_rows, type_rows, pattern_rows, score_rows, quality_rows = [], [], [], [], [], []
    cases = [('central', 'clean', 0)] + [(m, c, k) for c, k in scenarios() for m in METHODS]
    cache = {}
    for method, condition, k in cases:
        if (condition, k) not in cache:
            cache[(condition, k)] = build_scenario(condition, k, y, d['attack_train'], client_rows)
            labels, roles = cache[(condition, k)]
            if seed == SEEDS[0]:
                for c, rows in enumerate(client_rows):
                    quality_rows.append(dict(condition=condition, k=k, client=c, role=roles[c],
                        n=len(rows), n_errors=int(np.sum(y[rows] != labels[rows])),
                        n_target_rows=int(np.sum((d['attack_train'][rows] == TARGET_TYPE) & (y[rows] == 1)))))
        labels, roles = cache[(condition, k)]
        malicious = [i for i, r in enumerate(roles) if r == 'malicious']
        keys = dict(seed=seed, method=method, condition=condition, k=k)
        model = initial_model(X.shape[1], seed)
        for round_id, draws, pooled_order in rounds_for_seed(client_rows, seed):
            if method == 'central':
                model = train_pass(model, X, y, pooled_order)
            else:
                local = [train_pass(model, X, labels, group) for group in draws]
                if condition == 'alie' and malicious:
                    local = craft_alie(model, local, malicious, alie_z)
                root_update = None
                if method == 'fltrust':
                    order_rng = np.random.default_rng([seed, round_id, 7])
                    root_model = model
                    for _ in range(ROOT_EPOCHS):
                        root_model = train_pass(root_model, Xroot, yroot, order_rng.permutation(ROOT_ROWS))
                    root_update = flatten(root_model) - flatten(model)
                    _, norms, cos_root, max_pair = update_scores(model, local, root_update)
                prev = model
                model, trust = combine(prev, local, sizes, method, root_update)
                if method == 'fltrust':
                    for c in range(CLIENTS):
                        score_rows.append(dict(**keys, round=round_id, client=c, role=roles[c],
                                               cos_root=float(cos_root[c]), max_pair_cos=float(max_pair[c]),
                                               update_norm=float(norms[c]), trust=float(trust[c])))
            # Validation shows progress; it controls neither threshold nor stopping.
            val_scores = logits(model, Xval)
            val_f1 = metrics(yval, val_scores >= 0)['f1']
            val_loss = np.logaddexp(0., val_scores) - val_scores * yval
            curve_rows.append(dict(**keys, round=round_id, val_f1=val_f1,
                                   val_loss=float(val_loss.mean(dtype=np.float64))))
        # logit >= 0 is identical to probability >= 0.5.
        predicted = logits(model, Xt) >= 0
        overall = metrics(yt, predicted)
        # Attack success rate: share of the targeted attack type that slips through.
        asr = 1 - float(predicted[target_ids].mean())
        metric_rows.append(dict(**keys, **overall, asr=asr))
        for label, mask in (("seen", seen), ("new", ~seen)):
            pattern_rows.append(dict(**keys, pattern=label, n=int(mask.sum()), **metrics(yt[mask], predicted[mask])))
        for t, ids in subtypes.items():
            detected = int(predicted[ids].sum())
            missed = len(ids) - detected
            denominator = 2 * detected + missed + overall['fp']
            type_rows.append(dict(**keys, attack_type=t, n=len(ids), detected=detected,
                                  recall=detected / len(ids),
                                  f1_vs_benign=2 * detected / denominator if denominator else 0.,
                                  n_benign=overall['tn'] + overall['fp'], fp_benign=overall['fp']))
        print(f"Done: seed {seed}, {method}, {condition}, k={k}", flush=True)
    return dict(metrics=metric_rows, curves=curve_rows, by_type=type_rows, patterns=pattern_rows,
                client_scores=score_rows, client_quality=quality_rows)


def run_study(archive, destination, seeds, workers, alie_z=ALIE_Z):
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(run_seed, [str(archive)] * len(seeds), seeds, [alie_z] * len(seeds)))
    else:
        parts = [run_seed(archive, s, alie_z) for s in seeds]
    destination.mkdir(parents=True, exist_ok=True)
    for name in parts[0]:
        rows = [row for part in parts for row in part[name]]
        pd.DataFrame(rows).to_csv(destination / (name + '.csv'), index=False)
    d = load_data(archive)
    config = dict(seeds=seeds, rounds=ROUNDS, hidden_width=WIDTH, lr=STEP, batch=BATCH,
                  round_budget=ROUND_BUDGET, threshold=.5, participants=CLIENTS,
                  methods=list(METHODS), scenarios=[list(s) for s in scenarios()],
                  target_type=TARGET_TYPE, alie_z=alie_z, root_rows=ROOT_ROWS, root_epochs=ROOT_EPOCHS,
                  quality_seed=QUALITY_SEED, n_features=int(d['X'].shape[1]),
                  n_train=len(d['X']), n_val=len(d['Xv']), n_test=len(d['Xt']),
                  n_target_rows_train=int(((d['attack_train'] == TARGET_TYPE) & (d['y'] == 1)).sum()),
                  n_target_rows_test=int(((d['attack_test'] == TARGET_TYPE) & (d['yt'] == 1)).sum()),
                  round_draws=[len(x) for x in next(rounds_for_seed(d['client_rows'], seeds[0]))[1]],
                  class_mapping={'0': 'benign', '1': 'attack'})
    (destination / 'model_config.json').write_text(json.dumps(config, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data', type=Path, default=ROOT / 'data/model_data.npz')
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--seeds', type=int, nargs='+', default=SEEDS)
    parser.add_argument('--workers', type=int, default=1, help='processes (one seed per process)')
    parser.add_argument('--alie-z', type=float, default=ALIE_Z, help='ALIE strength (sensitivity runs)')
    args = parser.parse_args()
    run_study(args.data, args.results, args.seeds, args.workers, args.alie_z)

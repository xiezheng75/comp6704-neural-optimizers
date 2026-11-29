"""Reproduce the COMP6704 optimizer experiment with just Python and NumPy."""
import argparse
import csv
import itertools
import json
import platform
from pathlib import Path

import numpy as np

N_INPUT, WIDTH, CLASSES = 12, 32, 3
EPOCHS, BATCH, DECAY = 60, 64, 0.003
TUNE_SEEDS, EVAL_SEEDS = (31, 32), tuple(range(101, 109))
THRESHOLD = 0.65
WEIGHTS = ("W1", "W2", "W3")
GRIDS = {
    "SGD": [0.01, 0.03, 0.1, 0.3],
    "Momentum": [0.001, 0.003, 0.01, 0.03],
    "NAG": [0.001, 0.003, 0.01, 0.03],
    "AdaGrad": [0.003, 0.01, 0.03, 0.1],
    "RMSProp": [0.0003, 0.001, 0.003, 0.01],
    "Adam": [0.0003, 0.001, 0.003, 0.01],
    "AdamW": [0.0003, 0.001, 0.003, 0.01],
    "SGD+BN": [0.01, 0.03, 0.1, 0.3],
}


def dataset():
    """Independent draws per row. No standardization is applied to scaled inputs."""
    rng = np.random.default_rng(6704)
    u = rng.normal(size=(3072, N_INPUT))
    x = u * np.geomspace(0.4, 2.5, N_INPUT)
    scores = np.column_stack([
        u[:, 0] + 1.1 * np.sin(u[:, 3]) + 0.65 * u[:, 6] * u[:, 7],
        u[:, 1] + 1.1 * np.sin(u[:, 4]) + 0.65 * u[:, 7] * u[:, 8],
        u[:, 2] + 1.1 * np.sin(u[:, 5]) + 0.65 * u[:, 8] * u[:, 6],
    ])
    y = (scores + rng.normal(scale=0.45, size=scores.shape)).argmax(axis=1)
    return [(x[i:j], y[i:j]) for i, j in ((0, 1024), (1024, 1536), (1536, 3072))]


def initialize(seed, bn):
    rng = np.random.default_rng(seed)
    p, stats = {}, {}
    for i, (a, b) in enumerate(((N_INPUT, WIDTH), (WIDTH, WIDTH), (WIDTH, CLASSES)), 1):
        p[f"W{i}"] = rng.normal(size=(a, b)) * np.sqrt(2 / a)
        p[f"b{i}"] = np.zeros(b)
        if bn and i < 3:
            p[f"gamma{i}"], p[f"beta{i}"] = np.ones(b), np.zeros(b)
            stats[i] = (np.zeros(b), np.ones(b))
    return p, stats


def network(p, stats, x, y, train=False):
    """Return cross-entropy, accuracy and optional unregularized minibatch gradients."""
    a, cache = x, []
    for i in (1, 2):
        h = a @ p[f"W{i}"] + p[f"b{i}"]
        normalized = inv = None
        if i in stats:
            mu, var = stats[i]
            if train:
                mean, variance = h.mean(axis=0), h.var(axis=0)
                stats[i] = (0.9 * mu + 0.1 * mean, 0.9 * var + 0.1 * variance)
                mu, var = mean, variance
            inv = 1 / np.sqrt(var + 1e-5)
            normalized = (h - mu) * inv
            h = p[f"gamma{i}"] * normalized + p[f"beta{i}"]
        cache.append((a, h > 0, normalized, inv))
        a = np.maximum(h, 0)
    logits = a @ p["W3"] + p["b3"]
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp_scores = np.exp(shifted)
    normalizer = exp_scores.sum(axis=1)
    rows = np.arange(len(y))
    loss = float((np.log(normalizer) - shifted[rows, y]).mean())
    acc = float(np.mean(logits.argmax(axis=1) == y))
    if not train:
        return loss, acc, None
    delta = exp_scores / normalizer[:, None]
    delta[rows, y] -= 1
    delta /= len(y)
    grad = {"W3": a.T @ delta, "b3": delta.sum(axis=0)}
    for i in (2, 1):
        a, mask, normalized, inv = cache[i - 1]
        delta = (delta @ p[f"W{i+1}"].T) * mask
        if i in stats:
            grad[f"gamma{i}"] = (delta * normalized).sum(axis=0)
            grad[f"beta{i}"] = delta.sum(axis=0)
            delta = delta * p[f"gamma{i}"]
            delta = inv * (delta - delta.mean(axis=0) - normalized * (delta * normalized).mean(axis=0))
        grad[f"W{i}"] = a.T @ delta
        grad[f"b{i}"] = delta.sum(axis=0)
    return loss, acc, grad


class Optimizer:
    def __init__(self, p, method, lr):
        self.name, self.lr, self.t = method, lr, 0
        self.v = {k: np.zeros_like(x) for k, x in p.items()}
        self.q = {k: np.zeros_like(x) for k, x in p.items()}

    def evaluation_point(self, p):
        if self.name == "NAG":
            return {k: x + 0.9 * self.v[k] for k, x in p.items()}
        return p

    def step(self, p, grad, at):
        self.t += 1
        for k, x in p.items():
            g = grad[k]
            if self.name != "AdamW" and k in WEIGHTS:
                g = g + DECAY * at[k]
            v, q = self.v[k], self.q[k]
            if self.name in ("SGD", "SGD+BN"):
                x -= self.lr * g
            elif self.name in ("Momentum", "NAG"):
                v *= 0.9
                v -= self.lr * g
                x += v
            elif self.name in ("AdaGrad", "RMSProp"):
                if self.name == "AdaGrad":
                    q += g * g
                else:
                    q *= 0.99
                    q += 0.01 * g * g
                x -= self.lr * g / (np.sqrt(q) + 1e-8)
            elif self.name in ("Adam", "AdamW"):
                v *= 0.9
                v += 0.1 * g
                q *= 0.999
                q += 0.001 * g * g
                if self.name == "AdamW" and k in WEIGHTS:
                    x *= 1 - self.lr * DECAY
                mhat = v / (1 - 0.9 ** self.t)
                qhat = q / (1 - 0.999 ** self.t)
                x -= self.lr * mhat / (np.sqrt(qhat) + 1e-8)
            else:
                raise ValueError(self.name)


def run(data, name, lr, seed, tune=False):
    (xt, yt), (xv, yv), test = data
    p, stats = initialize(seed, name == "SGD+BN")
    opt = Optimizer(p, name, lr)
    batches = np.random.default_rng(seed + 100000)
    curve, endpoints, tails = [], [], {}
    for epoch in range(1, EPOCHS + 1):
        for ix in batches.permutation(len(yt)).reshape(-1, BATCH):
            at = opt.evaluation_point(p)
            _, _, g = network(at, stats, xt[ix], yt[ix], train=True)
            opt.step(p, g, at)
        if not tune or epoch == EPOCHS:
            vl, va, _ = network(p, stats, xv, yv)
            if not tune:
                tl, ta, _ = network(p, stats, xt, yt)
                curve.append(dict(method=name, seed=seed, lr=lr, epoch=epoch, train_ce=tl,
                                  train_acc=ta, val_ce=vl, val_acc=va))
        if not tune and name == "AdamW":
            for window in (10, 20, 30):
                if epoch > EPOCHS - window:
                    if window not in tails:
                        tails[window] = {k: np.zeros_like(x) for k, x in p.items()}
                    for k in p:
                        tails[window][k] += p[k] / window
    if tune:
        return vl
    for window, model in [(0, p), *sorted(tails.items())]:
        test_ce, test_acc, _ = network(model, stats, *test)
        val_ce, _, _ = network(model, stats, xv, yv)
        train_ce, _, _ = network(model, stats, xt, yt)
        epochs_hit = [r["epoch"] for r in curve if r["train_ce"] <= THRESHOLD]
        endpoints.append(dict(method=name, seed=seed, lr=lr, window=window, train_ce=train_ce,
                              val_ce=val_ce, test_ce=test_ce, test_acc=test_acc,
                              first_epoch_train_le_065=min(epochs_hit, default=0) if not window else "",
                              tail_val_jitter=np.abs(np.diff([r["val_ce"] for r in curve[-20:]])).mean()
                              if not window else ""))
    return curve, endpoints


def write_rows(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def verify():
    """Check analytic backprop against finite differences and the updates against a scalar quadratic."""
    errors = {}
    for bn in (False, True):
        p, stats = initialize(5, bn)
        x, y = dataset()[0]
        x, y = x[:13], y[:13]
        _, _, g = network(p, stats, x, y, train=True)
        rng = np.random.default_rng(876)
        errors_bn = []
        for k in p:
            direction = rng.normal(size=p[k].shape)
            direction /= np.linalg.norm(direction)
            eps = 1e-6
            p[k] += eps * direction
            hi = network(p, stats, x, y, train=True)[0]
            p[k] -= 2 * eps * direction
            lo = network(p, stats, x, y, train=True)[0]
            p[k] += eps * direction
            errors_bn.append(abs((hi - lo) / (2 * eps) - (g[k] * direction).sum()))
        errors[f"max_abs_directional_grad_error_bn_{bn}"] = float(max(errors_bn))
        assert max(errors_bn) < 1e-6, errors_bn
    for method in GRIDS:
        p = {"W1": np.array([0.7])}
        opt = Optimizer(p, method, 0.003)
        x, velocity, moment, square = 0.7, 0.0, 0.0, 0.0
        for t in range(1, 5):
            at = opt.evaluation_point(p)
            opt.step(p, {"W1": 1.7 * at["W1"] - 0.1}, at)
            look = x + 0.9 * velocity if method == "NAG" else x
            g = 1.7 * look - 0.1 + (0 if method == "AdamW" else DECAY * look)
            if method in ("SGD", "SGD+BN"):
                x -= 0.003 * g
            elif method in ("NAG", "Momentum"):
                velocity = 0.9 * velocity - 0.003 * g
                x += velocity
            elif method in ("AdaGrad", "RMSProp"):
                square = square + g*g if method == "AdaGrad" else 0.99*square + 0.01*g*g
                x -= 0.003*g/(np.sqrt(square)+1e-8)
            else:
                moment = 0.9*moment + 0.1*g
                square = 0.999*square + 0.001*g*g
                x *= 1 - 0.003*DECAY if method == "AdamW" else 1
                x -= 0.003*moment/(1-0.9**t)/(np.sqrt(square/(1-0.999**t))+1e-8)
            assert abs(p["W1"][0]-x) < 1e-12, method
    errors["four_step_quadratic_recurrences_passed"] = len(GRIDS)
    return errors


def aggregate(rows):
    summary = []
    for (method, window), group in itertools.groupby(sorted(rows, key=lambda r:(r["method"],r["window"])),
                                                       key=lambda r:(r["method"],r["window"])):
        group = list(group)
        s = dict(method=method, window=window, n=len(group), lr=group[0]["lr"])
        for key in ["train_ce","val_ce","test_ce","test_acc","tail_val_jitter"]:
            a = [r[key] for r in group if r[key] != ""]
            s[key+"_mean"] = np.mean(a) if a else ""
            s[key+"_sd"] = np.std(a,ddof=1) if a else ""
        hits = [r["first_epoch_train_le_065"] for r in group if r["first_epoch_train_le_065"]]
        s["num_hit"] = len(hits) if not window else ""
        s["median_epoch_among_hits"] = np.median(hits) if hits else ""
        summary.append(s)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent/"reproduced"/"synthetic")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    checks = verify()
    print(checks, flush=True)
    if args.check_only:
        return
    args.out.mkdir(parents=True, exist_ok=True)
    data = dataset()
    selection, rates = [], {}
    for name, grid in GRIDS.items():
        scores = []
        for lr in grid:
            vals = [run(data,name,lr,s,True) for s in TUNE_SEEDS]
            scores.append(np.mean(vals))
            selection.extend(dict(method=name, lr=lr, seed=s, final_val_ce=v) for s,v in zip(TUNE_SEEDS,vals))
        rates[name] = grid[np.argmin(scores)]
        print("Selected", name, rates[name], np.round(scores,4),flush=True)
    write_rows(args.out/"tuning.csv", selection)
    curves, endpoints = [], []
    for name, lr in rates.items():
        for seed in EVAL_SEEDS:
            curve, end = run(data,name,lr,seed)
            curves.extend(curve)
            endpoints.extend(end)
        print("Evaluated", name, flush=True)
    # Direct fixed-rate BN ablation in addition to matched-size tuning grids.
    if rates["SGD"] != rates["SGD+BN"]:
        for seed in EVAL_SEEDS:
            curve, end = run(data,"SGD+BN",rates["SGD"],seed)
            for r in curve+end:
                r["method"] = "SGD+BN@SGDlr"
            curves.extend(curve)
            endpoints.extend(end)
    write_rows(args.out/"learning_curves.csv",curves)
    write_rows(args.out/"endpoints.csv",endpoints)
    write_rows(args.out/"summary.csv",aggregate(endpoints))
    meta = dict(python=platform.python_version(), numpy=np.__version__, verification=checks,
                data_seed=6704, split_sizes=[len(y) for _,y in data], train_class_counts=np.bincount(data[0][1]).tolist(),
                tuning_seeds=TUNE_SEEDS, evaluation_seeds=EVAL_SEEDS, grids=GRIDS, selected=rates,
                epochs=EPOCHS,batch=BATCH,weight_penalty=DECAY,threshold=THRESHOLD,
                averaging_windows=[10,20,30],primary_window=20)
    (args.out/"protocol.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__ == "__main__":
    main()

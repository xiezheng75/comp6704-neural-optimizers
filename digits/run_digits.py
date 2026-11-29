"""Paired AdamW readouts on UCI Optical Recognition of Handwritten Digits."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

BASE = Path(__file__).resolve().parent
DATA = BASE / 'optdigits_subset.zip'
LEARNING_RATE = 0.001
WEIGHT_DECAY = 0.003
BETA1, BETA2 = 0.9, 0.999
EPSILON = 1e-8
EPOCHS, WINDOW, BATCH = 60, 20, 64
SEEDS = range(101, 109)
SPLIT_SEED = 6704


def load_split():
    with zipfile.ZipFile(DATA) as archive:
        with archive.open('optdigits.tra') as fp:
            training = np.loadtxt(fp, delimiter=',', dtype=np.uint8)
        with archive.open('optdigits.tes') as fp:
            testing = np.loadtxt(fp, delimiter=',', dtype=np.uint8)
    assert training.shape == (3823, 65) and testing.shape == (1797, 65)
    for table in (training, testing):
        assert table[:, :-1].max() <= 16 and set(table[:, -1]) == set(range(10))
    rng = np.random.default_rng(SPLIT_SEED)
    validation = []
    for k in range(10):
        ids = np.flatnonzero(training[:, -1] == k)
        validation.extend(rng.permutation(ids)[:round(0.2 * len(ids))])
    validation = np.sort(validation)
    fit = np.setdiff1d(np.arange(len(training)), validation)
    def unpack(table):
        return table[:, :-1].astype(np.float64) / 16, table[:, -1].astype(int)
    return unpack(training[fit]), unpack(training[validation]), unpack(testing), validation


def initialize(rng):
    weights = []
    for inputs, outputs in [(64, 32), (32, 32), (32, 10)]:
        weights.extend([rng.standard_normal((inputs, outputs)) * np.sqrt(2 / inputs), np.zeros(outputs)])
    return weights


def forward(x, params):
    w1, b1, w2, b2, w3, b3 = params
    h1 = np.maximum(x @ w1 + b1, 0)
    h2 = np.maximum(h1 @ w2 + b2, 0)
    scores = h2 @ w3 + b3
    scores -= scores.max(axis=1, keepdims=True)
    return h1, h2, scores


def evaluate(pair, params):
    x, y = pair
    _, _, scores = forward(x, params)
    loss = np.log(np.exp(scores).sum(axis=1)) - scores[np.arange(len(y)), y]
    return float(loss.mean()), float(np.mean(np.argmax(scores, axis=1) == y))


def gradient(x, y, params):
    h1, h2, scores = forward(x, params)
    delta = np.exp(scores)
    delta /= delta.sum(axis=1, keepdims=True)
    delta[np.arange(len(y)), y] -= 1
    delta /= len(y)
    d2 = (delta @ params[4].T) * (h2 > 0)
    d1 = (d2 @ params[2].T) * (h1 > 0)
    return [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ delta, delta.sum(0)]


def update(params, grads, first, second, step):
    for index, (p, g, m, v) in enumerate(zip(params, grads, first, second)):
        m *= BETA1
        m += (1 - BETA1) * g
        v *= BETA2
        v += (1 - BETA2) * g * g
        if index % 2 == 0:  # weight matrix, not a bias vector
            p *= 1 - LEARNING_RATE * WEIGHT_DECAY
        p -= LEARNING_RATE * (m / (1 - BETA1**step)) / (np.sqrt(v / (1 - BETA2**step)) + EPSILON)


def checks():
    rng = np.random.default_rng(520)
    params = initialize(rng)
    x = rng.random((10, 64))
    y = np.arange(10)
    analytic = gradient(x, y, params)
    errors = []
    for p, g in zip(params, analytic):
        for _ in range(5):
            direction = rng.normal(size=p.shape)
            direction /= np.linalg.norm(direction)
            h = 1e-6
            p += h * direction
            high = evaluate((x, y), params)[0]
            p -= 2 * h * direction
            low = evaluate((x, y), params)[0]
            p += h * direction
            errors.append(abs((high - low) / (2 * h) - np.sum(g * direction)))
    assert max(errors) < 1e-7, max(errors)
    expected = [p * (1 - LEARNING_RATE * WEIGHT_DECAY if j % 2 == 0 else 1.) - LEARNING_RATE * g / (abs(g) + EPSILON) for j, (p, g) in enumerate(zip(params, analytic))]
    update(params, analytic, [np.zeros_like(p) for p in params], [np.zeros_like(p) for p in params], 1)
    first_step_error = max(np.max(abs(a-b)) for a, b in zip(params, expected))
    assert first_step_error < 1e-13
    return {'max_directional_gradient_check_error': float(max(errors)), 'max_first_step_check_error': float(first_step_error)}


def train(fit, validation, seed):
    rng = np.random.default_rng(seed)
    p = initialize(rng)
    x, y = fit
    m, v, mean = ([np.zeros_like(t) for t in p] for _ in range(3))
    updates = 0
    averaged = 0
    history = []
    for epoch in range(1, EPOCHS + 1):
        ids = rng.permutation(len(y))
        for start in range(0, len(ids), BATCH):
            batch = ids[start:start+BATCH]
            grads = gradient(x[batch], y[batch], p)
            updates += 1
            update(p, grads, m, v, updates)
        if epoch > EPOCHS - WINDOW:
            averaged += 1
            for accumulator, parameter in zip(mean, p):
                accumulator += (parameter - accumulator) / averaged
        train_loss, train_acc = evaluate(fit, p)
        val_loss, val_acc = evaluate(validation, p)
        history.append(dict(seed=seed, epoch=epoch, updates=updates, train_ce=train_loss, train_acc=train_acc, val_ce=val_loss, val_acc=val_acc))
    assert averaged == WINDOW
    return p, mean, history


def save_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    validation_checks = checks()
    fit, validation, test, validation_rows = load_split()
    metrics, history = [], []
    for seed in SEEDS:
        last, mean, log = train(fit, validation, seed)
        history.extend(log)
        candidates = {'last': last, 'tail20': mean}
        val = {key: evaluate(validation, p) for key, p in candidates.items()}
        chosen = 'tail20' if val['tail20'][0] < val['last'][0] else 'last'
        metrics_for = {}
        for key, p in candidates.items():
            loss, accuracy = evaluate(test, p)
            metrics_for[key] = dict(val_ce=val[key][0], val_acc=val[key][1], test_ce=loss, test_acc=accuracy)
        for readout in ('last', 'tail20', 'gate'):
            key = chosen if readout == 'gate' else readout
            metrics.append(dict(seed=seed, readout=readout, selected=key, **metrics_for[key]))
    save_csv(out/'raw.csv', metrics)
    save_csv(out/'curves.csv', history)
    np.savetxt(out/'validation_ids.csv', validation_rows, fmt='%d', header='zero_based_official_training_row', comments='')
    stats = {}
    for key in ('last', 'tail20', 'gate'):
        rows = [r for r in metrics if r['readout'] == key]
        stats[key] = {f'{field}_{fn}': float(np.mean(values) if fn == 'mean' else np.std(values,ddof=1)) for field in ('val_ce', 'test_ce', 'test_acc') for values in [[r[field] for r in rows]] for fn in ('mean','sd')}
    pair = {}
    for key in ('tail20','gate'):
        ce_last = np.array([r['test_ce'] for r in metrics if r['readout']=='last'])
        ce_readout = np.array([r['test_ce'] for r in metrics if r['readout']==key])
        delta=ce_readout-ce_last
        pair[key]={'mean_test_ce_delta':float(delta.mean()), 'sd_test_ce_delta':float(delta.std(ddof=1)), 'improved':int((delta<0).sum()),'tied':int((delta==0).sum()), 'worsened':int((delta>0).sum())}
    summary = dict(dataset_doi='10.24432/C50P49', archive_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(), numpy=np.__version__, split_sizes=[len(s[1]) for s in (fit,validation,test)], seeds=list(SEEDS), updates_per_seed=history[-1]['updates'], tail_selected_count=sum(r['selected']=='tail20' for r in metrics if r['readout']=='gate'), checks=validation_checks, metrics=stats, paired=pair)
    (out/'summary.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=BASE.parent/'reproduced'/'digits')
    run(parser.parse_args().out)

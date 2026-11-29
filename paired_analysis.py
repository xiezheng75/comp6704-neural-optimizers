"""Apply the prespecified validation gate and calculate seed-paired contrasts."""
import argparse
import csv
from pathlib import Path

import numpy as np


def read(path):
    with path.open(newline="") as fp:
        return list(csv.DictReader(fp))


def write(path, rows):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyze(directory):
    data = read(directory / "endpoints.csv")
    summary = read(directory / "summary.csv")
    bn_match = next((r["method"] for r in summary if r["method"] == "SGD+BN@SGDlr"), "SGD+BN")
    records = {(r["method"], int(r["seed"]), int(r["window"])): r for r in data}
    seeds = sorted({int(row["seed"]) for row in data})
    comparisons = {"tail10": [], "tail20": [], "tail30": [], "gate20": [], "BN_tuned": [], "BN_fixed_lr": []}
    gates = []
    for seed in seeds:
        last, tail = records["AdamW", seed, 0], records["AdamW", seed, 20]
        # The selection function reads only validation scores.
        use_tail = float(tail["val_ce"]) < float(last["val_ce"])
        selected = tail if use_tail else last
        gates.append(dict(seed=seed, selected="average" if use_tail else "last",
                          last_val_ce=last["val_ce"], avg20_val_ce=tail["val_ce"],
                          selected_val_ce=selected["val_ce"], last_test_ce=last["test_ce"],
                          avg20_test_ce=tail["test_ce"], selected_test_ce=selected["test_ce"],
                          last_test_acc=last["test_acc"], avg20_test_acc=tail["test_acc"],
                          selected_test_acc=selected["test_acc"]))
        for win in (10, 20, 30):
            comparisons[f"tail{win}"].append((records["AdamW", seed, win], last))
        comparisons["gate20"].append((selected,last))
        comparisons["BN_tuned"].append((records["SGD+BN", seed, 0],records["SGD",seed,0]))
        comparisons["BN_fixed_lr"].append((records[bn_match, seed, 0],records["SGD",seed,0]))
    contrasts = []
    for name, pairs in comparisons.items():
        for metric in ("train_ce","val_ce","test_ce","test_acc"):
            diffs = np.array([float(a[metric]) - float(b[metric]) for a,b in pairs])
            vals = [float(a[metric]) for a,b in pairs]
            sd = diffs.std(ddof=1)
            # Two-sided t interval conditional on one split, df=7, n=8 evaluation seeds.
            assert len(diffs) == 8
            hw = 2.364624251 * sd / np.sqrt(len(diffs))
            contrasts.append(dict(comparison=name,metric=metric,mean_value=np.mean(vals),sd_value=np.std(vals,ddof=1),
                                  paired_mean_difference=diffs.mean(),sd_difference=sd,
                                  t95_lower=diffs.mean()-hw,t95_upper=diffs.mean()+hw,
                                  n_less=int(np.sum(diffs < 0)),n_equal=int(np.sum(diffs == 0)),n_greater=int(np.sum(diffs > 0))))
    write(directory / "gate_by_seed.csv", gates)
    write(directory / "paired_contrasts.csv", contrasts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"reproduced"/"synthetic")
    analyze(ap.parse_args().out)

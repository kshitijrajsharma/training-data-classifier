"""Score predictions against hand-labelled chips, and calibrate p_fine on validation chips.

tdc-evaluate reports the model (quality score 1 - p_fine) and a majority-class baseline on all
labelled chips and on the random subset when there is one. A chip counts as a problem when
p_fine is at or below the threshold from --calibration or from the out-of-fold files (--oof), and
otherwise when its predicted class is not fine. Intervals come from a bootstrap over whole block_m
blocks, because nearby chips share imagery and mapping and are not independent.

tdc-calibrate fits Platt scaling of p_fine and the F1-maximising threshold on labelled chips of
the given sets and writes them to calibration.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)

from tdc.chips import block, in_sets, load_chips, load_config, read_csv
from tdc.corrupt import CLASSES

BOOTSTRAP_DRAWS = 1000
EPS = 1e-6


def binary_metrics(y: np.ndarray, score: np.ndarray, hard: np.ndarray) -> dict:
    """y and hard are 1 for a problem chip; score is higher for a likelier problem."""
    both = len(set(y)) == 2
    return {
        "auroc": float(roc_auc_score(y, score)) if both else None,
        "ap": float(average_precision_score(y, score)) if both else None,
        "f1": float(f1_score(y, hard, zero_division=0)) if y.any() else None,
    }


def bootstrap(blocks: list, y: np.ndarray, score: np.ndarray, hard: np.ndarray) -> dict:
    rng = np.random.default_rng(0)
    unique = sorted(set(blocks))
    members = [np.flatnonzero([b == u for b in blocks]) for u in unique]
    draws: dict[str, list] = {"auroc": [], "ap": [], "f1": []}
    for _ in range(BOOTSTRAP_DRAWS):
        picked = rng.integers(0, len(unique), len(unique))
        rows = np.concatenate([members[j] for j in picked])
        for name, value in binary_metrics(y[rows], score[rows], hard[rows]).items():
            if value is not None:
                draws[name].append(value)
    interval = {
        name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else None
        for name, v in draws.items()
    }
    return {**interval, "n_draws": {name: len(v) for name, v in draws.items()}}


def f1_threshold(y: np.ndarray, p_fine: np.ndarray) -> tuple[float, float]:
    """The p_fine threshold (problem at or below it) maximising F1 for "not fine", and that F1."""
    precision, recall, cut = precision_recall_curve(y, -p_fine)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best = int(f1[:-1].argmax())
    return float(-cut[best]), float(f1[best])


def out_of_fold(paths: list[str]) -> dict:
    """Threshold on p_fine that maximises F1 for "not fine" over all folds, with per-fold AUROC."""
    folds = [read_csv(p) for p in paths]
    rows = [r for fold in folds for r in fold]
    y = np.array([r["decision"] != "fine" for r in rows], int)
    p_fine = np.array([float(r["p_fine"]) for r in rows])
    threshold, f1 = f1_threshold(y, p_fine)
    per_fold = [
        roc_auc_score([r["decision"] != "fine" for r in fold], [-float(r["p_fine"]) for r in fold])
        for fold in folds
    ]
    return {
        "n": len(rows),
        "n_problem": int(y.sum()),
        "p_fine_threshold": threshold,
        "f1": f1,
        "auroc": float(roc_auc_score(y, -p_fine)),
        "auroc_per_fold": [float(a) for a in per_fold],
    }


def report(rows: list[dict], threshold: float | None, block_m: float) -> dict:
    y = np.array([r["decision"] != "fine" for r in rows], int)
    blocks = [block(r, block_m) for r in rows]
    p_fine = np.array([float(r["p_fine"]) for r in rows])
    if threshold is None:
        hard = np.array([r["pred"] != "fine" for r in rows], int)
    else:
        hard = (p_fine <= threshold).astype(int)
    features = np.zeros((len(y), 1))
    majority = DummyClassifier(strategy="most_frequent").fit(features, y)
    majority_hard = majority.predict(features)
    majority_score = majority.predict_proba(features)[:, -1]
    truth = [r["decision"] for r in rows]
    return {
        "n": len(rows),
        "n_problem": int(y.sum()),
        "n_blocks": len(set(blocks)),
        "counts": {c: truth.count(c) for c in CLASSES},
        "model": {
            **binary_metrics(y, 1 - p_fine, hard),
            "ci95": bootstrap(blocks, y, 1 - p_fine, hard),
            "confusion": {
                "labels": CLASSES,
                "rows_truth_cols_pred": confusion_matrix(
                    truth, [r["pred"] for r in rows], labels=CLASSES
                ).tolist(),
            },
        },
        "majority": {
            **binary_metrics(y, majority_score, majority_hard),
            "ci95": bootstrap(blocks, y, majority_score, majority_hard),
        },
    }


def labelled(reviews: list[dict], preds: dict, source: str | None = None) -> list[dict]:
    """Review rows, optionally of one source, joined to preds."""
    rows = []
    for r in reviews:
        if source is not None and r["source"] != source:
            continue
        if r["decision"] not in CLASSES:
            raise ValueError(f"unknown decision {r['decision']!r} for {r['project']} {r['tile']}")
        rows.append({**r, **preds[(str(r["project"]), r["tile"])]})
    return rows


def held_out(config: dict, sets: list[str]) -> list[dict]:
    """Validation and test chips of the given sets, without their images."""
    chips = load_chips(config["dataset"], images=False)
    return in_sets([c for c in chips if c["split"] != "train"], sets)


def predictions(paths: list[str]) -> dict:
    return {(r["project"], r["tile"]): r for path in paths for r in read_csv(path)}


def logit(p_fine: np.ndarray) -> np.ndarray:
    p = np.clip(p_fine, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def p_problem(p_fine: np.ndarray, a: float, b: float) -> np.ndarray:
    """Calibrated probability that a chip's labels have a problem."""
    return 1 / (1 + np.exp(-(a * logit(p_fine) + b)))


def fit_calibration(y: np.ndarray, p_fine: np.ndarray) -> dict:
    """Platt coefficients for p_problem and the p_fine threshold that maximises F1."""
    model = LogisticRegression(alpha=0).fit(logit(p_fine)[:, None], y)
    threshold, f1 = f1_threshold(y, p_fine)
    return {
        "a": float(model.coef_[0, 0]),
        "b": float(model.intercept_[0]),
        "p_fine_threshold": threshold,
        "f1": f1,
        "n": len(y),
        "n_problem": int(y.sum()),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("preds")
    parser.add_argument("out")
    parser.add_argument("--set", nargs="+", required=True, help="dataset sets to score")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--calibration", help="calibration.json from tdc-calibrate")
    group.add_argument("--oof", nargs="+", default=[], help="out-of-fold oof.csv files")
    args = parser.parse_args()
    config = load_config(args.config)
    rows = labelled(held_out(config, args.set), predictions([args.preds]))
    oof = out_of_fold(args.oof) if args.oof else None
    if args.calibration:
        threshold = json.loads(Path(args.calibration).read_text())["p_fine_threshold"]
    else:
        threshold = oof["p_fine_threshold"] if oof else None
    random = [r for r in rows if r["source"] == "random"]
    out = {"all": report(rows, threshold, config["block_m"])}
    if random:
        out["random"] = report(random, threshold, config["block_m"])
    if oof:
        out["out_of_fold"] = oof
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def calibrate():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("out", help="calibration.json to write")
    parser.add_argument("--preds", nargs="+", required=True, help="prediction CSVs")
    parser.add_argument("--set", nargs="+", required=True, help="dataset sets to fit on")
    parser.add_argument("--source", help="keep only chips with this source, such as random")
    args = parser.parse_args()
    reviews = held_out(load_config(args.config), args.set)
    rows = labelled(reviews, predictions(args.preds), args.source)
    y = np.array([r["decision"] != "fine" for r in rows], int)
    result = fit_calibration(y, np.array([float(r["p_fine"]) for r in rows]))
    Path(args.out).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))

"""Score chips with one or more checkpoints, averaging their probabilities.

Scores the config's dataset (or the chips of the sets given with --set), or every chip of a
fAIr-ds-builder build with --build, at any chip size and ground resolution: chips are resampled
to the model's gsd_m and a chip larger than one window scores as its window of lowest p_fine.
Writes project, tile, split, n, p_fine (the quality score), p_incomplete, p_misaligned, p_stale,
pred, and with --calibration also p_problem, the calibrated probability of a label problem.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from tdc.chips import chip_index, in_sets, load_chips, load_config, read_chip
from tdc.corrupt import CLASSES
from tdc.evaluate import p_problem
from tdc.train import Model, probabilities

BATCH = 128


def chips_to_score(config: dict, sets: list[str] | None, build: str | None) -> list[dict]:
    if build:
        return chip_index(Path(build))
    chips = load_chips(config["dataset"])
    if sets:
        chips = in_sets(chips, sets)
    return [{**c, "n": len(c["labels"])} for c in chips]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("out")
    parser.add_argument("checkpoints", nargs="+")
    parser.add_argument("--calibration", help="calibration.json from tdc-calibrate")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--set", nargs="+", help="score only these sets of the dataset")
    source.add_argument("--build", help="score every chip of this build folder instead")
    args = parser.parse_args()
    config = load_config(args.config)
    calibration = json.loads(Path(args.calibration).read_text()) if args.calibration else None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = [Model.load_from_checkpoint(c, map_location=device).eval() for c in args.checkpoints]
    chips = chips_to_score(config, args.set, args.build)
    fields = ["project", "tile", "split", "n", *(f"p_{c}" for c in CLASSES), "pred"]
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields + (["p_problem"] if calibration else []))
        writer.writeheader()
        for start in range(0, len(chips), BATCH):
            batch = chips[start : start + BATCH]
            if args.build:
                batch = [
                    {**c, **read_chip(Path(args.build), c["project"], c["tile"])} for c in batch
                ]
            for c, p in zip(batch, probabilities(models, batch, config), strict=True):
                row = {key: c[key] for key in ("project", "tile", "split", "n")}
                row |= {f"p_{name}": round(float(v), 4) for name, v in zip(CLASSES, p, strict=True)}
                row["pred"] = CLASSES[p.argmax()]
                if calibration:
                    p_fine = np.array(row["p_fine"])
                    row["p_problem"] = round(
                        float(p_problem(p_fine, calibration["a"], calibration["b"])), 4
                    )
                writer.writerow(row)
    print(len(chips), "chips ->", args.out)


if __name__ == "__main__":
    main()

"""Made-up mistakes on correct building outlines, close to what validators send back.

Mistakes: missing (outlines removed, small ones more often), misaligned (all or some outlines
moved), extra (building shapes where there is no building) and merged (neighbours drawn as one).
Outlines and the tile footprint are shapely polygons in metres.
"""

import argparse
import math
from pathlib import Path

import numpy as np
import shapely
from datasets import Features, List, Value, load_dataset
from datasets import Image as ImageFeature
from shapely.affinity import rotate, scale, translate

from tdc.chips import from_metres, load_config, polygons, to_metres, write_rows

MISTAKES = ("missing", "misaligned", "extra", "merged")
FEATURES = Features(
    {
        "project": Value("int64"),
        "x": Value("float64"),
        "y": Value("float64"),
        "image": ImageFeature(),
        "crs": Value("string"),
        "bounds": List(Value("float64")),
        "labels": Value("string"),
        "labels_correct": Value("string"),
        **{name: Value("bool") for name in MISTAKES},
        "imagery": Value("string"),
        "license": Value("string"),
    }
)


def visible(shape, footprint) -> bool:
    """True when enough of the outline lies inside the tile to judge it."""
    inside = shape.intersection(footprint).area
    return inside >= min(0.35 * shape.area, 81) and inside > 1.08


def typical_size(labels: list, footprint) -> float:
    """Median building side in metres, by the part inside the tile."""
    sides = [math.sqrt(max(p.intersection(footprint).area, 0.09)) for p in labels]
    return float(np.median(sides)) if sides else 2.4


def random_step(labels: list, footprint, rng) -> tuple[float, float]:
    """A move large enough to matter for buildings of this size."""
    size = typical_size(labels, footprint)
    low = max(0.35 * size, 1.5)
    length = rng.uniform(low, max(min(1.1 * size, 13.5), low * 1.5))
    angle = rng.uniform(0, 2 * math.pi)
    return length * math.cos(angle), length * math.sin(angle)


def missing(labels: list, footprint, rng) -> list | None:
    """Remove some buildings, and all of them in one tile out of ten."""
    seen = [i for i, p in enumerate(labels) if visible(p, footprint)]
    if not seen:
        return None
    share = 1.0 if rng.random() < 0.1 else rng.beta(1.3, 2.6)
    count = min(len(seen), max(1, round(share * len(seen))))
    weight = np.array([labels[i].area for i in seen]) ** -0.45
    gone = set(rng.choice(seen, count, replace=False, p=weight / weight.sum()).tolist())
    return [p for i, p in enumerate(labels) if i not in gone]


def misaligned(labels: list, footprint, rng) -> list | None:
    """Move the whole layer, as with another image, or some of the buildings one by one."""
    seen = [i for i, p in enumerate(labels) if visible(p, footprint)]
    if not seen:
        return None
    if rng.random() < 0.55:
        dx, dy = random_step(labels, footprint, rng)
        factor = rng.uniform(0.85, 1.18) if rng.random() < 0.2 else 1.0
        degrees = rng.uniform(3, 12) * rng.choice([-1, 1]) if rng.random() < 0.25 else 0.0
        centre = footprint.centroid
        turned = [rotate(scale(p, factor, factor, 1, centre), degrees, centre) for p in labels]
        return [translate(p, dx, dy) for p in turned]
    count = max(1, round(rng.uniform(0.3, 1) * len(seen)))
    out = list(labels)
    for i in sorted(rng.choice(seen, count, replace=False).tolist()):
        elongated = out[i].length ** 2 / out[i].area > 17
        if rng.random() < 0.5 and elongated:
            out[i] = rotate(out[i], rng.uniform(15, 60) * rng.choice([-1, 1]), "centroid")
        else:
            out[i] = translate(out[i], *random_step([out[i]], footprint, rng))
    return out


def extra(labels: list, footprint, rng, bank: list) -> list | None:
    """Add building shapes from other tiles where this tile has no building."""
    taken = shapely.union_all([p.buffer(1.2) for p in labels]) if labels else shapely.Polygon()
    want = int(rng.integers(1, 1 + max(1, min(5, round(0.35 * len(labels))))))
    minx, miny, maxx, maxy = footprint.buffer(-1.2).bounds
    out = list(labels)
    for _ in range(want * 25):
        if len(out) - len(labels) == want:
            break
        shape = rotate(bank[int(rng.integers(len(bank)))], rng.uniform(0, 360), "centroid")
        left, bottom, right, top = shape.bounds
        width, height = right - left, top - bottom
        if not 1.8 <= max(width, height) <= 60 or width > maxx - minx or height > maxy - miny:
            continue
        x, y = rng.uniform(minx, maxx - width), rng.uniform(miny, maxy - height)
        shape = translate(shape, x - left, y - bottom)
        if not shape.intersects(taken):
            out.append(shape)
            taken = taken.union(shape.buffer(1.2))
    return out if len(out) > len(labels) else None


def merged(labels: list, footprint, rng) -> list | None:
    """Draw groups of two to four close neighbours as one outline."""
    seen = [i for i, p in enumerate(labels) if visible(p, footprint)]
    if len(seen) < 2:
        return None
    size = typical_size([labels[i] for i in seen], footprint)
    reach = max(0.35 * size, 0.9)
    pairs = [
        (i, j)
        for a, i in enumerate(seen)
        for j in seen[a + 1 :]
        if labels[i].distance(labels[j]) < reach
    ]
    if not pairs:
        return None
    count = max(1, round(rng.uniform(0.1, 0.5) * len(pairs)))
    group = {i: i for i in seen}
    for k in rng.permutation(len(pairs))[:count]:
        a, b = (group[i] for i in pairs[k])
        if a != b and sum(g in (a, b) for g in group.values()) <= 4:
            group = {i: a if g == b else g for i, g in group.items()}
    out = [p for i, p in enumerate(labels) if i not in group]
    for name in set(group.values()):
        members = [labels[i] for i in seen if group[i] == name]
        if len(members) == 1:
            out += members
            continue
        union = shapely.union_all(members)
        if rng.random() < 0.35:
            out += polygons([union.convex_hull])
        elif rng.random() < 0.4:
            out += polygons([union.minimum_rotated_rectangle])
        else:
            gap = reach + 0.6
            grown = union.buffer(gap, join_style="mitre").buffer(-gap, join_style="mitre")
            # Buildings that only face each other at a corner fall apart again
            whole = grown.geom_type == "Polygon"
            out += polygons([grown if whole else union.convex_hull])
    return out


def make_mistakes(labels: list, footprint, rng, settings: dict, bank: list) -> tuple[list, dict]:
    """The outlines with a small harmless shift, and in most tiles one or more mistakes."""
    flags = dict.fromkeys(MISTAKES, False)
    shift = rng.normal(0, 0.06 * typical_size(labels, footprint), 2).clip(-0.9, 0.9)
    out = [translate(p, *shift) for p in labels]
    if rng.random() < settings["correct"]:
        return out, flags
    wanted = [name for name in MISTAKES if rng.random() < settings["rates"][name]]
    if not wanted:
        rates = np.array([settings["rates"][name] for name in MISTAKES])
        wanted = [str(rng.choice(MISTAKES, p=rates / rates.sum()))]
    make = {
        "merged": lambda: merged(out, footprint, rng),
        "missing": lambda: missing(out, footprint, rng),
        "misaligned": lambda: misaligned(out, footprint, rng),
        "extra": lambda: extra(out, footprint, rng, bank),
    }
    for name, change in make.items():
        if name in wanted and (changed := change()) is not None:
            out, flags[name] = changed, True
    return out, flags


def labels_of(row: dict) -> list:
    return polygons(shapely.from_geojson(row["labels_after"]).geoms)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("tiles", nargs="+", help="parquet files written by tdc-tiles")
    parser.add_argument("--out", type=Path, required=True, help="parquet file to write")
    parser.add_argument("--count", type=int, required=True, help="number of tiles to make")
    args = parser.parse_args()
    config = load_config(args.config)
    rng = np.random.default_rng(config["seed"])
    source = load_dataset("parquet", data_files=args.tiles, split="train")
    rows = [source[i] for i in rng.permutation(len(source))]
    correct = []
    for row in rows:
        labels = labels_of(row)
        if labels:
            correct.append((row, *to_metres(row, labels)))
        if len(correct) == args.count:
            break
    bank = [p for _, _, footprint, labels in correct for p in labels if visible(p, footprint)]
    if not bank:
        raise ValueError("no building in the chosen tiles is visible enough")
    made = []
    for row, zone, footprint, labels in correct:
        out, flags = make_mistakes(labels, footprint, rng, config["synthetic"], bank)
        rgb = np.asarray(row["image"].convert("RGB"))
        drawn = {"labels": from_metres(row, zone, out), "labels_correct": labels_of(row)}
        made.append({**row, **flags, **drawn, "rgb": rgb})
    write_rows(args.out, made, FEATURES)
    counts = {name: sum(bool(row[name]) for row in made) for name in MISTAKES}
    print(f"{len(made)} tiles {counts} -> {args.out}")


if __name__ == "__main__":
    main()

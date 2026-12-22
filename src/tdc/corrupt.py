"""Make labelled training samples from verified-good chips by corrupting their labels.

Classes: 0 fine, 1 incomplete (labels dropped), 2 misaligned (labels shifted, scaled or
rotated), 3 stale (building-shaped labels pasted where the imagery shows no building).
Labels and the chip footprint are shapely polygons in metres.
"""

import math

import shapely
from shapely.affinity import rotate, scale, translate

CLASSES = ["fine", "incomplete", "misaligned", "stale"]
MIN_VISIBLE_M2 = 3.6
JITTER_M = 0.45
STALE_GAP_M = 1.2
STALE_SIZE_M = (1.2, 36)


def visible_area(labels, footprint) -> float:
    return shapely.union_all(labels).intersection(footprint).area if labels else 0.0


def misalign(labels, footprint, rng, settings):
    angle = rng.uniform(0, 2 * math.pi)
    shift = rng.uniform(*settings["shift_m"])
    factor = rng.uniform(*settings["scale"]) if rng.random() < 0.3 else 1.0
    degrees = rng.uniform(*settings["rotate_deg"]) * rng.choice([-1, 1])
    degrees = degrees if rng.random() < 0.3 else 0.0
    centre = footprint.centroid
    moved = []
    for p in labels:
        p = rotate(scale(p, factor, factor, origin=centre), degrees, origin=centre)
        moved.append(translate(p, shift * math.cos(angle), shift * math.sin(angle)))
    return moved


def drop(labels, footprint, rng, settings):
    """Remove a few labels, chosen only among those large enough for the gap to show."""
    visible = [i for i, p in enumerate(labels) if visible_area([p], footprint) >= MIN_VISIBLE_M2]
    if not visible:
        return None
    low, high = settings["drop_n"]
    count = min(len(visible), int(rng.integers(low, high + 1)))
    gone = set(rng.choice(visible, size=count, replace=False).tolist())
    return [p for i, p in enumerate(labels) if i not in gone]


def add_stale(labels, footprint, rng, settings, bank):
    """Paste building shapes from other chips where this (complete) chip has no label."""
    taken = shapely.union_all(labels).buffer(STALE_GAP_M) if labels else shapely.Polygon()
    out = list(labels)
    low, high = settings["stale_add"]
    want = int(rng.integers(low, high + 1))
    minx, miny, maxx, maxy = footprint.bounds
    for _ in range(want * 20):
        if len(out) - len(labels) == want:
            break
        shape = rotate(bank[int(rng.integers(len(bank)))], rng.uniform(0, 360), origin="centroid")
        left, bottom, right, top = shape.bounds
        extent = sorted([right - left, top - bottom])
        if extent[1] > STALE_SIZE_M[1] or extent[0] < STALE_SIZE_M[0]:
            continue
        x = rng.uniform(minx - left, maxx - right)
        y = rng.uniform(miny - bottom, maxy - top)
        candidate = translate(shape, x, y)
        if candidate.intersects(taken) or not candidate.within(footprint):
            continue
        out.append(candidate)
        taken = taken.union(candidate)
    return out if len(out) > len(labels) else None


def make_sample(labels, footprint, label, rng, settings, bank):
    """Corrupted labels for the requested class, or None if this chip cannot give it."""
    if label == 0:
        dx, dy = rng.uniform(-JITTER_M, JITTER_M, 2)
        return [translate(p, dx, dy) for p in labels]
    if label == 1:
        return drop(labels, footprint, rng, settings)
    if label == 2:
        if visible_area(labels, footprint) < MIN_VISIBLE_M2:
            return None
        return misalign(labels, footprint, rng, settings)
    return add_stale(labels, footprint, rng, settings, bank)

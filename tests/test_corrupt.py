import numpy as np
import pytest
import shapely

from tdc.chips import polygons
from tdc.corrupt import JITTER_M, STALE_GAP_M, add_stale, drop, make_sample, misalign

CFG = {
    "drop_n": [1, 3],
    "shift_m": [1.5, 6],
    "scale": [1.0, 1.0],
    "rotate_deg": [0, 0],
    "stale_add": [1, 6],
}
FOOTPRINT = shapely.box(0, 0, 76, 76)
BIG = [shapely.box(x, 5, x + 9, 14) for x in (5, 23, 41, 59)]
TINY = shapely.box(5, 60, 6, 61)


@pytest.mark.parametrize("seed", range(20))
def test_drop_removes_one_to_three_large_buildings(seed: int) -> None:
    labels = [*BIG, TINY]
    out = drop(labels, FOOTPRINT, np.random.default_rng(seed), CFG)
    assert out is not None
    assert TINY in out
    assert 1 <= len(labels) - len(out) <= 3


def test_drop_gives_nothing_when_every_building_is_small() -> None:
    assert drop([TINY], FOOTPRINT, np.random.default_rng(0), CFG) is None


@pytest.mark.parametrize("seed", range(10))
def test_misalign_shifts_labels_within_the_configured_distance(seed: int) -> None:
    labels = [shapely.box(30, 30, 42, 42)]
    out = misalign(labels, FOOTPRINT, np.random.default_rng(seed), CFG)
    assert 1.5 <= out[0].centroid.distance(labels[0].centroid) <= 6
    assert out[0].area == pytest.approx(labels[0].area)


@pytest.mark.parametrize("seed", range(10))
def test_add_stale_pastes_inside_the_chip_clear_of_existing_labels(seed: int) -> None:
    labels = BIG[:2]
    out = add_stale(labels, FOOTPRINT, np.random.default_rng(seed), CFG, BIG)
    assert out is not None
    assert out[: len(labels)] == labels
    assert 1 <= len(out) - len(labels) <= 6
    keep_out = shapely.union_all(labels).buffer(STALE_GAP_M)
    assert all(p.within(FOOTPRINT) and not p.intersects(keep_out) for p in out[len(labels) :])


def test_fine_sample_moves_labels_by_at_most_jitter() -> None:
    labels = [shapely.box(30, 30, 42, 42)]
    out = make_sample(labels, FOOTPRINT, 0, np.random.default_rng(0), CFG, BIG)
    assert out[0].hausdorff_distance(labels[0]) <= JITTER_M * np.sqrt(2)


@pytest.mark.parametrize("label", [1, 2, 3])
def test_every_corrupting_class_gives_valid_labels_from_a_repaired_bowtie(label: int) -> None:
    labels = [*polygons([shapely.Polygon([(30, 30), (40, 40), (40, 30), (30, 40)])]), *BIG]
    out = make_sample(labels, FOOTPRINT, label, np.random.default_rng(0), CFG, BIG)
    assert out is not None
    assert all(p.is_valid for p in out)


def test_misaligned_sample_needs_enough_visible_label_area() -> None:
    assert make_sample([TINY], FOOTPRINT, 2, np.random.default_rng(0), CFG, BIG) is None

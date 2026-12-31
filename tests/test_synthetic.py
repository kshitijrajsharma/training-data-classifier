from pathlib import Path

import numpy as np
import pytest
import shapely
from datasets import load_dataset

from tdc import synthetic, tiles
from tdc.chips import load_config, write_rows

CONFIG = str(Path(__file__).parents[1] / "config.yaml")
SETTINGS = load_config(CONFIG)["synthetic"]
TILE = shapely.box(0, 0, 76, 76)
HOUSES = [shapely.box(x, y, x + 8, y + 8) for x in (5, 14, 40) for y in (5, 14, 50)]
SEEDS = range(40)


def area_shared(a: list, b: list) -> float:
    a_all, b_all = shapely.union_all(a), shapely.union_all(b)
    return a_all.intersection(b_all).area / a_all.union(b_all).area


@pytest.mark.parametrize("seed", SEEDS)
def test_missing_only_removes(seed: int) -> None:
    out = synthetic.missing(HOUSES, TILE, np.random.default_rng(seed))
    assert out is not None
    assert len(out) < len(HOUSES)
    assert all(p in HOUSES for p in out)


@pytest.mark.parametrize("seed", SEEDS)
def test_misaligned_keeps_the_number_and_moves_enough_to_see(seed: int) -> None:
    out = synthetic.misaligned(HOUSES, TILE, np.random.default_rng(seed))
    assert out is not None
    assert len(out) == len(HOUSES)
    overlap = [a.intersection(b).area / a.union(b).area for a, b in zip(HOUSES, out, strict=True)]
    assert min(overlap) < 0.75


@pytest.mark.parametrize("seed", SEEDS)
def test_extra_stands_on_free_ground_inside_the_tile(seed: int) -> None:
    out = synthetic.extra(HOUSES, TILE, np.random.default_rng(seed), HOUSES)
    assert out is not None
    added = out[len(HOUSES) :]
    assert added
    assert out[: len(HOUSES)] == HOUSES
    assert all(p.within(TILE) for p in added)
    assert not shapely.union_all(added).intersects(shapely.union_all(HOUSES))


@pytest.mark.parametrize("seed", SEEDS)
def test_merged_draws_neighbours_as_one(seed: int) -> None:
    out = synthetic.merged(HOUSES, TILE, np.random.default_rng(seed))
    assert out is not None
    assert len(out) < len(HOUSES)
    assert shapely.union_all(HOUSES).difference(shapely.union_all(out).buffer(0.01)).area < 1


def test_nothing_to_change_in_an_empty_tile() -> None:
    rng = np.random.default_rng(0)
    for change in (synthetic.missing, synthetic.misaligned, synthetic.merged):
        assert change([], TILE, rng) is None


def test_flags_say_whether_the_outlines_changed() -> None:
    rng = np.random.default_rng(0)
    correct = 0
    for _ in range(200):
        out, flags = synthetic.make_mistakes(HOUSES, TILE, rng, SETTINGS, HOUSES)
        if not any(flags.values()):
            correct += 1
            # The harmless shift is at most 0.9 m on each axis, for buildings of 8 m
            assert area_shared(HOUSES, out) > 0.64
        elif not flags["misaligned"]:
            assert len(out) != len(HOUSES) or area_shared(HOUSES, out) < 0.95
    assert correct == pytest.approx(200 * SETTINGS["correct"], abs=20)


def make_examples(folder: Path, monkeypatch, buildings: list) -> Path:
    tile = tiles.tile_box(309439, 301272)
    west, south, east, north = tile.bounds
    place = np.array([west, south]), np.array([east - west, north - south]) / 76
    labels = [shapely.transform(p, lambda c: place[0] + c * place[1]) for p in buildings]
    row = {
        "project": 7,
        "task": 1,
        "sent_back": True,
        "weight": 1.0,
        "x": 309439,
        "y": 301272,
        "rgb": np.full((256, 256, 3), 90, np.uint8),
        "crs": "EPSG:4326",
        "bounds": tile.bounds,
        "labels_before": [],
        "labels_after": labels,
        "before": None,
        "after": "2025-01-06",
        **dict.fromkeys(tiles.MISTAKES),
        "imagery": "",
        "license": "CC-BY-4.0",
    }
    write_rows(folder / "tiles.parquet", [row] * 5, tiles.FEATURES)
    out = folder / "synthetic.parquet"
    command = ["tdc-synthetic", CONFIG, str(folder / "tiles.parquet"), "--out", str(out)]
    monkeypatch.setattr("sys.argv", [*command, "--count", "4"])
    synthetic.main()
    return out


def test_main_stops_without_a_visible_building(tmp_path: Path, monkeypatch) -> None:
    with pytest.raises(ValueError, match="visible enough"):
        make_examples(tmp_path, monkeypatch, [shapely.box(5, 5, 5.5, 5.5)])


def test_main_writes_the_mistakes_next_to_the_correct_outlines(tmp_path: Path, monkeypatch) -> None:
    out = make_examples(tmp_path, monkeypatch, HOUSES)
    made = load_dataset("parquet", data_files=str(out), split="train")
    assert len(made) == 4
    for r in made:
        same = r["labels"] == r["labels_correct"]
        assert not same
        assert len(shapely.from_geojson(r["labels_correct"]).geoms) == len(HOUSES)

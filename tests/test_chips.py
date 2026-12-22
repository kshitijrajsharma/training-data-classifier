from pathlib import Path

import numpy as np
import pytest
import shapely

from conftest import chip_at
from tdc.chips import (
    block,
    chip_index,
    in_sets,
    load_chips,
    load_config,
    load_pool,
    near,
    polygons,
    raster,
    read_chip,
    utm,
    write_set,
)

CHIP_WIDTH_M = 256 * 1e-5 * 111_320 * np.cos(np.radians(19.5))


def test_read_chip_keeps_labels_in_the_chip_crs(build: Path) -> None:
    chip = read_chip(build, 1, "OAM-100-200-19")
    assert chip["rgb"].shape == (256, 256, 3)
    assert chip["crs"] == "EPSG:4326"
    west, south, east, north = chip["bounds"]
    assert east - west == pytest.approx(256 * 1e-5)
    assert len(chip["labels"]) == 3
    assert all(west <= p.bounds[0] and p.bounds[2] <= east for p in chip["labels"])


def test_raster_resamples_to_the_ground_resolution_and_burns_the_labels(build: Path) -> None:
    chip = read_chip(build, 1, "OAM-100-200-19")
    rgb, mask = raster(chip, chip["labels"], 2.0)
    assert rgb.shape[:2] == mask.shape
    assert mask.shape[1] == pytest.approx(CHIP_WIDTH_M / 2.0, abs=2)
    assert mask.mean() == pytest.approx((40**2 + 20**2 + 50**2) / 256**2, abs=0.01)
    assert raster(chip, [], 2.0)[1].sum() == 0


def test_raster_puts_each_label_where_it_lies_on_the_ground(build: Path) -> None:
    chip = read_chip(build, 1, "OAM-100-200-19")
    _, mask = raster(chip, chip["labels"], 1.0)
    rows, cols = mask.shape[0] / 256, mask.shape[1] / 256
    top, left = slice(int(12 * rows), int(48 * rows)), slice(int(12 * cols), int(48 * cols))
    assert mask[top, left].all()
    mirrored = slice(mask.shape[0] - int(48 * rows), mask.shape[0] - int(12 * rows))
    assert not mask[mirrored, left].any()


def test_invalid_labels_are_made_valid_without_losing_area() -> None:
    bowtie = shapely.Polygon([(0, 0), (4, 4), (4, 0), (0, 4)])
    [*parts] = polygons([bowtie])
    assert all(p.is_valid for p in parts)
    assert sum(p.area for p in parts) == pytest.approx(8)


def test_utm_picks_the_zone_of_the_chip() -> None:
    assert utm(chip_at("OAM-100-200-19", "train")).to_epsg() == 32632


def test_near_measures_the_gap_between_footprints_in_metres() -> None:
    chips = [chip_at("OAM-100-200-19", "train")]
    assert near(chips, [chip_at("OAM-101-200-19", "test")], 1) == {0}
    two_away = [chip_at("OAM-102-200-19", "test")]
    assert near(chips, two_away, CHIP_WIDTH_M - 5) == set()
    assert near(chips, two_away, CHIP_WIDTH_M + 5) == {0}
    assert near([], two_away, 1) == set()


def test_block_groups_chips_by_a_grid_cell_in_metres() -> None:
    first, second = chip_at("OAM-100-200-19", "train"), chip_at("OAM-101-200-19", "train")
    assert block(first, 1e7) == block(second, 1e7)
    assert block(first, 10) != block(second, 10)


def test_chip_index_records_split_and_feature_count(build: Path) -> None:
    rows = {r["tile"]: r for r in chip_index(build)}
    assert rows["OAM-100-200-19"] == {
        "project": 1,
        "tile": "OAM-100-200-19",
        "split": "train",
        "n": 3,
    }
    assert rows["OAM-300-200-19"]["split"] == "validation"
    assert rows["OAM-101-200-19"]["split"] == "none"
    assert rows["OAM-101-200-19"]["n"] == 0


def test_load_config_resolves_run_dir_against_the_config_folder(tmp_path: Path) -> None:
    config_file = tmp_path / "config.yaml"
    config_file.write_text("run_dir: runs/x\n")
    assert load_config(str(config_file))["run_dir"] == tmp_path / "runs" / "x"


def test_load_chips_returns_written_chips_with_split_set_pixels_and_labels(
    project: Path, build: Path
) -> None:
    chips = load_chips(str(project / "data"))
    assert [(c["split"], c["set"], c["tile"], c["decision"]) for c in chips] == [
        ("train", "main", "OAM-100-200-19", "fine"),
        ("train", "main", "OAM-120-200-19", "fine"),
        ("train", "main", "OAM-140-200-19", "incomplete"),
        ("validation", "main", "OAM-300-200-19", "fine"),
        ("validation", "main", "OAM-320-200-19", "incomplete"),
        ("test", "other", "OAM-340-200-19", "stale"),
    ]
    source = read_chip(build, 1, "OAM-100-200-19")
    assert np.array_equal(chips[0]["rgb"], source["rgb"])
    assert chips[0]["crs"] == source["crs"]
    assert chips[0]["bounds"] == pytest.approx(source["bounds"])
    assert all(a.equals(b) for a, b in zip(chips[0]["labels"], source["labels"], strict=True))
    assert "rgb" not in load_chips(str(project / "data"), images=False)[0]


def test_load_pool_lists_region_chip_footprints(project: Path) -> None:
    pool = load_pool(str(project / "data"))
    assert [(r["tile"], r["crs"]) for r in pool] == [
        ("OAM-300-200-19", "EPSG:4326"),
        ("OAM-360-200-19", "EPSG:4326"),
    ]
    assert pool[0]["bounds"] == pytest.approx(chip_at("OAM-300-200-19", "test")["bounds"])


def test_write_set_refuses_to_overwrite_a_shard(project: Path) -> None:
    with pytest.raises(FileExistsError):
        write_set(project / "data", "train", "main", [])


def test_in_sets_raises_for_a_set_without_chips() -> None:
    chips = [{"set": "main"}, {"set": "test2"}]
    assert in_sets(chips, ["test2"]) == [{"set": "test2"}]
    with pytest.raises(ValueError, match="test3"):
        in_sets(chips, ["test2", "test3"])

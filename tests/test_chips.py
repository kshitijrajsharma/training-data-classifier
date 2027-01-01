from pathlib import Path

import numpy as np
import pytest
import shapely
from datasets import Features, Image, List, Value

from tdc.chips import load_chips, polygons, raster, utm, windows, write_rows

DEGREE = 1e-5
SIDE = 256 * DEGREE
WIDTH_M = SIDE * 111_320 * np.cos(np.radians(20))


def pixel_square(x: int, y: int, side: int) -> shapely.Polygon:
    west, north = 10 + x * DEGREE, 20 - y * DEGREE
    return shapely.box(west, north - side * DEGREE, west + side * DEGREE, north)


CHIP = {
    "rgb": np.full((256, 256, 3), 100, np.uint8),
    "crs": "EPSG:4326",
    "bounds": (10, 20 - SIDE, 10 + SIDE, 20),
}
LABELS = [pixel_square(10, 10, 40), pixel_square(100, 100, 20), pixel_square(150, 30, 50)]


def test_raster_resamples_to_the_ground_resolution_and_burns_the_labels() -> None:
    rgb, mask = raster(CHIP, LABELS, 2.0)
    assert rgb.shape[:2] == mask.shape
    assert mask.shape[1] == pytest.approx(WIDTH_M / 2.0, abs=2)
    assert mask.mean() == pytest.approx((40**2 + 20**2 + 50**2) / 256**2, abs=0.01)
    assert raster(CHIP, [], 2.0)[1].sum() == 0


def test_raster_puts_each_label_where_it_lies_on_the_ground() -> None:
    _, mask = raster(CHIP, LABELS, 1.0)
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
    assert utm(CHIP).to_epsg() == 32632


def test_windows_pad_a_small_chip_to_one_centred_window() -> None:
    [(rgb, mask)] = windows(np.ones((100, 120, 3), np.uint8), np.ones((100, 120), np.uint8), 160)
    assert rgb.shape == (160, 160, 3)
    assert mask.sum() == 100 * 120
    assert mask[30, 20] == 1
    assert mask[29, 20] == 0


def test_windows_cover_a_large_chip_with_half_overlapping_windows() -> None:
    mask = np.arange(300 * 200).reshape(300, 200)
    found = windows(np.zeros((300, 200, 3)), mask, 160)
    assert len(found) == 3 * 2
    assert all(m.shape == (160, 160) for _, m in found)
    assert set(np.concatenate([m.ravel() for _, m in found])) == set(mask.ravel())


def test_load_chips_returns_written_chips_with_split_pixels_and_labels(tmp_path: Path) -> None:
    features = Features(
        {
            "tile": Value("string"),
            "image": Image(),
            "bounds": List(Value("float64")),
            "labels": Value("string"),
        }
    )
    pixels = np.random.default_rng(0).integers(0, 256, (4, 16, 16, 3), dtype=np.uint8)
    written: list[dict] = [
        {"tile": str(i), "rgb": rgb, "bounds": CHIP["bounds"], "labels": LABELS[: i % 3]}
        for i, rgb in enumerate(pixels)
    ]
    for split, rows in (("test", [3]), ("validation", [2]), ("train", [0, 1])):
        path = tmp_path / "chips" / split / "main.parquet"
        write_rows(path, [written[i] for i in rows], features)
    chips = load_chips(str(tmp_path))
    splits = [(c["split"], c["tile"]) for c in chips]
    assert splits == [("train", "0"), ("train", "1"), ("validation", "2"), ("test", "3")]
    for chip, source in zip(chips, written, strict=True):
        assert np.array_equal(chip["rgb"], source["rgb"])
        assert chip["bounds"] == pytest.approx(source["bounds"])
        assert all(a.equals(b) for a, b in zip(chip["labels"], source["labels"], strict=True))

import json
from pathlib import Path

import datasets
import datasets.config
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from tdc.chips import read_chip, write_set

RES = 1e-5
LON0, LAT0 = 10.0, 20.0
CONFIG = """seed: 0
run_dir: runs
gsd_m: 2.0
window_px: 160
buffer_m: 150
block_m: 5000
corrupt:
  per_seed: 2
  drop_n: [1, 2]
  shift_m: [5, 20]
  scale: [0.75, 1.3]
  rotate_deg: [4, 15]
  stale_add: [1, 3]
train:
  backbone: resnet18
  epochs: 1
  batch_size: 4
  lr: 0.001
  weight_decay: 0.0001
  real_repeat: 2
  folds: 2
  precision: 32
  num_workers: 1
"""
CARD = """---
configs:
- config_name: chips
  data_files:
  - split: train
    path: chips/train/*.parquet
  - split: validation
    path: chips/validation/*.parquet
  - split: test
    path: chips/test/*.parquet
- config_name: pool
  data_files: pool.parquet
---
"""


def origin(tile: str) -> tuple[float, float]:
    _, x, y, _ = tile.split("-")
    return LON0 + int(x) * 256 * RES, LAT0 - int(y) * 256 * RES


def tile_bounds(tile: str) -> tuple[float, float, float, float]:
    west, north = origin(tile)
    return west, north - 256 * RES, west + 256 * RES, north


def chip_at(tile: str, split: str, decision: str = "fine", source: str = "random") -> dict:
    return {
        "project": 1,
        "tile": tile,
        "split": split,
        "decision": decision,
        "source": source,
        "crs": "EPSG:4326",
        "bounds": tile_bounds(tile),
        "labels": [],
    }


def geo_square(tile: str, x0: int, y0: int, side: int) -> list[tuple[float, float]]:
    west, north = origin(tile)
    px = [(x0, y0), (x0 + side, y0), (x0 + side, y0 + side), (x0, y0 + side), (x0, y0)]
    return [(west + x * RES, north - y * RES) for x, y in px]


def write_chip(root: Path, project: int, tile: str, squares: list[tuple[int, int, int]]):
    project_dir = root / f"project_{project}"
    (project_dir / "chips").mkdir(parents=True, exist_ok=True)
    (project_dir / "labels").mkdir(exist_ok=True)
    profile = {
        "driver": "GTiff",
        "width": 256,
        "height": 256,
        "count": 3,
        "dtype": "uint8",
        "crs": "EPSG:4326",
        "transform": from_origin(*origin(tile), RES, RES),
    }
    with rasterio.open(project_dir / "chips" / f"{tile}.tif", "w", **profile) as dst:
        dst.write(np.full((3, 256, 256), 100, np.uint8))
    features = [
        {
            "type": "Feature",
            "properties": {},
            "geometry": {"type": "Polygon", "coordinates": [geo_square(tile, *s)]},
        }
        for s in squares
    ]
    collection = {"type": "FeatureCollection", "features": features}
    (project_dir / "labels" / f"{tile}.geojson").write_text(json.dumps(collection))


BUILDINGS = [(10, 10, 40), (100, 100, 20), (150, 30, 50)]
TRAIN_TILES = [f"OAM-{x}-200-19" for x in (100, 120, 140, 160)]
VALIDATION_TILE = "OAM-300-200-19"
SHARDS = {
    ("train", "main"): [
        (TRAIN_TILES[0], "fine", "seed"),
        (TRAIN_TILES[1], "fine", "seed"),
        (TRAIN_TILES[2], "incomplete", "targeted"),
    ],
    ("validation", "main"): [
        (VALIDATION_TILE, "fine", "random"),
        ("OAM-320-200-19", "incomplete", "random"),
    ],
    ("test", "other"): [("OAM-340-200-19", "stale", "random")],
}


@pytest.fixture(autouse=True)
def dataset_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def build(tmp_path: Path) -> Path:
    root = tmp_path / "build"
    for tile in TRAIN_TILES:
        write_chip(root, 1, tile, BUILDINGS)
    write_chip(root, 1, VALIDATION_TILE, BUILDINGS[:1])
    write_chip(root, 1, "OAM-320-200-19", BUILDINGS)
    write_chip(root, 1, "OAM-340-200-19", BUILDINGS[:2])
    write_chip(root, 1, "OAM-101-200-19", [])
    splits = {tile: "train" for tile in TRAIN_TILES} | {VALIDATION_TILE: "validation"}
    (root / "splits.json").write_text(json.dumps({"tiles": splits}))
    return root


def write_dataset(folder: Path, build: Path) -> None:
    for (split, name), rows in SHARDS.items():
        chips = []
        for tile, decision, source in rows:
            meta = {"project": 1, "tile": tile, "decision": decision, "source": source}
            chips.append({**meta, "reason": "", **read_chip(build, 1, tile)})
        write_set(folder, split, name, chips)
    tiles = [VALIDATION_TILE, "OAM-360-200-19"]
    pool = [{"project": 1, "tile": t, "crs": "EPSG:4326", "bounds": tile_bounds(t)} for t in tiles]
    datasets.Dataset.from_list(pool).to_parquet(folder / "pool.parquet")
    (folder / "README.md").write_text(CARD)


@pytest.fixture
def project(build: Path) -> Path:
    folder = build.parent
    write_dataset(folder / "data", build)
    (folder / "config.yaml").write_text(f"dataset: {folder / 'data'}\n" + CONFIG)
    return folder

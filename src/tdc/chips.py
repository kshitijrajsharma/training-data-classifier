"""Config, the chip dataset, build chips, and chips as footprints and rasters in metres.

A chip is a dict with rgb (H, W, 3 uint8), crs, bounds (in crs) and labels (shapely polygons in
crs). Distances, buffers and corruption work in a UTM zone near the chip's centre, in metres.
"""

import csv
import functools
import io
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
import shapely
import yaml
from datasets import Dataset, Features, List, Value, load_dataset
from datasets import Image as ImageFeature
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds

SPLITS = ("train", "validation", "test")
FEATURES = Features(
    {
        "project": Value("int64"),
        "tile": Value("string"),
        "set": Value("string"),
        "decision": Value("string"),
        "source": Value("string"),
        "reason": Value("string"),
        "image": ImageFeature(),
        "crs": Value("string"),
        "bounds": List(Value("float64")),
        "labels": Value("string"),
    }
)


def load_config(path: str) -> dict:
    """The YAML config, with run_dir resolved against the config file's folder."""
    config = yaml.safe_load(Path(path).read_text())
    config["run_dir"] = Path(path).resolve().parent / config["run_dir"]
    return config


def read_csv(path: str | Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def polygons(geometries) -> list:
    """The non-empty polygons of geometries, made valid, with multipolygons split into parts."""
    valid = shapely.make_valid(np.asarray(list(geometries), dtype=object))
    parts = shapely.get_parts(shapely.get_parts(valid))
    return [p for p in parts if p.geom_type == "Polygon" and not p.is_empty]


def load_part(dataset: str, name: str):
    """A dataset config from the Hub, or from a local folder's current parquet files."""
    folder = Path(dataset)
    if not folder.is_dir():
        return load_dataset(dataset, name)
    if name == "pool":
        return load_dataset("parquet", data_files={"train": [str(folder / "pool.parquet")]})
    files = {s: sorted(str(p) for p in (folder / name / s).glob("*.parquet")) for s in SPLITS}
    return load_dataset("parquet", data_files={s: found for s, found in files.items() if found})


def load_chips(dataset: str, images: bool = True) -> list[dict]:
    """Every reviewed chip of a Hub dataset id or local folder, with its split, in file order."""
    parts = load_part(dataset, "chips")
    chips = []
    for split in SPLITS:
        rows = parts[split] if images else parts[split].remove_columns("image")
        for row in rows:
            labels = polygons(shapely.from_geojson(row["labels"]).geoms)
            chip = {**row, "split": split, "labels": labels}
            if images:
                chip["rgb"] = np.asarray(row["image"].convert("RGB"))
                del chip["image"]
            chips.append(chip)
    return chips


def load_pool(dataset: str) -> list[dict]:
    """Project, tile, crs and bounds of every validation and test region chip of the source."""
    return list(load_part(dataset, "pool")["train"])


def in_sets(chips: list[dict], sets: list[str]) -> list[dict]:
    """Chips of the given sets; raises for a set that holds none of them."""
    missing = set(sets) - {c["set"] for c in chips}
    if missing:
        raise ValueError(f"no chips in sets {sorted(missing)}")
    return [c for c in chips if c["set"] in sets]


def write_rows(path: Path, rows: list[dict], features: Features) -> None:
    """Write rows as parquet, with rgb as a PNG image and outline lists as GeoJSON."""
    columns: dict[str, list] = {key: [] for key in features}
    for row in rows:
        png = io.BytesIO()
        Image.fromarray(row["rgb"]).save(png, format="PNG")
        for key, column in columns.items():
            value = {"bytes": png.getvalue(), "path": None} if key == "image" else row[key]
            if key.startswith("labels"):
                value = shapely.to_geojson(shapely.GeometryCollection(value))
            column.append(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_dict(columns, features=features).to_parquet(path)


def write_set(folder: Path, split: str, name: str, chips: list[dict]) -> Path:
    """Write chips with their project, tile, decision, source and reason as one parquet shard."""
    path = folder / "chips" / split / f"{name}.parquet"
    if path.exists():
        raise FileExistsError(f"{path} exists; choose another set name")
    write_rows(path, [{**c, "set": name} for c in chips], FEATURES)
    return path


def chip_index(root: Path) -> list[dict]:
    """Project, tile, dataset split and label count of every chip of a fAIr-ds-builder build."""
    splits = json.loads((root / "splits.json").read_text())["tiles"]
    rows = []
    for project_dir in sorted(root.glob("project_*")):
        project = int(project_dir.name.split("_")[1])
        for tif in sorted((project_dir / "chips").glob("*.tif")):
            labels = json.loads((project_dir / "labels" / f"{tif.stem}.geojson").read_text())
            split = splits.get(tif.stem, "none")
            rows.append(
                {"project": project, "tile": tif.stem, "split": split, "n": len(labels["features"])}
            )
    return rows


def read_chip(root: Path, project: int, tile: str) -> dict:
    """A build chip: its RGB, crs and bounds, and its labels reprojected to that crs."""
    project_dir = root / f"project_{project}"
    with rasterio.open(project_dir / "chips" / f"{tile}.tif") as src:
        rgb = src.read([1, 2, 3]).transpose(1, 2, 0)
        crs, bounds = src.crs.to_string(), tuple(src.bounds)
    labels = gpd.read_file(project_dir / "labels" / f"{tile}.geojson")
    if len(labels):
        labels = labels.to_crs(crs)
    return {"rgb": rgb, "crs": crs, "bounds": bounds, "labels": polygons(labels.geometry)}


def footprints(chips: list[dict]) -> gpd.GeoSeries:
    """Chip outlines in EPSG:4326."""
    outlines = gpd.GeoSeries([None] * len(chips), crs="EPSG:4326")
    for crs in {c["crs"] for c in chips}:
        index = [i for i, c in enumerate(chips) if c["crs"] == crs]
        boxes = gpd.GeoSeries([shapely.box(*chips[i]["bounds"]) for i in index], index, crs=crs)
        outlines[index] = boxes.to_crs("EPSG:4326")
    return outlines


def utm(chip: dict):
    """A UTM CRS within half a degree of the chip's centre, cached per whole degree."""
    centre = footprints([chip]).iloc[0].centroid
    return utm_at(round(centre.x), round(centre.y))


@functools.cache
def utm_at(lon: int, lat: int):
    return gpd.GeoSeries([shapely.Point(lon, lat)], crs="EPSG:4326").estimate_utm_crs()


def to_metres(chip: dict, labels: list) -> tuple:
    """The chip's UTM CRS, its footprint and the given labels in that CRS."""
    zone = utm(chip)
    outline = gpd.GeoSeries([shapely.box(*chip["bounds"])], crs=chip["crs"]).to_crs(zone)
    return zone, outline.iloc[0], list(gpd.GeoSeries(labels, crs=chip["crs"]).to_crs(zone))


def from_metres(chip: dict, zone, labels: list) -> list:
    return list(gpd.GeoSeries(labels, crs=zone).to_crs(chip["crs"]))


def near(chips: list[dict], others: list[dict], distance_m: float) -> set[int]:
    """Indexes of chips whose footprint lies within distance_m of any footprint in others."""
    if not chips or not others:
        return set()
    zones = [utm(c) for c in chips]
    left_all, right_all = footprints(chips), footprints(others)
    found = set()
    for zone in set(zones):
        members = [i for i, z in enumerate(zones) if z == zone]
        left = gpd.GeoDataFrame(geometry=left_all[members].to_crs(zone))
        right = gpd.GeoDataFrame(geometry=right_all.to_crs(zone))
        found |= set(left.sjoin(right, predicate="dwithin", distance=distance_m).index)
    return found


def block(chip: dict, size_m: float) -> tuple:
    """The size_m grid cell of the chip's UTM zone that holds the chip's centre."""
    zone, outline, _ = to_metres(chip, [])
    centre = outline.centroid
    return zone.to_string(), int(centre.x // size_m), int(centre.y // size_m)


def raster(chip: dict, labels: list, gsd_m: float) -> tuple[np.ndarray, np.ndarray]:
    """The chip's RGB resampled to gsd_m metres per pixel, and the labels burned in as a mask."""
    minx, miny, maxx, maxy = chip["bounds"]
    corners = [shapely.Point(minx, miny), shapely.Point(maxx, miny), shapely.Point(minx, maxy)]
    corner, right, top = gpd.GeoSeries(corners, crs=chip["crs"]).to_crs(utm(chip))
    width, height = round(corner.distance(right) / gsd_m), round(corner.distance(top) / gsd_m)
    image = Image.fromarray(chip["rgb"]).resize((width, height), Image.Resampling.BILINEAR)
    if not labels:
        return np.asarray(image), np.zeros((height, width), np.uint8)
    transform = from_bounds(minx, miny, maxx, maxy, width, height)
    mask = rasterize(labels, out_shape=(height, width), transform=transform, dtype="uint8")
    return np.asarray(image), mask

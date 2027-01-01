"""Config, the dataset, and chips as outlines and rasters in metres.

A chip is a dict with rgb (H, W, 3 uint8), crs, bounds (in crs) and labels (shapely polygons in
crs). Distances are measured in a UTM zone near the chip's centre, in metres.
"""

import functools
import io
from pathlib import Path

import geopandas as gpd
import numpy as np
import shapely
import yaml
from datasets import Dataset, Features, load_dataset
from PIL import Image
from rasterio.features import rasterize
from rasterio.transform import from_bounds

SPLITS = ("train", "validation", "test")


def load_config(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text())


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
    files = {s: sorted(str(p) for p in (folder / name / s).glob("*.parquet")) for s in SPLITS}
    return load_dataset("parquet", data_files={s: found for s, found in files.items() if found})


def load_chips(dataset: str) -> list[dict]:
    """Every reviewed chip of a Hub dataset id or local folder, with its split, in file order."""
    parts = load_part(dataset, "chips")
    chips = []
    for split in SPLITS:
        for row in parts[split]:
            rgb = np.asarray(row.pop("image").convert("RGB"))
            labels = polygons(shapely.from_geojson(row["labels"]).geoms)
            chips.append({**row, "split": split, "labels": labels, "rgb": rgb})
    return chips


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


def windows(rgb: np.ndarray, mask: np.ndarray, size: int) -> list[tuple]:
    """size x size windows covering the chip, half overlapping; a smaller chip is padded."""
    height, width = mask.shape
    top, left = max(size - height, 0) // 2, max(size - width, 0) // 2
    pad = ((top, max(size - height, 0) - top), (left, max(size - width, 0) - left))
    rgb, mask = np.pad(rgb, (*pad, (0, 0))), np.pad(mask, pad)
    starts = [
        sorted({*range(0, length - size + 1, size // 2), length - size}) for length in mask.shape
    ]
    return [
        (rgb[y : y + size, x : x + size], mask[y : y + size, x : x + size])
        for y in starts[0]
        for x in starts[1]
    ]

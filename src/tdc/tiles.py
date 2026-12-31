"""Tiles of a finished Tasking Manager project with their buildings before and after validation.

Tasks that were sent back give the buildings at the first send-back and at the last approval.
Tasks that never were give the buildings when the mapper finished and at the last approval. Tiles
are zoom 19 squares inside the task, cut from the OpenAerialMap imagery of the project. Building
versions come from the ohsome API, which needs a key in HEIGIT_API_KEY. User names are not stored.
"""

import argparse
import io
import json
import math
import os
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path

import geopandas as gpd
import httpx2 as httpx
import numpy as np
import pandas as pd
import pyproj
import shapely
from datasets import Features, List, Value
from datasets import Image as ImageFeature
from PIL import Image

from tdc.chips import load_config, polygons, utm_at, write_rows

TASKING_MANAGER = "https://tasking-manager-production-api.hotosm.org/api/v2"
OHSOME = "https://api.heigit.org/ohsome-api/v2/extraction/contributions.parquet"
ZOOM = 19
PIXELS = 256
EDGE = 20037508.342789244
TILE = 2 * EDGE / 2**ZOOM
TO_MERCATOR = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3857", always_xy=True)
MISTAKES = ("missing", "extra", "moved", "shape")
FEATURES = Features(
    {
        "project": Value("int64"),
        "task": Value("int64"),
        "sent_back": Value("bool"),
        "weight": Value("float64"),
        "x": Value("float64"),
        "y": Value("float64"),
        "image": ImageFeature(),
        "crs": Value("string"),
        "bounds": List(Value("float64")),
        "labels_before": Value("string"),
        "labels_after": Value("string"),
        "before": Value("string"),
        "after": Value("string"),
        **{name: Value("int64") for name in MISTAKES},
        "imagery": Value("string"),
        "license": Value("string"),
    }
)


def request(client: httpx.Client, method: str, url: str, **options) -> httpx.Response:
    """The answer of a server that may be busy or drop the connection, after at most four tries."""
    for wait in (5, 15, 45):
        try:
            response = client.request(method, url, **options)
        except httpx.TransportError as error:
            print(f"{error}, next try in {wait} s")
        else:
            if response.status_code < 500 and response.status_code != 429:
                return response
        time.sleep(wait)
    return client.request(method, url, **options)


def tasking_manager(client: httpx.Client, path: str) -> dict:
    response = request(client, "GET", f"{TASKING_MANAGER}/projects/{path}")
    response.raise_for_status()
    return response.json()


def imagery_url(project: dict) -> tuple[str, datetime]:
    """The project's OpenAerialMap tile URL and the upload time that its image id carries."""
    imagery = project["imagery"] or ""
    found = re.search(r"https://tiles\.openaerialmap\.org/([0-9a-f]{24})/.+", imagery)
    if not found or not all(name in found[0] for name in ("{z}", "{x}", "{y}")):
        raise ValueError(f"project imagery is not an OpenAerialMap tile URL: {imagery!r}")
    return found[0], datetime.fromtimestamp(int(found[1][:8], 16), UTC)


def comparison(history: list[dict], uploaded: datetime) -> dict | None:
    """The two times to compare, from a task's state changes in order, or None without approval."""
    states = [(datetime.fromisoformat(h["actionDate"]), h["actionText"]) for h in history]
    approved = [t for t, state in states if state == "VALIDATED"]
    if not approved:
        return None
    sent_back = [t for t, state in states if state == "INVALIDATED"]
    if sent_back:
        # A send-back from before the upload was about another image
        first = next((t for t in sent_back if uploaded <= t < approved[-1]), None)
        if first is None:
            return None
        return {"sent_back": True, "before": first, "after": approved[-1]}
    mapped = [t for t, state in states if state == "MAPPED" and t < approved[-1]]
    before = mapped[-1] if mapped else approved[-1]
    return {"sent_back": False, "before": before, "after": approved[-1]}


def tile_box(x: float, y: float) -> shapely.Polygon:
    """The EPSG:4326 footprint of a zoom 19 tile, which may lie between whole tiles."""
    west, north = x * TILE - EDGE, EDGE - y * TILE
    bounds = TO_MERCATOR.transform_bounds(
        west, north - TILE, west + TILE, north, direction="INVERSE"
    )
    return shapely.box(*bounds)


def tiles_inside(area: shapely.Geometry) -> list[tuple[float, float]]:
    """Whole tiles inside the area, or one tile at its centre when only that fits."""
    if area.is_empty:
        return []
    west, south, east, north = TO_MERCATOR.transform_bounds(*area.bounds)
    columns = range(math.floor((west + EDGE) / TILE), math.ceil((east + EDGE) / TILE))
    rows = range(math.floor((EDGE - north) / TILE), math.ceil((EDGE - south) / TILE))
    whole = [(float(x), float(y)) for x in columns for y in rows if area.contains(tile_box(x, y))]
    if whole:
        return whole
    lon, lat = TO_MERCATOR.transform(area.centroid.x, area.centroid.y)
    x = round(((lon + EDGE) / TILE - 0.5) * PIXELS) / PIXELS
    y = round(((EDGE - lat) / TILE - 0.5) * PIXELS) / PIXELS
    return [(x, y)] if area.contains(tile_box(x, y)) else []


def move(geometries: list, dx: float, dy: float) -> list:
    """Geometries in EPSG:4326 moved dx metres east and dy metres north."""
    if not geometries or not (dx or dy):
        return list(geometries)
    centre = shapely.box(*shapely.total_bounds(geometries)).centroid
    series = gpd.GeoSeries(geometries, crs="EPSG:4326")
    zone = utm_at(round(centre.x), round(centre.y))
    return list(series.to_crs(zone).translate(dx, dy).to_crs("EPSG:4326"))


def building_versions(client: httpx.Client, areas: list, end: datetime) -> gpd.GeoDataFrame:
    """Every version of every building around the areas until end, with the time it was valid."""
    around = shapely.union_all([shapely.box(*a.bounds).buffer(0.0005) for a in areas])
    parts = shapely.MultiPolygon(shapely.get_parts(around).tolist())
    until = (end + timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z")
    query = {
        "filter": "building=* and geometry:polygon",
        "aoi": json.loads(shapely.to_geojson(parts)),
        "time": {"start": "earliest", "end": until},
    }
    key = {"authorization": os.environ["HEIGIT_API_KEY"]}
    response = request(client, "POST", OHSOME, json=query, headers=key)
    response.raise_for_status()
    if response.content[-4:] != b"PAR1":
        # ohsome cuts a large answer off without an error, so ask for half of the areas at a time
        if len(areas) == 1:
            raise ValueError("ohsome sent an incomplete answer for a single task")
        half = len(areas) // 2
        halves = [building_versions(client, part, end) for part in (areas[:half], areas[half:])]
        versions = pd.concat(halves).drop_duplicates(["osm_type", "osm_id", "edit_timestamp"])
        return gpd.GeoDataFrame(versions.reset_index(drop=True))
    columns = ["osm_type", "osm_id", "edit_timestamp", "valid_to_timestamp", "contribution_type"]
    table = pd.read_parquet(io.BytesIO(response.content), columns=[*columns, "geom"])
    table = table[table["contribution_type"] != "DELETION"].reset_index(drop=True)
    shapes = shapely.make_valid(shapely.from_wkb(table.pop("geom").to_numpy()))
    return gpd.GeoDataFrame(table, geometry=shapes, crs="EPSG:4326")


def buildings_at(versions: gpd.GeoDataFrame, when: datetime, area: shapely.Geometry) -> list:
    """Buildings that touch the area at a time. Half a minute covers edits saved with the task."""
    near = versions.iloc[versions.sindex.query(area, predicate="intersects")]
    when += timedelta(seconds=30)
    valid = near[(near["edit_timestamp"] <= when) & (near["valid_to_timestamp"] > when)]
    return list(valid.geometry)


def overlap(shape, others: gpd.GeoSeries) -> float:
    """The best intersection over union of the shape with one of the others."""
    near = others.iloc[others.sindex.query(shape, predicate="intersects")]
    if not len(near):
        return 0.0
    shared = near.intersection(shape).area
    return float((shared / (near.area + shape.area - shared)).max())


def mistakes(before: list, after: list, tile: shapely.Polygon, settings: dict) -> dict[str, int]:
    """Buildings of the tile that validation added, removed, moved or clearly redrew."""
    zone = utm_at(round(tile.centroid.x), round(tile.centroid.y))

    def metres(shapes) -> gpd.GeoSeries:
        return gpd.GeoSeries(shapes, crs="EPSG:4326").to_crs(zone)

    old, new, square = metres(polygons(before)), metres(polygons(after)), metres([tile]).iloc[0]
    # Only outlines that did not stay can be the old or the new place of a moved building
    changed_old = old[[overlap(p, new) < settings["same_shape"] for p in old]]
    changed_new = new[[overlap(p, old) < settings["same_shape"] for p in new]]

    def share_covered(shape, others) -> float:
        near = others.iloc[others.sindex.query(shape, predicate="intersects")]
        return near.union_all().intersection(shape).area / shape.area if len(near) else 0.0

    def moved(shape, others) -> bool:
        near = others.iloc[others.sindex.query(shape.buffer(settings["moved_m"]), "intersects")]
        ratio = near.area / shape.area
        return bool(ratio.between(settings["same_size"], 1 / settings["same_size"]).any())

    def large_enough(shapes) -> gpd.GeoSeries:
        return shapes[shapes.intersection(square).area >= settings["min_area_m2"]]

    counts = dict.fromkeys(MISTAKES, 0)
    for shape in large_enough(changed_new):
        if share_covered(shape, old) < settings["covered"]:
            counts["moved" if moved(shape, changed_old) else "missing"] += 1
        elif shape.area >= settings["min_shape_m2"]:
            counts["shape"] += 1
    for shape in large_enough(changed_old):
        gone = share_covered(shape, new) < settings["covered"]
        if gone and not moved(shape, changed_new):
            counts["extra"] += 1
    return counts


def fetch_image(client: httpx.Client, url: str, x: float, y: float) -> np.ndarray | None:
    """The tile's RGB, joined from up to four server tiles, or None where the image has a gap."""
    left, top = math.floor(x), math.floor(y)
    canvas = Image.new("RGB", (2 * PIXELS, 2 * PIXELS))
    for i in range(math.ceil(x) - left + 1):
        for j in range(math.ceil(y) - top + 1):
            address = url.replace("{z}", str(ZOOM))
            address = address.replace("{x}", str(left + i)).replace("{y}", str(top + j))
            response = request(client, "GET", address)
            if response.status_code in (204, 404):
                return None
            response.raise_for_status()
            part = Image.open(io.BytesIO(response.content)).convert("RGB")
            canvas.paste(part.resize((PIXELS, PIXELS)), (i * PIXELS, j * PIXELS))
    a, b = round((x - left) * PIXELS), round((y - top) * PIXELS)
    return np.asarray(canvas.crop((a, b, a + PIXELS, b + PIXELS)))


def usable(rgb: np.ndarray, settings: dict) -> bool:
    black, blank = (rgb.max(2) == 0).mean(), (rgb.min(2) > 250).mean()
    return bool(black <= settings["max_black"] and blank <= settings["max_blank"])


def weigh(rows: list[dict], sent_back: int, approved: int) -> None:
    """Give rows the number of project tiles they stand for, from its tasks of each kind."""
    per_task = Counter(row["task"] for row in rows)
    for kind, total in ((True, sent_back), (False, approved)):
        of_kind = [row for row in rows if row["sent_back"] == kind]
        sampled = len({row["task"] for row in of_kind})
        for row in of_kind:
            row["weight"] = total / sampled * row["tiles_in_task"] / per_task[row["task"]]


def build(
    client: httpx.Client, number: int, settings: dict, offset: tuple[float, float], terms: str
) -> tuple[list[dict], int]:
    """The rows with usable imagery of a project, and the number of tiles that were picked."""
    project = tasking_manager(client, f"{number}/")
    url, uploaded = imagery_url(project)
    area = shapely.from_geojson(json.dumps(project["areaOfInterest"])).buffer(0)
    tasks = {
        t["properties"]["taskId"]: shapely.from_geojson(json.dumps(t["geometry"])).buffer(0)
        for t in tasking_manager(client, f"{number}/tasks/")["features"]
    }
    counts = tasking_manager(client, f"{number}/tasks/invalidated/")["tasks"]
    sent_back = sorted(t["taskId"] for t in counts if t["invalidatedCount"])
    others = sorted(t["taskId"] for t in counts if not t["invalidatedCount"])
    chosen = [
        task
        for tasks_of_kind, most in (
            (sent_back, settings["sent_back_tasks"]),
            (others, settings["approved_tasks"]),
        )
        for task in random.Random(0).sample(tasks_of_kind, min(most, len(tasks_of_kind)))
    ]

    def times(task: int) -> dict | None:
        history = tasking_manager(client, f"{number}/tasks/{task}/")["taskHistory"]
        states = [h for h in history if h["action"] == "STATE_CHANGE"]
        return comparison(sorted(states, key=lambda h: h["actionDate"]), uploaded)

    with ThreadPoolExecutor(2) as pool:
        found_times = zip(chosen, pool.map(times, chosen), strict=True)
        compared = {task: c for task, c in found_times if c}
    squares = {t: tiles_inside(tasks[t].intersection(area)) for t in compared}
    squares = {t: s for t, s in squares.items() if s}
    if not squares:
        raise ValueError(f"project {number} has no approved task that holds a whole tile")
    end = max(compared[t]["after"] for t in squares)
    # With an imagery offset, a building sits offset metres away from its place in the image
    footprints = [move([tasks[t]], *offset)[0] for t in squares]
    versions = building_versions(client, footprints, end)

    rows = []
    for task, places in squares.items():
        found = []
        for x, y in places:
            tile = tile_box(x, y)
            [mapped] = move([tile], *offset)
            before, after = (
                buildings_at(versions, compared[task][when], mapped) for when in ("before", "after")
            )
            if before or after:
                labels = [move(shapes, -offset[0], -offset[1]) for shapes in (before, after)]
                found.append(
                    {
                        "project": number,
                        "task": task,
                        "sent_back": compared[task]["sent_back"],
                        "tiles_in_task": len(places),
                        "x": x,
                        "y": y,
                        "tile": tile,
                        "labels_before": polygons(labels[0]),
                        "labels_after": polygons(labels[1]),
                        "before": compared[task]["before"].isoformat(),
                        "after": compared[task]["after"].isoformat(),
                        "imagery": url,
                    }
                )
        random.Random(number * 100000 + task).shuffle(found)
        rows += found[: settings["per_task"]]
    for row in rows:
        row |= mistakes(row["labels_before"], row["labels_after"], row["tile"], settings)
    with ThreadPoolExecutor(8) as pool:
        images = list(pool.map(lambda r: fetch_image(client, url, r["x"], r["y"]), rows))
    kept = [
        {**row, "rgb": rgb, "license": terms}
        for row, rgb in zip(rows, images, strict=True)
        if rgb is not None and usable(rgb, settings)
    ]
    if not kept:
        raise ValueError(f"none of the {len(rows)} tiles of project {number} has usable imagery")
    weigh(kept, len(sent_back), len(others))
    return kept, len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    parser.add_argument("project", type=int, help="number of a finished Tasking Manager project")
    parser.add_argument("out", type=Path, help="folder for the parquet file, PROJECT.parquet")
    parser.add_argument("--license", required=True, help="image license from OpenAerialMap")
    parser.add_argument(
        "--offset",
        nargs=2,
        type=float,
        default=(0.0, 0.0),
        metavar=("EAST", "NORTH"),
        help="imagery offset in metres from the project instructions",
    )
    args = parser.parse_args()
    settings = load_config(args.config)["tiles"]
    with httpx.Client(timeout=300, follow_redirects=True) as client:
        kept, picked = build(client, args.project, settings, tuple(args.offset), args.license)
    path = args.out / f"{args.project}.parquet"
    write_rows(
        path, [{**row, "crs": "EPSG:4326", "bounds": row["tile"].bounds} for row in kept], FEATURES
    )
    wrong = sum(any(row[name] for name in MISTAKES) for row in kept)
    print(f"{len(kept)} tiles of {picked} have usable imagery, {wrong} with a mistake -> {path}")


if __name__ == "__main__":
    main()

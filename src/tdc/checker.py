# /// script
# requires-python = ">=3.12,<3.15"
# dependencies = [
#   "mercantile==1.2.1",
#   "numpy==2.5.5",
#   "onnxruntime==1.28.0",
#   "pillow==13.0.0",
#   "pyproj==3.8.0",
#   "scipy==1.18.1",
#   "shapely==2.2.0",
# ]
# ///
"""Usage: uv run checker.py IMAGERY_URL AREA.geojson OUTLINES.geojson REPORT.geojson"""

import json
import math
import sys
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from itertools import repeat
from pathlib import Path

import mercantile
import numpy as np
import onnxruntime
import pyproj
import shapely
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = Path(__file__).parent
ZOOM = 19
WINDOW_PIXELS = 512
METRES_PER_PIXEL = 0.15
GRID_CELLS = 256
CELL_SQUARE_METRES = (WINDOW_PIXELS / GRID_CELLS * METRES_PER_PIXEL) ** 2
EARTH = pyproj.Geod(ellps="WGS84")


def pixel_box(bounds):
    west, south, east, north = bounds
    latitude = (south + north) / 2
    width = round(EARTH.inv(west, latitude, east, latitude)[2] / METRES_PER_PIXEL)
    height = round(EARTH.inv(west, south, west, north)[2] / METRES_PER_PIXEL)
    left, top = (WINDOW_PIXELS - width) // 2, (WINDOW_PIXELS - height) // 2
    return left, top, left + width, top + height


def grid_box(bounds):
    return [value * GRID_CELLS / WINDOW_PIXELS for value in pixel_box(bounds)]


def fit_window(image, bounds):
    left, top, right, bottom = pixel_box(bounds)
    window = Image.new("RGB", (WINDOW_PIXELS, WINDOW_PIXELS))
    window.paste(image.resize((right - left, bottom - top), Image.Resampling.BILINEAR), (left, top))
    return np.asarray(window).transpose(2, 0, 1)


def rasterise(outline, bounds, box, size):
    west, south, east, north = bounds
    left, top, right, bottom = box
    canvas = Image.new("L", (size, size))
    pen = ImageDraw.Draw(canvas)
    for ring, value in [(outline.exterior, 1), *((hole, 0) for hole in outline.interiors)]:
        x, y = np.asarray(ring.coords)[:, :2].T
        column = left + (x - west) / (east - west) * (right - left)
        row = top + (north - y) / (north - south) * (bottom - top)
        pen.polygon(list(zip(column, row, strict=True)), fill=value)
    return np.asarray(canvas, bool)


def union_mask(outlines, bounds, box, size):
    mask = np.zeros((size, size), bool)
    for outline in outlines:
        mask |= rasterise(outline, bounds, box, size)
    return mask


def enlarge(building_map):
    cells = len(building_map)
    centres = ((np.arange(GRID_CELLS) + 0.5) * cells / GRID_CELLS - 0.5).clip(0, cells - 1)
    grid = np.meshgrid(centres, centres, indexing="ij")
    return ndimage.map_coordinates(building_map.astype(np.float32), grid, order=1)


def unmapped_spots(building_map, mapped, valid):
    inside = ndimage.binary_erosion(valid[::2, ::2], iterations=3)
    if not inside.any():
        return []
    excluded = ndimage.binary_dilation(mapped, iterations=4) | ~inside
    labels, _ = ndimage.label(np.where(excluded, 0, building_map) > 0.35)
    cover = mapped[inside].mean()
    spots = []
    for number, part in enumerate(ndimage.find_objects(labels), 1):
        cells = labels[part] == number
        area = cells.sum() * CELL_SQUARE_METRES
        if area < 6:
            continue
        height, width = cells.shape
        values = building_map[part][cells]
        fill = cells.sum() / (height * width)
        squareness = min(height, width) / max(height, width)
        features = [values.max(), values.mean(), math.log(area), fill, squareness, cover]
        spots.append((features, labels == number))
    return spots


def logistic(model, features):
    scaled = (np.asarray(features) - model["mean"]) / model["std"]
    return 1 / (1 + np.exp(-(scaled @ np.asarray(model["weights"]) + model["bias"])))


def spot_box(cells, bounds):
    left, top, right, bottom = grid_box(bounds)
    west, south, east, north = bounds
    rows, columns = np.nonzero(cells)
    x = [(column - left) / (right - left) for column in (columns.min(), columns.max() + 1)]
    y = [(row - top) / (bottom - top) for row in (rows.max() + 1, rows.min())]
    return shapely.box(
        west + x[0] * (east - west),
        north - y[0] * (north - south),
        west + x[1] * (east - west),
        north - y[1] * (north - south),
    )


def score_tile(image, outlines, bounds, session, scorers):
    valid = image.max(0) > 0
    if valid.mean() < 0.01:
        return None, []
    mask = union_mask(outlines, bounds, pixel_box(bounds), WINDOW_PIXELS) & valid
    problem, reasons, building_map = session.run(
        ["problem", "reasons", "building_map"],
        {"image": image[None], "mask": mask[None].astype(np.uint8)},
    )
    mapped = union_mask(outlines, bounds, grid_box(bounds), GRID_CELLS)
    found = unmapped_spots(enlarge(building_map[0]), mapped, valid)
    spots = [
        (spot_box(cells, bounds), float(logistic(scorers["unmapped"], features)))
        for features, cells in found
    ]
    return (float(problem.item()), reasons[0]), spots


def read_polygons(path):
    data = json.loads(Path(path).read_text())
    geometries = [
        shapely.from_geojson(json.dumps(geometry))
        for feature in data.get("features", [data])
        if (geometry := feature.get("geometry", feature))
    ]
    parts = shapely.get_parts(
        shapely.get_parts(shapely.make_valid(np.array(geometries, dtype=object)))
    )
    polygons = [part for part in parts if part.geom_type == "Polygon" and not part.is_empty]
    world = shapely.box(-180, -90, 180, 90)
    if not all(world.covers(polygon) for polygon in polygons):
        sys.exit(f"{path} is not in longitude and latitude")
    return polygons


def whole_tiles(area):
    candidates = {
        tile
        for part in shapely.get_parts(area)
        for tile in mercantile.tiles(*part.bounds, zooms=ZOOM)
    }
    tiles = [(tile, shapely.box(*mercantile.bounds(tile))) for tile in sorted(candidates)]
    # Rounded coordinates leave slivers outside an area that was drawn on tile edges.
    return [tile for tile, box in tiles if area.intersection(box).area >= 0.99 * box.area]


def download(url, tile):
    bounds = mercantile.bounds(tile)
    link = url.replace("{z}", str(tile.z)).replace("{x}", str(tile.x)).replace("{y}", str(tile.y))
    request = urllib.request.Request(link, headers={"User-Agent": "outline-checker"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            picture = Image.open(BytesIO(response.read())).convert("RGBA")
    except urllib.error.HTTPError as error:
        # Imagery servers answer 404 outside the scene.
        if error.code != 404:
            raise
        return np.zeros((3, WINDOW_PIXELS, WINDOW_PIXELS), np.uint8)
    black = Image.new("RGBA", picture.size, (0, 0, 0, 255))
    return fit_window(Image.alpha_composite(black, picture).convert("RGB"), bounds)


def tile_properties(tile, scored, scorers):
    properties = {"kind": "tile", "tile": f"{tile.z}/{tile.x}/{tile.y}"}
    if scored is None:
        return {**properties, "score": None, "note": "no imagery"}
    problem, reasons = scored
    named = dict(
        zip(scorers["reasons"], (round(float(reason), 3) for reason in reasons), strict=True)
    )
    flagged = problem >= scorers["tile_threshold"]
    return {**properties, "score": round(problem, 4), "flagged": flagged, **named}


def main(url, area_path, outlines_path, report_path):
    if not all(placeholder in url for placeholder in ("{z}", "{x}", "{y}")):
        sys.exit("the imagery URL needs {z}, {x} and {y}")
    scorers = json.loads((HERE / "scorers.json").read_text())
    session = onnxruntime.InferenceSession(
        HERE / "checker.onnx", providers=["CPUExecutionProvider"]
    )
    area, outlines = shapely.union_all(read_polygons(area_path)), read_polygons(outlines_path)
    if area.is_empty:
        sys.exit("the area file holds no polygon")
    tiles = whole_tiles(area)
    if not tiles:
        sys.exit(f"no whole zoom {ZOOM} tile lies inside the area")
    tree = shapely.STRtree(outlines)
    rows = []
    with ThreadPoolExecutor(8) as pool:
        for tile, image in zip(tiles, pool.map(download, repeat(url), tiles), strict=True):
            bounds = mercantile.bounds(tile)
            box = shapely.box(*bounds)
            inside = [outlines[index] for index in tree.query(box, predicate="intersects")]
            scored, spots = score_tile(image, inside, bounds, session, scorers)
            rows.append((box, tile_properties(tile, scored, scorers)))
            rows += [
                (
                    spot,
                    {
                        "kind": "unmapped building",
                        "score": round(score, 4),
                        "flagged": score >= 0.5,
                    },
                )
                for spot, score in spots
            ]
    without_imagery = sum(properties["score"] is None for _, properties in rows)
    if without_imagery == len(tiles):
        sys.exit("the imagery URL has no imagery for this area")
    rows.sort(key=lambda row: (row[1]["kind"], -(row[1]["score"] or 0)))
    features = [
        {
            "type": "Feature",
            "geometry": json.loads(shapely.to_geojson(geometry)),
            "properties": properties,
        }
        for geometry, properties in rows
    ]
    report = {"type": "FeatureCollection", "features": features}
    Path(report_path).write_text(json.dumps(report, allow_nan=False))
    print(f"{len(tiles) - without_imagery} tiles scored, {without_imagery} without imagery")


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    main(*sys.argv[1:])

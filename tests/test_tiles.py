import io
import json
from datetime import UTC, datetime
from pathlib import Path

import geopandas as gpd
import httpx2 as httpx
import numpy as np
import pytest
import shapely
from datasets import load_dataset
from PIL import Image

from tdc import tiles
from tdc.chips import load_config

SETTINGS = load_config(str(Path(__file__).parents[1] / "config.yaml"))["tiles"]
X, Y = 309439, 301272
TILE = tiles.tile_box(X, Y)
WEST, SOUTH, EAST, NORTH = TILE.bounds
UPLOADED = datetime(2024, 11, 24, tzinfo=UTC)


def house(column: float, row: float, size: float = 0.1) -> shapely.Polygon:
    width, height = EAST - WEST, NORTH - SOUTH
    left, bottom = WEST + column * width, SOUTH + row * height
    return shapely.box(left, bottom, left + size * width, bottom + size * height)


def states(*events: tuple[str, str]) -> list[dict]:
    return [
        {"action": "STATE_CHANGE", "actionText": state, "actionDate": f"{day}T10:00:00.5Z"}
        for state, day in events
    ]


def test_sent_back_task_compares_first_send_back_with_last_approval() -> None:
    history = states(
        ("MAPPED", "2025-01-01"),
        ("INVALIDATED", "2025-01-02"),
        ("INVALIDATED", "2025-01-04"),
        ("VALIDATED", "2025-01-05"),
        ("VALIDATED", "2025-01-06"),
    )
    found = tiles.comparison(history, UPLOADED)
    assert found is not None
    assert found["sent_back"]
    assert (found["before"].day, found["after"].day) == (2, 6)


def test_task_that_was_never_sent_back_starts_when_the_mapper_finished() -> None:
    history = states(
        ("MAPPED", "2025-01-01"), ("MAPPED", "2025-01-03"), ("VALIDATED", "2025-01-05")
    )
    found = tiles.comparison(history, UPLOADED)
    assert found is not None
    assert not found["sent_back"]
    assert (found["before"].day, found["after"].day) == (3, 5)


@pytest.mark.parametrize(
    "history",
    [
        states(("MAPPED", "2025-01-01")),
        states(("INVALIDATED", "2024-01-02"), ("VALIDATED", "2025-01-05")),
        states(("VALIDATED", "2025-01-05"), ("INVALIDATED", "2025-01-06")),
    ],
    ids=["never approved", "sent back before the imagery", "sent back after the approval"],
)
def test_task_without_a_usable_comparison(history: list[dict]) -> None:
    assert tiles.comparison(history, UPLOADED) is None


def test_whole_tiles_inside_a_task() -> None:
    area = shapely.box(*TILE.union(tiles.tile_box(X + 1, Y)).bounds).buffer(1e-6)
    assert tiles.tiles_inside(area) == [(X, Y), (X + 1, Y)]


def test_small_task_gets_one_tile_at_its_centre() -> None:
    area = tiles.tile_box(X + 0.5, Y + 0.5).buffer(1e-5)
    [(x, y)] = tiles.tiles_inside(area)
    assert (x, y) == pytest.approx((X + 0.5, Y + 0.5), abs=1 / 256)
    assert tiles.tiles_inside(TILE.buffer(-1e-5)) == []


def test_move_is_in_metres() -> None:
    [moved] = tiles.move([TILE], 10, -5)
    zone = gpd.GeoSeries([TILE], crs="EPSG:4326").estimate_utm_crs()
    start, end = (
        gpd.GeoSeries([g], crs="EPSG:4326").to_crs(zone).centroid[0] for g in (TILE, moved)
    )
    assert (end.x - start.x, end.y - start.y) == pytest.approx((10, -5), abs=1e-3)


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        ([house(0.1, 0.1)], [house(0.1, 0.1)], {}),
        ([], [house(0.1, 0.1)], {"missing": 1}),
        ([house(0.1, 0.1)], [], {"extra": 1}),
        ([house(0.1, 0.1)], [house(0.21, 0.1)], {"moved": 1}),
        ([house(0.1, 0.1)], [house(0.1, 0.1, 0.2)], {"shape": 1}),
        ([house(0.1, 0.1)], [house(0.1, 0.1), house(0.21, 0.1)], {"missing": 1}),
        ([house(0.1, 0.1), house(0.21, 0.1)], [house(0.1, 0.1)], {"extra": 1}),
        ([], [house(0.1, 0.1, 0.01)], {}),
    ],
    ids=[
        "same",
        "added",
        "removed",
        "moved",
        "redrawn",
        "added next door",
        "removed next door",
        "tiny",
    ],
)
def test_mistakes(before: list, after: list, expected: dict) -> None:
    counts = tiles.mistakes(before, after, TILE, SETTINGS)
    assert {name: n for name, n in counts.items() if n} == expected


def test_weights_add_up_to_the_tiles_of_the_project() -> None:
    rows = [
        {"task": 1, "sent_back": True, "tiles_in_task": 6},
        {"task": 1, "sent_back": True, "tiles_in_task": 6},
        {"task": 2, "sent_back": False, "tiles_in_task": 4},
    ]
    tiles.weigh(rows, sent_back=2, approved=10)
    assert [row["weight"] for row in rows] == [6, 6, 40]


def test_imagery_url_needs_openaerialmap() -> None:
    url, uploaded = tiles.imagery_url(
        {
            "imagery": "tms[22]:https://tiles.openaerialmap.org/674218695f60b100016fc06e/0/a/{z}/{x}/{y}"
        }
    )
    assert url.startswith("https://tiles.openaerialmap.org/")
    assert uploaded.date().isoformat() == "2024-11-23"
    other_place = url.replace("{z}", "{zoom}")
    for wrong in ("https://example.org/{z}/{x}/{y}", other_place):
        with pytest.raises(ValueError, match="not an OpenAerialMap"):
            tiles.imagery_url({"imagery": wrong})


def versions(*rows: tuple[int, str, str, shapely.Polygon]) -> bytes:
    table = gpd.pd.DataFrame(
        {
            "osm_type": ["way"] * len(rows),
            "osm_id": [r[0] for r in rows],
            "edit_timestamp": gpd.pd.to_datetime([r[1] for r in rows], utc=True),
            "valid_to_timestamp": gpd.pd.to_datetime([r[2] for r in rows], utc=True),
            "contribution_type": ["CREATION"] * len(rows),
            "geom": [shapely.to_wkb(r[3]) for r in rows],
        }
    )
    out = io.BytesIO()
    table.to_parquet(out)
    return out.getvalue()


@pytest.fixture
def servers(monkeypatch) -> list[httpx.Request]:
    monkeypatch.setenv("HEIGIT_API_KEY", "test")
    monkeypatch.setattr(tiles.time, "sleep", lambda _: None)
    requests: list[httpx.Request] = []
    area = json.loads(shapely.to_geojson(TILE.buffer(1e-6)))
    history = states(("INVALIDATED", "2025-01-02"), ("VALIDATED", "2025-01-06"))
    imagery = "https://tiles.openaerialmap.org/674218695f60b100016fc06e/0/a/{z}/{x}/{y}"
    answers = {
        "/projects/7/": {"imagery": imagery, "areaOfInterest": area},
        "/projects/7/tasks/": {"features": [{"properties": {"taskId": 1}, "geometry": area}]},
        "/projects/7/tasks/invalidated/": {"tasks": [{"taskId": 1, "invalidatedCount": 1}]},
        "/projects/7/tasks/1/": {"taskHistory": history},
    }
    picture = io.BytesIO()
    Image.new("RGB", (256, 256), (90, 120, 60)).save(picture, format="PNG")
    late = "2030-01-01"
    buildings = versions(
        (1, "2025-01-01", late, house(0.1, 0.1)), (2, "2025-01-05", late, house(0.6, 0.6))
    )

    def answer(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.host == "api.heigit.org":
            return httpx.Response(200, content=buildings)
        if request.url.host == "tiles.openaerialmap.org":
            busy = sum(r.url.host == "tiles.openaerialmap.org" for r in requests) == 1
            return httpx.Response(503) if busy else httpx.Response(200, content=picture.getvalue())
        return httpx.Response(200, json=answers[request.url.path.removeprefix("/api/v2")])

    real = httpx.Client
    monkeypatch.setattr(
        tiles.httpx, "Client", lambda **_: real(transport=httpx.MockTransport(answer))
    )
    return requests


def test_build_writes_the_tile_with_its_missing_building(
    servers, tmp_path: Path, monkeypatch
) -> None:
    config = str(Path(__file__).parents[1] / "config.yaml")
    monkeypatch.setattr(
        "sys.argv", ["tdc-tiles", config, "7", str(tmp_path), "--license", "CC-BY-4.0"]
    )
    tiles.main()
    [row] = load_dataset("parquet", data_files=str(tmp_path / "7.parquet"), split="train")
    assert (row["x"], row["y"], row["sent_back"], row["weight"]) == (X, Y, True, 1)
    assert (row["missing"], row["extra"], row["moved"], row["shape"]) == (1, 0, 0, 0)
    before, after = (shapely.from_geojson(row[f"labels_{t}"]) for t in ("before", "after"))
    assert (len(before.geoms), len(after.geoms)) == (1, 2)
    assert np.asarray(row["image"]).shape == (256, 256, 3)


def test_build_stops_without_usable_imagery(servers, tmp_path: Path, monkeypatch) -> None:
    config = str(Path(__file__).parents[1] / "config.yaml")
    command = ["tdc-tiles", config, "7", str(tmp_path), "--license", "CC-BY-4.0"]
    monkeypatch.setattr("sys.argv", command)
    monkeypatch.setattr(tiles, "usable", lambda *_: False)
    with pytest.raises(ValueError, match="none of the 1 tiles of project 7"):
        tiles.main()
    assert not list(tmp_path.iterdir())


def test_incomplete_ohsome_answer_is_an_error(monkeypatch) -> None:
    monkeypatch.setenv("HEIGIT_API_KEY", "test")
    transport = httpx.MockTransport(lambda _: httpx.Response(200, content=b"PAR1 cut off"))
    with httpx.Client(transport=transport) as client, pytest.raises(ValueError, match="incomplete"):
        tiles.building_versions(client, [TILE], UPLOADED)

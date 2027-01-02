import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime
import pytest
import shapely
import torch
import yaml
from datasets import Features, Image, List, Value

from tdc import checker, outlines, tiles
from tdc.chips import load_config, write_rows

NAMES = 22


def scene() -> tuple[torch.Tensor, torch.Tensor]:
    building = torch.zeros(1, 64, 64)
    building[0, 10:20, 10:20] = building[0, 40:50, 40:50] = 0.98
    return building, torch.ones(1, 64, 64)


def test_measures_tell_a_good_tile_from_a_missing_and_a_shifted_one() -> None:
    building, valid = scene()
    good = (building > 0.5).float()
    missing = good.clone()
    missing[0, 40:50, 40:50] = 0
    fits, lacks, off = (
        outlines.measures(building, cover, valid)[0]
        for cover in (good, missing, good.roll((3, 0), (1, 2)))
    )
    assert len(fits) == NAMES
    outside, unmoved, gain, distance = 5, 17, 18, 19
    assert fits[outside] < 0 < lacks[outside]
    assert fits[unmoved] > 0.95
    assert fits[distance] == 0
    assert off[gain] > 0.2
    assert off[distance] == pytest.approx(3 / 5)


def test_balanced_weights() -> None:
    weight = outlines.balanced(np.array([True, False, False, False]), 100)
    assert weight[0] == pytest.approx(50)
    assert weight[1:].sum() == pytest.approx(50)


@pytest.fixture
def exported(tmp_path: Path) -> tuple[outlines.Checker, Path]:
    torch.manual_seed(0)
    net = outlines.MapNet("ecvitt", pretrained=False)
    model = outlines.Checker(
        net,
        384,
        np.zeros(NAMES),
        np.ones(NAMES),
        np.random.default_rng(0).normal(size=(5, NAMES)),
        np.zeros(5),
        np.array([1.0, 0.0]),
    )
    outlines.export(model.eval(), 512, tmp_path / "checker.onnx")
    return model, tmp_path


def test_exported_checker_gives_the_same_scores_and_runs_in_the_release_script(exported) -> None:
    model, folder = exported
    rng = np.random.default_rng(1)
    image = rng.integers(1, 255, (1, 3, 512, 512), dtype=np.uint8)
    mask = np.zeros((1, 512, 512), np.uint8)
    mask[0, 100:200, 100:200] = 1
    session = onnxruntime.InferenceSession(folder / "checker.onnx")
    found = session.run(None, {"image": image, "mask": mask})
    with torch.no_grad():
        expected = model(torch.from_numpy(image), torch.from_numpy(mask))
    for ours, theirs in zip(expected, found, strict=True):
        assert np.abs(ours.numpy() - np.asarray(theirs)).max() < 1e-4
    unmapped = {"mean": [0] * 6, "std": [1] * 6, "weights": [0] * 6, "bias": 0}
    scorers = {"unmapped": unmapped}
    (problem, reasons), _ = checker.score_tile(
        image[0], [], (32.0, -25.0, 32.0006, -24.9994), session, scorers
    )
    assert 0 <= problem <= 1
    assert len(reasons) == len(outlines.REASONS)


def test_8bit_copy_is_smaller_and_stays_close(exported) -> None:
    _, folder = exported
    rng = np.random.default_rng(2)
    images = torch.from_numpy(rng.integers(1, 255, (4, 3, 512, 512), dtype=np.uint8))
    outlines.export_8bit(folder, images, torch.zeros(4, 512, 512, dtype=torch.uint8))
    sizes = [(folder / name).stat().st_size for name in ("checker.onnx", "checker_8bit.onnx")]
    assert sizes[1] < 0.4 * sizes[0]
    feed = {"image": images[:1].numpy(), "mask": np.zeros((1, 512, 512), np.uint8)}
    full, small = (
        np.asarray(onnxruntime.InferenceSession(folder / name).run(["building_map"], feed)[0])
        for name in ("checker.onnx", "checker_8bit.onnx")
    )
    assert 0 < np.abs(full - small).mean() < 0.02
    graph = onnx.load(folder / "checker_8bit.onnx").graph
    makers = {name: node.op_type for node in graph.node for name in node.output}
    products = [node for node in graph.node if node.op_type == "MatMul"]
    assert all(makers.get(name) == "DequantizeLinear" for name in products[0].input)
    assert all(makers.get(name) != "DequantizeLinear" for name in products[-1].input)


def rows(scores: list[float], wrong: list[bool]) -> list[dict]:
    return [
        {
            "score": s,
            "weight": 1.0,
            "wrong": w,
            "changed": float(w),
            "missing": int(w),
            "moved": 0,
            "extra": 0,
            "score_missing": s,
            "spots": [(s, w)],
            "project": 1,
        }
        for s, w in zip(scores, wrong, strict=True)
    ]


def test_project_results_of_a_perfect_ranking() -> None:
    wrong = [True] * 10 + [False] * 30
    result = outlines.project_results(rows(list(np.linspace(1, 0, 40)), wrong), 0.76, 0.05)
    assert result["auroc"] == result["precision_top20"] == result["auroc_missing"] == 1
    assert result["recall_top20"] == pytest.approx(0.8)
    assert result["precision_all"] == result["flagged"] == pytest.approx(0.25)
    assert result["unmapped_top100"] == pytest.approx(0.25)


HOUSES = [(0.1, 0.1), (0.24, 0.1), (0.7, 0.6), (0.2, 0.7)]


def houses(tile: shapely.Polygon, count: int) -> list[shapely.Polygon]:
    west, south, east, north = tile.bounds
    width, height = east - west, north - south
    corners = [(west + x * width, south + y * height) for x, y in HOUSES[:count]]
    return [shapely.box(x, y, x + 0.12 * width, y + 0.12 * height) for x, y in corners]


def picture(count: int) -> np.ndarray:
    """Bright roofs where houses() puts buildings, and a paler place that is not a building."""
    rgb = np.full((256, 256, 3), 60, np.uint8)
    rgb[170:200, 90:120] = 135
    for x, y in HOUSES[:count]:
        left, bottom = round(x * 256), round((1 - y) * 256)
        rgb[bottom - 31 : bottom, left : left + 31] = 220
    return rgb


def write_project(folder: Path, split: str, project: int) -> None:
    """Six tiles of a project; in every second one the mapper missed two buildings."""
    rows = []
    for i in range(6):
        x, y = 309400 + 10 * project + i, 301200
        tile = tiles.tile_box(x, y)
        after = houses(tile, 4)
        before = after[: 2 if i % 2 else 4]
        settings = load_config(CONFIG)["tiles"]
        rows.append(
            {
                "project": project,
                "task": i,
                "sent_back": bool(i % 2),
                "weight": 1.0,
                "x": x,
                "y": y,
                "rgb": picture(4),
                "crs": "EPSG:4326",
                "bounds": tile.bounds,
                "labels_before": before,
                "labels_after": after,
                "before": "2025-01-01",
                "after": "2025-01-06",
                "imagery": "",
                "license": "CC-BY-4.0",
                **tiles.mistakes(before, after, tile, settings),
            }
        )
    if project == 3:  # like the older tiles, without outlines before validation
        old = {**rows[0], "labels_before": [], **dict.fromkeys(tiles.MISTAKES)}
        rows += [old, {**old, "labels_after": []}]
    write_rows(folder / "tiles" / split / f"{project}.parquet", rows, tiles.FEATURES)


CHIP_FEATURES = Features(
    {
        "project": Value("int64"),
        "tile": Value("string"),
        "decision": Value("string"),
        "source": Value("string"),
        "image": Image(),
        "crs": Value("string"),
        "bounds": List(Value("float64")),
        "labels": Value("string"),
    }
)


def write_chips(folder: Path, split: str, column: int, row: int = 301000) -> None:
    chips = []
    for i in range(8):
        tile = tiles.tile_box(309000 + column + i, row)
        chips.append(
            {
                "project": 1,
                "tile": f"{split}-{i}",
                "decision": "incomplete" if i % 2 else "fine",
                "source": "random",
                "rgb": picture(4),
                "crs": "EPSG:4326",
                "bounds": tile.bounds,
                "labels": houses(tile, 2 if i % 2 else 4),
            }
        )
    write_rows(folder / "chips" / split / "main.parquet", chips, CHIP_FEATURES)


def write_mapped(folder: Path, first: float = 309300) -> None:
    tiles_mapped = []
    for i in range(4):
        tile = tiles.tile_box(first + i, 301200)
        tiles_mapped.append(
            {
                "project": 9,
                "tile": f"mapped-{i}",
                "rgb": picture(4),
                "crs": "EPSG:4326",
                "bounds": tile.bounds,
                "labels": houses(tile, 4),
            }
        )
    features = Features({k: v for k, v in CHIP_FEATURES.items() if k not in ("decision", "source")})
    write_rows(folder / "mapped" / "train" / "main.parquet", tiles_mapped, features)


CONFIG = str(Path(__file__).parents[1] / "config.yaml")


class BrightRoofs(torch.nn.Module):
    """Stands in for MapNet, which needs more than two steps. Its input must be 64 px wide."""

    def __init__(self, *_):
        super().__init__()
        self.backbone, self.lateral = (
            torch.nn.Conv2d(3, 1, 1, bias=False),
            torch.nn.Conv2d(1, 1, 1, bias=False),
        )
        self.head = torch.nn.Identity()
        with torch.no_grad():
            self.backbone.weight[:] = torch.tensor([5.0, 0, 0])[None, :, None, None]
            self.lateral.weight.fill_(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lateral(self.backbone(x))[:, 0]


def test_results_need_tiles_with_and_without_a_mistake() -> None:
    with pytest.raises(ValueError, match="with and without"):
        outlines.project_results(rows([0.9, 0.1], [True, True]), 0.5, 0.05)


def test_map_has_one_value_per_cell() -> None:
    net = outlines.MapNet(load_config(CONFIG)["outlines"]["backbone"], pretrained=False)
    assert net(torch.zeros(2, 3, 96, 96)).shape == (2, 64, 64)


def test_train_then_evaluate(tmp_path: Path, monkeypatch, capsys) -> None:
    """The whole path with a few steps and without downloaded weights."""
    data = tmp_path / "data"
    for column, split in enumerate(("train", "validation", "test")):
        write_chips(data, split, 100 * column)
    for project, split in ((1, "train"), (2, "train"), (3, "train"), (4, "test")):
        write_project(data, split, project)
    write_mapped(data)
    config = yaml.safe_load(Path(CONFIG).read_text()) | {"dataset": str(data)}
    config["outlines"] |= {"base_projects": [1], "update_projects": [2, 3], "batch_size": 4}
    config["outlines"] |= {"precision": "32-true", "input_px": 64}
    for stage in ("base", "update"):
        config["outlines"][stage]["steps"] = 2
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(outlines, "MapNet", BrightRoofs)
    monkeypatch.setattr(outlines, "teacher_maps", lambda t, *_: outlines.share(t.after))
    learned, scored, models, measured, judged = [], [], [], [], []
    fit_map, fit = outlines.fit_map, outlines.LogisticRegression.fit
    monkeypatch.setattr(
        outlines, "fit_map", lambda net, *a: learned.append(len(a[1])) or fit_map(net, *a)
    )
    monkeypatch.setattr(
        outlines.LogisticRegression,
        "fit",
        lambda self, x, *a, **k: scored.append(x) or models.append(self) or fit(self, x, *a, **k),
    )
    measures, auroc = outlines.measures, outlines.roc_auc_score
    monkeypatch.setattr(
        outlines, "measures", lambda *a: measured.append(measures(*a)) or measured[-1]
    )
    monkeypatch.setattr(
        outlines, "roc_auc_score", lambda y, s: judged.append((y, s)) or auroc(y, s)
    )
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["tdc-outlines", "train", str(path), str(out)])
    outlines.main()
    assert learned[0] == 8 + 6 + 4  # train chips, base project, mapped tiles
    assert learned[1] == learned[0] + 2 * 8  # an update project, as often as the others
    made_up = 6 * yaml.safe_load(path.read_text())["outlines"]["synthetic_per_tile"]
    sizes = [len(x) for x in scored]
    assert sizes[2] - sizes[0] > made_up  # a left-out project takes its made-up mistakes along
    made_up = made_up // 6 * (4 + 6 + 6 + 1)  # fine chips and the update tiles with buildings
    assert sizes[2] == made_up + 8 + 12 + 14  # chips, counted tiles, all tiles after validation
    # The scores of left-out project 2, whose mistakes follow those of the four fine chips
    made, _, before, _ = (values.numpy() for values in measured[:4])
    others = np.delete(made, slice(4 * 5, 10 * 5), axis=0)
    assert sizes[0] == len(others) + 8 + 6 + 8
    spread = others.std(0) + 1e-6
    scaled = ((before[:6] - others.mean(0)) / spread).clip(-6, 6)
    expected = scaled @ models[0].coef_[0] + models[0].intercept_[0]
    assert judged[0][1] == pytest.approx(expected, abs=1e-4)
    scaled = ((others - others.mean(0)) / spread).clip(-6, 6)
    assert scored[0][: len(others)] == pytest.approx(scaled, abs=1e-4)
    assert sizes[-1] == 6 * 2 + 12  # missing buildings and pale places of the counted tiles
    names = {
        "checker.onnx",
        "checker_8bit.onnx",
        "network.pt",
        "checker.py",
        "scorers.json",
        "config.yaml",
    }
    assert {f.name for f in out.iterdir()} == names
    capsys.readouterr()
    monkeypatch.setattr("sys.argv", ["tdc-outlines", "evaluate", str(path), str(out)])
    outlines.main()
    results = json.loads(capsys.readouterr().out)
    assert results["projects"]["4"]["tiles"] == 6
    assert results["mean"]["precision_all"] == pytest.approx(0.5)
    assert results["projects"]["4"]["auroc"] == 1
    assert "shape_only" not in results["flagged_by_mistake"]


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"update_projects": [2, 4]}, "are test projects"),
        ({"update_projects": [2, 99]}, "no train tiles"),
        ({"update_projects": [2]}, "needs two projects"),
    ],
)
def test_train_refuses_wrong_projects(tmp_path: Path, monkeypatch, change, message) -> None:
    write_chips(tmp_path / "data", "train", 0)
    write_chips(tmp_path / "data", "validation", 100)
    write_chips(tmp_path / "data", "test", 200)
    for project, split in ((1, "train"), (2, "train"), (4, "test")):
        write_project(tmp_path / "data", split, project)
    config = yaml.safe_load(Path(CONFIG).read_text()) | {"dataset": str(tmp_path / "data")}
    config["outlines"] |= {"base_projects": [1], **change}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("sys.argv", ["tdc-outlines", "train", str(path), str(tmp_path / "out")])
    with pytest.raises(ValueError, match=message):
        outlines.main()


@pytest.mark.parametrize(
    ("chips", "mapped", "count"),
    [((0, 301000), 309420, 4), ((0, 301000), 309416, 1), ((420, 301199), 309300, 7)],
)
def test_train_refuses_chips_and_tiles_on_the_ground_of_an_update_project(
    tmp_path: Path, monkeypatch, chips: tuple[int, int], mapped: float, count: int
) -> None:
    write_chips(tmp_path / "data", "train", *chips)
    write_chips(tmp_path / "data", "validation", 100)
    write_chips(tmp_path / "data", "test", 200)
    for project, split in ((1, "train"), (2, "train"), (3, "train"), (4, "test")):
        write_project(tmp_path / "data", split, project)
    write_mapped(tmp_path / "data", first=mapped)
    config = yaml.safe_load(Path(CONFIG).read_text()) | {"dataset": str(tmp_path / "data")}
    config["outlines"] |= {"base_projects": [1], "update_projects": [2, 3]}
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr("sys.argv", ["tdc-outlines", "train", str(path), str(tmp_path / "out")])
    monkeypatch.setattr(outlines, "Tiles", None)  # the next step fails at once if the check is gone
    with pytest.raises(ValueError, match=f"^{count} train chips or tiles touch"):
        outlines.main()

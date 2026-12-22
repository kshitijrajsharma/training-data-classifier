import csv
import json
from pathlib import Path

import lightning as L
import pytest
import torch
from torch.utils.data import DataLoader

from conftest import write_chip
from tdc import evaluate, predict, train
from tdc.chips import load_chips, load_config, read_chip, write_set


def run(monkeypatch, command: list[str], entry) -> None:
    monkeypatch.setattr("sys.argv", command)
    entry()


def test_smoke_training_runs_one_batch(project: Path, monkeypatch) -> None:
    run(
        monkeypatch,
        ["tdc-train", str(project / "config.yaml"), "--seed", "0", "--smoke"],
        train.main,
    )
    assert (project / "runs" / "seed0" / "config.yaml").exists()


@pytest.fixture
def checkpoint(project: Path) -> Path:
    L.seed_everything(0)
    config = load_config(str(project / "config.yaml"))
    chips = train.training_chips(config, load_chips(config["dataset"]), [])
    loader = DataLoader(train.ChipDataset(config, chips), batch_size=4)
    model = train.Model("resnet18", 0.001, 0.0001)
    trainer = L.Trainer(accelerator="cpu", max_steps=1, logger=False, enable_checkpointing=False)
    trainer.fit(model, loader)
    path = project / "model.ckpt"
    trainer.save_checkpoint(path)
    return path


def test_predict_calibrate_evaluate_on_a_checkpoint(
    project: Path, checkpoint: Path, monkeypatch
) -> None:
    config = str(project / "config.yaml")
    preds, calibration, report = project / "preds.csv", project / "cal.json", project / "eval.json"
    run(monkeypatch, ["tdc-predict", config, str(preds), str(checkpoint)], predict.main)
    rows = list(csv.DictReader(preds.open()))
    assert len(rows) == 6
    assert all(
        abs(sum(float(r[f"p_{c}"]) for c in ("fine", "incomplete", "misaligned", "stale")) - 1)
        < 0.01
        for r in rows
    )
    command = [
        "tdc-calibrate",
        config,
        str(calibration),
        "--preds",
        str(preds),
        "--set",
        "main",
        "--source",
        "random",
    ]
    run(monkeypatch, command, evaluate.calibrate)
    assert json.loads(calibration.read_text())["n"] == 2
    command = [
        "tdc-predict",
        config,
        str(preds),
        str(checkpoint),
        "--calibration",
        str(calibration),
    ]
    run(monkeypatch, command, predict.main)
    assert all(0 <= float(r["p_problem"]) <= 1 for r in csv.DictReader(preds.open()))
    run(
        monkeypatch,
        [
            "tdc-evaluate",
            config,
            str(preds),
            str(report),
            "--set",
            "main",
            "--calibration",
            str(calibration),
        ],
        evaluate.main,
    )
    result = json.loads(report.read_text())["all"]
    assert result["n"] == 2
    assert result["counts"]["incomplete"] == 1


def test_write_oof_scores_held_out_chips_with_their_given_labels(
    project: Path, checkpoint: Path, monkeypatch
) -> None:
    config = load_config(str(project / "config.yaml"))
    held = train.training_chips(config, load_chips(config["dataset"]), [])
    model = train.Model.load_from_checkpoint(checkpoint, map_location="cpu")
    path = project / "oof.csv"
    train.write_oof(config, model, held, path)
    rows = list(csv.DictReader(path.open()))
    assert [(r["tile"], r["decision"]) for r in rows] == [
        ("OAM-100-200-19", "fine"),
        ("OAM-120-200-19", "fine"),
        ("OAM-140-200-19", "incomplete"),
    ]
    preds = project / "preds.csv"
    command = ["tdc-predict", str(project / "config.yaml"), str(preds), str(checkpoint)]
    run(monkeypatch, command, predict.main)
    predicted = {r["tile"]: float(r["p_fine"]) for r in csv.DictReader(preds.open())}
    for r in rows:
        assert float(r["p_fine"]) == pytest.approx(predicted[r["tile"]], abs=1e-3)


def test_predict_scores_one_set_or_a_whole_build(
    project: Path, build: Path, checkpoint: Path, monkeypatch
) -> None:
    config, preds = str(project / "config.yaml"), project / "preds.csv"
    run(
        monkeypatch,
        ["tdc-predict", config, str(preds), str(checkpoint), "--set", "other"],
        predict.main,
    )
    assert [r["tile"] for r in csv.DictReader(preds.open())] == ["OAM-340-200-19"]
    command = ["tdc-predict", config, str(preds), str(checkpoint), "--build", str(build)]
    run(monkeypatch, command, predict.main)
    rows = {r["tile"]: r for r in csv.DictReader(preds.open())}
    assert len(rows) == 8
    assert rows["OAM-101-200-19"]["n"] == "0"
    assert rows["OAM-300-200-19"]["split"] == "validation"


def test_predict_scores_chips_larger_than_one_window_as_one_row_each(
    project: Path, build: Path, checkpoint: Path, monkeypatch
) -> None:
    config = project / "config.yaml"
    config.write_text(config.read_text().replace("gsd_m: 2.0", "gsd_m: 0.5"))
    preds = project / "preds.csv"
    command = ["tdc-predict", str(config), str(preds), str(checkpoint), "--build", str(build)]
    run(monkeypatch, command, predict.main)
    assert len(list(csv.DictReader(preds.open()))) == 8


def test_evaluate_reports_all_chips_and_skips_an_empty_random_subset(
    project: Path, build: Path, checkpoint: Path, monkeypatch
) -> None:
    meta = {"project": 1, "tile": "OAM-160-200-19", "decision": "stale", "source": "targeted"}
    chip = {**meta, "reason": "", **read_chip(build, 1, "OAM-160-200-19")}
    write_set(project / "data", "test", "picked", [chip])
    config, preds, report = str(project / "config.yaml"), project / "preds.csv", project / "e.json"
    run(monkeypatch, ["tdc-predict", config, str(preds), str(checkpoint)], predict.main)
    command = ["tdc-evaluate", config, str(preds), str(report), "--set", "picked"]
    run(monkeypatch, command, evaluate.main)
    result = json.loads(report.read_text())
    assert result["all"]["n"] == 1
    assert "random" not in result


class MaskDetector(torch.nn.Module):
    """Gives a low p_fine to a window that holds labels and 0.25 to one that doesn't."""

    def __init__(self):
        super().__init__()
        self.unused = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        labelled = (x[:, 3] > 0).flatten(1).any(1).float()
        return torch.stack([-10 * labelled, *[torch.zeros_like(labelled)] * 3], 1)


def test_a_chip_takes_the_scores_of_its_window_of_lowest_p_fine(build: Path) -> None:
    write_chip(build, 1, "OAM-500-200-19", [(200, 200, 40)])
    chip = read_chip(build, 1, "OAM-500-200-19")
    config = {"gsd_m": 0.5, "window_px": 160, "train": {"batch_size": 4}}
    with torch.no_grad():
        scores = train.probabilities([MaskDetector()], [chip], config)
    assert scores.shape == (1, 4)
    assert scores[0, 0] < 0.01

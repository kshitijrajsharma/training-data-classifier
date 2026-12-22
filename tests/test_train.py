from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import chip_at
from tdc.chips import load_chips, load_config, near
from tdc.train import ChipDataset, fold_split, sample_rng, training_chips, windows

CONFIG = {"buffer_m": 150}
TRAIN = [
    chip_at("OAM-100-200-19", "train", source="seed"),
    chip_at("OAM-140-200-19", "train", "incomplete", "targeted"),
]


def test_training_chips_keep_train_chips_and_corrupt_only_seed_chips() -> None:
    selected = training_chips(CONFIG, [*TRAIN, chip_at("OAM-300-200-19", "validation")], [])
    assert [(c["tile"], c["label"], c["corrupt"]) for c in selected] == [
        ("OAM-100-200-19", 0, True),
        ("OAM-140-200-19", 1, False),
    ]


def test_training_chips_reject_a_train_chip_next_to_a_validation_chip() -> None:
    with pytest.raises(ValueError, match="within 150 m"):
        training_chips(CONFIG, [*TRAIN, chip_at("OAM-101-200-19", "validation")], [])


def test_training_chips_reject_a_train_chip_next_to_a_pool_chip() -> None:
    with pytest.raises(ValueError, match="within 150 m"):
        training_chips(CONFIG, TRAIN, [chip_at("OAM-141-201-19", "test")])


def test_training_chips_allow_a_chip_one_chip_width_away() -> None:
    assert len(training_chips(CONFIG, TRAIN, [chip_at("OAM-142-200-19", "test")])) == 2


def test_training_chips_reject_a_chip_listed_twice() -> None:
    with pytest.raises(ValueError, match="twice"):
        training_chips(CONFIG, [*TRAIN, chip_at("OAM-100-200-19", "train", "stale")], [])


def test_fold_split_keeps_training_chips_away_from_held_out_chips() -> None:
    config = {"train": {"folds": 2}, "seed": 0, "buffer_m": 150, "block_m": 1000}
    chips = [{**chip_at(f"OAM-{i * 10}-0-19", "train"), "label": i % 2} for i in range(8)]
    chips.append({**chip_at("OAM-1-0-19", "train"), "label": 0})
    for fold in (0, 1):
        train, held = fold_split(config, chips, fold)
        assert held
        assert near(train, held, 150) == set()
        assert {c["tile"] for c in train}.isdisjoint(c["tile"] for c in held)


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


def test_sample_rng_follows_the_torch_seed() -> None:
    torch.manual_seed(5)
    first = sample_rng().random(3)
    torch.manual_seed(5)
    assert np.array_equal(sample_rng().random(3), first)


def test_stale_paste_bank_holds_only_seed_chip_buildings(project: Path) -> None:
    config = load_config(str(project / "config.yaml"))
    dataset = ChipDataset(config, training_chips(config, load_chips(config["dataset"]), []))
    assert len(dataset.bank) == 2 * 3


def test_a_training_chip_larger_than_one_window_is_refused(project: Path) -> None:
    config = load_config(str(project / "config.yaml"))
    config["window_px"] = 64
    dataset = ChipDataset(config, training_chips(config, load_chips(config["dataset"]), []))
    with pytest.raises(ValueError, match="larger than one window"):
        dataset[0]

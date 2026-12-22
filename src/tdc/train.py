"""Train the chip quality classifier on corrupted copies of checked seed chips plus real chips.

--seed N trains on all chips into run_dir/seed{N}; --fold K trains one cross-validation fold over
block_m blocks into run_dir/fold{K} and writes oof.csv for its held-out chips. Input is a
window_px window at gsd_m metres per pixel, 4 channels (RGB + label mask); output is 4 classes,
and p_fine is the chip's quality score.
"""

import argparse
import csv
import shutil
from pathlib import Path

import lightning as L
import numpy as np
import shapely
import timm
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset

from tdc.chips import (
    block,
    from_metres,
    load_chips,
    load_config,
    load_pool,
    near,
    raster,
    to_metres,
)
from tdc.corrupt import CLASSES, make_sample

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_input(rgb: np.ndarray, mask: np.ndarray) -> torch.Tensor:
    image = (rgb.astype(np.float32) / 255 - MEAN) / STD
    label = mask.astype(np.float32)[..., None] * 2 - 1
    return torch.from_numpy(np.concatenate([image, label], -1).transpose(2, 0, 1).copy())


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


def sample_rng() -> np.random.Generator:
    """A generator seeded from torch, whose per-worker seeds follow seed_everything."""
    return np.random.default_rng(int(torch.randint(0, 2**62, (1,)).item()))


def augment(rgb: np.ndarray, mask: np.ndarray, rng) -> tuple[np.ndarray, np.ndarray]:
    turns = int(rng.integers(4))
    rgb, mask = np.rot90(rgb, turns), np.rot90(mask, turns)
    if rng.random() < 0.5:
        rgb, mask = rgb[:, ::-1], mask[:, ::-1]
    brightened = rgb.astype(np.float32) * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
    return np.clip(brightened, 0, 255), mask


def training_chips(config: dict, chips: list[dict], pool: list[dict]) -> list[dict]:
    """Train-split chips, beyond buffer_m of held-out chips; seed chips get corrupted."""
    selected = [
        {**c, "label": CLASSES.index(c["decision"]), "corrupt": c["source"] == "seed"}
        for c in chips
        if c["split"] == "train"
    ]
    keys = [(c["project"], c["tile"]) for c in selected]
    if len(keys) != len(set(keys)):
        raise ValueError("a chip is listed twice in the train split")
    held = [*pool, *(c for c in chips if c["split"] != "train")]
    close = sorted(near(selected, held, config["buffer_m"]))
    if close:
        c = selected[close[0]]
        raise ValueError(
            f"{c['project']} {c['tile']} is within {config['buffer_m']} m of a held-out chip"
        )
    return selected


def fold_split(config: dict, chips: list[dict], fold: int) -> tuple[list[dict], list[dict]]:
    """Training and held-out chips of one fold; training chips near held-out blocks are left out."""
    folds = StratifiedGroupKFold(
        config["train"]["folds"], shuffle=True, random_state=config["seed"]
    )
    blocks = [block(c, config["block_m"]) for c in chips]
    labels = [c["label"] for c in chips]
    _, held_index = list(folds.split(np.zeros(len(chips)), labels, [str(b) for b in blocks]))[fold]
    held_blocks = {blocks[i] for i in held_index}
    held = [c for c, b in zip(chips, blocks, strict=True) if b in held_blocks]
    rest = [c for c, b in zip(chips, blocks, strict=True) if b not in held_blocks]
    close = near(rest, held, config["buffer_m"])
    return [c for i, c in enumerate(rest) if i not in close], held


class ChipDataset(Dataset):
    """Augmented samples: per_seed corrupted ones per seed chip, real_repeat per real chip."""

    def __init__(self, config: dict, chips: list[dict]):
        self.config = config
        repeats = {True: config["corrupt"]["per_seed"], False: config["train"]["real_repeat"]}
        self.chips = [(c, to_metres(c, c["labels"]) if c["corrupt"] else None) for c in chips]
        self.items = [i for i, c in enumerate(chips) for _ in range(repeats[c["corrupt"]])]
        self.bank = [shapely.Polygon(p.exterior) for _, m in self.chips if m for p in m[2]]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        item, metres = self.chips[self.items[index]]
        rng = sample_rng()
        label, labels = item["label"], item["labels"]
        if item["corrupt"]:
            zone, footprint, source = metres
            corrupted = None
            while corrupted is None:
                label = int(rng.integers(4))
                settings = self.config["corrupt"]
                corrupted = make_sample(source, footprint, label, rng, settings, self.bank)
            labels = from_metres(item, zone, corrupted)
        rgb, mask = augment(*raster(item, labels, self.config["gsd_m"]), rng)
        window = windows(rgb, mask, self.config["window_px"])
        if len(window) > 1:
            raise ValueError(f"{item['project']} {item['tile']} is larger than one window")
        return to_input(*window[0]), label


class Model(L.LightningModule):
    def __init__(self, backbone: str, lr: float, weight_decay: float):
        super().__init__()
        self.save_hyperparameters()
        self.net = timm.create_model(backbone, pretrained=True, in_chans=4, num_classes=4)

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, _):
        x, y = batch
        logits = self(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        self.log("train_loss", loss, prog_bar=True)
        self.log("train_acc", (logits.argmax(1) == y).float().mean(), prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.hparams["lr"], weight_decay=self.hparams["weight_decay"]
        )
        steps = int(self.trainer.estimated_stepping_batches)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=steps)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "interval": "step"},
        }


def fit(config: dict, chips: list[dict], out: Path, smoke: bool) -> Model:
    settings = config["train"]
    loader = DataLoader(
        ChipDataset(config, chips),
        batch_size=settings["batch_size"],
        shuffle=True,
        num_workers=settings["num_workers"],
        persistent_workers=True,
    )
    model = Model(settings["backbone"], settings["lr"], settings["weight_decay"])
    trainer = L.Trainer(
        max_epochs=settings["epochs"],
        precision=settings["precision"],
        default_root_dir=out,
        fast_dev_run=smoke,
        accelerator="cpu" if smoke else "gpu",
        deterministic=True,
        callbacks=[ModelCheckpoint(save_top_k=0, save_last=True)],
        logger=CSVLogger(out),
    )
    trainer.fit(model, loader)
    return model


def probabilities(models: list, chips: list[dict], config: dict) -> np.ndarray:
    """Class probabilities of each chip, averaged over models, from its window of lowest p_fine."""
    inputs, owner = [], []
    for i, c in enumerate(chips):
        for window in windows(*raster(c, c["labels"], config["gsd_m"]), config["window_px"]):
            inputs.append(to_input(*window))
            owner.append(i)
    device = next(models[0].parameters()).device
    batch_size, scores = config["train"]["batch_size"], []
    for start in range(0, len(inputs), batch_size):
        with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16):
            x = torch.stack(inputs[start : start + batch_size]).to(device)
            scores.append(torch.stack([m(x).float().softmax(1) for m in models]).mean(0).cpu())
    per_window, owner = torch.cat(scores).numpy(), np.array(owner)
    best = [
        np.flatnonzero(owner == i)[per_window[owner == i, 0].argmin()] for i in range(len(chips))
    ]
    return per_window[best]


def write_oof(config: dict, model: Model, held: list[dict], path: Path) -> None:
    """p_fine of each held-out chip, scored as labelled, with its decision (seed keeps are fine)."""
    model.eval()
    p_fine = probabilities([model], held, config)[:, 0]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["project", "tile", "decision", "p_fine"])
        for c, p in zip(held, p_fine, strict=True):
            writer.writerow([c["project"], c["tile"], CLASSES[c["label"]], round(float(p), 4)])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("config")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--seed", type=int, help="train on all chips into run_dir/seed{N}")
    group.add_argument("--fold", type=int, help="train one fold, with the config seed")
    parser.add_argument("--smoke", action="store_true", help="run one CPU batch")
    args = parser.parse_args()
    config = load_config(args.config)
    seed = config["seed"] if args.seed is None else args.seed
    L.seed_everything(seed, workers=True)
    chips = training_chips(config, load_chips(config["dataset"]), load_pool(config["dataset"]))
    if args.fold is None:
        train, held, out = chips, [], config["run_dir"] / f"seed{seed}"
    else:
        train, held = fold_split(config, chips, args.fold)
        out = config["run_dir"] / f"fold{args.fold}"
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out / "config.yaml")
    print(f"{len(train)} training chips, {len(held)} held out -> {out}")
    model = fit(config, train, out, args.smoke)
    if held and not args.smoke:
        write_oof(config, model, held, out / "oof.csv")


if __name__ == "__main__":
    main()

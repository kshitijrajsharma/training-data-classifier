"""Train, export and test the building outline checker.

train:    a small network learns where buildings are from checked outlines and from the maps of a
          frozen DINOv2 network, is then updated with finished projects, and a linear layer learns
          to score how well outlines fit that map. Writes the checker script with its model
          files, an 8-bit copy, the network for further training, and the training config.
evaluate: scores the test tiles with an exported checker and prints the results as JSON.
"""

import argparse
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import onnx
import onnxruntime
import shapely
import timm
import torch
import yaml
from lightly_train._models.ecvit.ecvit import (
    ECVIT_PRESETS,
    ECVIT_PRETRAINED_URLS,
    VisionTransformer,
)
from onnxruntime.quantization import CalibrationDataReader, QuantType, quantize_static
from PIL import Image
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, RandomSampler, TensorDataset

from tdc import checker, synthetic
from tdc.chips import (
    footprints,
    from_metres,
    load_chips,
    load_config,
    load_part,
    polygons,
    raster,
    to_metres,
    windows,
)

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
REASONS = synthetic.MISTAKES
CELLS = 64
SHIFTS = [(dy, dx) for dy in range(-5, 6) for dx in range(-5, 6)]


def window(row: dict, labels: list, config: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """The tile's RGB and outline mask, resampled and padded to one input window."""
    parts = windows(*raster(row, labels, config["gsd_m"]), config["window_px"])
    if len(parts) != 1:
        raise ValueError(f"tile of project {row['project']} is larger than one window")
    image, mask = parts[0]
    return torch.from_numpy(image).permute(2, 0, 1), torch.from_numpy(mask)


def share(mask: torch.Tensor, cells: int = CELLS) -> torch.Tensor:
    """The covered share of each cell of a coarse grid, for (n, h, w) masks."""
    parts = [F.adaptive_avg_pool2d(part[:, None].float(), cells)[:, 0] for part in mask.split(256)]
    return torch.cat(parts)


class Tiles:
    """Images of tiles with the outlines before and after validation, as masks."""

    def __init__(self, rows: list[dict], config: dict):
        self.rows = rows
        size = config["window_px"]
        self.image = torch.empty(len(rows), 3, size, size, dtype=torch.uint8)
        self.before, self.after = (
            torch.empty(len(rows), size, size, dtype=torch.uint8) for _ in "ba"
        )
        for i, row in enumerate(rows):
            self.image[i], self.after[i] = window(row, row["after"], config)
            same = row["before"] is row["after"]
            self.before[i] = self.after[i] if same else window(row, row["before"], config)[1]
        self.valid = self.image.amax(1) > 0
        for mask in (self.before, self.after):
            mask *= self.valid
        self.project = np.array([row["project"] for row in rows])

    def part(self, start: int, stop: int) -> Tiles:
        """Some of the tiles, without a copy of their images."""
        view = copy(self)
        for name in ("rows", "image", "before", "after", "valid", "project"):
            setattr(view, name, getattr(self, name)[start:stop])
        return view


def project_rows(dataset: str, split: str, projects: list[int] | None = None) -> list[dict]:
    """Tiles of finished projects; before is empty where the dataset has no earlier outlines."""
    part = load_part(dataset, "tiles")[split]
    if projects is not None:
        if absent := set(projects) - set(part["project"]):
            raise ValueError(f"no {split} tiles of projects {sorted(absent)} in {dataset}")
        part = part.select(np.flatnonzero(np.isin(part["project"], projects)))
    rows = []
    for row in part:
        row["rgb"] = np.asarray(row.pop("image").convert("RGB"))
        for time in ("before", "after"):
            text = row.pop(f"labels_{time}")
            row[time] = polygons(shapely.from_geojson(text).geoms) if text else []
        rows.append(row)
    return rows


def chip_rows(dataset: str) -> list[dict]:
    """Reviewed training and validation chips; their outlines count as before and after."""
    chips = [c for c in load_chips(dataset) if c["split"] != "test"]
    return [{**c, "before": c["labels"], "after": c["labels"]} for c in chips]


def mapped_rows(dataset: str) -> list[dict]:
    """Well mapped tiles that teach the network where buildings are."""
    rows = []
    for row in load_part(dataset, "mapped")["train"]:
        rgb = np.asarray(row.pop("image").convert("RGB"))
        labels = polygons(shapely.from_geojson(row["labels"]).geoms)
        rows.append({**row, "rgb": rgb, "before": labels, "after": labels})
    return rows


def normalise(image: torch.Tensor) -> torch.Tensor:
    mean, std = (torch.tensor(v, device=image.device).view(1, 3, 1, 1) for v in (MEAN, STD))
    return (image.float() / 255 - mean) / std


def shrink(x: torch.Tensor, side: int) -> torch.Tensor:
    return F.interpolate(x, size=(side, side), mode="bilinear", antialias=True)


@torch.no_grad()
def teacher_maps(tiles: Tiles, fine: np.ndarray, settings: dict) -> torch.Tensor:
    """Soft building maps from a linear layer on frozen DINOv2 features of the fine chips."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    side = settings["teacher_px"]
    net: Any = timm.create_model(settings["teacher"], pretrained=True, num_classes=0, img_size=side)
    net.to(device).eval()

    def features(images: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device, dtype=torch.bfloat16):
            tokens = net.forward_features(shrink(normalise(images.to(device)), side))
        return tokens[:, net.num_prefix_tokens :].float()

    known = torch.cat([features(tiles.image[i]).cpu() for i in np.array_split(fine, 16)])
    grid = int(known.shape[1] ** 0.5)
    cover, valid = share(tiles.after[fine], grid), share(tiles.valid[fine], grid)
    building = (cover > 0.7) & (valid > 0.95)
    ground = (F.max_pool2d(cover[:, None], 3, 1, 1)[:, 0] < 0.02) & (valid > 0.95)
    used = (building | ground).flatten()
    x, y = known.flatten(0, 1)[used].numpy(), building.flatten()[used].numpy()
    mean, std = x.mean(0), x.std(0) + 1e-4
    weight = np.where(y, 0.5 / y.sum(), 0.5 / (~y).sum())
    layer = Ridge(alpha=settings["teacher_penalty"]).fit((x - mean) / std, 2.0 * y - 1, weight)
    maps = []
    for images in tiles.image.split(32):
        tokens = features(images).cpu()
        logit = layer.predict((tokens.flatten(0, 1).numpy() - mean) / std)
        coarse = torch.from_numpy(logit).float().view(len(images), 1, grid, grid)
        maps.append(torch.sigmoid(4 * F.interpolate(coarse, (CELLS, CELLS), mode="bilinear"))[:, 0])
    return torch.cat(maps)


class MapNet(nn.Module):
    """EdgeCrafter's small transformer with one building logit per 1.2 m cell."""

    def __init__(self, backbone: str, pretrained: bool, width: int = 64):
        super().__init__()
        preset: dict[str, Any] = ECVIT_PRESETS[backbone]
        channels = preset["embed_dim"]
        sizes = {name: preset[name] for name in ("embed_dim", "num_heads", "ffn_ratio")}
        self.backbone = VisionTransformer(**sizes, return_layers=[10, 11])
        if pretrained:
            weights = torch.hub.load_state_dict_from_url(
                ECVIT_PRETRAINED_URLS[backbone], map_location="cpu", weights_only=True
            )
            self.backbone.load_state_dict(weights)
        self.lateral = nn.ModuleList(nn.Conv2d(c, width, 1) for c in (channels // 2, channels))
        self.head = nn.Sequential(
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, 1, 1, groups=width),
            nn.Conv2d(width, width, 1),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        height, width = x.shape[-2] // 16, x.shape[-1] // 16
        fine = []
        convolutions: Any = self.backbone.patch_embed.convs
        hook = convolutions[-1].register_forward_hook(lambda *call: fine.append(call[2]))
        blocks = self.backbone(x)
        hook.remove()
        coarse = (blocks[0] + blocks[1]) / 2
        found = [fine[0], coarse.transpose(1, 2).reshape(len(x), -1, height, width)]
        total = sum(
            F.interpolate(layer(level), size=(height * 2, width * 2), mode="bilinear")
            for layer, level in zip(self.lateral, found, strict=True)
        )
        return F.interpolate(self.head(total), size=(CELLS, CELLS), mode="bilinear")[:, 0]


class MapTraining(L.LightningModule):
    """Half of the loss follows checked outlines, the other half the teacher's map."""

    def __init__(self, net: MapNet, settings: dict, side: int):
        super().__init__()
        self.net, self.settings, self.side = net, settings, side

    def training_step(self, batch, _):
        image, cover, valid, teacher, checked = batch
        image, target = image.float(), torch.stack([cover, valid, teacher], 1)
        turns = int(torch.randint(4, ()))
        image, target = (torch.rot90(t, turns, (2, 3)) for t in (image, target))
        if torch.rand(()) < 0.5:
            image, target = image.flip(3), target.flip(3)
        padding = image.sum(1, keepdim=True) == 0
        shape = (len(image), 1, 1, 1)
        gain = image.new_empty(shape).uniform_(0.7, 1.3)
        tint = image.new_empty((len(image), 3, 1, 1)).uniform_(0.9, 1.1)
        shift = image.new_empty(shape).uniform_(-25, 25)
        image = image.where(padding, (image * gain * tint + shift).clamp(0, 255))
        logit = self.net(shrink(normalise(image), self.side)).float()
        cover, valid, teacher = target.unbind(1)
        # Open ground that the network takes for a building counts more
        false_alarm = (cover < 0.02) & (logit.detach() > -0.85)
        weight = valid * checked[:, None, None] * torch.where(false_alarm, self.settings["hard"], 1)
        outline_loss = F.binary_cross_entropy_with_logits(logit, cover, weight, reduction="sum")
        teacher_loss = F.binary_cross_entropy_with_logits(logit, teacher, valid, reduction="sum")
        return 0.5 * outline_loss / weight.sum().clamp(min=1) + 0.5 * teacher_loss / valid.sum()

    def configure_optimizers(self):
        rate, steps = self.settings["lr"], self.settings["steps"]
        new = [*self.net.lateral.parameters(), *self.net.head.parameters()]
        groups = [{"params": self.net.backbone.parameters()}, {"params": new}]
        optimizer = torch.optim.AdamW(groups, lr=rate, weight_decay=0.01)
        schedule = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, [rate / 3, rate], total_steps=steps, pct_start=0.1
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": schedule, "interval": "step"},
        }


def fit_map(net: MapNet, data: TensorDataset, picks: np.ndarray, settings: dict, config: dict):
    """Train net on the picked tiles of data; a tile listed twice is drawn twice as often."""
    options, size = config["outlines"], config["outlines"]["batch_size"]
    subset = torch.utils.data.Subset(data, picks.tolist())
    draws = RandomSampler(subset, replacement=True, num_samples=settings["steps"] * size)
    trainer = L.Trainer(
        max_steps=settings["steps"],
        precision=options["precision"],
        gradient_clip_val=1.0,
        logger=False,
        enable_checkpointing=False,
        enable_model_summary=False,
    )
    model = MapTraining(net.train(), settings, options["input_px"])
    trainer.fit(model, DataLoader(subset, batch_size=size, sampler=draws, num_workers=0))
    return net.eval().cpu()


@torch.no_grad()
def building_maps(net: MapNet, images: torch.Tensor, side: int) -> torch.Tensor:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net.to(device)
    maps = [
        torch.sigmoid(net(shrink(normalise(batch.to(device)), side))).cpu()
        for batch in images.split(64)
    ]
    net.cpu()
    return torch.cat(maps)


def average(values: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    return (values * where).flatten(1).sum(1) / where.flatten(1).sum(1).clamp(min=1)


def ranked(values: torch.Tensor, where: torch.Tensor, other: float, largest: bool) -> torch.Tensor:
    """The values of the chosen cells in order, with the other cells set to a fixed value."""
    filled = torch.where(where, values, torch.full_like(values, other)).flatten(1)
    return filled.sort(1, descending=largest)[0]


def measures(building: torch.Tensor, cover: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """22 numbers per tile that say how well the outlined share fits the building map."""
    half = [F.avg_pool2d(t[:, None], 2)[:, 0] for t in (building, cover, valid)]
    q, m, v = half[0] * 2 - 1, half[1], half[2]
    around = F.max_pool2d(m[:, None], 3, 1, 1)[:, 0]
    outside, far = (around < 0.05) & (v > 0.95), (m < 0.02) & (v > 0.95)
    inside, ring = (m > 0.6) & (v > 0.9), (around > 0.3) & (m < 0.15) & (v > 0.9)
    high = ranked(q, outside, -1.5, largest=True)
    high_far = ranked(q, far, -1.5, largest=True)
    low = ranked(q, inside, 1.5, largest=False)
    count = inside.flatten(1).sum(1)
    numbers = [
        average(q, inside),
        average(q, ring),
        average(q, outside),
        average(q, inside) - average(q, ring),
        high[:, 0],
        high[:, :3].mean(1),
        high[:, :8].mean(1),
        high_far[:, :8].mean(1),
        (high > 0).float().mean(1) * 10,
        (high_far > 0).float().mean(1) * 10,
        low[:, 0],
        low[:, :4].mean(1),
        (low < 0).float().sum(1) / count.clamp(min=1),
        inside.flatten(1).float().mean(1) * 5,
        m.flatten(1).mean(1) * 5,
        (count == 0).float(),
        (ring.flatten(1).sum(1) == 0).float(),
    ]
    # The best overlap lies away from the middle when the outlines are off
    seen = building * valid
    total = seen.flatten(1).sum(1) + cover.flatten(1).sum(1) + 1
    overlap = torch.stack(
        [2 * (seen * cover.roll(s, (1, 2))).flatten(1).sum(1) / total for s in SHIFTS], 1
    )
    distance = torch.tensor([math.hypot(*s) for s in SHIFTS], device=cover.device)
    best, where = overlap.max(1)
    unmoved = overlap[:, SHIFTS.index((0, 0))]
    mapped, drawn = seen.flatten(1).mean(1), cover.flatten(1).mean(1)
    numbers += [
        unmoved,
        best - unmoved,
        distance[where] / 5 * (best > 0.2),
        mapped * 5,
        (mapped - drawn) * 5,
    ]
    return torch.stack(numbers, 1)


class Checker(nn.Module):
    """Image and outline mask in; problem probability, reason probabilities and map out."""

    mean: torch.Tensor
    std: torch.Tensor
    weights: torch.Tensor
    bias: torch.Tensor
    calibration: torch.Tensor

    def __init__(self, net: MapNet, side: int, mean, std, weights, bias, calibration):
        super().__init__()
        self.net, self.side = net, side
        named = {
            "mean": mean,
            "std": std,
            "weights": weights,
            "bias": bias,
            "calibration": calibration,
        }
        for name, value in named.items():
            self.register_buffer(name, torch.as_tensor(np.asarray(value), dtype=torch.float32))

    def forward(self, image: torch.Tensor, mask: torch.Tensor):
        x = normalise(image)
        size = (self.side, self.side)
        building = torch.sigmoid(self.net(F.interpolate(x, size=size, mode="bilinear")))
        cover = F.avg_pool2d(mask.float()[:, None], 8)[:, 0]
        valid = F.avg_pool2d((image.amax(1, keepdim=True) > 0).float(), 8)[:, 0]
        numbers = ((measures(building, cover, valid) - self.mean) / self.std).clamp(-6, 6)
        scores = numbers @ self.weights.T + self.bias
        problem = self.calibration[0] * scores[:, 0] + self.calibration[1]
        return torch.sigmoid(problem), torch.sigmoid(scores[:, 1:]), building


def export(model: Checker, pixels: int, path: Path) -> None:
    """One ONNX file that takes the image and the outline mask of a tile."""
    example = (
        torch.randint(1, 255, (1, 3, pixels, pixels), dtype=torch.uint8),
        torch.zeros(1, pixels, pixels, dtype=torch.uint8),
    )
    torch.onnx.export(
        model,
        example,
        path,
        input_names=["image", "mask"],
        output_names=["problem", "reasons", "building_map"],
        dynamo=True,
        external_data=False,
        opset_version=20,
    )


class Examples(CalibrationDataReader):
    """Training tiles that set the value ranges of the 8-bit copy."""

    def __init__(self, images: torch.Tensor, masks: torch.Tensor):
        picks = np.random.default_rng(0).permutation(len(images))[:64].tolist()
        self.feeds = iter({"image": images[[i]].numpy(), "mask": masks[[i]].numpy()} for i in picks)

    def get_next(self) -> Any:
        return next(self.feeds, None)


def export_8bit(folder: Path, images: torch.Tensor, masks: torch.Tensor) -> None:
    """A smaller copy of checker.onnx; the comparison with the outlines keeps full precision."""
    kinds = ["Conv", "MatMul"]
    nodes = onnx.load(folder / "checker.onnx").graph.node
    # Nodes are in order of use, and the scores are computed after the map
    scoring = [node.name for node in nodes if node.op_type in kinds][-1]
    quantize_static(
        folder / "checker.onnx",
        folder / "checker_8bit.onnx",
        Examples(images, masks),
        per_channel=True,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        op_types_to_quantize=kinds,
        nodes_to_exclude=[scoring],
    )


def balanced(y: np.ndarray, total: float) -> np.ndarray:
    """Weights that give both classes half of the total."""
    return total * np.where(y, 0.5 / max(y.sum(), 1), 0.5 / max((~y).sum(), 1))


def synthetic_masks(rows: list[dict], config: dict) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Outline shares with made-up mistakes, the row of each, and which mistakes it has."""
    rng = np.random.default_rng(config["seed"])
    metres = [to_metres(row, row["after"]) for row in rows]
    bank = [p for _, area, labels in metres[::3] for p in labels if synthetic.visible(p, area)]
    covers, index, flags = [], [], []
    for i, (row, (zone, area, labels)) in enumerate(zip(rows, metres, strict=True)):
        for _ in range(config["outlines"]["synthetic_per_tile"]):
            drawn, made = synthetic.make_mistakes(labels, area, rng, config["synthetic"], bank)
            image, mask = window(row, from_metres(row, zone, drawn), config)
            covers.append(share((mask * (image.amax(0) > 0))[None])[0])
            index.append(i)
            flags.append([made[name] for name in REASONS])
    return torch.stack(covers), np.array(index), np.array(flags)


def spots(building: torch.Tensor, row: dict, valid: torch.Tensor) -> tuple[list, list]:
    """Unmapped spots of a tile with their features, and whether a building was added there."""
    bounds = row["bounds"]
    box = checker.grid_box(bounds)
    before, after = (
        checker.union_mask(row[time], bounds, box, checker.GRID_CELLS)
        for time in ("before", "after")
    )
    found = checker.unmapped_spots(checker.enlarge(building.numpy()), before, valid.numpy())
    return [f for f, _ in found], [bool(after[cells].mean() > 0.3) for _, cells in found]


def fit_scores(
    config: dict,
    chips: Tiles,
    update: Tiles,
    maps: dict[str, torch.Tensor],
) -> tuple[dict, dict]:
    """The linear layers, and scorers.json, from maps that are held out for update tiles."""
    options = config["outlines"]
    label = np.array([c["decision"] != "fine" for c in chips.rows])
    split = np.array([c["split"] for c in chips.rows])
    source = np.array([c["source"] for c in chips.rows])
    correct = [(chips, "chips", int(i)) for i in np.flatnonzero((split == "train") & ~label)]
    correct += [(update, "update", i) for i, row in enumerate(update.rows) if row["after"]]
    covers, index, made = synthetic_masks([tiles.rows[i] for tiles, _, i in correct], config)
    building = torch.stack([maps[name][i] for _, name, i in correct])
    valid = share(torch.stack([tiles.valid[i] for tiles, _, i in correct]))
    x_made = measures(building[index], covers, valid[index]).numpy()
    made_from = np.array([tiles.rows[i]["project"] for tiles, _, i in correct])[index]

    def scaled(x: np.ndarray, made_up: np.ndarray) -> np.ndarray:
        return ((x - made_up.mean(0)) / (made_up.std(0) + 1e-6)).clip(-6, 6)

    x_chips = measures(maps["chips"], share(chips.after), share(chips.valid)).numpy()
    x_before, x_after = (
        measures(maps["update"], share(mask), share(update.valid)).numpy()
        for mask in (update.before, update.after)
    )
    # Tiles without earlier outlines have no counts; they only give correct outlines
    judged = np.array([row["missing"] is not None for row in update.rows])
    real = {
        "missing": np.array([bool(row["missing"]) for row in update.rows]),
        "misaligned": np.array([bool(row["moved"]) for row in update.rows]),
        "extra": np.array([bool(row["extra"]) for row in update.rows]),
    }
    wrong = np.array(
        [any(row[k] for k in ("missing", "extra", "moved", "shape")) for row in update.rows]
    )
    joined = (update.before.bool() | update.after.bool()).flatten(1).sum(1).clamp(min=1)
    changed = (update.before.bool() ^ update.after.bool()).flatten(1).sum(1) / joined
    clean = judged & ~wrong & (changed.numpy() <= options["clean_change"])
    reviewed = (split == "train") & (source != "seed")

    def layer(use: np.ndarray, reason: int | None) -> tuple[np.ndarray, float, np.ndarray]:
        truth = made.any(1) if reason is None else made[:, reason]
        known = ~np.isin(made_from, update.project[~use])
        parts = [(x_made[known], truth[known], options["weight_synthetic"])]
        if reason is None:
            parts.append((x_chips[reviewed], label[reviewed], options["weight_reviewed"]))
        if reason is None or REASONS[reason] in real:
            is_wrong = wrong if reason is None else real[REASONS[reason]]
            kept = use & (is_wrong | clean)
            x = np.concatenate([x_before[kept], x_after[use]])
            y = np.concatenate([is_wrong[kept], np.zeros(use.sum(), bool)])
            parts.append((x, y, options["weight_projects"]))
        model = LogisticRegression(alpha=options["penalty"], max_iter=2000).fit(
            scaled(np.concatenate([x for x, _, _ in parts]), x_made[known]),
            np.concatenate([y for _, y, _ in parts]),
            sample_weight=np.concatenate([balanced(y, total) for _, y, total in parts]),
        )
        return model.coef_[0], float(model.intercept_[0]), x_made[known]

    held_out = np.zeros(len(update.rows))
    for project in np.unique(update.project):
        weights, bias, made_up = layer(update.project != project, None)
        mine = update.project == project
        held_out[mine] = scaled(x_before[mine], made_up) @ weights + bias
    everything = np.ones(len(update.rows), bool)
    layers = [layer(everything, reason) for reason in (None, *range(len(REASONS)))]
    calibrate = (split == "validation") & (source == "random")
    raw = scaled(x_chips[calibrate], x_made) @ layers[0][0] + layers[0][1]
    fitted = LogisticRegression(alpha=1e-6).fit(raw[:, None], label[calibrate])
    slope, start = float(fitted.coef_[0, 0]), float(fitted.intercept_[0])
    limit = np.quantile(held_out[clean], 1 - options["false_flags"])

    found = [
        spots(building, row, valid)
        for building, row, valid in zip(maps["update"], update.rows, update.valid, strict=True)
        if row["missing"] is not None
    ]
    x_spots = np.array([f for features, _ in found for f in features])
    y_spots = np.array([y for _, answers in found for y in answers])
    centre, spread = x_spots.mean(0), x_spots.std(0) + 1e-6
    spot = LogisticRegression(alpha=1.0, max_iter=2000).fit((x_spots - centre) / spread, y_spots)
    scorers = {
        "reasons": list(REASONS),
        "tile_threshold": float(1 / (1 + np.exp(-(slope * limit + start)))),
        "unmapped": {
            "mean": centre.tolist(),
            "std": spread.tolist(),
            "weights": spot.coef_[0].tolist(),
            "bias": float(spot.intercept_[0]),
        },
    }
    linear = {
        "mean": x_made.mean(0),
        "std": x_made.std(0) + 1e-6,
        "weights": np.stack([weights for weights, _, _ in layers]),
        "bias": np.array([bias for _, bias, _ in layers]),
        "calibration": np.array([slope, start]),
    }
    for project in np.unique(update.project):
        mine = (update.project == project) & (wrong | clean)
        print(f"project {project} left out: AUROC {roc_auc_score(wrong[mine], held_out[mine]):.3f}")
    return linear, scorers


def train(args) -> None:
    config = load_config(args.config)
    options = config["outlines"]
    learned = [*options["base_projects"], *options["update_projects"]]
    test = set(load_part(config["dataset"], "tiles")["test"]["project"])
    if shared := test & set(learned):
        raise ValueError(f"projects {sorted(shared)} are test projects")
    if len(options["update_projects"]) < 2:
        raise ValueError("update_projects needs two projects, to hold out one at a time")
    L.seed_everything(config["seed"])
    chip_list = chip_rows(config["dataset"])
    base_list, update_list = (
        project_rows(config["dataset"], "train", options[name])
        for name in ("base_projects", "update_projects")
    )
    base_list += mapped_rows(config["dataset"])
    ground = footprints([c for c in chip_list if c["split"] == "train"] + base_list)
    near = shapely.STRtree(ground.values).query(footprints(update_list).values, "intersects")
    if near.size:
        count = len(np.unique(near[1]))
        raise ValueError(f"{count} train chips or tiles touch a tile of update_projects")
    tiles = Tiles([*chip_list, *base_list, *update_list], config)
    first_base = len(chip_list)
    first_update = first_base + len(base_list)
    chips = tiles.part(0, first_base)
    update = tiles.part(first_update, len(tiles.rows))
    in_train = np.array([c["split"] == "train" for c in chips.rows])
    fine = in_train & np.array([c["decision"] == "fine" for c in chips.rows])
    checked = np.concatenate([fine, np.ones(len(base_list) + len(update_list), bool)])
    data = TensorDataset(
        tiles.image,
        share(tiles.after),
        share(tiles.valid),
        teacher_maps(tiles, np.flatnonzero(fine), options),
        torch.from_numpy(checked).float(),
    )
    known = np.concatenate([np.flatnonzero(in_train), np.arange(first_base, first_update)])
    net = fit_map(MapNet(options["backbone"], True), data, known, options["base"], config)
    start = {key: value.clone() for key, value in net.state_dict().items()}

    def updated(projects: np.ndarray) -> MapNet:
        new = first_update + np.flatnonzero(projects)
        repeated = np.repeat(new, max(1, round(len(known) / len(new))))
        fresh = MapNet(options["backbone"], False)
        fresh.load_state_dict(start)
        return fit_map(fresh, data, np.concatenate([known, repeated]), options["update"], config)

    side = options["input_px"]
    unseen = torch.zeros(len(update.rows), CELLS, CELLS)
    for project in np.unique(update.project):
        mine = update.project == project
        unseen[mine] = building_maps(updated(~mine), update.image[mine], side)
    final = updated(np.ones(len(update.rows), bool))
    maps = {
        "chips": building_maps(final, chips.image, side),
        "update": unseen,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    torch.save(final.state_dict(), args.out / "network.pt")
    linear, scorers = fit_scores(config, chips, update, maps)
    checked_net = Checker(final, side, **linear).eval()
    export(checked_net, config["window_px"], args.out / "checker.onnx")
    export_8bit(args.out, chips.image[in_train], chips.after[in_train])
    (args.out / "scorers.json").write_text(json.dumps(scorers, indent=2) + "\n")
    (args.out / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    shutil.copy(checker.__file__, args.out / "checker.py")
    print("checker ->", args.out)


def project_results(rows: list[dict], limit: float, clean_change: float) -> dict:
    """Results of one project, weighted to its own mix of sent-back and approved tasks."""
    score = np.array([row["score"] for row in rows])
    weight = np.array([row["weight"] for row in rows])
    wrong = np.array([row["wrong"] for row in rows])
    clean = ~wrong & (np.array([row["changed"] for row in rows]) <= clean_change)
    judged = wrong | clean
    order = np.argsort(-score, kind="stable")
    w, y = weight[order], (weight * wrong)[order]
    if not 0 < wrong[judged].sum() < judged.sum():
        raise ValueError(f"project {rows[0]['project']} needs tiles with and without a mistake")
    flagged = score >= limit
    result = {
        "tiles": len(rows),
        "auroc": roc_auc_score(wrong[judged], score[judged]),
        "precision_all": y.sum() / w.sum(),
        "flagged": (weight * flagged).sum() / weight.sum(),
        "flagged_recall": (weight * flagged * wrong).sum() / (weight * wrong).sum(),
    }
    if flagged.any():
        result["flagged_precision"] = (weight * flagged * wrong).sum() / (weight * flagged).sum()
    for percent in (5, 10, 20):
        top = np.cumsum(w) / w.sum() <= percent / 100
        top[:3] = True
        result[f"precision_top{percent}"] = y[top].sum() / w[top].sum()
        result[f"recall_top{percent}"] = y[top].sum() / y.sum()
    for name, column in (("missing", "missing"), ("misaligned", "moved"), ("extra", "extra")):
        has = np.array([row[column] > 0 for row in rows])
        if has.sum() >= 5:
            values = np.array([row[f"score_{name}"] for row in rows])
            result[f"auroc_{name}"] = roc_auc_score(has[has | clean], values[has | clean])
    found = sorted((s for row in rows for s in row["spots"]), reverse=True)[:100]
    if found:
        result["unmapped_top100"] = float(np.mean([right for _, right in found]))
    return result


def score_row(row: dict, session, scorers: dict) -> None:
    """Add what the release script says about a tile, and whether that is right."""
    bounds = row["bounds"]
    image = checker.fit_window(Image.fromarray(row["rgb"]), bounds)
    scored, found = checker.score_tile(image, row["before"], bounds, session, scorers)
    if scored is None:
        raise ValueError(f"tile of project {row['project']} has no imagery")
    row["score"], reasons = scored
    row |= {f"score_{name}": float(v) for name, v in zip(REASONS, reasons, strict=True)}
    box = checker.pixel_box(bounds)
    before, after = (
        checker.union_mask(row[time], bounds, box, checker.WINDOW_PIXELS)
        for time in ("before", "after")
    )
    row["changed"] = float((before ^ after).sum() / max((before | after).sum(), 1))
    row["wrong"] = any(row[name] for name in ("missing", "extra", "moved", "shape"))
    built = shapely.union_all(row["after"])
    row["spots"] = [(s, built.intersection(spot).area > 0.3 * spot.area) for spot, s in found]


def evaluate(args) -> None:
    config = load_config(args.config)
    options = config["outlines"]
    threads = onnxruntime.SessionOptions()
    threads.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(
        args.folder / "checker.onnx", threads, providers=["CPUExecutionProvider"]
    )
    scorers = json.loads((args.folder / "scorers.json").read_text())
    rows = project_rows(config["dataset"], "test")
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda row: score_row(row, session, scorers), rows))
    results: dict = {}
    for project in sorted({row["project"] for row in rows}):
        mine = [row for row in rows if row["project"] == project]
        results[project] = project_results(mine, scorers["tile_threshold"], options["clean_change"])
    keys = list(dict.fromkeys(k for r in results.values() for k in r if k != "tiles"))
    mean = {k: float(np.mean([r[k] for r in results.values() if k in r])) for k in keys}
    kinds = {
        "missing_5_or_more": lambda r: r["missing"] >= 5,
        "missing_2_to_4": lambda r: 2 <= r["missing"] <= 4,
        "missing_1_only": lambda r: (
            r["missing"] == 1 and not (r["extra"] or r["moved"] or r["shape"])
        ),
        "shape_only": lambda r: r["shape"] and not (r["missing"] or r["extra"] or r["moved"]),
    }
    flagged = {
        name: float(np.mean([r["score"] >= scorers["tile_threshold"] for r in mine]))
        for name, chosen in kinds.items()
        if (mine := [r for r in rows if chosen(r)])
    }
    print(json.dumps({"mean": mean, "flagged_by_mistake": flagged, "projects": results}, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    train_parser = commands.add_parser("train")
    train_parser.add_argument("config")
    train_parser.add_argument("out", type=Path, help="folder for the checker")
    train_parser.set_defaults(run=train)
    evaluate_parser = commands.add_parser("evaluate")
    evaluate_parser.add_argument("config")
    evaluate_parser.add_argument("folder", type=Path, help="folder with checker.onnx, scorers.json")
    evaluate_parser.set_defaults(run=evaluate)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

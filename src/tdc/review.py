"""Labelling tools: review sheets and 2x zooms of a build, review notes, and adding chips.

sheets: draw a build's chips from a project,tile CSV, 24 per sheet at 256 px, and write
        out_prefix_manifest.csv (sheet, cell, project, tile) so every cell maps back to its chip.
zoom:   draw chosen SHEET-CELL keys of a manifest at 512 px, labels left and plain imagery right.
notes:  join notes ("SHEET-CELL decision reason" lines) to a manifest; cells the notes leave out
        get `default`, and "none" keeps only the listed cells.
add:    copy the decided chips of a review CSV from a build into a local dataset folder, as the
        parquet shard chips/SPLIT/SET.parquet; unsure chips are left out.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rasterio.features import rasterize
from rasterio.transform import from_bounds

from tdc.chips import SPLITS, read_chip, read_csv, write_set
from tdc.corrupt import CLASSES

MAGENTA = (255, 0, 255)
FILL_ALPHA = 70 / 255
UNLISTED_REASON = "not listed: all visible buildings labelled and aligned"


def render(chip: dict, size: int) -> tuple[Image.Image, Image.Image]:
    """The chip at size px on its long side, with labels filled and outlined, and plain."""
    height, width = chip["rgb"].shape[:2]
    shape = (round(height * size / max(height, width)), round(width * size / max(height, width)))
    plain = Image.fromarray(chip["rgb"]).resize(shape[::-1], Image.Resampling.NEAREST)
    rgb = np.asarray(plain).astype(np.float32)
    if chip["labels"]:
        transform = from_bounds(*chip["bounds"], shape[1], shape[0])
        fill = rasterize(chip["labels"], out_shape=shape, transform=transform).astype(bool)
        edges = [p.boundary for p in chip["labels"]]
        outline = rasterize(edges, out_shape=shape, transform=transform).astype(bool)
        rgb[fill] = rgb[fill] * (1 - FILL_ALPHA) + np.array(MAGENTA) * FILL_ALPHA
        rgb[outline] = MAGENTA
    return Image.fromarray(rgb.astype(np.uint8)), plain


def cell_key(row: dict) -> str:
    return f"{int(row['sheet']):02d}-{int(row['cell']):02d}"


def sheets(args) -> None:
    rows = read_csv(args.tiles)
    per_sheet = args.cols * 4
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    width = 256 * (2 if args.pair else 1) + 8
    font = ImageFont.load_default(size=15)
    manifest = []
    for start in range(0, len(rows), per_sheet):
        number = start // per_sheet
        chunk = rows[start : start + per_sheet]
        canvas = Image.new(
            "RGB",
            (args.cols * width, (len(chunk) + args.cols - 1) // args.cols * 278),
            (40, 40, 40),
        )
        draw = ImageDraw.Draw(canvas)
        for i, r in enumerate(chunk):
            chip = read_chip(Path(args.build), int(r["project"]), r["tile"])
            labelled, plain = render(chip, 256)
            x, y = (i % args.cols) * width, (i // args.cols) * 278
            canvas.paste(labelled, (x, y))
            if args.pair:
                canvas.paste(plain, (x + 256, y))
            caption = f"{number:02d}-{i:02d} {r['project']} n{len(chip['labels'])}"
            draw.text((x + 2, y + 259), caption, fill=(255, 255, 255), font=font)
            manifest.append(
                {"sheet": number, "cell": i, "project": r["project"], "tile": r["tile"]}
            )
        canvas.save(f"{args.out_prefix}_{number:02d}.png")
    with open(f"{args.out_prefix}_manifest.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["sheet", "cell", "project", "tile"])
        writer.writeheader()
        writer.writerows(manifest)
    print((len(rows) + per_sheet - 1) // per_sheet, "sheets")


def zoom(args) -> None:
    manifest = {cell_key(r): r for r in read_csv(args.manifest)}
    canvas = Image.new("RGB", (2 * 1032, (len(args.cells) + 1) // 2 * 540), (40, 40, 40))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    for i, key in enumerate(args.cells):
        r = manifest[key]
        chip = read_chip(Path(args.build), int(r["project"]), r["tile"])
        labelled, plain = render(chip, 512)
        x, y = (i % 2) * 1032, (i // 2) * 540
        canvas.paste(labelled, (x, y))
        canvas.paste(plain, (x + 514, y))
        caption = f"{key} {r['project']} {r['tile']} n{len(chip['labels'])}"
        draw.text((x + 4, y + 516), caption, fill=(255, 255, 255), font=font)
    canvas.save(args.out)


def read_notes(path: str) -> dict[str, tuple[str, str]]:
    decisions = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cell, decision, reason = line.split(" ", 2)
        decisions[cell] = (decision, reason)
    return decisions


def notes(args) -> None:
    decisions = read_notes(args.notes)
    rows = []
    for r in read_csv(args.manifest):
        cell = cell_key(r)
        decision, reason = decisions.get(cell, (args.default, UNLISTED_REASON))
        if decision != "none":
            rows.append(
                {
                    "project": r["project"],
                    "tile": r["tile"],
                    "decision": decision,
                    "reason": reason,
                    "sheet_cell": cell,
                }
            )
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["project", "tile", "decision", "reason", "sheet_cell"]
        )
        writer.writeheader()
        writer.writerows(rows)
    print(len(rows), "rows ->", args.out)


def add(args) -> None:
    chips = []
    for r in read_csv(args.reviews):
        if r["decision"] == "unsure":
            continue
        if r["decision"] not in CLASSES:
            raise ValueError(f"unknown decision {r['decision']!r} for {r['project']} {r['tile']}")
        if args.source == "seed" and r["decision"] != "fine":
            raise ValueError(f"seed chip {r['project']} {r['tile']} is {r['decision']}, not fine")
        chip = read_chip(Path(args.build), int(r["project"]), r["tile"])
        chips.append({**r, **chip, "project": int(r["project"]), "source": args.source})
    path = write_set(Path(args.dataset), args.split, args.set, chips)
    print(len(chips), "chips ->", path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(required=True)
    sheet_parser = commands.add_parser("sheets")
    sheet_parser.add_argument("build")
    sheet_parser.add_argument("tiles")
    sheet_parser.add_argument("out_prefix")
    sheet_parser.add_argument("--cols", type=int, default=6)
    sheet_parser.add_argument(
        "--pair", action="store_true", help="show plain imagery beside each chip"
    )
    sheet_parser.set_defaults(run=sheets)
    zoom_parser = commands.add_parser("zoom")
    zoom_parser.add_argument("build")
    zoom_parser.add_argument("manifest")
    zoom_parser.add_argument("out")
    zoom_parser.add_argument("cells", nargs="+", metavar="SHEET-CELL")
    zoom_parser.set_defaults(run=zoom)
    notes_parser = commands.add_parser("notes")
    notes_parser.add_argument("notes")
    notes_parser.add_argument("manifest")
    notes_parser.add_argument("out")
    notes_parser.add_argument("default")
    notes_parser.set_defaults(run=notes)
    add_parser = commands.add_parser("add")
    add_parser.add_argument("build")
    add_parser.add_argument("reviews", help="review CSV from notes")
    add_parser.add_argument("dataset", help="local dataset folder")
    add_parser.add_argument("--set", required=True, help="name of the new set")
    add_parser.add_argument("--split", required=True, choices=SPLITS)
    add_parser.add_argument("--source", required=True, help="how the chips were picked")
    add_parser.set_defaults(run=add)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()

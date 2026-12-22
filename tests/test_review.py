from pathlib import Path

import pytest
from PIL import Image

from tdc.chips import load_chips
from tdc.review import main


def test_notes_give_listed_cells_their_decision_and_others_the_default(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "notes.txt").write_text("# header\n00-01 incomplete shed left unlabelled\n")
    (tmp_path / "manifest.csv").write_text(
        "sheet,cell,project,tile\n0,0,1,OAM-1-1-19\n0,1,1,OAM-2-1-19\n"
    )
    out = tmp_path / "out.csv"
    monkeypatch.setattr(
        "sys.argv",
        [
            "tdc-review",
            "notes",
            str(tmp_path / "notes.txt"),
            str(tmp_path / "manifest.csv"),
            str(out),
            "fine",
        ],
    )
    main()
    lines = out.read_text().splitlines()
    assert lines[1].startswith("1,OAM-1-1-19,fine,not listed")
    assert lines[2] == "1,OAM-2-1-19,incomplete,shed left unlabelled,00-01"


def test_sheets_and_zoom_draw_chips_and_map_cells_back(build: Path, monkeypatch) -> None:
    folder = build.parent
    (folder / "tiles.csv").write_text(
        "project,tile\n1,OAM-100-200-19\n1,OAM-120-200-19\n1,OAM-140-200-19\n"
    )
    prefix = folder / "sheets" / "sheet"
    command = ["tdc-review", "sheets", str(build), str(folder / "tiles.csv")]
    monkeypatch.setattr("sys.argv", [*command, str(prefix), "--cols", "2"])
    main()
    manifest = (folder / "sheets" / "sheet_manifest.csv").read_text().splitlines()
    assert manifest == [
        "sheet,cell,project,tile",
        "0,0,1,OAM-100-200-19",
        "0,1,1,OAM-120-200-19",
        "0,2,1,OAM-140-200-19",
    ]
    assert Image.open(folder / "sheets" / "sheet_00.png").size == (2 * 264, 2 * 278)
    command = ["tdc-review", "zoom", str(build), str(folder / "sheets" / "sheet_manifest.csv")]
    monkeypatch.setattr("sys.argv", [*command, str(folder / "zoom.png"), "00-01"])
    main()
    zoom = Image.open(folder / "zoom.png")
    assert zoom.size == (2064, 540)
    assert zoom.getpixel((90, 90)) != (100, 100, 100)
    assert zoom.getpixel((514 + 90, 90)) == (100, 100, 100)


def test_add_writes_decided_chips_as_a_new_set(project: Path, build: Path, monkeypatch) -> None:
    reviews = project / "reviews.csv"
    reviews.write_text(
        "project,tile,decision,reason,sheet_cell\n"
        "1,OAM-160-200-19,misaligned,shifted,00-00\n"
        "1,OAM-101-200-19,unsure,dark,00-01\n"
    )
    command = ["tdc-review", "add", str(build), str(reviews), str(project / "data")]
    options = ["--set", "new", "--split", "test", "--source", "random"]
    monkeypatch.setattr("sys.argv", [*command, *options])
    main()
    added = [c for c in load_chips(str(project / "data")) if c["set"] == "new"]
    assert [(c["tile"], c["split"], c["decision"], c["source"]) for c in added] == [
        ("OAM-160-200-19", "test", "misaligned", "random")
    ]
    assert len(added[0]["labels"]) == 3


def test_add_rejects_an_unknown_decision_and_a_seed_chip_that_is_not_fine(
    project: Path, build: Path, monkeypatch
) -> None:
    reviews = project / "reviews.csv"
    command = ["tdc-review", "add", str(build), str(reviews), str(project / "data")]
    for decision, source, message in [
        ("missaligned", "random", "unknown"),
        ("stale", "seed", "not fine"),
    ]:
        reviews.write_text(
            f"project,tile,decision,reason,sheet_cell\n1,OAM-160-200-19,{decision},x,00-00\n"
        )
        options = ["--set", "new", "--split", "train", "--source", source]
        monkeypatch.setattr("sys.argv", [*command, *options])
        with pytest.raises(ValueError, match=message):
            main()

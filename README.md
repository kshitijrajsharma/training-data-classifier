# Training data classifier

Flags fAIr building training chips whose labels are incomplete, misaligned or stale. Five ResNet-18
models read each chip with its label mask, and the average of their outputs gives four class
probabilities: fine, incomplete, misaligned and stale. A low `p_fine` means the labels likely
have a problem. Chips of any size, zoom and CRS are resampled to 0.15 m per pixel. A chip larger
than the 512 px window takes the scores of its window with the lowest `p_fine`.

| | Hugging Face |
|---|---|
| Dataset | [kshitijrajsharma/fAIr-training-data-classifier](https://huggingface.co/datasets/kshitijrajsharma/fAIr-training-data-classifier) |
| Model and results | [kshitijrajsharma/fAIr-training-data-classifier](https://huggingface.co/kshitijrajsharma/fAIr-training-data-classifier) |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/), and a CUDA GPU for
training.

```bash
just setup
uv run hf download kshitijrajsharma/fAIr-training-data-classifier --local-dir runs/model
```

Training, calibration, evaluation and `tdc-predict` without `--build` download the dataset named
in `config.yaml` from Hugging Face on first use.

## Use

```bash
uv run tdc-predict config.yaml preds.csv runs/model/seed*.ckpt --calibration runs/model/calibration.json --build <build>
```

`<build>` is a [fAIr-ds-builder](https://github.com/hotosm/fAIr-ds-builder) output folder, holding
`splits.json` and `project_<id>/chips` and `labels`. `preds.csv` has one row per chip. Treat a chip
as flagged when its `p_fine` is at or below `p_fine_threshold` in `calibration.json`. `p_problem`
is the calibrated probability of a label problem, and `pred` is the most likely class.

## Reproduce

```bash
just run
uv run tdc-predict config.yaml runs/final/preds.csv runs/final/seed*/lightning_logs/version_0/checkpoints/last.ckpt
uv run tdc-calibrate config.yaml runs/final/calibration.json --preds runs/final/preds.csv --set main holdout --source random
uv run tdc-evaluate config.yaml runs/final/preds.csv runs/final/test.json --set test2 test3 --calibration runs/final/calibration.json
```

`just run` trains five models into `runs/final`. Delete `runs/final` before training again, or the
checkpoint paths above read the earlier models. `tdc-train config.yaml --fold K` trains one
cross-validation fold and writes its out-of-fold scores to `runs/final/foldK/oof.csv`.
`--set test2` or `--set test3` evaluates one test set.

## Add data

1. Download the dataset:

   ```bash
   uv run hf download kshitijrajsharma/fAIr-training-data-classifier --repo-type dataset --local-dir data
   ```

2. Build the new projects with fAIr-ds-builder and list the chips to review as a `project,tile` CSV.
3. Draw review sheets: `uv run tdc-review sheets <build> chips.csv sheets/new`. This writes
   `sheets/new_00.png` onwards, with a `SHEET-CELL` key such as `00-03` under each chip, and
   `sheets/new_manifest.csv`.
4. Write one line per problem chip, `SHEET-CELL decision reason`, in a notes file. A decision is
   `fine`, `incomplete`, `misaligned`, `stale` or `unsure`. Turn it into a review CSV; unlisted
   chips become `fine`:
   `uv run tdc-review notes notes.txt sheets/new_manifest.csv new.csv fine`.
5. Add the decided chips as a new set:
   `uv run tdc-review add <build> new.csv data --set new --split test --source random`.
6. Set `dataset: data` in `config.yaml` and run from the repository folder. Chips in the `train`
   split go into training; each must fit one 512 px window after resampling (76.8 m a side), or
   training stops with an error. Chips in `validation` or `test` are scored by `tdc-predict`,
   `tdc-evaluate` and `tdc-calibrate` with `--set new`. Training stops with an error if a `train`
   chip lies within 150 m of a `validation`, `test` or pool chip. Training
   corrupts chips added with `--source seed`, so add only chips verified fine that way.

`tdc-review zoom` draws chosen cells at 512 px. Each `tdc-*` command lists its options with
`--help`.

## Building outline checker

The [building outline checker](https://huggingface.co/kshitijrajsharma/building-outline-checker)
finds tiles of a mapped project where buildings are missing or badly drawn. It is a second, smaller
model that learns from finished Tasking Manager projects.

Train and test it:

```bash
uv run tdc-outlines train config.yaml runs/outlines
uv run tdc-outlines evaluate config.yaml runs/outlines
```

`train` writes the ONNX model, its scorers, the config and a copy of `src/tdc/checker.py`, the script
that is released with the model.

To add a finished project to the training data:

1. Download the dataset to `data`, as in step 1 of [Add data](#add-data).
2. Get a [HeiGIT API key](https://api.heigit.org/) for the ohsome API and set it as `HEIGIT_API_KEY`.
3. Look up the license of the project's image on [OpenAerialMap](https://imagery.hotosm.org) and
   write it like `CC-BY-4.0`.
4. Build the tiles, with the buildings before and after validation. If the project instructions give
   an imagery offset, add `--offset EAST NORTH` in metres:

   ```bash
   uv run tdc-tiles config.yaml <project> data/tiles/train --license <license>
   ```

5. Set `dataset: data` in `config.yaml`, add the project number to `update_projects` and train again.

`tdc-synthetic` writes examples of the made-up mistakes that training adds to correct outlines.

## Develop

```bash
just lint
just test
```

## License

AGPL-3.0-or-later. The dataset carries OpenStreetMap labels (ODbL 1.0) and OpenAerialMap imagery
under CC-BY, CC-BY-NC or CC-BY-SA 4.0 by project; the dataset card lists each project.

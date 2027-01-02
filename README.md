# Building outline checker

Training, evaluation and dataset code for a 5.6 M parameter network that detects building mapping
mistakes in OpenStreetMap from RGB aerial imagery at zoom 19, tile by tile.

![Three image tiles with their scores. Two are flagged and have red boxes around buildings that were not mapped.](https://huggingface.co/kshitijrajsharma/building-outline-checker/resolve/main/example.png)

*Model output on three tiles. Yellow: mapped outlines. Red: predicted unmapped buildings.*

| Resource | Link |
|---|---|
| Model, results and usage | [building-outline-checker](https://huggingface.co/kshitijrajsharma/building-outline-checker) |
| Dataset | [fAIr-training-data-classifier](https://huggingface.co/datasets/kshitijrajsharma/fAIr-training-data-classifier) |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and [just](https://just.systems/). Training takes 30 minutes on an
NVIDIA RTX 4090 laptop GPU and about 22 GB of RAM.

```bash
just setup
```

## Training and evaluation

```bash
just train
just evaluate
```

The dataset is downloaded on first use. Settings are in `config.yaml`, and the model is written to
`runs/outlines`.

## Architecture

![Diagram of the model. A small network turns the image tile into a building map. The map is compared with the outlines to give a problem score, reasons and the unmapped buildings.](https://huggingface.co/kshitijrajsharma/building-outline-checker/resolve/main/architecture.png)

## New projects

`tdc-tiles` builds the tiles of a validated Tasking Manager project that uses OpenAerialMap imagery. It
needs a [HeiGIT API key](https://api.heigit.org/) and the image license listed on
[OpenAerialMap](https://imagery.hotosm.org).

```bash
export HEIGIT_API_KEY=your-key
uv run hf download kshitijrajsharma/fAIr-training-data-classifier \
  --repo-type dataset --local-dir data
uv run tdc-tiles config.yaml PROJECT data/tiles/train --license CC-BY-4.0
```

Add `--offset EAST NORTH` in metres if the project has an imagery offset. Then set `dataset: data`, add
the project to `update_projects` in `config.yaml`, and train.

## Development

```bash
just lint
just test
```

## License

AGPL-3.0-or-later. The model and the dataset carry their own licenses.

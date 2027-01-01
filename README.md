# Building outline checker

Flags the tiles of a mapped project where buildings are probably missing or badly drawn, so
validators know where to look first.

![Three image tiles with their scores. Two are flagged and have red boxes around buildings that were not mapped.](https://huggingface.co/kshitijrajsharma/building-outline-checker/resolve/main/example.png)

**[Model, results and how to check a project](https://huggingface.co/kshitijrajsharma/building-outline-checker)** · **[Dataset](https://huggingface.co/datasets/kshitijrajsharma/fAIr-training-data-classifier)**

![Diagram of the model. A small network turns the image tile into a building map. The map is compared with the outlines to give a problem score, reasons and the unmapped buildings.](https://huggingface.co/kshitijrajsharma/building-outline-checker/resolve/main/architecture.png)

## Train and evaluate

It needs [uv](https://docs.astral.sh/uv/), [just](https://just.systems/) and a CUDA GPU. The dataset
downloads on first use, and the model is written to `runs/outlines`.

```bash
just setup
just train
just evaluate
```

`config.yaml` holds every setting. `src/tdc/checker.py` is the script released with the model.

## Learn from a finished project

Get a [HeiGIT API key](https://api.heigit.org/) and look up the image license on
[OpenAerialMap](https://imagery.hotosm.org). Replace `PROJECT` with the number of a finished project
that is not in the dataset.

```bash
export HEIGIT_API_KEY=your-key
uv run hf download kshitijrajsharma/fAIr-training-data-classifier --repo-type dataset --local-dir data
uv run tdc-tiles config.yaml PROJECT data/tiles/train --license CC-BY-4.0
```

Then set `dataset: data` in `config.yaml`, add the project to `update_projects` and train again. If
the project has an imagery offset, add `--offset EAST NORTH` in metres.

## Contribute

Run `just lint` and `just test` before a pull request.

## License

AGPL-3.0-or-later. The model and the dataset carry their own licenses.

from pathlib import Path

import datasets.config
import pytest


@pytest.fixture(autouse=True)
def dataset_cache(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", str(tmp_path / "cache"))

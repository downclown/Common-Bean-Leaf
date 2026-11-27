import os
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

CLASSES = ["Angular Leaf Spot", "Anthracnose", "Fresh Leaf", "Mosaic Virus", "Rust"]


@pytest.fixture(scope="session")
def tiny_root(tmp_path_factory):
    """A synthetic 5-class image dataset (class = dominant colour) in a temp dir."""
    root = tmp_path_factory.mktemp("proj")
    raw = root / "raw"
    rng = np.random.default_rng(0)
    for ci, cls in enumerate(CLASSES):
        (raw / cls).mkdir(parents=True)
        for k in range(24):
            arr = rng.integers(0, 60, (48, 48, 3), dtype=np.uint8)
            arr[..., ci % 3] += 150 + 20 * (ci // 3)
            Image.fromarray(arr).save(raw / cls / f"img_{k}.jpg")
    return root


@pytest.fixture(scope="session")
def tiny_cfg(tiny_root):
    from src.configuration import load_config
    return load_config(overrides=[
        f"data.raw_dir={tiny_root / 'raw'}",
        f"data.processed_dir={tiny_root / 'processed'}",
        f"paths.artifacts_dir={tiny_root / 'artifacts'}",
        f"paths.prediction_dir={tiny_root / 'uploads'}",
        "data.image_size=[64, 64]", "data.batch_size=16",
        "model.filters=[8,16,16,32]", "model.dense_units=[16,8]",
        "train.epochs=2", "gradcam.num_images=3",
    ])


@pytest.fixture(scope="session")
def trained(tiny_cfg):
    """Run the full pipeline once on the tiny dataset and share the result."""
    from src.pipeline.train_pipeline import run_training
    return run_training(tiny_cfg)

"""Small, framework-agnostic helpers (seeding, GPU setup, json/yaml IO)."""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from src.logger import logger


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_json(obj: Any, path: str | Path) -> None:
    ensure_dir(Path(path).parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def load_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def set_seed(seed: int) -> None:
    """Seed python, numpy and TensorFlow/Keras for reproducible runs."""
    import keras

    random.seed(seed)
    np.random.seed(seed)
    keras.utils.set_random_seed(seed)  # seeds python, numpy and the backend


def configure_gpu() -> None:
    """Enable memory growth so TensorFlow does not grab all GPU memory up front."""
    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if not gpus:
        logger.info("No GPU detected - running on CPU")
        return
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError as exc:  # must be set before GPUs are initialised
            logger.warning("Could not set memory growth: %s", exc)
    logger.info("GPU(s) detected: %s", [g.name for g in gpus])

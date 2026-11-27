"""Inference on single images (used by the CLI and the Flask app)."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Union

import keras
import numpy as np

import src.components.attention  # noqa: F401  (registers the custom CBAM layers)
from src.components.explainability import GradCAM, overlay_heatmap
from src.configuration import Config, load_config
from src.constants import BEST_MODEL_FILENAME, CLASS_NAMES_FILENAME
from src.logger import logger
from src.utils.common import load_json
from src.utils.image import load_image


class PredictPipeline:
    def __init__(self, cfg: Optional[Config] = None):
        self.cfg = cfg or load_config()
        exp = self.cfg.experiment_dir
        model_path, names_path = exp / BEST_MODEL_FILENAME, exp / CLASS_NAMES_FILENAME
        if not model_path.exists():
            raise FileNotFoundError(f"No trained model at {model_path}. Run `python main.py train` first.")
        self.model = keras.models.load_model(model_path)
        self.class_names = load_json(names_path)
        self.image_size = tuple(self.model.input_shape[1:3])  # always matches what the model was trained on
        self.gradcam = GradCAM(self.model)
        logger.info("Loaded %s (%d classes)", model_path, len(self.class_names))

    def predict(self, source: Union[str, Path, bytes], explain: bool = False) -> Dict:
        img = load_image(source, self.image_size)
        heatmap, idx, probs = self.gradcam.heatmap(img[None].astype("float32"))
        result = {
            "label": self.class_names[idx],
            "confidence": float(probs[idx]),
            "probabilities": {c: float(p) for c, p in zip(self.class_names, probs)},
        }
        if explain:
            result["image"] = img
            result["overlay"] = overlay_heatmap(img, heatmap, self.cfg.gradcam.alpha)
        return result

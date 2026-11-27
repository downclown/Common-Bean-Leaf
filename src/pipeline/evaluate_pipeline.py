"""Re-evaluate a previously trained model on the saved test split (no training)."""
from __future__ import annotations

from typing import Optional, Sequence

import keras

import src.components.attention  # noqa: F401  (registers the custom CBAM layers)
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.explainability import generate_gradcam_grid
from src.components.model_evaluation import ModelEvaluation
from src.configuration import Config, load_config
from src.constants import BEST_MODEL_FILENAME, FIGURES_DIRNAME


def run_evaluation(cfg: Optional[Config] = None, overrides: Optional[Sequence[str]] = None) -> dict:
    cfg = cfg or load_config(overrides=overrides)
    ingestion = DataIngestion(cfg).run()
    data = DataTransformation(cfg).run(ingestion)
    model = keras.models.load_model(cfg.experiment_dir / BEST_MODEL_FILENAME)
    test_df = ingestion.subset("test")
    metrics = ModelEvaluation(cfg).run(model, data.test, test_df, data.class_names)
    generate_gradcam_grid(model, test_df, cfg.data.raw_dir, data.class_names, cfg.data.image_size,
                          cfg.experiment_dir / FIGURES_DIRNAME / "gradcam_samples.png",
                          cfg.gradcam.num_images, cfg.gradcam.alpha, cfg.seed)
    return metrics

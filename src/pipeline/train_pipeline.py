"""End-to-end training pipeline: ingest -> transform -> build -> train -> evaluate -> explain."""
from __future__ import annotations

import sys
from typing import Optional, Sequence

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.explainability import generate_gradcam_grid
from src.components.model_builder import build_model
from src.components.model_evaluation import ModelEvaluation
from src.components.model_trainer import ModelTrainer
from src.configuration import Config, load_config
from src.constants import FIGURES_DIRNAME
from src.exception import CustomException
from src.logger import logger
from src.utils.common import configure_gpu, set_seed


def run_training(cfg: Optional[Config] = None, overrides: Optional[Sequence[str]] = None,
                 force_resplit: bool = False) -> dict:
    cfg = cfg or load_config(overrides=overrides)
    try:
        logger.info("=== Experiment: %s ===", cfg.experiment_name)
        set_seed(cfg.seed)
        configure_gpu()

        ingestion = DataIngestion(cfg).run(force=force_resplit)
        data = DataTransformation(cfg).run(ingestion)

        h, w = cfg.data.image_size
        model = build_model((h, w, 3), len(data.class_names), cfg.model)
        model = ModelTrainer(cfg).run(model, data)

        test_df = ingestion.subset("test")
        metrics = ModelEvaluation(cfg).run(model, data.test, test_df, data.class_names)
        generate_gradcam_grid(model, test_df, cfg.data.raw_dir, data.class_names, cfg.data.image_size,
                              cfg.experiment_dir / FIGURES_DIRNAME / "gradcam_samples.png",
                              cfg.gradcam.num_images, cfg.gradcam.alpha, cfg.seed)
        return metrics
    except CustomException:
        raise
    except Exception as exc:
        raise CustomException(exc, sys) from exc

"""Compile + train. Best weights are chosen on validation loss only (never on the test set)."""
from __future__ import annotations

import sys

import keras
import pandas as pd
from keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from keras.optimizers import Adam

from src.components.data_transformation import Datasets
from src.configuration import Config
from src.constants import BEST_MODEL_FILENAME, CLASS_NAMES_FILENAME, FIGURES_DIRNAME, HISTORY_FILENAME
from src.exception import CustomException
from src.logger import logger
from src.utils.common import ensure_dir, save_json
from src.utils.plotting import plot_history


class ModelTrainer:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.exp_dir = ensure_dir(cfg.experiment_dir)

    def compile(self, model: keras.Model) -> keras.Model:
        model.compile(optimizer=Adam(learning_rate=self.cfg.train.learning_rate),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        return model

    def callbacks(self) -> list:
        t = self.cfg.train
        # One monitored quantity (val_loss) for checkpointing, LR schedule and early stopping.
        return [
            ModelCheckpoint(str(self.exp_dir / BEST_MODEL_FILENAME), monitor="val_loss",
                            mode="min", save_best_only=True, verbose=1),
            EarlyStopping(monitor="val_loss", patience=t.early_stopping_patience,
                          restore_best_weights=True, verbose=1),
            ReduceLROnPlateau(monitor="val_loss", factor=t.reduce_lr_factor,
                              patience=t.reduce_lr_patience, min_lr=t.min_lr, verbose=1),
            CSVLogger(str(self.exp_dir / HISTORY_FILENAME)),
        ]

    def run(self, model: keras.Model, data: Datasets) -> keras.Model:
        """Train and return the model reloaded from the best checkpoint."""
        try:
            self.compile(model)
            save_json(data.class_names, self.exp_dir / CLASS_NAMES_FILENAME)
            model.summary(print_fn=logger.info)
            model.fit(data.train, validation_data=data.val, epochs=self.cfg.train.epochs,
                      callbacks=self.callbacks(), verbose=2)

            history = pd.read_csv(self.exp_dir / HISTORY_FILENAME)
            plot_history(history, self.exp_dir / FIGURES_DIRNAME / "training_curves.png")

            # Explicitly reload the best checkpoint: EarlyStopping only restores weights
            # when it actually triggers, so this guarantees "best" in every case.
            best = keras.models.load_model(self.exp_dir / BEST_MODEL_FILENAME)
            logger.info("Best epoch: %d (val_loss=%.4f)", history["val_loss"].idxmin() + 1,
                        history["val_loss"].min())
            return best
        except Exception as exc:
            raise CustomException(exc, sys) from exc

"""Held-out test-set evaluation: metrics, per-class report, confusion matrices."""
from __future__ import annotations

import sys
from typing import List

import keras
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, log_loss,
                             precision_recall_fscore_support)

from src.configuration import Config
from src.constants import FIGURES_DIRNAME, METRICS_FILENAME, PREDICTIONS_FILENAME, REPORT_FILENAME
from src.exception import CustomException
from src.logger import logger
from src.utils.common import ensure_dir, save_json
from src.utils.plotting import plot_confusion_matrix


def compute_metrics(y_true, y_pred, probs, class_names: List[str]) -> dict:
    labels = list(range(len(class_names)))
    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "test_loss": float(log_loss(y_true, probs, labels=labels)),
           "num_samples": int(len(y_true))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average=avg, zero_division=0)
        out[avg] = {"precision": float(p), "recall": float(r), "f1": float(f)}
    out["per_class"] = classification_report(y_true, y_pred, labels=labels, target_names=class_names,
                                             output_dict=True, zero_division=0)
    return out


class ModelEvaluation:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.out_dir = ensure_dir(cfg.experiment_dir)

    def run(self, model: keras.Model, test_ds, test_df: pd.DataFrame, class_names: List[str]) -> dict:
        try:
            probs = model.predict(test_ds, verbose=0)          # one ordered pass over the test set
            y_pred = probs.argmax(axis=1)
            y_true = test_df["label_id"].to_numpy()

            # Safety check: dataset order must match splits.csv rows exactly.
            ds_labels = np.concatenate([y.numpy() for _, y in test_ds])
            if not np.array_equal(ds_labels, y_true):
                raise RuntimeError("Test dataset order does not match splits.csv - refusing to report metrics")

            metrics = compute_metrics(y_true, y_pred, probs, class_names)
            cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
            metrics["confusion_matrix"] = cm.tolist()

            save_json(metrics, self.out_dir / METRICS_FILENAME)
            report = classification_report(y_true, y_pred, labels=list(range(len(class_names))),
                                           target_names=class_names, digits=4, zero_division=0)
            (self.out_dir / REPORT_FILENAME).write_text(report, encoding="utf-8")

            preds = test_df[["filepath", "label"]].copy()
            preds["pred"] = [class_names[i] for i in y_pred]
            preds["confidence"] = probs.max(axis=1)
            preds["correct"] = preds["label"] == preds["pred"]
            preds.to_csv(self.out_dir / PREDICTIONS_FILENAME, index=False)

            fig_dir = self.out_dir / FIGURES_DIRNAME
            plot_confusion_matrix(cm, class_names, fig_dir / "confusion_matrix.png")
            plot_confusion_matrix(cm, class_names, fig_dir / "confusion_matrix_normalized.png", normalize=True)

            logger.info("TEST  acc=%.4f  macro-F1=%.4f  loss=%.4f  (n=%d)\n%s", metrics["accuracy"],
                        metrics["macro"]["f1"], metrics["test_loss"], metrics["num_samples"], report)
            return metrics
        except Exception as exc:
            raise CustomException(exc, sys) from exc

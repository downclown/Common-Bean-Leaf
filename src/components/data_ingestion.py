"""Data ingestion: scan the raw image folders and build a FIXED stratified split.

Why a file-level split saved to disk?
The original notebook split a shuffled `tf.data` stream with take()/skip(). Because
that stream re-shuffles on every iteration, the membership of train/val/test changed
between epochs (and between evaluate() and predict()), so the "test" set was not a
reliable held-out set. Here the split is computed once, stratified, and persisted to
`data/processed/splits.csv`; every later step reads that file.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from src.configuration import Config
from src.constants import CLASS_NAMES_FILENAME, SPLITS_FILENAME
from src.exception import CustomException
from src.logger import logger
from src.utils.common import ensure_dir, save_json


@dataclass
class IngestionResult:
    splits: pd.DataFrame          # columns: filepath (relative to raw_dir), label, label_id, split
    class_names: List[str]

    def subset(self, name: str) -> pd.DataFrame:
        return self.splits[self.splits["split"] == name].reset_index(drop=True)


class DataIngestion:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.raw_dir = cfg.data.raw_dir
        self.splits_path = cfg.data.processed_dir / SPLITS_FILENAME

    # ------------------------------------------------------------------ scan
    def scan(self) -> tuple[pd.DataFrame, List[str]]:
        if not self.raw_dir.is_dir():
            raise FileNotFoundError(
                f"Raw data directory not found: {self.raw_dir}\n"
                "Place the dataset there (one sub-folder per class) or set the "
                "BEAN_DATA_DIR environment variable / data.raw_dir in configs/config.yaml."
            )
        class_names = sorted(d.name for d in self.raw_dir.iterdir() if d.is_dir())
        exts = set(self.cfg.data.extensions)
        rows = []
        for label_id, cls in enumerate(class_names):
            for p in sorted((self.raw_dir / cls).rglob("*")):
                if p.is_file() and p.suffix.lower() in exts:
                    rows.append({"filepath": p.relative_to(self.raw_dir).as_posix(),
                                 "label": cls, "label_id": label_id})
        df = pd.DataFrame(rows)
        if df.empty:
            raise FileNotFoundError(f"No images with extensions {sorted(exts)} found in {self.raw_dir}")
        logger.info("Found %d images in %d classes: %s", len(df), len(class_names), class_names)
        return df, class_names

    # -------------------------------------------------------------- validate
    def drop_corrupt(self, df: pd.DataFrame) -> pd.DataFrame:
        good = []
        for rel in df["filepath"]:
            try:
                with Image.open(self.raw_dir / rel) as im:
                    im.verify()
                good.append(True)
            except Exception:  # noqa: BLE001 - any decoding problem means "unusable"
                logger.warning("Dropping unreadable image: %s", rel)
                good.append(False)
        out = df[good].reset_index(drop=True)
        if len(out) != len(df):
            logger.warning("Removed %d unreadable images", len(df) - len(out))
        return out

    # ----------------------------------------------------------------- split
    def split(self, df: pd.DataFrame) -> pd.DataFrame:
        d, seed = self.cfg.data, self.cfg.seed
        train_df, rest = train_test_split(
            df, test_size=d.val_ratio + d.test_ratio, stratify=df["label_id"], random_state=seed)
        val_df, test_df = train_test_split(
            rest, test_size=d.test_ratio / (d.val_ratio + d.test_ratio),
            stratify=rest["label_id"], random_state=seed)
        out = pd.concat([train_df.assign(split="train"), val_df.assign(split="val"),
                         test_df.assign(split="test")])
        return out.sort_values("filepath").reset_index(drop=True)

    # ------------------------------------------------------------------- run
    def run(self, force: bool = False) -> IngestionResult:
        try:
            df, class_names = self.scan()
            if self.cfg.data.validate_images:
                df = self.drop_corrupt(df)

            reuse = False
            if self.splits_path.exists() and not force:
                stored = pd.read_csv(self.splits_path)
                if set(stored["filepath"]) == set(df["filepath"]):
                    df = df.merge(stored[["filepath", "split"]], on="filepath", how="left")
                    reuse = True
                    logger.info("Re-using existing split from %s", self.splits_path)
                else:
                    logger.warning("Dataset changed since the last split - creating a new split")
            if not reuse:
                df = self.split(df)
                ensure_dir(self.splits_path.parent)
                df.to_csv(self.splits_path, index=False)
                logger.info("Saved new split to %s", self.splits_path)

            save_json(class_names, self.cfg.data.processed_dir / CLASS_NAMES_FILENAME)
            counts = df["split"].value_counts().to_dict()
            logger.info("Split sizes: %s", counts)
            return IngestionResult(splits=df, class_names=class_names)
        except Exception as exc:
            raise CustomException(exc, sys) from exc

"""tf.data input pipelines + data augmentation.

Fixes vs. the original notebook
* Augmentation is applied AFTER `.cache()`, so every epoch sees new random
  augmentations (the notebook cached the augmented images, freezing them after epoch 1).
* Only decoded/resized uint8 images are cached (4x smaller than float32).
* Validation / test sets are deterministic (no shuffle) so their order matches
  the rows of splits.csv.
* Rescaling to [0, 1] lives inside the model, so inference needs no extra step.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from typing import List

import keras
import pandas as pd
import tensorflow as tf
from keras import layers

from src.configuration import Config
from src.exception import CustomException
from src.logger import logger
from src.utils.image import decode_and_resize

AUTOTUNE = tf.data.AUTOTUNE


@dataclass
class Datasets:
    train: tf.data.Dataset
    val: tf.data.Dataset
    test: tf.data.Dataset
    class_names: List[str]


class DataTransformation:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.size = tuple(cfg.data.image_size)

    def build_augmentation(self) -> keras.Sequential:
        a = self.cfg.augmentation
        return keras.Sequential(
            [
                layers.RandomFlip(a.flip),
                layers.RandomRotation(a.rotation),
                layers.RandomZoom(a.zoom),
                layers.RandomTranslation(a.translation, a.translation),
                layers.RandomContrast(a.contrast),
            ],
            name="augmentation",
        )

    def _load(self, path, label):
        img = decode_and_resize(tf.io.read_file(path), self.size)
        return img, label

    def make_dataset(self, df: pd.DataFrame, training: bool) -> tf.data.Dataset:
        paths = [str(self.cfg.data.raw_dir / p) for p in df["filepath"]]
        labels = df["label_id"].astype("int32").to_numpy()
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        ds = ds.map(self._load, num_parallel_calls=AUTOTUNE)  # order-preserving

        bs = self.cfg.data.batch_size
        if training:
            augment = self.build_augmentation()

            def _augment(x, y):
                x = augment(tf.cast(x, tf.float32), training=True)
                return tf.clip_by_value(x, 0.0, 255.0), y

            ds = (ds.cache()                                   # cache decoded images ...
                    .shuffle(len(df), seed=self.cfg.seed, reshuffle_each_iteration=True)
                    .batch(bs)
                    .map(_augment, num_parallel_calls=AUTOTUNE))  # ... augment AFTER the cache
        else:
            ds = (ds.batch(bs).cache()
                    .map(lambda x, y: (tf.cast(x, tf.float32), y), num_parallel_calls=AUTOTUNE))
        return ds.prefetch(AUTOTUNE)

    def run(self, ingestion_result) -> Datasets:
        try:
            ds = Datasets(
                train=self.make_dataset(ingestion_result.subset("train"), training=True),
                val=self.make_dataset(ingestion_result.subset("val"), training=False),
                test=self.make_dataset(ingestion_result.subset("test"), training=False),
                class_names=ingestion_result.class_names,
            )
            logger.info("tf.data pipelines ready (batch size %d, image size %s)",
                        self.cfg.data.batch_size, self.size)
            return ds
        except Exception as exc:
            raise CustomException(exc, sys) from exc

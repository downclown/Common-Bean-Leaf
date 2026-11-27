"""Builds the CNN (+ optional CBAM) classifier. Architecture matches the original study."""
from __future__ import annotations

from typing import Tuple

import keras
from keras import layers

from src.components.attention import CBAMBlock
from src.configuration.config import ModelConfig
from src.constants import GRADCAM_LAYER_NAME


def build_model(input_shape: Tuple[int, int, int], num_classes: int, cfg: ModelConfig) -> keras.Model:
    """Conv blocks: Conv -> BN -> ReLU -> [CBAM] -> MaxPool, then GAP + MLP head.

    * Input is raw pixels in [0, 255]; a `Rescaling` layer inside the model maps to [0, 1].
    * An `Identity` layer named `gradcam_target` marks the last feature map (before the
      final pooling) so Grad-CAM always targets the right tensor, with or without CBAM.
    """
    inputs = keras.Input(shape=input_shape, name="image")
    x = layers.Rescaling(1.0 / 255.0, name="rescale")(inputs)

    n_blocks = len(cfg.filters)
    for i, (filters, with_cbam) in enumerate(zip(cfg.filters, cfg.cbam_blocks), start=1):
        x = layers.Conv2D(filters, 3, padding="same", kernel_initializer="he_normal",
                          name=f"block{i}_conv")(x)
        x = layers.BatchNormalization(name=f"block{i}_bn")(x)
        x = layers.Activation("relu", name=f"block{i}_relu")(x)
        if cfg.use_cbam and with_cbam:
            x = CBAMBlock(ratio=cfg.cbam_ratio, name=f"cbam_{i}")(x)
        if i == n_blocks:
            x = layers.Identity(name=GRADCAM_LAYER_NAME)(x)
        x = layers.MaxPooling2D(2, name=f"block{i}_pool")(x)

    x = layers.GlobalAveragePooling2D(name="gap")(x)
    for j, (units, rate) in enumerate(zip(cfg.dense_units, cfg.dropout), start=1):
        x = layers.Dense(units, activation="relu", kernel_initializer="he_normal", name=f"fc{j}")(x)
        x = layers.Dropout(rate, name=f"drop{j}")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    return keras.Model(inputs, outputs, name="CNN_CBAM" if cfg.use_cbam else "CNN_Baseline")

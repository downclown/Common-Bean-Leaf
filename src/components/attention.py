"""CBAM (Convolutional Block Attention Module) as proper, serialisable Keras layers.

Fixes vs. the original notebook
* The notebook used `layers.Lambda(lambda ...)` for the spatial attention. Lambda layers
  are not safely (de)serialisable in Keras 3, so a saved model could not be reloaded in a
  fresh process without `safe_mode=False`. These are registered custom layers instead.
* Each CBAM module is ONE named layer (`cbam_3`, `cbam_4`). The notebook's Grad-CAM
  picked "the last Conv2D", which was the 1-channel spatial-attention conv (an attention
  map, not a feature map) - see `GRADCAM_LAYER_NAME` in src/constants.
"""
from __future__ import annotations

import keras
from keras import layers, ops

PACKAGE = "beanleaf"


@keras.saving.register_keras_serializable(package=PACKAGE)
class ChannelAttention(layers.Layer):
    """Shared-MLP channel attention over global average- and max-pooled descriptors."""

    def __init__(self, ratio: int = 8, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio

    def build(self, input_shape):
        channels = int(input_shape[-1])
        hidden = max(channels // self.ratio, 1)
        self.fc1 = layers.Dense(hidden, activation="relu", kernel_initializer="he_normal")
        self.fc2 = layers.Dense(channels, kernel_initializer="he_normal")
        self.fc1.build((None, channels))
        self.fc2.build((None, hidden))
        super().build(input_shape)

    def call(self, x):
        avg = self.fc2(self.fc1(ops.mean(x, axis=(1, 2))))
        mx = self.fc2(self.fc1(ops.max(x, axis=(1, 2))))
        scale = ops.sigmoid(avg + mx)
        return x * scale[:, None, None, :]

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update(ratio=self.ratio)
        return cfg


@keras.saving.register_keras_serializable(package=PACKAGE)
class SpatialAttention(layers.Layer):
    """7x7 conv over the channel-wise mean and max maps -> per-pixel attention mask."""

    def __init__(self, kernel_size: int = 7, **kwargs):
        super().__init__(**kwargs)
        self.kernel_size = kernel_size
        self.conv = layers.Conv2D(1, kernel_size, padding="same", activation="sigmoid",
                                  kernel_initializer="he_normal", use_bias=False)

    def build(self, input_shape):
        self.conv.build(tuple(input_shape[:-1]) + (2,))
        super().build(input_shape)

    def call(self, x):
        avg = ops.mean(x, axis=-1, keepdims=True)
        mx = ops.max(x, axis=-1, keepdims=True)
        return x * self.conv(ops.concatenate([avg, mx], axis=-1))

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update(kernel_size=self.kernel_size)
        return cfg


@keras.saving.register_keras_serializable(package=PACKAGE)
class CBAMBlock(layers.Layer):
    """Channel attention followed by spatial attention (Woo et al., 2018)."""

    def __init__(self, ratio: int = 8, kernel_size: int = 7, **kwargs):
        super().__init__(**kwargs)
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.channel = ChannelAttention(ratio)
        self.spatial = SpatialAttention(kernel_size)

    def build(self, input_shape):
        self.channel.build(input_shape)
        self.spatial.build(input_shape)
        super().build(input_shape)

    def call(self, x):
        return self.spatial(self.channel(x))

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        cfg = super().get_config()
        cfg.update(ratio=self.ratio, kernel_size=self.kernel_size)
        return cfg

"""Single source of truth for image decoding + resizing.

The training pipeline, evaluation, Grad-CAM and the Flask app all call these
functions, so an image is always preprocessed identically (no train/serve skew).
Images are returned as uint8 in [0, 255]; the model rescales to [0, 1] itself.
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import tensorflow as tf


def decode_and_resize(contents: tf.Tensor, size: Tuple[int, int]) -> tf.Tensor:
    img = tf.io.decode_image(contents, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, size, method="bilinear")
    return tf.cast(tf.clip_by_value(tf.round(img), 0.0, 255.0), tf.uint8)


def load_image(source: Union[str, Path, bytes], size: Tuple[int, int]) -> np.ndarray:
    """Load an image file path or raw bytes -> uint8 array of shape (H, W, 3)."""
    if isinstance(source, (bytes, bytearray)):
        contents = tf.constant(bytes(source))
    else:
        contents = tf.io.read_file(str(source))
    return decode_and_resize(contents, size).numpy()

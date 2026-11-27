"""Grad-CAM for the trained network.

Fix vs. the original notebook: the notebook explained "the last Conv2D layer" which, in
this architecture, is the single-channel spatial-attention convolution (a 1-filter
attention mask) rather than the last feature map. Here the target is the dedicated
`gradcam_target` layer (last feature map, 256 channels).
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import keras
import numpy as np
import pandas as pd
import tensorflow as tf

from src.constants import GRADCAM_LAYER_NAME
from src.logger import logger
from src.utils.image import load_image
from src.utils.plotting import save_gradcam_grid


class GradCAM:
    def __init__(self, model: keras.Model, layer_name: str = GRADCAM_LAYER_NAME):
        self.model = model
        self.layer_name = layer_name
        self.grad_model = keras.Model(model.inputs,
                                      [model.get_layer(layer_name).output, model.output])

    def heatmap(self, batch: np.ndarray, class_index: Optional[int] = None) -> Tuple[np.ndarray, int, np.ndarray]:
        """`batch`: float32 array (1, H, W, 3) in [0, 255]. Returns (heatmap[0..1], class_idx, probs)."""
        x = tf.convert_to_tensor(batch, dtype=tf.float32)
        with tf.GradientTape() as tape:
            feature_map, preds = self.grad_model(x, training=False)
            idx = int(tf.argmax(preds[0])) if class_index is None else int(class_index)
            score = preds[:, idx]
        grads = tape.gradient(score, feature_map)
        weights = tf.reduce_mean(grads, axis=(1, 2))                       # (1, C)
        cam = tf.reduce_sum(feature_map * weights[:, None, None, :], axis=-1)[0]
        cam = tf.nn.relu(cam)
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        return cam.numpy(), idx, preds[0].numpy()


def overlay_heatmap(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a [0..1] heatmap on an RGB uint8 image. Returns RGB uint8."""
    hm = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    hm = cv2.applyColorMap(np.uint8(255 * hm), cv2.COLORMAP_JET)
    hm = cv2.cvtColor(hm, cv2.COLOR_BGR2RGB)
    return cv2.addWeighted(image, 1 - alpha, hm, alpha, 0)


def generate_gradcam_grid(model: keras.Model, test_df: pd.DataFrame, raw_dir: Path,
                          class_names: List[str], image_size: Tuple[int, int], out_path: Path,
                          num_images: int = 9, alpha: float = 0.4, seed: int = 42) -> None:
    cam = GradCAM(model)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(test_df), size=min(num_images, len(test_df)), replace=False)
    rows = []
    for i in idxs:
        rec = test_df.iloc[int(i)]
        img = load_image(raw_dir / rec["filepath"], image_size)
        hm, pred, probs = cam.heatmap(img[None].astype("float32"))
        rows.append({"image": img, "heatmap": cv2.resize(hm, image_size), "true": rec["label"],
                     "overlay": overlay_heatmap(img, hm, alpha), "pred": class_names[pred],
                     "confidence": float(probs[pred])})
    save_gradcam_grid(rows, out_path)
    logger.info("Saved Grad-CAM grid -> %s", out_path)

import keras
import numpy as np

from src.components.attention import CBAMBlock
from src.components.model_builder import build_model
from src.configuration import load_config


def test_cbam_preserves_shape():
    x = np.random.rand(2, 14, 14, 32).astype("float32")
    assert CBAMBlock(ratio=8)(x).shape == x.shape


def test_model_roundtrip_without_safe_mode_off(tmp_path):
    """Custom layers must reload in a fresh load_model call (the old Lambda layers could not)."""
    cfg = load_config(overrides=["model.filters=[8,8,16,16]"])
    m = build_model((32, 32, 3), 5, cfg.model)
    m.save(tmp_path / "m.keras")
    m2 = keras.models.load_model(tmp_path / "m.keras")
    x = np.random.rand(2, 32, 32, 3).astype("float32") * 255
    np.testing.assert_allclose(m.predict(x, verbose=0), m2.predict(x, verbose=0), atol=1e-5)


def test_baseline_has_no_cbam():
    cfg = load_config(overrides=["model.use_cbam=false", "model.filters=[8,8,16,16]"])
    m = build_model((32, 32, 3), 5, cfg.model)
    assert not any(l.name.startswith("cbam") for l in m.layers)

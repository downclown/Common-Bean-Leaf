import numpy as np

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.explainability import GradCAM
from src.constants import (BEST_MODEL_FILENAME, GRADCAM_LAYER_NAME, METRICS_FILENAME,
                           PREDICTIONS_FILENAME)
from src.pipeline.predict_pipeline import PredictPipeline


def test_eval_pipeline_is_deterministic(tiny_cfg):
    """Two passes over val/test must give identical labels (the old take/skip split did not)."""
    ing = DataIngestion(tiny_cfg).run()
    ds = DataTransformation(tiny_cfg).run(ing)
    a = np.concatenate([y.numpy() for _, y in ds.test])
    b = np.concatenate([y.numpy() for _, y in ds.test])
    assert np.array_equal(a, b)
    assert np.array_equal(a, ing.subset("test")["label_id"].to_numpy())


def test_training_pipeline_writes_artifacts(trained, tiny_cfg):
    exp = tiny_cfg.experiment_dir
    for name in (BEST_MODEL_FILENAME, METRICS_FILENAME, PREDICTIONS_FILENAME, "history.csv",
                 "class_names.json", "figures/confusion_matrix.png", "figures/training_curves.png",
                 "figures/gradcam_samples.png"):
        assert (exp / name).exists(), name
    assert 0.0 <= trained["accuracy"] <= 1.0
    assert trained["num_samples"] == len(DataIngestion(tiny_cfg).run().subset("test"))


def test_gradcam_targets_feature_map_not_attention_mask(trained, tiny_cfg):
    p = PredictPipeline(tiny_cfg)
    target = p.model.get_layer(GRADCAM_LAYER_NAME)
    assert target.output.shape[-1] == tiny_cfg.model.filters[-1] > 1   # a real feature map
    hm, idx, probs = GradCAM(p.model).heatmap(np.random.rand(1, 64, 64, 3).astype("float32") * 255)
    assert hm.ndim == 2 and 0.0 <= hm.min() and hm.max() <= 1.0 + 1e-6
    assert abs(probs.sum() - 1) < 1e-4


def test_predict_pipeline(trained, tiny_cfg, tiny_root):
    p = PredictPipeline(tiny_cfg)
    img = next((tiny_root / "raw" / "Rust").glob("*.jpg"))
    out = p.predict(img, explain=True)
    assert out["label"] in p.class_names
    assert out["overlay"].shape == out["image"].shape
    assert out["overlay"].dtype == np.uint8
    out2 = p.predict(img.read_bytes())
    assert out2["label"] == out["label"]


def test_augmentation_differs_between_epochs(tiny_cfg):
    """The old notebook cached AFTER augmenting, freezing augmentations after epoch 1."""
    ing = DataIngestion(tiny_cfg).run()
    ds = DataTransformation(tiny_cfg).run(ing)
    first = next(iter(ds.train))[0].numpy()
    second = next(iter(ds.train))[0].numpy()
    assert not np.array_equal(first, second)
    assert first.min() >= 0.0 and first.max() <= 255.0

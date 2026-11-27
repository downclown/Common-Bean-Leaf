"""Typed configuration loaded from configs/config.yaml (+ env / CLI overrides)."""
from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import yaml

from src.constants import CONFIG_PATH, PROJECT_ROOT


@dataclass
class DataConfig:
    raw_dir: Path
    processed_dir: Path
    image_size: Tuple[int, int]
    batch_size: int
    extensions: List[str]
    validate_images: bool
    train_ratio: float
    val_ratio: float
    test_ratio: float


@dataclass
class AugmentationConfig:
    flip: str
    rotation: float
    zoom: float
    translation: float
    contrast: float


@dataclass
class ModelConfig:
    use_cbam: bool
    filters: List[int]
    cbam_blocks: List[bool]
    cbam_ratio: int
    dense_units: List[int]
    dropout: List[float]


@dataclass
class TrainConfig:
    epochs: int
    learning_rate: float
    early_stopping_patience: int
    reduce_lr_patience: int
    reduce_lr_factor: float
    min_lr: float


@dataclass
class GradCAMConfig:
    num_images: int
    alpha: float


@dataclass
class Config:
    seed: int
    data: DataConfig
    augmentation: AugmentationConfig
    model: ModelConfig
    train: TrainConfig
    gradcam: GradCAMConfig
    artifacts_dir: Path
    prediction_dir: Path
    logs_dir: Path

    @property
    def experiment_name(self) -> str:
        return "cnn_cbam" if self.model.use_cbam else "cnn_baseline"

    @property
    def experiment_dir(self) -> Path:
        return self.artifacts_dir / self.experiment_name


def _resolve(p: str | Path) -> Path:
    p = Path(p).expanduser()
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _apply_overrides(raw: Dict[str, Any], overrides: Optional[Sequence[str]]) -> Dict[str, Any]:
    """Apply 'a.b.c=value' strings (value parsed as YAML) onto the nested dict."""
    raw = copy.deepcopy(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key=value, got: {item!r}")
        key, value = item.split("=", 1)
        node = raw
        parts = key.strip().split(".")
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = yaml.safe_load(value)
    return raw


def _validate(cfg: Config) -> None:
    d = cfg.data
    total = d.train_ratio + d.val_ratio + d.test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")
    m = cfg.model
    if len(m.filters) != len(m.cbam_blocks):
        raise ValueError("model.filters and model.cbam_blocks must have the same length")
    if len(m.dense_units) != len(m.dropout):
        raise ValueError("model.dense_units and model.dropout must have the same length")


def load_config(path: str | Path | None = None, overrides: Optional[Sequence[str]] = None) -> Config:
    with open(path or CONFIG_PATH, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if os.environ.get("BEAN_DATA_DIR"):
        raw["data"]["raw_dir"] = os.environ["BEAN_DATA_DIR"]
    raw = _apply_overrides(raw, overrides)

    d = raw["data"]
    split = d["split"]
    data = DataConfig(
        raw_dir=_resolve(d["raw_dir"]),
        processed_dir=_resolve(d["processed_dir"]),
        image_size=tuple(d["image_size"]),
        batch_size=int(d["batch_size"]),
        extensions=[e.lower() for e in d["extensions"]],
        validate_images=bool(d["validate_images"]),
        train_ratio=float(split["train"]),
        val_ratio=float(split["val"]),
        test_ratio=float(split["test"]),
    )
    paths = raw["paths"]
    cfg = Config(
        seed=int(raw["seed"]),
        data=data,
        augmentation=AugmentationConfig(**raw["augmentation"]),
        model=ModelConfig(**raw["model"]),
        train=TrainConfig(**raw["train"]),
        gradcam=GradCAMConfig(**raw["gradcam"]),
        artifacts_dir=_resolve(paths["artifacts_dir"]),
        prediction_dir=_resolve(paths["prediction_dir"]),
        logs_dir=_resolve(paths["logs_dir"]),
    )
    _validate(cfg)
    return cfg

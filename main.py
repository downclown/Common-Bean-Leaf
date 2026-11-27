"""Command-line entry point.

    python main.py prepare-data                 # scan images + create the fixed stratified split
    python main.py train                        # CNN + CBAM (full pipeline)
    python main.py train --no-cbam              # plain CNN baseline (ablation)
    python main.py evaluate                     # re-evaluate the saved best model on the test split
    python main.py predict path/to/leaf.jpg     # single-image prediction (+ Grad-CAM image)
    # any config value:  --set train.epochs=5 --set data.batch_size=16
"""
from __future__ import annotations

import argparse
import json
import sys

from src.configuration import load_config
from src.logger import logger


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Bean leaf disease classification (CNN + CBAM)")
    p.add_argument("--config", default=None, help="path to a YAML config (default: configs/config.yaml)")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--no-cbam", action="store_true", help="train/evaluate the baseline CNN without CBAM")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("prepare-data", help="create (or reuse) the stratified train/val/test split")
    t = sub.add_parser("train", help="train, evaluate and explain")
    t.add_argument("--resplit", action="store_true", help="discard the saved split and create a new one")
    sub.add_parser("evaluate", help="evaluate the saved best model on the test split")
    pr = sub.add_parser("predict", help="predict one image")
    pr.add_argument("image")
    pr.add_argument("--save-gradcam", default=None, help="optional path to save the Grad-CAM overlay (png)")
    return p


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    overrides = list(args.overrides)
    if args.no_cbam:
        overrides.append("model.use_cbam=false")
    cfg = load_config(args.config, overrides)

    if args.command == "prepare-data":
        from src.components.data_ingestion import DataIngestion
        res = DataIngestion(cfg).run()
        print(res.splits.groupby(["split", "label"]).size().unstack(0))
    elif args.command == "train":
        from src.pipeline.train_pipeline import run_training
        m = run_training(cfg, force_resplit=args.resplit)
        logger.info("Test accuracy %.4f | macro-F1 %.4f", m["accuracy"], m["macro"]["f1"])
    elif args.command == "evaluate":
        from src.pipeline.evaluate_pipeline import run_evaluation
        m = run_evaluation(cfg)
        logger.info("Test accuracy %.4f | macro-F1 %.4f", m["accuracy"], m["macro"]["f1"])
    elif args.command == "predict":
        from PIL import Image
        from src.pipeline.predict_pipeline import PredictPipeline
        out = PredictPipeline(cfg).predict(args.image, explain=bool(args.save_gradcam))
        if args.save_gradcam:
            Image.fromarray(out.pop("overlay")).save(args.save_gradcam)
            out.pop("image")
        print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

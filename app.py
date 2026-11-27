"""Flask demo: upload a bean-leaf photo -> predicted disease + Grad-CAM explanation.

    python app.py                      # dev server on http://127.0.0.1:5000
    gunicorn -b 0.0.0.0:5000 app:app   # production-style
Uses the model in artifacts/<experiment>/ (train first, or set BEAN_EXPERIMENT_DIR).
"""
from __future__ import annotations

import base64
import io
import uuid
from pathlib import Path
from typing import Callable, Optional

from flask import Flask, jsonify, render_template, request
from PIL import Image
from werkzeug.utils import secure_filename

from src.configuration import load_config
from src.constants import ALLOWED_UPLOAD_EXTENSIONS
from src.logger import logger


def _b64_png(arr) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def create_app(predictor_factory: Optional[Callable] = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB uploads
    cfg = load_config()
    cfg.prediction_dir.mkdir(parents=True, exist_ok=True)
    state = {"predictor": None}

    def predictor():
        if state["predictor"] is None:  # lazy: the app starts even before a model exists
            if predictor_factory is not None:
                state["predictor"] = predictor_factory()
            else:
                from src.pipeline.predict_pipeline import PredictPipeline
                state["predictor"] = PredictPipeline(cfg)
        return state["predictor"]

    def _read_upload():
        f = request.files.get("file")
        if f is None or f.filename == "":
            return None, "Please choose an image file."
        if Path(f.filename).suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
            return None, f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_UPLOAD_EXTENSIONS))}"
        data = f.read()
        # keep a copy of the upload (sanitised, unique name) in prediction_test_file/
        name = f"{uuid.uuid4().hex[:8]}_{secure_filename(f.filename)}"
        (cfg.prediction_dir / name).write_bytes(data)
        return data, None

    @app.get("/")
    def index():
        return render_template("index.html", result=None, error=None)

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/predict")
    def predict_page():
        data, error = _read_upload()
        if error:
            return render_template("index.html", result=None, error=error), 400
        try:
            out = predictor().predict(data, explain=True)
        except FileNotFoundError as exc:
            return render_template("index.html", result=None, error=str(exc)), 503
        except Exception:  # noqa: BLE001 - e.g. a corrupt image
            logger.exception("Prediction failed")
            return render_template("index.html", result=None,
                                   error="Could not read that image."), 400
        result = {"label": out["label"], "confidence": out["confidence"],
                  "probabilities": sorted(out["probabilities"].items(), key=lambda kv: -kv[1]),
                  "image": _b64_png(out["image"]), "overlay": _b64_png(out["overlay"])}
        return render_template("index.html", result=result, error=None)

    @app.post("/api/predict")
    def predict_api():
        data, error = _read_upload()
        if error:
            return jsonify(error=error), 400
        try:
            out = predictor().predict(data)
        except FileNotFoundError as exc:
            return jsonify(error=str(exc)), 503
        except Exception:  # noqa: BLE001
            logger.exception("Prediction failed")
            return jsonify(error="Could not read that image."), 400
        return jsonify(out)

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)

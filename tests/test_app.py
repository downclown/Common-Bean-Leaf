import io

import pytest

from app import create_app
from src.pipeline.predict_pipeline import PredictPipeline


@pytest.fixture()
def client(trained, tiny_cfg):
    app = create_app(predictor_factory=lambda: PredictPipeline(tiny_cfg))
    app.config["TESTING"] = True
    return app.test_client()


def _img(tiny_root):
    p = next((tiny_root / "raw" / "Rust").glob("*.jpg"))
    return p.read_bytes()


def test_health_and_index(client):
    assert client.get("/health").json == {"status": "ok"}
    assert client.get("/").status_code == 200


def test_predict_page_and_api(client, tiny_root):
    data = {"file": (io.BytesIO(_img(tiny_root)), "leaf.jpg")}
    r = client.post("/predict", data=data, content_type="multipart/form-data")
    assert r.status_code == 200 and b"Grad-CAM" in r.data
    data = {"file": (io.BytesIO(_img(tiny_root)), "leaf.jpg")}
    r = client.post("/api/predict", data=data, content_type="multipart/form-data")
    assert r.status_code == 200 and "label" in r.json


def test_rejects_bad_uploads(client):
    r = client.post("/api/predict", data={"file": (io.BytesIO(b"x"), "a.txt")},
                    content_type="multipart/form-data")
    assert r.status_code == 400
    r = client.post("/api/predict", data={"file": (io.BytesIO(b"not an image"), "a.jpg")},
                    content_type="multipart/form-data")
    assert r.status_code == 400
    assert client.post("/api/predict").status_code == 400

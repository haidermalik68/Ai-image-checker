import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app

MODELS = Path(__file__).resolve().parent.parent / "models"
needs_model = pytest.mark.skipif(
    not (MODELS / "thresholds.json").exists(), reason="model files not found"
)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:        # "with" runs startup, so the model loads once
        yield c


def image_bytes(fmt="JPEG"):
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), (120, 80, 200)).save(buffer, format=fmt)
    return buffer.getvalue()


@needs_model
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


@needs_model
def test_home_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "AI Image Checker" in r.text


@needs_model
def test_predict_valid_image(client):
    r = client.post("/predict", files={"file": ("a.jpg", image_bytes("JPEG"), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["verdict"] in ("real", "fake", "uncertain")
    assert 0 <= body["fake_probability"] <= 1
    assert body["heatmap"].startswith("data:image/png;base64,")


@needs_model
def test_rejects_text_pretending_to_be_an_image(client):
    r = client.post("/predict", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 400


@needs_model
def test_rejects_gif(client):
    r = client.post("/predict", files={"file": ("a.gif", image_bytes("GIF"), "image/gif")})
    assert r.status_code == 415


@needs_model
def test_rejects_file_over_5_mb(client):
    big = b"0" * (5 * 1024 * 1024 + 10)
    r = client.post("/predict", files={"file": ("big.jpg", big, "image/jpeg")})
    assert r.status_code == 413
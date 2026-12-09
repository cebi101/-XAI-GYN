"""
XAI-GYN | tests/test_api.py
Flask API uçtan uca testleri (CPU'da; checkpoint yoksa demo model ile).
"""
import base64
import io

import numpy as np
import pytest
from PIL import Image

from web.app import app


@pytest.fixture(scope="module")
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def cell_image_bytes(size=(120, 100), fmt="PNG"):
    rng = np.random.default_rng(0)
    arr = np.full((size[1], size[0], 3), 220, np.uint8)
    arr[30:70, 35:85] = (90, 60, 130)
    arr = np.clip(arr.astype(int) + rng.integers(-10, 10, arr.shape), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    buf.seek(0)
    return buf


@pytest.fixture(scope="module")
def prediction(client):
    rv = client.post("/predict", data={"image": (cell_image_bytes(), "hucre.png"), "xai_method": "gradcam"},
                     content_type="multipart/form-data")
    assert rv.status_code == 200, rv.get_json()
    return rv.get_json()


def test_health_endpoint(client):
    j = client.get("/health").get_json()
    assert j["status"] == "ok"
    assert set(j["models"]) == {"efficientnet", "resnet50"}
    assert "unet" in j and "model_status" in j


def test_model_info_endpoint(client):
    j = client.get("/model_info").get_json()
    assert {"efficientnet", "resnet50", "unet"} <= set(j)


def test_index_page(client):
    rv = client.get("/")
    assert rv.status_code == 200
    assert "Pap Smear".encode() in rv.data
    assert b"Laparoskopi" not in rv.data          # belge kapsamı dışı modalite kaldırıldı


def test_predict_no_image(client):
    rv = client.post("/predict")
    assert rv.status_code == 400 and "error" in rv.get_json()


def test_predict_wrong_extension(client):
    rv = client.post("/predict", data={"image": (io.BytesIO(b"x"), "a.gif")}, content_type="multipart/form-data")
    assert rv.status_code == 400


def test_predict_corrupt_file(client):
    rv = client.post("/predict", data={"image": (io.BytesIO(b"bozuk"), "a.jpg")}, content_type="multipart/form-data")
    assert rv.status_code == 400
    assert "görüntü" in rv.get_json()["error"]


def test_predict_too_small(client):
    rv = client.post("/predict", data={"image": (cell_image_bytes((5, 5)), "k.png")},
                     content_type="multipart/form-data")
    assert rv.status_code == 400


def test_predict_file_too_large_returns_413(client):
    """Sınırı aşan yükleme 413 ve anlaşılır bir hata mesajı döndürmeli (sınır testte küçültülür)."""
    old = app.config["MAX_CONTENT_LENGTH"]
    app.config["MAX_CONTENT_LENGTH"] = 1024
    try:
        rv = client.post("/predict", data={"image": (cell_image_bytes((200, 200)), "buyuk.png")},
                         content_type="multipart/form-data")
    finally:
        app.config["MAX_CONTENT_LENGTH"] = old
    assert rv.status_code == 413
    assert "error" in rv.get_json()


def test_predict_large_image(client):
    """Büyük bir fotoğraf (3000x2000) MAX_IMAGE_SIDE'a küçültülüp hatasız analiz edilmeli."""
    from web.app import MAX_IMAGE_SIDE
    assert MAX_IMAGE_SIDE <= 1024
    rv = client.post("/predict", data={"image": (cell_image_bytes((3000, 2000), fmt="JPEG"), "buyuk.jpg")},
                     content_type="multipart/form-data")
    assert rv.status_code == 200, rv.get_json()
    assert rv.get_json()["class_name"] in ("Benign", "Malign")


def test_predict_response_fields(prediction):
    for key in ["class_name", "class_idx", "confidence", "probabilities", "threshold", "explanation",
                "original_b64", "overlay_b64", "heatmap_b64", "counterfactual", "counterfactual_plot_b64",
                "processing_ms", "model_status", "segmentation_b64"]:
        assert key in prediction, key
    assert prediction["class_idx"] in (0, 1)
    assert 0 <= prediction["confidence"] <= 100
    assert prediction["probabilities"]["benign"] + prediction["probabilities"]["malign"] == pytest.approx(100, abs=0.05)
    assert "Karşı-olgusal" in prediction["explanation"]
    assert "%15 daha az" not in prediction["explanation"]   # eski sabit (hesaplanmayan) cümle geri gelmesin


def test_predict_images_are_png(prediction):
    for key in ("original_b64", "overlay_b64", "heatmap_b64", "counterfactual_plot_b64"):
        assert base64.b64decode(prediction[key])[:4] == b"\x89PNG"


@pytest.mark.parametrize("method, label", [("lime", "LIME"), ("shap", "SHAP")])
def test_predict_other_xai_methods(client, method, label):
    rv = client.post("/predict", data={"image": (cell_image_bytes(), "h.png"), "xai_method": method},
                     content_type="multipart/form-data")
    assert rv.status_code == 200
    assert rv.get_json()["xai_method"] == label


def test_generate_pdf(client, prediction):
    rv = client.post("/generate_pdf", json=prediction)
    assert rv.status_code == 200
    assert base64.b64decode(rv.get_json()["pdf_b64"])[:5] == b"%PDF-"


def test_generate_pdf_bad_request(client):
    assert client.post("/generate_pdf", json={}).status_code == 400

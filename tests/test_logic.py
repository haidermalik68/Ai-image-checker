from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.inference import decide, image_to_array, load_model, prepare_image, run_model

MODELS = Path(__file__).resolve().parent.parent / "models"
needs_model = pytest.mark.skipif(
    not (MODELS / "model.onnx").exists() or not (MODELS / "thresholds.json").exists(),
    reason="model files not found",
)


def test_low_probability_is_real():
    assert decide(0.10, 0.3, 0.8) == "real"


def test_middle_probability_is_uncertain():
    assert decide(0.50, 0.3, 0.8) == "uncertain"


def test_high_probability_is_fake():
    assert decide(0.90, 0.3, 0.8) == "fake"


def test_exact_cutoffs_count_as_uncertain():
    assert decide(0.3, 0.3, 0.8) == "uncertain"
    assert decide(0.8, 0.3, 0.8) == "uncertain"


def test_prepare_image_makes_a_256_square_rgb_image():
    image = Image.new("RGB", (640, 480), (200, 50, 50))     # not square on purpose
    out = prepare_image(image)
    assert out.size == (256, 256)
    assert out.mode == "RGB"


def test_prepare_image_accepts_grayscale():
    out = prepare_image(Image.new("L", (300, 300)))
    assert out.mode == "RGB"


def test_image_to_array_has_the_shape_the_model_expects():
    array = image_to_array(prepare_image(Image.new("RGB", (400, 300), (10, 20, 30))))
    assert array.shape == (1, 3, 224, 224)
    assert str(array.dtype) == "float32"


@needs_model
def test_model_gives_a_probability_and_a_heatmap():
    session, settings = load_model()
    array = image_to_array(prepare_image(Image.new("RGB", (400, 300), (90, 120, 200))))
    fake_prob, heat = run_model(session, array)
    assert 0.0 <= fake_prob <= 1.0
    assert heat.shape == (224, 224)
    assert heat.min() >= 0.0 and heat.max() <= 1.0 + 1e-6


@needs_model
def test_same_input_gives_the_same_answer():
    session, settings = load_model()
    array = image_to_array(prepare_image(Image.new("RGB", (400, 300), (90, 120, 200))))
    first, _ = run_model(session, array)
    second, _ = run_model(session, array)
    assert first == second


@needs_model
@pytest.mark.parametrize("color", [(0, 0, 0), (255, 255, 255), (90, 120, 200)])
def test_flat_images_give_a_finite_heatmap(color):
    # flat images can produce an all-zero heatmap; it must stay zeros, never NaN
    session, settings = load_model()
    array = image_to_array(prepare_image(Image.new("RGB", (400, 300), color)))
    fake_prob, heat = run_model(session, array)
    assert np.isfinite(fake_prob)
    assert np.isfinite(heat).all()
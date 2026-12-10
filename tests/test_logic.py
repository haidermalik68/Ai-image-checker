from PIL import Image

from app.model import decide, prepare_image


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
import base64
import io
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

# the models folder sits next to the app folder
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

# ImageNet averages and spreads, the same numbers used in training
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)


def load_model():
    with open(MODELS_DIR / "thresholds.json") as f:
        settings = json.load(f)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1      # predictable on small free servers
    session = ort.InferenceSession(
        str(MODELS_DIR / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )
    return session, settings


def prepare_image(image):
    # same steps as the training data: RGB, center square, 256x256, JPEG quality 95
    image = image.convert("RGB")
    w, h = image.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((256, 256))

    buffer = io.BytesIO()                 # a pretend file in memory
    image.save(buffer, format="JPEG", quality=95)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def crop_224(image):
    # the exact 224x224 piece the model looks at (the middle of the 256x256 image)
    left = (image.width - 224) // 2
    top = (image.height - 224) // 2
    return image.crop((left, top, left + 224, top + 224))


def image_to_array(image):
    # turn the image into the numbers the model expects: 1 x 3 x 224 x 224
    array = np.asarray(crop_224(image), dtype=np.float32) / 255.0   # 224 x 224 x 3, values 0..1
    array = array.transpose(2, 0, 1)                                # 3 x 224 x 224
    array = (array - MEAN) / STD
    return array[np.newaxis].astype(np.float32)


def run_model(session, array):
    logits, cam, cam_max = session.run(None, {"image": array})
    scores = np.exp(logits[0] - logits[0].max())                    # softmax, step 1
    fake_prob = float(scores[1] / scores.sum())                     # softmax, step 2
    # scale the heatmap to 0..1 here; a heatmap of all zeros stays all zeros
    heat = cam[0] / (float(cam_max[0]) + 1e-8)
    return fake_prob, heat                                          # heat is 224 x 224


def decide(fake_prob, low, high):
    if fake_prob < low:
        return "real"
    if fake_prob > high:
        return "fake"
    return "uncertain"


def make_overlay(image_224, heat):
    # red layer whose opacity follows the heatmap
    layer = np.zeros((224, 224, 4), dtype=np.uint8)
    layer[..., 0] = 255
    layer[..., 3] = (np.clip(heat, 0, 1) * 160).astype(np.uint8)
    overlay = Image.fromarray(layer)
    return Image.alpha_composite(image_224.convert("RGBA"), overlay)


def to_data_uri(image):
    # turns an image into text that a web page can show directly
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    text = base64.b64encode(buffer.getvalue()).decode()
    return "data:image/png;base64," + text
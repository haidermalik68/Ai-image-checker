import io 
import json
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models,transforms
from PIL import Image

import io
import json
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

# the models folder sits next to the app folder
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

# last steps of the pipeline: crop 224, to numbers, normalize (same as in training)
_to_tensor = transforms.Compose([
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


def load_model():
    with open(MODELS_DIR / "thresholds.json") as f:
        settings = json.load(f)

    net = models.resnet18(weights=None)
    net.fc = nn.Linear(net.fc.in_features, 2)
    state = torch.load(MODELS_DIR / settings["model"], map_location="cpu")
    net.load_state_dict(state)
    net.eval()                       # testing mode
    return net, settings


def prepare_image(image):
    # same steps as the training data: RGB, center square, 256x256, JPEG quality 95
    image = image.convert("RGB")
    w, h = image.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    image = image.crop((left, top, left + side, top + side)).resize((256, 256))

    buffer = io.BytesIO()            # a pretend file in memory
    image.save(buffer, format="JPEG", quality=95)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def crop_224(image):
    # the exact 224x224 piece the model looks at
    return transforms.CenterCrop(224)(image)


def image_to_tensor(image):
    return _to_tensor(image).unsqueeze(0)    # add a batch dimension of 1


def decide(fake_prob, low, high):
    if fake_prob < low:
        return "real"
    if fake_prob > high:
        return "fake"
    return "uncertain"
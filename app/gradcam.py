import base64
import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


def make_heatmap(net, tensor):
    store = {}

    def save_grad(grad):
        store["grads"] = grad

    def forward_hook(module, inputs, output):
        store["acts"] = output
        output.register_hook(save_grad)      # also catch the gradient later

    handle = net.layer4[-1].register_forward_hook(forward_hook)
    try:
        net.zero_grad()
        output = net(tensor)                 # two scores: real, fake
        output[0, 1].backward()              # focus on the "fake" score
    finally:
        handle.remove()                      # always remove the hook afterward

    acts = store["acts"][0]
    grads = store["grads"][0]
    weights = grads.mean(dim=(1, 2))
    cam = (weights[:, None, None] * acts).sum(dim=0)
    cam = F.relu(cam)
    cam = cam / (cam.max() + 1e-8)
    cam = F.interpolate(cam[None, None], size=(224, 224),
                        mode="bilinear", align_corners=False)[0, 0]

    fake_prob = torch.softmax(output.detach(), dim=1)[0, 1].item()
    return cam.detach().numpy(), fake_prob


def make_overlay(image_224, heat):
    # red layer whose opacity follows the heatmap
    layer = np.zeros((224, 224, 4), dtype=np.uint8)
    layer[..., 0] = 255
    layer[..., 3] = (heat * 160).astype(np.uint8)
    overlay = Image.fromarray(layer, "RGBA")
    return Image.alpha_composite(image_224.convert("RGBA"), overlay)


def to_data_uri(image):
    # turns an image into text that a web page can show directly
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    text = base64.b64encode(buffer.getvalue()).decode()
    return "data:image/png;base64," + text
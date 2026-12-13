import os

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from dev.torch_gradcam import make_heatmap
from dev.torch_model import image_to_tensor, load_model, prepare_image


class ExportNet(nn.Module):
    # ResNet-18 that also returns the raw heatmap, so no gradients are needed later
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        n = self.net
        x = n.maxpool(n.relu(n.bn1(n.conv1(x))))
        x = n.layer4(n.layer3(n.layer2(n.layer1(x))))        # last feature maps: 512 x 7 x 7
        logits = n.fc(torch.flatten(n.avgpool(x), 1))

        weights = n.fc.weight[1].view(1, -1, 1, 1)             # the "fake" row of the last layer
        cam = F.relu((x * weights).sum(dim=1, keepdim=True))   # 1 x 1 x 7 x 7
        cam_max = cam.amax(dim=(1, 2, 3))                      # the biggest value, shape [1]
        cam = F.interpolate(cam, size=(224, 224), mode="bilinear", align_corners=False)

        # NOTE: the heatmap is NOT divided by cam_max here. The app does that division
        # in NumPy, so an all-zero heatmap can never turn into NaN.
        return logits, cam[:, 0], cam_max


net, settings = load_model()                  # the same loader the website used before
export_net = ExportNet(net).eval()
dummy = torch.zeros(1, 3, 224, 224)
path = "models/model.onnx"
names = ["logits", "cam", "cam_max"]

try:
    torch.onnx.export(export_net, (dummy,), path, input_names=["image"],
                      output_names=names, external_data=False)
except Exception as error:
    print("default exporter failed, trying the older one:", error)
    torch.onnx.export(export_net, (dummy,), path, input_names=["image"],
                      output_names=names, dynamo=False)

print("saved", path, round(os.path.getsize(path) / 1e6, 1), "MB")

# ---- parity check: ONNX against PyTorch ----
session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

def softmax_fake(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True))[:, 1]

torch.manual_seed(0)
inputs = [
    ("sample.jpg", image_to_tensor(prepare_image(Image.open("sample.jpg")))),
    ("random noise", torch.randn(1, 3, 224, 224)),
    ("flat blue image", image_to_tensor(prepare_image(Image.new("RGB", (400, 300), (90, 120, 200))))),
    ("all black image", image_to_tensor(prepare_image(Image.new("RGB", (400, 300), (0, 0, 0))))),
]

for name, tensor in inputs:
    logits_onnx, cam_onnx, cam_max = session.run(None, {"image": tensor.numpy()})
    heat_onnx = cam_onnx[0] / (float(cam_max[0]) + 1e-8)          # same division the app does

    heat_torch, prob_torch = make_heatmap(net, tensor.clone())    # the PyTorch reference
    prob_onnx = float(softmax_fake(logits_onnx)[0])

    print(name)
    print("   fake probability  torch:", round(prob_torch, 5), " onnx:", round(prob_onnx, 5))
    print("   NaN values in onnx heatmap:", int(np.isnan(heat_onnx).sum()))
    print("   largest heatmap difference:", float(np.abs(heat_onnx - heat_torch).max()))
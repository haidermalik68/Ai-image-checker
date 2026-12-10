import json
import torch
import torch.nn as nn
from torchvision import models

settings = json.load(open("models/thresholds.json"))
print(settings)                                   # model name, low and high cutoffs

net = models.resnet18(weights=None)
net.fc = nn.Linear(net.fc.in_features, 2)         # same shape as when we trained
net.load_state_dict(torch.load("models/" + settings["model"], map_location="cpu"))
net.eval()
print("model loaded on CPU")
import sys

from PIL import Image

from app.gradcam import make_heatmap, make_overlay
from app.model import crop_224, decide, image_to_tensor, load_model, prepare_image

path = sys.argv[1]                      # the image file to check
net, settings = load_model()

prepared = prepare_image(Image.open(path))
tensor = image_to_tensor(prepared)

heat, fake_prob = make_heatmap(net, tensor)
verdict = decide(fake_prob, settings["low"], settings["high"])
print("fake probability:", round(fake_prob, 3), "->", verdict)

make_overlay(crop_224(prepared), heat).save("heatmap_out.png")
print("saved heatmap_out.png")
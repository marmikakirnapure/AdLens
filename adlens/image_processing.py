
import cv2
import numpy as np
from PIL import Image


def process_image(path):
    image = np.array(Image.open(path).convert("RGB"))
    image = cv2.resize(image, (224, 224))
    return image

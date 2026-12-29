import pytesseract
from PIL import Image


def extract_text(path):
    try:
        return pytesseract.image_to_string(Image.open(path)).strip()
    except Exception:
        return ""

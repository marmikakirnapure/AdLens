
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


class FeatureExtractor:
    def __init__(self):
        name = "openai/clip-vit-base-patch32"

        self.processor = CLIPProcessor.from_pretrained(name)
        self.model = CLIPModel.from_pretrained(name)
        self.model.eval()

    def extract(self, image):
        image = Image.fromarray(image).convert("RGB")

        inputs = self.processor(
            images=image,
            return_tensors="pt"
        )

        with torch.no_grad():
            output = self.model.get_image_features(**inputs)

        if hasattr(output, "pooler_output"):
            features = output.pooler_output
        else:
            features = output

        features = features / features.norm(
            dim=-1, keepdim=True
        )

        return features.squeeze(0).cpu().numpy()

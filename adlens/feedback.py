import torch
from PIL import Image
from transformers import (
    BlipProcessor,
    BlipForConditionalGeneration,
    pipeline
)


class ADFeedback:
    def __init__(self):
        self.caption_processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        self.caption_model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        self.caption_model.eval()

        self.generator = pipeline(
            "text2text-generation",
            model="google/flan-t5-base",
            device=-1
        )

    def analyze(self, image_path, ad_text, persona):
        image = Image.open(image_path).convert("RGB")
        inputs = self.caption_processor(images=image, return_tensors="pt")

        with torch.no_grad():
            output = self.caption_model.generate(
                **inputs, max_new_tokens=60
            )

        description = self.caption_processor.decode(
            output[0], skip_special_tokens=True
        )

        prompt = f"""
You are an advertising creative reviewer.
Target audience: {persona}
Visual description: {description}
Text found in the advertisement: {ad_text or "No readable text detected."}

Analyze this particular advertisement for the selected audience.
Use only evidence in the description and detected text. Do not invent details.

WEAK AREAS:
Identify up to three potential weaknesses and explain why they may matter.

IMPROVEMENT SUGGESTIONS:
Give up to three practical, specific changes connected to the weaknesses.

STRENGTHS:
Identify up to two strengths supported by the available evidence.

Be concise and avoid generic advice.
"""
        generated = self.generator(
            prompt, max_new_tokens=220, do_sample=False
        )[0]["generated_text"]

        return {
            "visual_description": description,
            "feedback": generated
        }

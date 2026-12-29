AdLens - Student Project

SETUP
1. Install Python 3.10 or 3.11.
2. Open this folder in VS Code.
3. Install dependencies:
   python -m pip install -r requirements.txt
   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
4. Install the Tesseract OCR application separately.
5. Put the Excel workbook beside app.py:
   AdLens_Complete_Formatted_Workbook_Without_Category_Summary.xlsx
6. Extract the image dataset into a folder named:
   DATASET FINAL
7. Train the scoring models:
   python train_model.py
8. Start the website:
   python app.py
9. Open http://127.0.0.1:5000

OUTPUTS
- Overall ad score from the trained rating model.
- Persona-specific score only if persona-specific ratings are present in
  the Human Ratings sheet and enough matched examples are available.
- AI-generated weak areas and suggestions using a pretrained image
  captioning model and text generation model.
- OCR text extracted from the uploaded advertisement.

DATA REQUIREMENTS
The Image Inventory sheet needs columns "Image ID" and "Image File Name".
The Human Ratings sheet needs "Image ID" and "Overall Rating (1–5)".
For persona-specific scores, Human Ratings must also contain a "Persona"
column with the persona associated with each rating. Separate persona
profiles alone are not persona-specific ad ratings.

The first run downloads pretrained models and requires internet access.
Predictions and generated feedback are estimates, not verified campaign
outcomes. Review AI-generated feedback before using it.

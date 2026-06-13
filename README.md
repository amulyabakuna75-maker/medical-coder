# 🏥 AI Medical Coding Assistant

A clinical NLP tool that suggests ICD-10 codes from doctor's notes using Sentence Transformers trained on medical data.

## What it does
Paste a clinical note and the tool suggests the most relevant ICD-10 diagnosis codes with confidence scores.

## How it works
- Clinical note is converted into a 768-dimensional vector using a medical Sentence Transformer
- Compared against ICD-10 code descriptions using cosine similarity
- Top 3 most similar codes returned with confidence scores

## Models Used
- `pritamdeka/S-PubMedBert-MS-MARCO` — Sentence Transformer trained on medical literature

## Limitations
- Currently trained on 50 ICD-10 codes — architecture supports full 70,000+ code database
- Negation detection not yet implemented — phrases like "denies pain" may not be handled accurately
- For educational purposes only — always verify with a certified medical coder

## Built With
- Python
- Streamlit
- Sentence Transformers
- HuggingFace
- Pandas
- PyTorch

## Run Locally
pip install -r requirements.txt
streamlit run app.py

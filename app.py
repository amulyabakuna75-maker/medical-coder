import streamlit as st
import pandas as pd
from sentence_transformers import SentenceTransformer, util

st.set_page_config(page_title="ICD-10 Medical Coder", page_icon="🏥")
st.title("🏥 AI Medical Coding Assistant")
st.subheader("Paste a clinical note to get ICD-10 suggestions")

@st.cache_resource
def load_model():
    return SentenceTransformer('pritamdeka/S-PubMedBert-MS-MARCO')

@st.cache_data
def load_icd(_model):
    df = pd.read_csv("icd_codes.csv")
    embeddings = _model.encode(
        df['description'].tolist(), 
        convert_to_tensor=True
    )
    return df, embeddings

model = load_model()
df, icd_embeddings = load_icd(model)

st.success("Model ready! ✅")
st.info("⚠️ Note: This tool may not handle negations like 'denies' or 'no' accurately. Always verify with a human coder.")

clinical_note = st.text_area(
    "📋 Clinical Note", 
    height=150,
    placeholder="e.g. Patient presents with chest pain and shortness of breath..."
)

if st.button("🔍 Suggest ICD Codes"):
    if clinical_note.strip() == "":
        st.warning("Please enter a clinical note!")
    else:
        with st.spinner("Analyzing..."):
            note_embedding = model.encode(
                clinical_note, 
                convert_to_tensor=True
            )
            similarities = util.cos_sim(
                note_embedding, 
                icd_embeddings
            )[0]
            top_indices = similarities.topk(3).indices
        
        st.subheader("🏥 ICD Suggestions:")
        for idx in top_indices:
            code = df['code'].iloc[idx.item()]
            desc = df['description'].iloc[idx.item()]
            score = similarities[idx].item()
            
            if score >= 0.87:
                st.success(
                    f"✅ **{code}** | {desc} | {round(score*100, 2)}%"
                )
            else:
                st.warning(
                    f"⚠️ LOW CONFIDENCE: **{code}** | {desc} | {round(score*100, 2)}%"
                )

st.markdown("---")
st.caption("Built with Bio_ClinicalBERT + Sentence Transformers | For educational purposes only")
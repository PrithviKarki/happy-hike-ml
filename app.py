import streamlit as st
import pandas as pd

# 1. IMPORT THE NEW ADVANCED PREDICTION FUNCTION
from src.ml_pipeline import predict_custom
from src.cv_pipeline import assess_gear
from src.rag_pipeline import generate_recommendation

st.set_page_config(page_title="Happy Hike Recommender", layout="wide")

st.title("🏔️ Happy Hike: Multi-Modal Trail & Gear Recommender")
st.markdown("Synthesizing trail conditions, visual gear assessments, and personalized microclimate advice.")

# --- Sidebar Inputs ---
st.sidebar.header("User & Trail Inputs")
selected_trail = st.sidebar.selectbox("Select a Trail", ["Granite Mountain", "Mt. Si", "Rattlesnake Ledge", "Afton Alps"], key="trail_selectbox")

# 2. UPDATED SLIDERS FOR CUSTOM DATASET (Length, Elevation, Popularity)
trail_length = st.sidebar.slider("Trail Length (miles)", 1.0, 15.0, 5.0)
elevation_gain = st.sidebar.slider("Elevation Gain (feet)", 100, 5000, 1200)
popularity = st.sidebar.slider("Popularity (Number of Reviews)", 50, 5000, 500)

# Initialize variables
ml_difficulty = "Unknown"
cv_assessment = "No gear uploaded."

# --- Main Layout ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Trail Difficulty Prediction (PCA + Clustering + RF)")
    
    # 3. CALL THE ADVANCED PIPELINE FUNCTION
    ml_difficulty = predict_custom(trail_length, elevation_gain, popularity)
    st.info(f"Advanced ML Model predicts: **{ml_difficulty}**")

    st.subheader("2. Gear Wear & Tear Assessment (CNN)")
    uploaded_file = st.file_uploader("Upload an image of your boot tread or gear...", type=["jpg", "png", "jpeg"])
    
    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Gear", use_container_width=True)
        
        # CV function call
        cv_assessment = assess_gear(uploaded_file)
        st.warning(f"CNN Classification: **{cv_assessment}**")

with col2:
    st.subheader("3. Final Recommendation (RAG Engine)")
    if st.button("Generate Recommendation"):
        if uploaded_file is None:
            st.error("Please upload an image of your gear first to run the full multi-modal pipeline!")
        else:
            with st.spinner("Synthesizing models and generating advice using Gemini..."):
                
                # 4. PASS THE NEW DIFFICULTY TO THE RAG ENGINE
                final_output = generate_recommendation(selected_trail, ml_difficulty, cv_assessment)
                st.success(final_output)
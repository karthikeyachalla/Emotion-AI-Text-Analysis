import streamlit as st
import pandas as pd
from inference import EmotionInferenceEngine

# Page Layout Setup
st.set_page_config(
    page_title="Emotion AI Engine — Interactive Dashboard",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Emotion AI Engine — Production NLP Dashboard")
st.markdown("### Fine-Tuned RoBERTa Utterance-Level Emotion Classifier")
st.caption("Targeted for Customer Support Analytics, Mental Health Chatbots, and Interactive AI Systems.")

@st.cache_resource
def load_engine():
    return EmotionInferenceEngine()

with st.spinner("Loading Transformer Model Weights..."):
    engine = load_engine()

st.success("Model Engine Online (RoBERTa — 7 Ekman Emotion Classes)")

# Input Section
st.subheader("1. Enter Conversation Utterance")
prev_text = st.text_input(
    "Optional Previous Turn (Context Window):",
    value="",
    placeholder="e.g. My order arrived 3 weeks late and completely broken!"
)
user_text = st.text_area(
    "Current Utterance Input:",
    value="What are you doing like THAT?! I told you not to touch it!",
    height=100
)

col1, col2 = st.columns([1, 2])

if st.button("Analyze Emotion 🚀", type="primary"):
    if user_text.strip():
        res = engine.predict(user_text, prev_text=prev_text if prev_text.strip() else None)
        
        with col1:
            st.metric(label="Predicted Emotion", value=res["predicted_emotion"])
            st.metric(label="Confidence", value=res["confidence_percentage"])
            st.info(f"**SLA Routing:** {res['routing_tier']}")
            st.success(f"**Recommended Action:** {res['action']}")
            
            if res["predicted_emotion"] in ["Anger", "Disgust"]:
                st.error("🚨 Critical Emotion: Automated Escalation Triggered")
            elif res["predicted_emotion"] in ["Fear", "Sadness"]:
                st.warning("⚠️ High Sensitivity: Review by Specialist")
            elif res["predicted_emotion"] == "Happiness":
                st.balloons()
                st.success("🎉 Positive Sentiment Detected")

        with col2:
            st.subheader("Probability Distribution Across All Classes")
            df_scores = pd.DataFrame(
                list(res["scores"].items()),
                columns=["Emotion", "Probability"]
            ).sort_values(by="Probability", ascending=False)
            
            st.bar_chart(df_scores.set_index("Emotion"))
    else:
        st.error("Please enter a sentence to analyze.")

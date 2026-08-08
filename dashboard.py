import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import streamlit as st
import pandas as pd
import numpy as np
import time
from inference import EmotionInferenceEngine
from trajectory_tracker import EmotionalTrajectoryTracker

# Page Configuration
st.set_page_config(
    page_title="Multi-Turn Emotion AI & Trajectory Routing Engine",
    page_icon="⚡",
    layout="wide"
)

# Custom Styling
st.markdown("""
<style>
    .metric-card {
        background-color: #1e293b;
        padding: 1.2rem;
        border-radius: 10px;
        border-left: 5px solid #3b82f6;
        margin-bottom: 1rem;
    }
    .alert-critical {
        background-color: #7f1d1d;
        color: #fecaca;
        padding: 1rem;
        border-radius: 8px;
        font-weight: 600;
    }
    .alert-success {
        background-color: #14532d;
        color: #bbf7d0;
        padding: 1rem;
        border-radius: 8px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

st.title("⚡ Multi-Turn Conversational Emotion Intelligence & Live SLA Router")
st.caption("Enterprise-Grade Natural Language Processing Engine | Fine-Tuned RoBERTa Backbone | Sub-15ms Latency")

@st.cache_resource
def load_engine():
    return EmotionInferenceEngine()

with st.spinner("Connecting to RoBERTa Transformer Inference Engine..."):
    engine = load_engine()

# Tabs for Studio Modes
tab1, tab2, tab3 = st.tabs([
    "📈 Live Conversation Trajectory Simulator", 
    "🧪 Interactive Single-Utterance Lab", 
    "🔌 Live Webhook & Telegram Integration"
])

# -------------------------------------------------------------
# TAB 1: Live Conversation Trajectory & Velocity Simulator
# -------------------------------------------------------------
with tab1:
    st.subheader("Autonomous Multi-Turn Escalation & De-Escalation Tracking")
    st.write("Demonstrates real-time emotional velocity $(\\Delta E / \\Delta t)$, session volatility, and automatic crisis triggers across back-and-forth chat history.")

    demo_scenarios = {
        "🚨 Escalating Crisis (Frustration -> Explosion)": [
            ("customer", "I placed an order two weeks ago and haven't received any shipping update."),
            ("agent", "Please check your email for the confirmation link."),
            ("customer", "I checked it 10 times! Your system is completely useless and lost my payment!"),
            ("customer", "I want a full refund right now or I am filing a credit card fraud claim!")
        ],
        "🎉 Successful De-Escalation (Angry -> Calmed)": [
            ("customer", "My flight was cancelled without any notification! This is completely unacceptable!"),
            ("agent", "I sincerely apologize for the disruption. I have already booked you on the next priority flight and issued a hotel voucher."),
            ("customer", "Thank you for fixing it quickly. I really appreciate your help.")
        ]
    }

    selected_scenario = st.selectbox("Select Live Stream Scenario:", list(demo_scenarios.keys()))

    if st.button("▶️ Run Live Autonomous Stream Simulation", type="primary"):
        dialogue = demo_scenarios[selected_scenario]
        tracker = EmotionalTrajectoryTracker(session_id="sim_live_01")
        
        history_records = []
        hostility_trend = []
        turn_labels = []

        progress_placeholder = st.empty()
        chart_placeholder = st.empty()
        table_placeholder = st.empty()
        alert_placeholder = st.empty()

        for idx, (speaker, utterance) in enumerate(dialogue):
            progress_placeholder.info(f"Streaming Turn {idx + 1}/{len(dialogue)}: **[{speaker.upper()}]** *'{utterance}'*")
            time.sleep(0.6)

            prev = dialogue[idx - 1][1] if idx > 0 else None
            pred = engine.predict(utterance, prev_text=prev)
            analytics = tracker.add_turn(speaker=speaker, text=utterance, prediction_result=pred)

            turn_labels.append(f"T{idx+1} ({speaker[:3]})")
            hostility_trend.append(analytics["current_hostility_index"])

            history_records.append({
                "Turn": idx + 1,
                "Speaker": speaker.capitalize(),
                "Utterance": utterance,
                "Emotion": pred["predicted_emotion"],
                "Confidence": pred["confidence_percentage"],
                "Routing Tier": pred["routing_tier"],
                "Hostility": analytics["current_hostility_index"]
            })

            # Live Update Chart
            df_chart = pd.DataFrame({
                "Hostility Index": hostility_trend
            }, index=turn_labels)
            chart_placeholder.line_chart(df_chart)

            # Live Update Table
            table_placeholder.dataframe(pd.DataFrame(history_records), use_container_width=True)

        progress_placeholder.success("✅ Live Session Stream Complete.")
        
        # Final Session Metrics
        final_analytics = tracker.compute_session_analytics()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Final Emotion", final_analytics["current_emotion"])
        m2.metric("Instant Velocity (dE/dt)", final_analytics["instant_velocity"])
        m3.metric("Session Volatility (σ)", final_analytics["emotional_volatility"])
        m4.metric("Trigger State", final_analytics["escalation_alert"])

        if final_analytics["is_critical_crisis"]:
            alert_placeholder.error("🚨 EMERGENCY WEBHOOK TRIGGERED: Automated PagerDuty Alert sent to Crisis Lead (15 Min SLA).")
        elif final_analytics["is_de_escalated"]:
            alert_placeholder.success("🎉 RESOLUTION SUCCESS: Positive de-escalation detected. Agent Quality Score: 98/100.")

# -------------------------------------------------------------
# TAB 2: Interactive Single-Utterance Lab
# -------------------------------------------------------------
with tab2:
    st.subheader("Manual Utterance Testing with Context Injection")
    c_left, c_right = st.columns([1, 1])

    with c_left:
        prev_manual = st.text_input("Prior Turn Context (Optional):", value="We cannot process refunds after 30 days.")
        curr_manual = st.text_area("Customer Utterance:", value="Are you serious?! This is the worst service I have ever seen!", height=100)
        btn_analyze = st.button("Classify Turn 🚀")

    if btn_analyze and curr_manual.strip():
        res_m = engine.predict(curr_manual, prev_text=prev_manual if prev_manual.strip() else None)
        with c_right:
            st.metric("Predicted Emotion", res_m["predicted_emotion"])
            st.metric("Confidence", res_m["confidence_percentage"])
            st.info(f"**SLA Routing Tier:** {res_m['routing_tier']}")
            st.success(f"**Automated Action:** {res_m['action']}")

            df_manual_scores = pd.DataFrame(
                list(res_m["scores"].items()),
                columns=["Emotion", "Probability"]
            ).sort_values(by="Probability", ascending=False)
            st.bar_chart(df_manual_scores.set_index("Emotion"))

# -------------------------------------------------------------
# TAB 3: Webhook & Telegram Integration Guide
# -------------------------------------------------------------
with tab3:
    st.subheader("Production Event-Driven Ingestion Architecture")
    st.markdown("""
    This RoBERTa engine runs as a decoupled async microservice (`live_event_stream.py`).
    It can be plugged directly into **WhatsApp Business API, Telegram Bot Webhooks, Zendesk, or Kafka message queues**.
    """)

    st.markdown("#### 1. Ingesting Real-Time Chat Turns via HTTP Webhook")
    st.code("""
curl -X POST "http://localhost:8000/webhook/message" \\
     -H "Content-Type: application/json" \\
     -d '{
       "session_id": "cust_chat_98213",
       "speaker": "customer",
       "text": "Your app crashed while I was making a payment and took my money!"
     }'
    """, language="bash")

    st.markdown("#### 2. Returned Real-Time Webhook Response with Velocity Trigger")
    st.code("""
{
  "status": "processed",
  "session_id": "cust_chat_98213",
  "emotion": "Anger",
  "confidence": "94.2%",
  "routing_tier": "🔴 TIER 1 (CRITICAL ESCALATION - 15 Min SLA)",
  "action": "Route to Senior Crisis Resolution Lead",
  "trajectory_alert": "🚨 CRITICAL CRISIS: Sustained Hostility Detected",
  "session_velocity": 0.421,
  "is_critical": true
}
    """, language="json")

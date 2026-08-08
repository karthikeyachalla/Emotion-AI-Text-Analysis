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

st.set_page_config(
    page_title="RoBERTa Emotion AI — Live Triage Studio",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling for modern dark enterprise aesthetics
st.markdown("""
<style>
    .reportview-container {
        background: #0f172a;
    }
    .main-header {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f8fafc;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 0.95rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }
    .tier-badge-1 {
        background: #ef4444; color: white; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem;
    }
    .tier-badge-2 {
        background: #f97316; color: white; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem;
    }
    .tier-badge-3 {
        background: #10b981; color: white; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem;
    }
    .tier-badge-4 {
        background: #64748b; color: white; padding: 4px 10px; border-radius: 6px; font-weight: 600; font-size: 0.8rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_engine():
    return EmotionInferenceEngine()

with st.spinner("⚡ Initializing RoBERTa Transformer Core..."):
    engine = load_engine()

# Initialize Session State for Live Chat
if "tracker" not in st.session_state:
    st.session_state.tracker = EmotionalTrajectoryTracker(session_id="live_session_01")
if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar Controls & Analytics
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=64)
    st.markdown("### ⚙️ Session Controls")
    
    speaker_role = st.radio(
        "Sending message as:",
        ["👤 Customer", "🎧 Support Agent"],
        horizontal=True
    )
    
    if st.button("🔄 Clear Chat / New Session", use_container_width=True):
        st.session_state.tracker = EmotionalTrajectoryTracker(session_id=f"session_{int(time.time())}")
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Live Session Telemetry")
    
    tracker = st.session_state.tracker
    num_turns = len(tracker.history)
    current_hostility = tracker.history[-1]["hostility_index"] if tracker.history else 0.0
    latest_velocity = tracker.history[-1]["instant_velocity"] if tracker.history else 0.0
    
    col1, col2 = st.columns(2)
    col1.metric("Turns Logged", num_turns)
    col2.metric("Hostility Index", f"{current_hostility:.2f}")
    st.metric("Escalation Velocity (dE/dt)", f"{latest_velocity:+.2f}")

    if tracker.history:
        status = tracker.history[-1]["escalation_alert"]
        if "CRITICAL" in status:
            st.error(f"🚨 {status}")
        elif "ESCALATING" in status:
            st.warning(f"⚠️ {status}")
        else:
            st.success(f"✅ {status}")

# Main Layout
st.markdown('<div class="main-header">🧠 RoBERTa Conversational Emotion AI & Live SLA Router</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Real-Time Multi-Turn Natural Language Processing Engine | Sub-15ms Latency | Enterprise Triage</div>', unsafe_allow_html=True)

# Top Split: Chat Stream on Left, Live Trajectory Graph on Right
chat_col, graph_col = st.columns([1.1, 0.9])

with graph_col:
    st.markdown("#### 📈 Real-Time Hostility Trajectory")
    if tracker.history:
        turns = [f"T{i+1}" for i in range(len(tracker.history))]
        hostility_scores = [h["hostility_index"] for h in tracker.history]
        df_chart = pd.DataFrame({"Turn": turns, "Hostility Score": hostility_scores}).set_index("Turn")
        st.line_chart(df_chart, height=240)
        
        # Latest breakdown
        last_turn = tracker.history[-1]
        st.markdown(f"**Latest Emotion:** `{last_turn['predicted_emotion']}` ({last_turn['confidence_percentage']})")
        st.markdown(f"**SLA Action:** `{last_turn['action']}`")
    else:
        st.info("💬 Start typing messages on the left to see live trajectory velocity and hostility plotted in real-time.")

with chat_col:
    st.markdown("#### 💬 Live Conversation Stream")
    
    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="👤" if msg["role"] == "user" else "🎧"):
            st.markdown(f"**{msg['text']}**")
            
            # Badge formatting
            tier = msg.get("tier", "")
            if "TIER 1" in tier:
                badge_html = f'<span class="tier-badge-1">{tier}</span>'
            elif "TIER 2" in tier:
                badge_html = f'<span class="tier-badge-2">{tier}</span>'
            elif "TIER 3" in tier:
                badge_html = f'<span class="tier-badge-3">{tier}</span>'
            else:
                badge_html = f'<span class="tier-badge-4">{tier}</span>'

            st.markdown(f"🧠 *{msg.get('emotion', '')} ({msg.get('conf', '')})* &nbsp;|&nbsp; {badge_html}", unsafe_allow_html=True)

# Chat Input Box
user_prompt = st.chat_input("Type a message to test real-time classification...")

if user_prompt:
    speaker_tag = "customer" if "Customer" in speaker_role else "agent"
    role_tag = "user" if speaker_tag == "customer" else "assistant"
    
    # Previous utterance for multi-turn context
    prev_text = tracker.history[-1]["text"] if tracker.history else None
    
    # Run Inference
    t0 = time.time()
    pred = engine.predict(raw_text=user_prompt, prev_text=prev_text)
    latency = (time.time() - t0) * 1000
    
    # Update Trajectory State Machine
    analytics = tracker.add_turn(
        speaker=speaker_tag,
        text=user_prompt,
        prediction_result=pred
    )
    
    # Append message to state
    st.session_state.messages.append({
        "role": role_tag,
        "text": user_prompt,
        "emotion": pred["predicted_emotion"],
        "conf": pred["confidence_percentage"],
        "tier": pred["routing_tier"],
        "action": pred["action"],
        "latency": f"{latency:.1f}ms"
    })
    
    st.rerun()

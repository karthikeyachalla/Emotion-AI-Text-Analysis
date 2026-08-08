import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import asyncio
from typing import Dict, Any, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from pydantic import BaseModel
from inference import EmotionInferenceEngine
from trajectory_tracker import EmotionalTrajectoryTracker

app = FastAPI(
    title="⚡ Live Event-Driven Emotion AI Stream & Webhook Router",
    description="Real-time async streaming engine for WhatsApp, Telegram, and Zendesk ticket pipelines.",
    version="2.0.0"
)

# Global active sessions and inference engine
engine = EmotionInferenceEngine()
sessions: Dict[str, EmotionalTrajectoryTracker] = {}
active_websockets: list[WebSocket] = []

class IncomingChatMessage(BaseModel):
    session_id: str
    speaker: str  # "customer" or "agent"
    text: str
    metadata: Optional[Dict[str, Any]] = None

@app.post("/webhook/message")
async def ingest_chat_webhook(msg: IncomingChatMessage):
    """
    Event-driven webhook endpoint for live chat ingestion.
    Processes message, calculates trajectory velocity, and triggers instant alerts.
    """
    session_id = msg.session_id
    if session_id not in sessions:
        sessions[session_id] = EmotionalTrajectoryTracker(session_id=session_id)

    tracker = sessions[session_id]
    
    # Retrieve previous turn for context if available
    prev_text = tracker.history[-1]["text"] if tracker.history else None

    # Run inference with multi-turn context
    pred = engine.predict(text=msg.text, prev_text=prev_text)

    # Compute trajectory analytics
    analytics = tracker.add_turn(
        speaker=msg.speaker,
        text=msg.text,
        prediction_result=pred
    )

    payload = {
        "turn": tracker.history[-1],
        "prediction": pred,
        "trajectory": analytics
    }

    # Broadcast to all connected live WebSocket monitors
    for ws in active_websockets:
        try:
            await ws.send_json(payload)
        except Exception:
            pass

    return {
        "status": "processed",
        "session_id": session_id,
        "emotion": pred["predicted_emotion"],
        "confidence": pred["confidence_percentage"],
        "routing_tier": pred["routing_tier"],
        "action": pred["action"],
        "trajectory_alert": analytics["escalation_alert"],
        "session_velocity": analytics["session_velocity"],
        "is_critical": analytics["is_critical_crisis"]
    }

@app.websocket("/ws/live-stream")
async def websocket_endpoint(websocket: WebSocket):
    """
    Live real-time WebSocket connection for zero-click dynamic monitoring.
    """
    await websocket.accept()
    active_websockets.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        active_websockets.remove(websocket)

@app.get("/sessions/{session_id}")
def get_session_history(session_id: str):
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    tracker = sessions[session_id]
    return {
        "session_id": session_id,
        "history": tracker.history,
        "analytics": tracker.compute_session_analytics()
    }

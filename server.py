import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import time
from typing import Dict, Any, Optional, List
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from inference import EmotionInferenceEngine
from trajectory_tracker import EmotionalTrajectoryTracker

app = FastAPI(
    title="RoBERTa Conversational Emotion AI & SLA Routing Service",
    description="Production-grade asynchronous NLP inference microservice for real-time customer dialogue triage.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Inference Engine and In-Memory Session Trackers
engine = EmotionInferenceEngine()
sessions: Dict[str, EmotionalTrajectoryTracker] = {}

# Performance telemetry counters
telemetry = {
    "total_requests": 0,
    "total_latency_ms": 0.0,
    "critical_escalations": 0
}

# --- Request / Response Schemas ---
class SingleInferenceRequest(BaseModel):
    text: str = Field(..., example="Are you serious?! This is the worst service I have ever seen!")
    prev_text: Optional[str] = Field(None, example="We cannot process refunds after 30 days.")

class SingleInferenceResponse(BaseModel):
    predicted_emotion: str
    confidence: float
    confidence_percentage: str
    routing_tier: str
    action: str
    scores: Dict[str, float]
    latency_ms: float

class StreamMessageRequest(BaseModel):
    session_id: str = Field(..., example="session_cust_9482")
    speaker: str = Field(..., example="customer")
    text: str = Field(..., example="I want a full refund right now or I am filing a dispute!")

class StreamMessageResponse(BaseModel):
    status: str
    session_id: str
    turn_idx: int
    predicted_emotion: str
    confidence_percentage: str
    routing_tier: str
    action: str
    hostility_index: float
    instant_velocity: float
    session_velocity: float
    escalation_alert: str
    is_critical_crisis: bool
    latency_ms: float

# --- Middleware for Telemetry ---
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    response.headers["X-Process-Time-Ms"] = f"{process_time:.2f}"
    return response

# --- Health & Telemetry Endpoints ---
@app.get("/healthz", tags=["Ops"])
def health_check():
    """Liveness probe for Kubernetes / Container orchestration."""
    return {"status": "healthy", "timestamp": time.time()}

@app.get("/readyz", tags=["Ops"])
def readiness_check():
    """Readiness probe verifying model is loaded in memory."""
    is_ready = engine.model is not None and engine.tokenizer is not None
    return {"status": "ready" if is_ready else "not_ready", "device": str(engine.model.device if hasattr(engine.model, 'device') else 'cpu')}

@app.get("/metrics", tags=["Ops"])
def get_telemetry_metrics():
    """Telemetry metrics endpoint for monitoring."""
    avg_latency = (
        round(telemetry["total_latency_ms"] / telemetry["total_requests"], 2)
        if telemetry["total_requests"] > 0 else 0.0
    )
    return {
        "total_requests_processed": telemetry["total_requests"],
        "average_inference_latency_ms": avg_latency,
        "critical_tier1_escalations": telemetry["critical_escalations"],
        "active_sessions_tracked": len(sessions)
    }

# --- Core Inference Endpoints ---
@app.post("/predict", response_model=SingleInferenceResponse, tags=["Inference"])
def predict_single(req: SingleInferenceRequest):
    """
    Synchronous / Asynchronous single-turn emotion prediction with context window.
    """
    t0 = time.time()
    result = engine.predict(raw_text=req.text, prev_text=req.prev_text)
    latency = (time.time() - t0) * 1000

    # Update Telemetry
    telemetry["total_requests"] += 1
    telemetry["total_latency_ms"] += latency
    if "TIER 1" in result["routing_tier"]:
        telemetry["critical_escalations"] += 1

    return {
        "predicted_emotion": result["predicted_emotion"],
        "confidence": result["confidence"],
        "confidence_percentage": result["confidence_percentage"],
        "routing_tier": result["routing_tier"],
        "action": result["action"],
        "scores": result["scores"],
        "latency_ms": round(latency, 2)
    }

@app.post("/stream/message", response_model=StreamMessageResponse, tags=["Streaming"])
def ingest_streaming_turn(msg: StreamMessageRequest):
    """
    Event-driven endpoint for live chat streaming (WhatsApp, Telegram, Zendesk).
    Updates multi-turn trajectory velocity and detects crisis triggers.
    """
    t0 = time.time()
    session_id = msg.session_id

    if session_id not in sessions:
        sessions[session_id] = EmotionalTrajectoryTracker(session_id=session_id)

    tracker = sessions[session_id]
    prev_text = tracker.history[-1]["text"] if tracker.history else None

    # Run inference with multi-turn context
    pred = engine.predict(raw_text=msg.text, prev_text=prev_text)

    # Compute trajectory analytics
    analytics = tracker.add_turn(
        speaker=msg.speaker,
        text=msg.text,
        prediction_result=pred
    )
    latency = (time.time() - t0) * 1000

    # Update Telemetry
    telemetry["total_requests"] += 1
    telemetry["total_latency_ms"] += latency
    if analytics["is_critical_crisis"]:
        telemetry["critical_escalations"] += 1

    return {
        "status": "success",
        "session_id": session_id,
        "turn_idx": len(tracker.history),
        "predicted_emotion": pred["predicted_emotion"],
        "confidence_percentage": pred["confidence_percentage"],
        "routing_tier": pred["routing_tier"],
        "action": pred["action"],
        "hostility_index": analytics["current_hostility_index"],
        "instant_velocity": analytics["instant_velocity"],
        "session_velocity": analytics["session_velocity"],
        "escalation_alert": analytics["escalation_alert"],
        "is_critical_crisis": analytics["is_critical_crisis"],
        "latency_ms": round(latency, 2)
    }

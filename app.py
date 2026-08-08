from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from inference import EmotionInferenceEngine

app = FastAPI(
    title="Production Emotion AI REST API",
    description="Utterance-level emotion recognition engine fine-tuned on DailyDialog dataset using RoBERTa.",
    version="1.0.0"
)

# Initialize Inference Engine
engine = EmotionInferenceEngine()

class PredictRequest(BaseModel):
    text: str
    prev_text: str = None

class PredictResponse(BaseModel):
    text: str
    predicted_emotion: str
    confidence: float
    confidence_percentage: str
    routing_tier: str
    action: str
    scores: dict

@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Emotion AI Engine API",
        "model": "RoBERTa (7-Class Ekman Scale)",
        "endpoints": ["/predict", "/docs"]
    }

@app.post("/predict", response_model=PredictResponse)
def predict_emotion(payload: PredictRequest):
    if not payload.text or not payload.text.strip():
        raise HTTPException(status_code=400, detail="Text field cannot be empty.")
    
    result = engine.predict(payload.text, prev_text=payload.prev_text)
    return result


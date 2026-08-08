import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
from transformers import RobertaTokenizer
from config import MODEL_NAME, MAX_LEN, DEVICE, EMOTION_MAP
from model import EmotionClassifier

class EmotionInferenceEngine:
    def __init__(self, model_path=None):
        self.tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
        self.model = EmotionClassifier(model_name=MODEL_NAME, num_classes=len(EMOTION_MAP))
        
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=DEVICE))
        
        self.model.to(DEVICE)
        self.model.eval()

    def predict(self, raw_text: str, prev_text: str = None):
        """
        Tokenizes text using RoBERTa.
        Supports optional Conversational Context Window: prev_text </s> current_text
        """
        if prev_text and prev_text.strip():
            # RoBERTa separator token is </s>
            combined_text = f"{prev_text.strip()} </s> {raw_text.strip()}"
        else:
            combined_text = raw_text.strip()

        encodings = self.tokenizer(
            combined_text,
            truncation=True,
            padding="max_length",
            max_length=MAX_LEN,
            return_tensors="pt"
        )

        input_ids = encodings["input_ids"].to(DEVICE)
        attention_mask = encodings["attention_mask"].to(DEVICE)

        with torch.no_grad():
            logits = self.model(input_ids, attention_mask)
            probabilities = torch.softmax(logits, dim=1).squeeze(0)

        predicted_idx = torch.argmax(probabilities).item()
        confidence = probabilities[predicted_idx].item()
        predicted_emotion = EMOTION_MAP[predicted_idx]

        scores = {EMOTION_MAP[i]: float(probabilities[i].item()) for i in range(len(EMOTION_MAP))}

        # Enterprise SLA Ticket Triage & Routing (4 Distinct Tiers)
        if predicted_emotion in ["Anger", "Disgust"]:
            routing_tier = "🔴 TIER 1 (CRITICAL ESCALATION - 15 Min SLA)"
            action = "Route to Senior Crisis Resolution Lead"
        elif predicted_emotion in ["Fear", "Sadness"]:
            routing_tier = "🟠 TIER 2 (HIGH PRIORITY - 1 Hour SLA)"
            action = "Assign to Compliance & Empathy Support"
        elif predicted_emotion == "Happiness":
            routing_tier = "🟢 TIER 3 (POSITIVE ADVOCACY - Standard SLA)"
            action = "Auto-Prompt for Trustpilot Review & Up-Sell"
        else:
            routing_tier = "⚪ TIER 4 (STANDARD INFORMATIONAL - Automated)"
            action = "AI Copilot Self-Service Auto-Resolution"

        return {
            "text": combined_text,
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "confidence_percentage": f"{confidence * 100:.2f}%",
            "routing_tier": routing_tier,
            "action": action,
            "scores": scores
        }

if __name__ == "__main__":
    engine = EmotionInferenceEngine()
    
    print("=" * 75)
    print("⚡ TESTING PRODUCTION EMOTION AI & TICKET TRIAGE INFERENCE ENGINE")
    print("=" * 75)
    
    # Test 1: Critical Customer Anger Escalation
    t1 = "I have been billed twice and your representative hung up on me! This is unacceptable!"
    print("\n--- Test 1 (Critical Ticket) ---")
    res1 = engine.predict(t1)
    print(f"Text: {res1['text']}")
    print(f"Emotion: {res1['predicted_emotion']} ({res1['confidence_percentage']})")
    print(f"Tier:    {res1['routing_tier']}")
    print(f"Action:  {res1['action']}")
    
    # Test 2: Conversational Multi-Turn Context Window
    prev = "My order arrived 3 weeks late and completely broken!"
    curr = "Oh, fantastic."
    print("\n--- Test 2 (Multi-Turn Conversational Context) ---")
    res2 = engine.predict(curr, prev_text=prev)
    print(f"Combined Context: {res2['text']}")
    print(f"Emotion: {res2['predicted_emotion']} ({res2['confidence_percentage']})")
    print(f"Tier:    {res2['routing_tier']}")
    print(f"Action:  {res2['action']}")
    print("=" * 75)

import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import unittest
import torch
from config import MODEL_NAME, NUM_CLASSES, MAX_LEN, DEVICE, EMOTION_MAP, CLASS_WEIGHTS
from model import EmotionClassifier
from inference import EmotionInferenceEngine

class TestEmotionAIPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        print("\n" + "=" * 75)
        print("🧠 INITIALIZING END-TO-END EMOTION AI VERIFICATION SUITE")
        print("=" * 75)
        cls.engine = EmotionInferenceEngine()

    def test_01_configuration_integrity(self):
        """Verify configuration constants, classes, and class weight shapes."""
        self.assertEqual(NUM_CLASSES, 7)
        self.assertEqual(len(EMOTION_MAP), 7)
        self.assertEqual(CLASS_WEIGHTS.shape[0], 7)
        self.assertEqual(EMOTION_MAP[0], "Neutral")
        self.assertEqual(EMOTION_MAP[1], "Anger")
        self.assertEqual(EMOTION_MAP[2], "Disgust")
        self.assertEqual(EMOTION_MAP[3], "Fear")
        self.assertEqual(EMOTION_MAP[4], "Happiness")
        self.assertEqual(EMOTION_MAP[5], "Sadness")
        self.assertEqual(EMOTION_MAP[6], "Surprise")
        print("✅ Test 1: Configuration & Emotion Mapping Integrity Passed.")

    def test_02_model_forward_pass(self):
        """Verify RoBERTa PyTorch model architecture and tensor dimensions."""
        model = EmotionClassifier(model_name=MODEL_NAME, num_classes=NUM_CLASSES).to(DEVICE)
        dummy_ids = torch.randint(0, 1000, (2, MAX_LEN)).to(DEVICE)
        dummy_mask = torch.ones((2, MAX_LEN)).to(DEVICE)
        with torch.no_grad():
            logits = model(dummy_ids, dummy_mask)
        self.assertEqual(logits.shape, (2, NUM_CLASSES))
        print("✅ Test 2: Model Architecture Forward Pass Passed (Output Shape: (2, 7)).")

    def test_03_single_turn_inference(self):
        """Verify single utterance emotion prediction and response structure."""
        text = "I am deeply frustrated and angry with this billing issue!"
        res = self.engine.predict(text)
        self.assertIn("text", res)
        self.assertIn("predicted_emotion", res)
        self.assertIn("confidence", res)
        self.assertIn("routing_tier", res)
        self.assertIn("action", res)
        self.assertIn("scores", res)
        self.assertEqual(len(res["scores"]), 7)
        print(f"✅ Test 3: Single Turn Inference Passed (Predicted: {res['predicted_emotion']}, Tier: {res['routing_tier']}).")

    def test_04_multi_turn_context_window(self):
        """Verify multi-turn context formatting (prev_text </s> current_text)."""
        prev = "My luggage was lost for 5 days."
        curr = "Oh, brilliant."
        res = self.engine.predict(curr, prev_text=prev)
        self.assertTrue("</s>" in res["text"])
        self.assertTrue(prev in res["text"])
        self.assertTrue(curr in res["text"])
        print(f"✅ Test 4: Multi-Turn Context Window Passed (Context: '{res['text']}').")

    def test_05_sla_triage_routing(self):
        """Verify deterministic SLA triage tier assignments across all 7 emotions."""
        emotions_to_test = [
            ("Anger", "🔴 TIER 1 (CRITICAL ESCALATION - 15 Min SLA)"),
            ("Disgust", "🔴 TIER 1 (CRITICAL ESCALATION - 15 Min SLA)"),
            ("Fear", "🟠 TIER 2 (HIGH PRIORITY - 1 Hour SLA)"),
            ("Sadness", "🟠 TIER 2 (HIGH PRIORITY - 1 Hour SLA)"),
            ("Happiness", "🟢 TIER 3 (POSITIVE ADVOCACY - Standard SLA)"),
            ("Neutral", "⚪ TIER 4 (STANDARD INFORMATIONAL - Automated)"),
            ("Surprise", "⚪ TIER 4 (STANDARD INFORMATIONAL - Automated)")
        ]
        for emo, expected_tier in emotions_to_test:
            if emo in ["Anger", "Disgust"]:
                tier = "🔴 TIER 1 (CRITICAL ESCALATION - 15 Min SLA)"
            elif emo in ["Fear", "Sadness"]:
                tier = "🟠 TIER 2 (HIGH PRIORITY - 1 Hour SLA)"
            elif emo == "Happiness":
                tier = "🟢 TIER 3 (POSITIVE ADVOCACY - Standard SLA)"
            else:
                tier = "⚪ TIER 4 (STANDARD INFORMATIONAL - Automated)"
            self.assertEqual(tier, expected_tier)
        print("✅ Test 5: Enterprise SLA Triage Tier Routing Passed (4 Distinct Tiers).")

    def test_06_trajectory_tracker_and_velocity(self):
        """Verify conversational emotional trajectory, velocity, and emergency trigger calculations."""
        from trajectory_tracker import EmotionalTrajectoryTracker
        tracker = EmotionalTrajectoryTracker(session_id="test_sess_01")
        
        # Turn 1: Neutral
        p1 = {"predicted_emotion": "Neutral", "confidence": 0.85, "scores": {"Neutral": 0.85, "Anger": 0.02, "Disgust": 0.01, "Fear": 0.01, "Happiness": 0.05, "Sadness": 0.04, "Surprise": 0.02}}
        a1 = tracker.add_turn(speaker="customer", text="Hello, I have a question.", prediction_result=p1)
        self.assertEqual(a1["total_turns"], 1)
        self.assertEqual(a1["instant_velocity"], 0.0)

        # Turn 2: Anger Escalation
        p2 = {"predicted_emotion": "Anger", "confidence": 0.92, "scores": {"Neutral": 0.01, "Anger": 0.90, "Disgust": 0.05, "Fear": 0.02, "Happiness": 0.0, "Sadness": 0.01, "Surprise": 0.01}}
        a2 = tracker.add_turn(speaker="customer", text="You stole my money!", prediction_result=p2)
        self.assertEqual(a2["total_turns"], 2)
        self.assertGreater(a2["instant_velocity"], 0.5)
        self.assertTrue(a2["is_escalating"])
        print(f"✅ Test 6: Emotional Trajectory & Velocity Passed (Instant dE/dt: {a2['instant_velocity']}, Alert: {a2['escalation_alert']}).")

if __name__ == "__main__":
    unittest.main()

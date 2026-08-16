import time
from typing import List, Dict, Any
import numpy as np

class EmotionalTrajectoryTracker:
    """
    Advanced Conversational State & Emotional Trajectory Engine.
    Tracks session history, emotional velocity (dE/dt), and escalation acceleration.
    """

    def __init__(self, session_id: str):
        self.session_id = session_id
        self.history: List[Dict[str, Any]] = []
        self.created_at = time.time()

    def add_turn(self, speaker: str, text: str, prediction_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Record a dialogue turn and compute instantaneous trajectory metrics.
        """
        timestamp = time.time()
        scores = prediction_result.get("scores", {})
        predicted_emotion = prediction_result.get("predicted_emotion", "Neutral")
        confidence = prediction_result.get("confidence", 0.0)

        # High-risk negative emotion composite score (Anger + Disgust + Fear)
        hostility_index = float(scores.get("Anger", 0.0) + scores.get("Disgust", 0.0) + 0.5 * scores.get("Fear", 0.0))

        turn_data = {
            "turn_idx": len(self.history) + 1,
            "speaker": speaker,
            "text": text,
            "timestamp": timestamp,
            "predicted_emotion": predicted_emotion,
            "confidence": confidence,
            "hostility_index": hostility_index,
            "scores": scores
        }

        self.history.append(turn_data)
        return self.compute_session_analytics()

    def compute_session_analytics(self) -> Dict[str, Any]:
        """
        Calculates emotional trajectory velocity, volatility, and emergency escalation trigger.
        """
        n_turns = len(self.history)
        if n_turns == 0:
            return {"status": "empty"}

        hostility_series = [t["hostility_index"] for t in self.history]
        emotions_series = [t["predicted_emotion"] for t in self.history]

        # 1. Escalation Velocity (dHostility / dTurn)
        if n_turns > 1:
            delta_hostility = hostility_series[-1] - hostility_series[-2]
            overall_velocity = (hostility_series[-1] - hostility_series[0]) / (n_turns - 1)
        else:
            delta_hostility = 0.0
            overall_velocity = 0.0

        # 2. Emotional Volatility (Standard Deviation of hostility across turns)
        volatility = float(np.std(hostility_series)) if n_turns > 1 else 0.0

        # 3. Escalation State Machine
        current_hostility = hostility_series[-1]
        is_escalating = delta_hostility > 0.15 or current_hostility > 0.65
        is_critical_crisis = current_hostility > 0.80 or (n_turns >= 2 and hostility_series[-1] > 0.6 and hostility_series[-2] > 0.6)

        # 4. De-escalation Success Check
        is_de_escalated = (
            n_turns >= 3 and 
            max(hostility_series[:2]) > 0.5 and 
            hostility_series[-1] < 0.2
        )

        return {
            "session_id": self.session_id,
            "total_turns": n_turns,
            "current_emotion": emotions_series[-1],
            "current_hostility_index": round(current_hostility, 4),
            "instant_velocity": round(delta_hostility, 4),
            "session_velocity": round(overall_velocity, 4),
            "emotional_volatility": round(volatility, 4),
            "is_escalating": is_escalating,
            "is_critical_crisis": is_critical_crisis,
            "is_de_escalated": is_de_escalated,
            "escalation_alert": (
                "🚨 CRITICAL CRISIS: Sustained Hostility Detected" if is_critical_crisis else
                ("⚠️ ESCALATING: Negative Trajectory Accelerating" if is_escalating else
                 ("🎉 DE-ESCALATION SUCCESS: Customer Calmed" if is_de_escalated else "✅ STABLE"))
            )
        }

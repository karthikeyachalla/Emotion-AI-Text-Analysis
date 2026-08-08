import os
import time
import requests
from inference import EmotionInferenceEngine
from trajectory_tracker import EmotionalTrajectoryTracker

# Initialize RoBERTa Engine and Session Manager
engine = EmotionInferenceEngine()
user_sessions = {}

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "YOUR_BOT_TOKEN_HERE")
API_URL = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"

def handle_message(chat_id, user_text, user_name):
    """
    Processes an incoming Telegram message through the RoBERTa Emotion & Trajectory Engine.
    """
    if chat_id not in user_sessions:
        user_sessions[chat_id] = EmotionalTrajectoryTracker(session_id=str(chat_id))

    tracker = user_sessions[chat_id]
    prev_text = tracker.history[-1]["text"] if tracker.history else None

    # Run transformer inference
    t0 = time.time()
    result = engine.predict(raw_text=user_text, prev_text=prev_text)
    latency = (time.time() - t0) * 1000

    # Compute trajectory velocity
    analytics = tracker.add_turn(
        speaker="customer",
        text=user_text,
        prediction_result=result
    )

    # Format reply for Telegram
    reply = (
        f"🧠 *RoBERTa Emotion Analysis*\n"
        f"• *Predicted Emotion:* {result['predicted_emotion']} ({result['confidence_percentage']})\n"
        f"• *Routing Tier:* {result['routing_tier']}\n"
        f"• *Action:* {result['action']}\n"
        f"• *Hostility Score:* {analytics['current_hostility_index']:.2f}\n"
        f"• *Escalation Velocity (dE/dt):* {analytics['instant_velocity']:+.2f}\n"
        f"• *Status:* {analytics['escalation_alert']}\n"
        f"⚡ *Inference Latency:* {latency:.1f}ms"
    )

    if analytics["is_critical_crisis"]:
        reply += "\n\n🚨 *[CRITICAL CRISIS ALERT]:* Ticket automatically escalated to Senior Crisis Lead!"

    send_telegram_message(chat_id, reply)

def send_telegram_message(chat_id, text):
    try:
        url = f"{API_URL}/sendMessage"
        payload = {"chat_id": chat_id, "text": text, "parse_mode": "Markdown"}
        requests.post(url, json=payload, timeout=5)
    except Exception as e:
        print(f"Error sending message: {e}")

def run_bot():
    print("=" * 70)
    print("🤖 TELEGRAM EMOTION AI BOT LISTENER")
    print("=" * 70)
    print(f"Bot Token Configured: {TELEGRAM_BOT_TOKEN[:8]}... (Set via TELEGRAM_BOT_TOKEN env var)")
    print("Polling for live incoming messages...")
    
    last_update_id = 0
    while True:
        try:
            url = f"{API_URL}/getUpdates?offset={last_update_id + 1}&timeout=30"
            resp = requests.get(url, timeout=35).json()
            
            if "result" in resp:
                for item in resp["result"]:
                    last_update_id = item["update_id"]
                    if "message" in item and "text" in item["message"]:
                        chat_id = item["message"]["chat"]["id"]
                        user_text = item["message"]["text"]
                        user_name = item["message"]["from"].get("first_name", "User")
                        
                        print(f"📥 Received from [{user_name}]: \"{user_text}\"")
                        handle_message(chat_id, user_text, user_name)
        except Exception as e:
            time.sleep(2)

if __name__ == "__main__":
    if TELEGRAM_BOT_TOKEN == "YOUR_BOT_TOKEN_HERE":
        print("💡 To connect a real Telegram Bot:")
        print("1. Message @BotFather on Telegram to get a free BOT_TOKEN.")
        print("2. Run: export TELEGRAM_BOT_TOKEN='your_token_here'")
        print("3. Run: python telegram_bot.py")
    else:
        run_bot()

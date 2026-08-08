import os
import time
import requests
from inference import EmotionInferenceEngine
from trajectory_tracker import EmotionalTrajectoryTracker

engine = EmotionInferenceEngine()
user_sessions = {}

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "")
ALERT_ADMIN_CHAT_ID = os.environ.get("ALERT_ADMIN_CHAT_ID", "")
API_URL = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}"


def send_message(chat_id, text, parse_mode="Markdown"):
    try:
        requests.post(
            f"{API_URL}/sendMessage",
            json={"chat_id": chat_id, "text": text, "parse_mode": parse_mode},
            timeout=5
        )
    except Exception as e:
        print(f"  [send error] {e}")


def send_alert_to_admin(user_name, user_text, result, analytics, chat_id):
    """Sends a crisis alert to the designated admin chat."""
    if not ALERT_ADMIN_CHAT_ID:
        return
    alert_text = (
        f"🚨 *CRISIS ALERT — ACTION REQUIRED*\n"
        f"─────────────────────────────\n"
        f"*Customer:* {user_name} (ID: `{chat_id}`)\n"
        f"*Message:* _{user_text}_\n"
        f"*Emotion:* {result['predicted_emotion']} ({result['confidence_percentage']})\n"
        f"*Routing:* {result['routing_tier']}\n"
        f"*Hostility Index:* {analytics['current_hostility_index']:.2f}\n"
        f"*Velocity (dE/dt):* {analytics['instant_velocity']:+.2f}\n"
        f"─────────────────────────────\n"
        f"⚡ *SLA: Respond within 15 minutes.*"
    )
    send_message(ALERT_ADMIN_CHAT_ID, alert_text)
    print(f"  [ALERT] Crisis alert dispatched to admin {ALERT_ADMIN_CHAT_ID}")


def handle_message(chat_id, user_text, user_name):
    # Track session per user
    if chat_id not in user_sessions:
        user_sessions[chat_id] = EmotionalTrajectoryTracker(session_id=str(chat_id))

    tracker = user_sessions[chat_id]

    # Run inference directly on current utterance for maximum accuracy
    t0 = time.time()
    result = engine.predict(raw_text=user_text)
    latency = (time.time() - t0) * 1000

    # Update trajectory state machine
    analytics = tracker.add_turn(speaker="customer", text=user_text, prediction_result=result)

    emotion = result["predicted_emotion"]
    conf    = result["confidence_percentage"]
    tier    = result["routing_tier"]
    hostility = analytics["current_hostility_index"]
    velocity  = analytics["instant_velocity"]
    status    = analytics["escalation_alert"]
    is_crisis = analytics["is_critical_crisis"]
    is_de_escalated = analytics["is_de_escalated"]

    # ── Contextual Customer Service Reply ────────────────────────────
    if is_crisis or "TIER 1" in tier:
        reply = (
            f"⚠️ *Priority Support Notice*\n\n"
            f"We understand your frustration and take your issue very seriously. "
            f"A senior support specialist has been assigned to your ticket with **urgent 15-minute priority**.\n\n"
            f"─────────────────────────────\n"
            f"_🧠 Emotion AI: {emotion} ({conf}) | {tier}_"
        )
    elif "TIER 2" in tier:
        reply = (
            f"We notice you may be experiencing a concern or difficulty. "
            f"Your request has been routed to our compliance and support team for priority assistance (1-Hour SLA).\n\n"
            f"─────────────────────────────\n"
            f"_🧠 Emotion AI: {emotion} ({conf}) | {tier}_"
        )
    elif "TIER 3" in tier:
        reply = (
            f"😊 Thank you so much for the positive feedback, {user_name}!\n\n"
            f"We're thrilled you had a great experience. "
            f"Would you like to leave us a quick review?\n\n"
            f"─────────────────────────────\n"
            f"_🧠 Emotion AI: {emotion} ({conf}) | {tier}_"
        )
    elif is_de_escalated:
        reply = (
            f"Thank you! We're glad we could help resolve this for you. "
            f"Please let us know if there's anything else you need assistance with.\n\n"
            f"─────────────────────────────\n"
            f"_🧠 Emotion AI: {emotion} ({conf}) | ⚪ Tier 4 Standard_"
        )
    else:
        reply = (
            f"Thank you for contacting us.\n\n"
            f"How can we assist you today? Please share your question or order details and we'll gladly help.\n\n"
            f"─────────────────────────────\n"
            f"_🧠 Emotion AI: {emotion} ({conf}) | ⚪ Tier 4 Standard_"
        )

    send_message(chat_id, reply)

    # ── Console Telemetry Log ─────────────────────────────────────────
    print(f"  [{user_name}] \"{user_text[:50]}\"")
    print(f"  → {emotion} ({conf}) | {tier} ({latency:.1f}ms)")
    print(f"  → Hostility: {hostility:.2f} | dE/dt: {velocity:+.2f} | {status}")
    print("-" * 60)

    # ── Dispatches internal alert only when in Crisis or Tier 1 ──────
    if is_crisis or "TIER 1" in tier:
        send_alert_to_admin(user_name, user_text, result, analytics, chat_id)


def run_bot():
    print("=" * 60)
    print("🤖  TELEGRAM EMOTION AI BOT — LIVE (ACCURATE INFERENCE ENGINE)")
    print("=" * 60)
    print(f"Bot Token : {TELEGRAM_BOT_TOKEN[:10]}...")
    print(f"Admin alerts: {'ENABLED → chat ' + ALERT_ADMIN_CHAT_ID if ALERT_ADMIN_CHAT_ID else 'DISABLED'}")
    print("Listening for incoming messages...\n")

    last_update_id = 0
    while True:
        try:
            resp = requests.get(
                f"{API_URL}/getUpdates?offset={last_update_id + 1}&timeout=30",
                timeout=35
            ).json()

            for item in resp.get("result", []):
                last_update_id = item["update_id"]
                msg = item.get("message", {})
                if "text" in msg:
                    chat_id   = msg["chat"]["id"]
                    user_text = msg["text"]
                    user_name = msg["from"].get("first_name", "User")
                    handle_message(chat_id, user_text, user_name)

        except requests.exceptions.Timeout:
            continue
        except Exception as e:
            print(f"  [error] {e}")
            time.sleep(2)


if __name__ == "__main__":
    if not TELEGRAM_BOT_TOKEN:
        print("ERROR: Set TELEGRAM_BOT_TOKEN environment variable first.")
    else:
        run_bot()

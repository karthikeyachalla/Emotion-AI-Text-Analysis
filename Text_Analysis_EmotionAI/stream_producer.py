import time
import requests
import json
import sys

BASE_URL = "http://localhost:8000"

SCENARIOS = {
    "1": {
        "name": "🚨 Escalating Crisis (Billing Dispute & Chargeback Threat)",
        "session_id": "live_chat_crisis_882",
        "turns": [
            ("customer", "Hi, I noticed a strange charge of $299 on my account today."),
            ("agent", "Please check your recent subscription renewals."),
            ("customer", "I did NOT authorize this! Your support is totally unhelpful and ignoring me!"),
            ("customer", "I am contacting my bank to file a fraud dispute and reporting this company right now!")
        ]
    },
    "2": {
        "name": "🎉 Successful De-Escalation (Flight Disruption Resolved)",
        "session_id": "live_chat_deescalate_104",
        "turns": [
            ("customer", "My flight was cancelled at the last minute! This is completely unacceptable!"),
            ("agent", "I sincerely apologize for the delay. I have already rebooked you on the next priority flight and issued a hotel voucher."),
            ("customer", "Thank you so much for fixing it quickly! I really appreciate your help.")
        ]
    }
}

def print_banner():
    print("=" * 80)
    print("⚡ REAL-TIME CONVERSATIONAL EMOTION AI — STREAMING CLI INGESTION")
    print("=" * 80)
    print(f"Target API Endpoint: {BASE_URL}/stream/message")
    print("Simulating real-time WebSocket / Webhook message event stream...")
    print("=" * 80)

def run_simulation(scenario_key="1"):
    scenario = SCENARIOS.get(scenario_key, SCENARIOS["1"])
    print(f"\n▶️ Starting Session: [{scenario['session_id']}] — {scenario['name']}\n")

    for idx, (speaker, utterance) in enumerate(scenario["turns"], 1):
        print(f"⏱️ [{time.strftime('%H:%M:%S')}] Ingesting Turn {idx}/{len(scenario['turns'])} from [{speaker.upper()}]...")
        
        payload = {
            "session_id": scenario["session_id"],
            "speaker": speaker,
            "text": utterance
        }

        try:
            t0 = time.time()
            resp = requests.post(f"{BASE_URL}/stream/message", json=payload, timeout=5)
            elapsed_ms = (time.time() - t0) * 1000

            if resp.status_code == 200:
                data = resp.json()
                print(f"   💬 Text: \"{utterance}\"")
                print(f"   🧠 Emotion: \033[1;36m{data['predicted_emotion']}\033[0m ({data['confidence_percentage']}) | Latency: \033[1;32m{data['latency_ms']}ms\033[0m")
                print(f"   🎯 Routing Tier: {data['routing_tier']}")
                print(f"   📈 Hostility Index: {data['hostility_index']:.3f} | Instant Velocity (dE/dt): {data['instant_velocity']:.3f}")
                print(f"   🔔 Trigger Status: \033[1;33m{data['escalation_alert']}\033[0m")
                if data["is_critical_crisis"]:
                    print(f"   🚨 \033[1;31m[CRITICAL ALERT]: Outbound PagerDuty Webhook Fired! (15-Min SLA)\033[0m")
            else:
                print(f"   ❌ Error {resp.status_code}: {resp.text}")

        except Exception as e:
            print(f"   ❌ Connection Error: Is the API running at {BASE_URL}? ({e})")
            return

        print("-" * 80)
        time.sleep(1.2)

    # Fetch final session telemetry
    try:
        metrics = requests.get(f"{BASE_URL}/metrics", timeout=5).json()
        print("\n📊 TELEMETRY REPORT:")
        print(f"   • Total Requests Processed: {metrics['total_requests_processed']}")
        print(f"   • Average Latency: {metrics['average_inference_latency_ms']} ms")
        print(f"   • Critical Tier-1 Escalations: {metrics['critical_tier1_escalations']}")
        print("=" * 80)
    except Exception:
        pass

if __name__ == "__main__":
    print_banner()
    choice = sys.argv[1] if len(sys.argv) > 1 else "1"
    run_simulation(choice)

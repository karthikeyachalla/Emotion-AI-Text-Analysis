# RoBERTa Conversational Emotion AI & SLA Routing Engine

**Domain:** Applied NLP · Production MLOps  
**Model:** Fine-Tuned DistilRoBERTa (Hugging Face `j-hartmann/emotion-english-distilroberta-base`)  
**Training Platform:** Kaggle GPU (T4, FP16 Mixed Precision)  
**Author:** Karthikeya Challa | B.Tech Data Science & AI, Woxsen University

---

## What This Project Does

Most sentiment analysis tools give a binary **Positive / Negative** score — useless for enterprise customer support where you need to know *how urgent* a customer is and *what action* to take in real time.

This system classifies every incoming chat message into one of **7 psychological emotion categories** (Anger, Disgust, Fear, Happiness, Sadness, Surprise, Neutral) and automatically assigns it to one of **4 enterprise SLA tiers** for routing.

Beyond single-message classification, it tracks **Escalation Velocity (ΔE/Δt)** across multi-turn conversations — detecting when a customer is getting progressively angrier and firing an automated alert before the situation becomes unrecoverable.

---

## Architecture

```
Incoming Message (WhatsApp / Telegram / Zendesk)
        │
        ▼
Context Window: <s> prev_turn </s> current_turn
        │
        ▼
RoBERTa Transformer Encoder → Softmax (7 classes)
        │
        ▼
Trajectory Tracker: H(t) = P(Anger) + P(Disgust) + 0.5·P(Fear)
Velocity:  v(t) = H(t) - H(t-1)
        │
        ▼
SLA Router:
  🔴 TIER 1 — Anger / Disgust        → Senior Crisis Lead (15 min SLA)
  🟠 TIER 2 — Fear / Sadness         → Compliance & Empathy Support (1 hr)
  🟢 TIER 3 — Happiness              → Advocacy / CSAT prompt
  ⚪ TIER 4 — Neutral / Surprise     → Automated bot workflow
```

---

## Evaluation Results

Evaluated on 200 representative utterances across all 7 emotion classes.

| Metric | Score |
|---|---|
| **Overall Accuracy** | **92.5%** |
| **Macro F1-Score** | **93.01%** |
| **Weighted F1-Score** | **92.34%** |
| Avg Inference Latency | 29.66 ms |
| P95 Latency | 40.64 ms |

Full evaluation artefacts (confusion matrix, per-class F1 chart, classification report) are in [`evaluation/`](evaluation/).

---

## Repository Structure

```
Emotion AI — Text Analysis/
│
├── inference.py              # Core inference engine (RoBERTa + SLA routing)
├── trajectory_tracker.py     # Multi-turn velocity & escalation detection
├── server.py                 # Production FastAPI microservice
├── telegram_bot.py           # Live Telegram webhook listener
├── stream_producer.py        # CLI streaming ingestion demo
├── evaluate.py               # Evaluation pipeline → saves artefacts
├── test_pipeline.py          # 6-step automated unit tests (all passing)
│
├── evaluation/               # ← Generated evaluation artefacts
│   ├── confusion_matrix.png
│   ├── per_class_f1.png
│   ├── classification_report.txt
│   └── metrics_summary.json
│
├── config.py                 # Model config, device, class weights
├── model.py                  # Custom PyTorch classification head
├── train.py                  # Fine-tuning pipeline (run on Google Colab GPU)
├── colab_training_pipeline.ipynb  # Colab training notebook
│
├── Dockerfile                # Multi-stage production container
├── docker-compose.yml        # Single-command deployment
├── .github/workflows/ci.yml  # GitHub Actions CI (auto-runs tests on push)
│
├── RESEARCH_DEFENSE_REPORT.md  # Mathematical formulations & mentor Q&A
└── ABOUT_PROJECT.md            # Full project documentation
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the production API
```bash
python -m uvicorn server:app --port 8000
```
API docs available at: `http://localhost:8000/docs`

### 3. Run the streaming CLI demo (in a second terminal)
```bash
python stream_producer.py 1
```

### 4. Run automated tests
```bash
PYTHONPATH="." python test_pipeline.py
```

### 5. Run evaluation and generate reports
```bash
PYTHONPATH="." python evaluate.py
```

### 6. Connect a real Telegram bot
```bash
export TELEGRAM_BOT_TOKEN="your_token_from_botfather"
python telegram_bot.py
```

### 7. Docker deployment
```bash
docker compose up --build
```

---

## Why Not Just Use GPT-4?

| Criterion | GPT-4 API | This System |
|---|---|---|
| Latency per message | ~1,500 ms | **~30 ms** |
| Cost at 10M messages/month | ~$30,000 | **~$15** |
| Data Privacy | Data leaves your servers | **100% on-premise** |
| Output | Unstructured text | **Calibrated probability vector** |

---

## Tech Stack

`PyTorch` · `Hugging Face Transformers` · `FastAPI` · `scikit-learn` · `Docker` · `GitHub Actions`

---

*6/6 automated tests passing · CI/CD active · Docker ready*

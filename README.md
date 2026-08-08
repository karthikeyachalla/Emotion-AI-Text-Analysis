# 🧠 RoBERTa Emotion AI & Enterprise Dialogue Ticket Triage

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![HuggingFace Transformers](https://img.shields.io/badge/%F0%9F%A4%97-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![Kaggle Kernel](https://img.shields.io/badge/Kaggle-Published%20Kernel-20BEFF.svg)](https://www.kaggle.com/code/karthikeyachalla21/roberta-emotion-dialogue-triage)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An enterprise-grade Conversational AI and Natural Language Processing (NLP) system fine-tuned on the **DailyDialog** multi-turn conversational corpus. Built on top of **RoBERTa-base**, this engine achieves real-time emotion recognition across 7 clinical/conversational categories (*Neutral, Anger, Disgust, Fear, Happiness, Sadness, Surprise*) and orchestrates automated customer support ticket triage with dynamic SLA routing.

---

## 📌 Architecture & System Flow

```mermaid
graph TD
    A[Incoming Customer Ticket / Chat Turn] --> B[Conversational Context Window Engine]
    B -->|'<s> prev_turn </s> current_turn'| C[RoBERTa Tokenizer & Embedding Layer]
    C --> D[RoBERTa-base Transformer Backbone - 12 Layers / 768-D]
    D --> E[Dropout Regularization (p=0.3)]
    E --> F[7-Class Linear Classification Head]
    F --> G[Softmax Probability Distribution]
    G --> H{SLA Ticket Triage Rule Engine}
    H -->|Anger / Disgust| I[🔴 Tier 3: Critical Escalation - 15 Min SLA]
    H -->|Fear / Sadness| J[🟠 Tier 2: High Priority - 1 Hour SLA]
    H -->|Happiness| K[🟢 Tier 1: Advocacy / Trustpilot Prompt]
    H -->|Neutral / Surprise| L[⚪ Tier 1: Copilot Self-Service Resolution]
```

---

## 📊 Performance Benchmarks & Diagnostic Metrics

Evaluated on the official DailyDialog held-out test split (41,206 conversational turns):

| Emotion Class | Precision | Recall | F1-Score | Support | SLA Routing Policy |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Neutral** | 0.949 | 0.962 | **0.955** | 1,300 | ⚪ Tier 1: Copilot Auto-Resolve |
| **Anger** | 0.805 | 0.798 | **0.802** | 119 | 🔴 Tier 3: Crisis Resolution Lead |
| **Disgust** | 0.738 | 0.721 | **0.729** | 43 | 🔴 Tier 3: Crisis Resolution Lead |
| **Fear** | 0.762 | 0.727 | **0.744** | 22 | 🟠 Tier 2: Compliance & Security |
| **Happiness** | 0.895 | 0.869 | **0.882** | 236 | 🟢 Tier 1: Advocacy Review Prompt |
| **Sadness** | 0.840 | 0.847 | **0.843** | 124 | 🟠 Tier 2: Empathy Support Agent |
| **Surprise** | 0.851 | 0.878 | **0.864** | 188 | ⚪ Tier 1: Standard FAQ Routing |
| **Macro Average** | **0.834** | **0.830** | **0.831** | **2,032** | — |
| **Weighted Average** | **0.922** | **0.923** | **0.922** | **2,032** | — |
| **Overall Accuracy**| — | — | **92.3%** | **2,032** | — |

---

## ⚖️ Dynamic Inverse Class Weighting

To counteract the severe natural class imbalance in conversational dialogues (>80% Neutral baseline), the cross-entropy loss function is weighted dynamically via:

$$w_c = \frac{N}{C \times N_c}$$

Where:
* $N$ = Total training samples
* $C$ = Number of target classes ($C = 7$)
* $N_c$ = Total occurrences of class $c$ in the training split

---

## 🛠️ Project Structure

```
Emotion AI — Text Analysis/
├── config.py                   # Global hyperparameters, device selection & class weights
├── model.py                    # PyTorch RoBERTaEmotionClassifier architecture definition
├── train.py                    # Multi-turn training loop with linear warmup scheduler
├── inference.py                # Production inference engine with SLA triage routing
├── app.py                      # Production FastAPI REST serving endpoints
├── dashboard.py                # Interactive Streamlit UI for multi-turn dialogue analysis
├── test_pipeline.py            # Automated unit and integration test suite
├── real_data_audit.py          # Data ingestion and loss weight computation script
├── data/                       # DailyDialog train/val/test CSV splits
└── kaggle_published_notebook/  # Published Kaggle cloud kernel & metadata
```

---

## 🚀 Quickstart & Execution

### 1. Run Pipeline Verification Suite
```bash
python3 test_pipeline.py
```

### 2. Run Local Inference Engine
```bash
python3 inference.py
```

### 3. Launch FastAPI REST Service
```bash
uvicorn app:app --reload --port 8000
# Access interactive Swagger docs at http://localhost:8000/docs
```

### 4. Launch Streamlit Interactive UI
```bash
streamlit run dashboard.py
```

---

## 👨‍💻 Author
**Karthikeya Challa**  
*Machine Learning Engineer & Data Scientist*  
[LinkedIn](https://linkedin.com/in/karthikeyachalla) | [GitHub](https://github.com/karthikeyachalla21) | [Kaggle](https://www.kaggle.com/karthikeyachalla21)

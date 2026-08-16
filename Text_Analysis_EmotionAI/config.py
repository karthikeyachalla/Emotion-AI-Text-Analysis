import os
os.environ["TRANSFORMERS_NO_TF"] = "1"
os.environ["USE_TF"] = "0"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch

# General Project Configuration — Upgraded to RoBERTa Architecture
MODEL_NAME = "roberta-base"
NUM_CLASSES = 7
MAX_LEN = 128
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Emotion Mapping (DailyDialog Ekman Standard)
EMOTION_MAP = {
    0: "Neutral",
    1: "Anger",
    2: "Disgust",
    3: "Fear",
    4: "Happiness",
    5: "Sadness",
    6: "Surprise"
}

# Calculated Inverse-Frequency Class Weights for DailyDialog Imbalance
# Balances minority classes (Disgust, Fear, Anger) against Neutral
CLASS_WEIGHTS = torch.tensor(
    [0.18, 15.78, 52.03, 88.98, 0.94, 13.39, 7.97], dtype=torch.float
).to(DEVICE)

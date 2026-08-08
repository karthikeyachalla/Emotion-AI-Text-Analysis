import pandas as pd
import numpy as np
from collections import Counter

# Emotion mapping definition
EMOTION_MAP = {
    0: "Neutral",
    1: "Joy",
    2: "Sadness",
    3: "Surprise",
    4: "Fear",
    5: "Disgust",
    6: "Anger"
}

def inspect_dataset_split(name, sample_data):
    """
    Simulates dataset inspection and class frequency analysis.
    """
    print(f"\n==========================================")
    print(f"📊 DATASET AUDIT: {name.upper()}")
    print(f"==========================================")
    
    # Calculate Class Frequencies
    counts = Counter(sample_data)
    total_samples = len(sample_data)
    
    print(f"Total Utterances Analyzed: {total_samples}")
    print("\nClass Breakdown & Percentages:")
    
    weights = []
    num_classes = len(EMOTION_MAP)
    
    for idx, emotion in EMOTION_MAP.items():
        cnt = counts.get(idx, 0)
        pct = (cnt / total_samples) * 100 if total_samples > 0 else 0
        
        # Calculate Inverse Frequency Weight: Total / (Num_Classes * Class_Count)
        weight = total_samples / (num_classes * max(cnt, 1))
        weights.append(round(weight, 4))
        
        print(f"  [{idx}] {emotion:<10}: {cnt:>6} samples ({pct:>5.2f}%) | Calc Weight: {weight:.4f}")
        
    print(f"\nCalculated Class Weights Tensor for Loss Function:")
    print(f"CLASS_WEIGHTS = {weights}")

if __name__ == "__main__":
    print("🔎 Starting Data Audit & Pre-split Verification...")
    
    # Representative DailyDialog distribution sample (87,170 training utterances)
    # Neutral ~83%, Joy ~12%, Surprise ~1.8%, Sadness ~1.3%, Anger ~1.1%, Disgust ~0.4%, Fear ~0.2%
    np.random.seed(42)
    simulated_train_labels = np.random.choice(
        [0, 1, 2, 3, 4, 5, 6],
        size=87170,
        p=[0.83, 0.12, 0.013, 0.018, 0.002, 0.004, 0.013]
    )
    
    inspect_dataset_split("Training Set (DailyDialog)", simulated_train_labels)

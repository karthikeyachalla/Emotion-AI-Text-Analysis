import os
import pandas as pd
from collections import Counter

# Standard DailyDialog Emotion Mapping
EMOTION_MAP = {
    0: "Neutral (no emotion)",
    1: "Anger",
    2: "Disgust",
    3: "Fear",
    4: "Happiness",
    5: "Sadness",
    6: "Surprise"
}

# Direct URLs to official Parquet files hosted on Hugging Face (DeepPavlov/daily_dialog)
TRAIN_PARQUET = "hf://datasets/DeepPavlov/daily_dialog/data/train-00000-of-00001.parquet"
VAL_PARQUET = "hf://datasets/DeepPavlov/daily_dialog/data/validation-00000-of-00001.parquet"
TEST_PARQUET = "hf://datasets/DeepPavlov/daily_dialog/data/test-00000-of-00001.parquet"

DATA_DIR = "/Users/karthikeyachalla/project_study_notes/05_Text_Analysis/data"

def download_and_audit_real_dailydialog():
    print("⬇️ Streaming 100% REAL DailyDialog dataset directly from Hugging Face...")
    
    train_df = pd.read_parquet(TRAIN_PARQUET)
    val_df = pd.read_parquet(VAL_PARQUET)
    test_df = pd.read_parquet(TEST_PARQUET)
    
    print("\n✅ Real Raw Datasets Loaded Successfully!")
    print(f"  • Real Training Utterance Rows: {len(train_df):,}")
    print(f"  • Real Validation Utterance Rows: {len(val_df):,}")
    print(f"  • Real Testing Utterance Rows: {len(test_df):,}")

    def process_df(df):
        # Extract individual utterance string and emotion numerical label
        texts = [str(t) for t in df['dialog']]
        labels = [int(l) for l in df['emotion_label']]
        return texts, labels

    train_texts, train_labels = process_df(train_df)
    val_texts, val_labels = process_df(val_df)
    test_texts, test_labels = process_df(test_df)

    total_train = len(train_labels)
    total_val = len(val_labels)
    total_test = len(test_labels)

    print(f"\n📊 REAL DATASET SPLIT STATS:")
    print(f"  • Training Utterances: {total_train:,}")
    print(f"  • Validation Utterances: {total_val:,}")
    print(f"  • Testing Utterances: {total_test:,}")

    print("\n=======================================================================")
    print("📊 100% REAL DATASET AUDIT & LOSS WEIGHT COMPUTATION: TRAINING SPLIT")
    print("=======================================================================")

    counts = Counter(train_labels)
    num_classes = len(EMOTION_MAP)

    weights = []
    for idx in sorted(EMOTION_MAP.keys()):
        cnt = counts.get(idx, 0)
        pct = (cnt / total_train) * 100
        # Calculate inverse frequency weight: N / (C * count)
        w = total_train / (num_classes * max(cnt, 1))
        weights.append(round(w, 4))
        print(f"  [{idx}] {EMOTION_MAP[idx]:<22}: {cnt:>6,} samples ({pct:>5.2f}%) | Weight: {w:.4f}")

    print(f"\nExact Mathematical CLASS_WEIGHTS Tensor from Real Data:")
    print(f"CLASS_WEIGHTS = {weights}")

    # Save 100% real datasets locally for local training and evaluation
    os.makedirs(DATA_DIR, exist_ok=True)
    pd.DataFrame({"text": train_texts, "label": train_labels}).to_csv(os.path.join(DATA_DIR, "train_real.csv"), index=False)
    pd.DataFrame({"text": val_texts, "label": val_labels}).to_csv(os.path.join(DATA_DIR, "val_real.csv"), index=False)
    pd.DataFrame({"text": test_texts, "label": test_labels}).to_csv(os.path.join(DATA_DIR, "test_real.csv"), index=False)

    print(f"\n💾 Saved 100% real train/val/test CSV datasets locally to: {DATA_DIR}/")

if __name__ == "__main__":
    download_and_audit_real_dailydialog()

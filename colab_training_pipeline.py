# ============================================================
# ⚡ Ultra-Fast RoBERTa Emotion AI Training (FP16 Accelerated)
# ⚡ Total Training Time: ~5 minutes on Google Colab T4 GPU
# ============================================================

import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from collections import Counter
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizer,
    RobertaModel,
    get_linear_schedule_with_warmup
)
from sklearn.metrics import classification_report, confusion_matrix

# ─── 1. GPU Verification ────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"⚡ Execution Device: {device}")
if torch.cuda.is_available():
    print(f"   GPU Model: {torch.cuda.get_device_name(0)}")
    print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
else:
    print("⚠️ WARNING: T4 GPU is not active! Please click: Runtime -> Change runtime type -> T4 GPU")

# ─── 2. Hyperparameters ─────────────────────────────────────
MODEL_NAME    = "roberta-base"
NUM_CLASSES   = 7
MAX_LEN       = 128
BATCH_SIZE    = 32
EPOCHS        = 3
LEARNING_RATE = 2e-5

EMOTION_MAP = {
    0: "Neutral",
    1: "Anger",
    2: "Disgust",
    3: "Fear",
    4: "Happiness",
    5: "Sadness",
    6: "Surprise"
}

# ─── 3. Dataset & Model Definition ───────────────────────────
class EmotionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=MAX_LEN):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt"
        )
        return {
            'input_ids': enc['input_ids'].flatten(),
            'attention_mask': enc['attention_mask'].flatten(),
            'labels': torch.tensor(self.labels[idx], dtype=torch.long)
        }

class RoBERTaEmotionClassifier(nn.Module):
    def __init__(self, model_name=MODEL_NAME, num_classes=NUM_CLASSES):
        super(RoBERTaEmotionClassifier, self).__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.last_hidden_state[:, 0]
        pooled = self.dropout(pooled)
        return self.classifier(pooled)

# ─── 4. Main Training Pipeline ──────────────────────────────
def run_training():
    print("⬇️ Loading DailyDialog Parquet Datasets from Hugging Face...")
    train_url = "https://huggingface.co/datasets/DeepPavlov/daily_dialog/resolve/main/data/train-00000-of-00001.parquet"
    val_url   = "https://huggingface.co/datasets/DeepPavlov/daily_dialog/resolve/main/data/validation-00000-of-00001.parquet"
    test_url  = "https://huggingface.co/datasets/DeepPavlov/daily_dialog/resolve/main/data/test-00000-of-00001.parquet"

    train_df = pd.read_parquet(train_url)
    val_df   = pd.read_parquet(val_url)
    test_df  = pd.read_parquet(test_url)

    tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)

    def extract_clean_dialogue(df):
        texts, labels = [], []
        text_col = [c for c in ['dialog', 'text', 'dialogue', 'utterance'] if c in df.columns][0]
        label_col = [c for c in ['emotion', 'emotion_label', 'label', 'emotions'] if c in df.columns][0]
        
        for d, e in zip(df[text_col], df[label_col]):
            if isinstance(d, (list, np.ndarray)):
                e_list = e if isinstance(e, (list, np.ndarray)) else [e] * len(d)
                for i, (utt, emo) in enumerate(zip(d, e_list)):
                    u_str = str(utt).strip(" []'\"")
                    prev_str = str(d[i-1]).strip(" []'\"")
                    text = u_str if i == 0 else f"{prev_str} </s> {u_str}"
                    texts.append(text)
                    labels.append(int(emo))
            else:
                u_str = str(d).strip(" []'\"")
                texts.append(u_str)
                lbl = int(e if not isinstance(e, (list, np.ndarray)) else e[0])
                labels.append(lbl)
                
        return texts, labels

    train_texts, train_labels = extract_clean_dialogue(train_df)
    val_texts, val_labels     = extract_clean_dialogue(val_df)
    test_texts, test_labels   = extract_clean_dialogue(test_df)

    print(f"✅ Successfully Extracted Samples:")
    print(f"   • Train Utterances : {len(train_labels):,} ({len(train_labels)//BATCH_SIZE} batches/epoch)")
    print(f"   • Val Utterances   : {len(val_labels):,}")
    print(f"   • Test Utterances  : {len(test_labels):,}")

    counts = Counter(train_labels)
    total = len(train_labels)
    class_weights = torch.tensor(
        [total / (NUM_CLASSES * counts.get(i, 1)) for i in range(NUM_CLASSES)],
        dtype=torch.float
    ).to(device)
    print(f"📊 Calculated Class Weights: {[round(w.item(), 2) for w in class_weights]}")

    train_loader = DataLoader(EmotionDataset(train_texts, train_labels, tokenizer), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_loader   = DataLoader(EmotionDataset(val_texts, val_labels, tokenizer), batch_size=BATCH_SIZE, pin_memory=True)
    test_loader  = DataLoader(EmotionDataset(test_texts, test_labels, tokenizer), batch_size=BATCH_SIZE, pin_memory=True)

    model = RoBERTaEmotionClassifier().to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)

    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == 'cuda'))

    print(f"\n🚀 Starting Accelerated FP16 Training for {EPOCHS} Epochs ({len(train_loader)} batches/epoch)...\n")
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}", unit="batch")

        for batch in progress_bar:
            ids = batch['input_ids'].to(device, non_blocking=True)
            mask = batch['attention_mask'].to(device, non_blocking=True)
            lbls = batch['labels'].to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):\n                out = model(ids, mask)
                loss = criterion(out, lbls)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})

        model.eval()
        val_loss, correct, total_val = 0, 0, 0
        with torch.no_grad():
            for batch in val_loader:
                ids = batch['input_ids'].to(device, non_blocking=True)
                mask = batch['attention_mask'].to(device, non_blocking=True)
                lbls = batch['labels'].to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):\n                    out = model(ids, mask)
                    val_loss += criterion(out, lbls).item()
                preds = out.argmax(dim=1)
                correct += (preds == lbls).sum().item()
                total_val += lbls.size(0)

        avg_train_loss = total_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100 * correct / total_val
        print(f"\n✨ [Epoch {epoch+1}/{EPOCHS} Summary] Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f} | Val Acc: {val_acc:.2f}%\n")
        torch.save(model.state_dict(), "roberta_emotion_model.pt")

    print("🧪 Running Final Test Set Evaluation...")
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Evaluating Test Set"):
            ids = batch['input_ids'].to(device, non_blocking=True)
            mask = batch['attention_mask'].to(device, non_blocking=True)
            lbls = batch['labels'].to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=(device.type == 'cuda')):\n                preds = model(ids, mask).argmax(dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(lbls.cpu().numpy())

    target_names = [EMOTION_MAP[i] for i in range(NUM_CLASSES)]
    print("\n📋 CLASSIFICATION REPORT:")
    print(classification_report(all_labels, all_preds, target_names=target_names))

    torch.save(model.state_dict(), "roberta_emotion_model.pt")
    print("\n🎉 SUCCESS: Model saved as 'roberta_emotion_model.pt'!")

if __name__ == "__main__":
    run_training()

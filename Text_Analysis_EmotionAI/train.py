import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import RobertaTokenizer, get_linear_schedule_with_warmup
from torch.optim import AdamW
from config import MODEL_NAME, MAX_LEN, DEVICE, CLASS_WEIGHTS, NUM_CLASSES
from model import EmotionClassifier

class DialogueEmotionDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, item):
        text = str(self.texts[item])
        label = self.labels[item]

        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train_epoch(model, data_loader, loss_fn, optimizer, device, scheduler):
    model.train()
    total_loss = 0

    for batch in data_loader:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimizer.zero_grad()
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        
        loss = loss_fn(outputs, labels)
        total_loss += loss.item()

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step()

    return total_loss / len(data_loader)

def main():
    print(f"🚀 Initializing Production Training Pipeline on Device: {DEVICE}")
    print(f"📦 Backbone Model: {MODEL_NAME}")
    
    tokenizer = RobertaTokenizer.from_pretrained(MODEL_NAME)
    model = EmotionClassifier(model_name=MODEL_NAME, num_classes=NUM_CLASSES).to(DEVICE)

    # Example dummy sample dataset structure to demonstrate execution flow
    sample_texts = [
        "What are you doing like THAT?!",
        "I am so happy and excited today!",
        "This is terrible news, I feel so sad.",
        "Wait, really? That is a huge surprise!"
    ]
    sample_labels = [6, 1, 2, 3] # Anger, Joy, Sadness, Surprise

    dataset = DialogueEmotionDataset(sample_texts, sample_labels, tokenizer, max_len=MAX_LEN)
    data_loader = DataLoader(dataset, batch_size=2, shuffle=True)

    # Inverse-frequency class weighted CrossEntropyLoss
    criterion = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS)
    
    epochs = 4
    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    total_steps = len(data_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    print(f"⚡ Starting Training Loop ({epochs} Epochs)...")
    for epoch in range(epochs):
        train_loss = train_epoch(model, data_loader, criterion, optimizer, DEVICE, scheduler)
        print(f"Epoch {epoch + 1}/{epochs} | Training Loss: {train_loss:.4f}")

    # Save trained model weights
    save_path = "roberta_emotion_model.pt"
    torch.save(model.state_dict(), save_path)
    print(f"✅ Model weights saved to {save_path}")

if __name__ == "__main__":
    main()

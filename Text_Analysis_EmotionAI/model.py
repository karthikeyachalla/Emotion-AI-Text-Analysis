import torch
import torch.nn as nn
from transformers import RobertaModel

class EmotionClassifier(nn.Module):
    def __init__(self, model_name="roberta-base", num_classes=7, dropout_prob=0.3):
        super(EmotionClassifier, self).__init__()
        self.roberta = RobertaModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout_prob)
        self.classifier = nn.Linear(self.roberta.config.hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        # RoBERTa uses last_hidden_state[:, 0] for the [CLS] representation vector (768-D)
        pooled_output = outputs.last_hidden_state[:, 0]
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits

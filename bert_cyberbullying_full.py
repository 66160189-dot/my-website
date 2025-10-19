# -*- coding: utf-8 -*-
import torch
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from transformers import BertTokenizerFast, BertForSequenceClassification, Trainer, TrainingArguments
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

# ตรวจสอบ GPU
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {device}")

# 1. โหลด dataset
df = pd.read_csv("data/cyberbullying_tweets.csv")

# ลบแถวว่าง
df = df.dropna(subset=['tweet_text', 'cyberbullying_type'])

# 2. Encode label
le = LabelEncoder()
df['label'] = le.fit_transform(df['cyberbullying_type'])

# แบ่ง train/validation
train_texts, val_texts, train_labels, val_labels = train_test_split(
    df['tweet_text'].tolist(),
    df['label'].tolist(),
    test_size=0.1,
    random_state=42,
    stratify=df['label']  # stratify เพื่อ balance class
)

# 3. Tokenizer with adaptive padding
tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
train_encodings = tokenizer(train_texts, truncation=True, padding='longest', return_tensors='pt')
val_encodings = tokenizer(val_texts, truncation=True, padding='longest', return_tensors='pt')

# 4. Dataset object
class CyberDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx])
        return item

train_dataset = CyberDataset(train_encodings, train_labels)
val_dataset = CyberDataset(val_encodings, val_labels)

# 5. Model
model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=len(le.classes_)
).to(device)

# 6. Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    learning_rate=3e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=100,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    fp16=True,
)

# 7. Metrics (focus on not_cyberbullying and other_cyberbullying)
def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='weighted')
    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}

# 8. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=val_dataset,
    compute_metrics=compute_metrics
)

# 9. Train
trainer.train()

# 10. Evaluate
results = trainer.evaluate()
print(results)
                                                                                                                                                                                    
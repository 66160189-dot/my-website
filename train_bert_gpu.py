from transformers import BertTokenizer, BertForSequenceClassification, Trainer, TrainingArguments
import torch

print("GPU available:", torch.cuda.is_available())
print("GPU name:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

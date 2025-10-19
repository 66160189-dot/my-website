import torch
from transformers import BertTokenizer, BertForSequenceClassification

# 🧠 กำหนด path โมเดลที่เทรนไว้
MODEL_DIR = r"D:\codecyberbullying\results\checkpoint-8049"

# ✅ ตั้งค่า threshold — ถ้าความมั่นใจต่ำกว่านี้จะตอบว่า "ไม่รู้"
THRESHOLD = 0.65

# 📌 โหลด tokenizer และโมเดล
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = BertForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
model.eval()

# 🏷️ ป้ายชื่อ class ตามลำดับที่เทรนไว้
# (ใส่ตามลำดับจริงที่คุณเทรน)
LABELS = [
    "age",
    "ethnicity",
    "gender",
    "not_cyberbullying",
    "other_cyberbullying",
    "religion"
]

# 🔮 ฟังก์ชันทำนาย
def predict_text(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        confidence, predicted_class = torch.max(probs, dim=1)

    confidence = confidence.item()
    predicted_label = LABELS[predicted_class.item()]

    # 📉 ถ้าความมั่นใจต่ำกว่า threshold ให้ตอบว่า "ไม่รู้"
    if confidence < THRESHOLD:
        predicted_label = "ไม่รู้"

    return predicted_label, confidence * 100


# 🧪 ตัวอย่างการทดสอบ
texts = [
    "You are so stupid!",
    "Have a nice day, friend!",
    "That religion is a joke",
    "He looks old but kind.",
    "กดดำไกพด",    # ภาษาไทย
    "Stop spreading lies online!"
]

print("🔍 ผลการทำนาย:")
print("=" * 60)
for t in texts:
    label, conf = predict_text(t)
    print(f"💬 ข้อความ: {t}\n➡️ ประเภท: {label}\n🎯 ความมั่นใจ: {conf:.2f}%")
    print("-" * 60)

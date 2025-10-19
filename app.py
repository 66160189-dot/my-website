# เพิ่ม import csv, os, datetime
from flask import Flask, render_template, request, redirect, url_for, send_file, session, flash, jsonify
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import torch.nn.functional as F
import os
import io
import csv # <--- มีอยู่แล้ว
import re
from datetime import datetime # <--- มีอยู่แล้ว

app = Flask(__name__)
app.secret_key = "replace-with-a-strong-secret"

# ====== Config model ======
# ... (ส่วน Config และ Model Loading เหมือนเดิม) ...
MODEL_DIR = r"D:\codecyberbullying\results\checkpoint-8049"
THRESHOLD = 0.8
LABELS = [
    "age", "ethnicity", "gender",
    "not_cyberbullying", "other_cyberbullying", "religion"
]

# ▼▼▼ 1. เพิ่มชื่อไฟล์สำหรับเก็บ Feedback ▼▼▼
FEEDBACK_FILE = 'feedback_log.csv'

# ... (ส่วนโหลด Model เหมือนเดิม) ...
print("Loading model from:", MODEL_DIR)
tokenizer = BertTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
model = BertForSequenceClassification.from_pretrained(MODEL_DIR, local_files_only=True)
model.eval()
device = "cuda" if torch.cuda.is_available() else "cpu"
model.to(device)


# ... (helper functions: is_english, predict_text_single, append_history เหมือนเดิม) ...
def is_english(text: str) -> bool:
    if not text:
        return False
    return all(ord(c) < 128 for c in text)

def predict_text_single(text: str):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True, max_length=128)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        probs = F.softmax(outputs.logits, dim=-1)
        confidence, predicted_class = torch.max(probs, dim=1)
    confidence_val = confidence.item()
    label = LABELS[predicted_class.item()]
    if confidence_val < THRESHOLD:
        label = "unknown"
    return label, confidence_val * 100, probs.squeeze().cpu().tolist()

def append_history(item):
    history = session.get("history", [])
    history.insert(0, item)
    session["history"] = history[:200]

# ===== routes =====
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    warning = None
    if request.method == "POST":
        text = request.form.get("text_input", "").strip()
        if not text:
            warning = "⚠️ กรุณากรอกข้อความก่อนกด Predict"
        elif not is_english(text):
            warning = "⚠️ ระบบรองรับเฉพาะภาษาอังกฤษเท่านั้น"
        else:
            label, conf, probs = predict_text_single(text)
            result = {"text": text, "label": label, "confidence": f"{conf:.2f}%", "probs": probs}
            append_history({"time": datetime.now().isoformat(), **result})
            
    history = session.get("history", [])
    # เราส่ง LABELS ไปด้วย เผื่อคุณอยากทำกราฟในอนาคต
    return render_template("index.html", result=result, warning=warning, history=history, LABELS=LABELS)


# ▼▼▼ 2. เพิ่ม Route ใหม่สำหรับบันทึก Feedback ▼▼▼
@app.route("/log_feedback", methods=["POST"])
def log_feedback():
    try:
        data = request.json
        text = data.get('text')
        prediction = data.get('prediction')
        feedback = data.get('feedback') # ('correct' หรือ 'wrong')
        timestamp = datetime.now().isoformat()

        if not all([text, prediction, feedback]):
            return jsonify({"status": "error", "message": "Missing data"}), 400

        # ตรวจสอบว่าไฟล์มีอยู่หรือยัง เพื่อเขียน Header
        file_exists = os.path.exists(FEEDBACK_FILE)
        
        with open(FEEDBACK_FILE, 'a', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            # ถ้าไฟล์เพิ่งถูกสร้าง ให้เขียนหัวตารางก่อน
            if not file_exists:
                writer.writerow(["timestamp", "text", "prediction", "feedback"])
            
            # เขียนข้อมูล Feedback
            writer.writerow([timestamp, text, prediction, feedback])
            
        return jsonify({"status": "success"}), 200

    except Exception as e:
        print(f"Error logging feedback: {e}")
        return jsonify({"status": "error", "message": "Server error"}), 500
# ▲▲▲ สิ้นสุด Route ใหม่ ▲▲▲


# ... (Route /export_history และ /clear_history เหมือนเดิม) ...
@app.route("/export_history")
def export_history():
    # ... (โค้ดเดิม) ...
    history = session.get("history", [])
    if not history:
        return redirect(url_for("index"))
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(["timestamp", "text", "label", "confidence"])
    for h in history:
        writer.writerow([h.get("time", ""), h.get("text", ""), h.get("label", ""), h.get("confidence", "")])
    out.seek(0)
    return send_file(io.BytesIO(out.getvalue().encode("utf-8")),
                     mimetype="text/csv",
                     as_attachment=True,
                     download_name="history.csv")

@app.route("/clear_history")
def clear_history():
    session.pop("history", None)
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True)
import os

MODEL_DIR = r"D:\codecyberbullying\results\checkpoint-8049"

print("Path ที่ใช้:", MODEL_DIR)
print("มีอยู่จริงไหม:", os.path.isdir(MODEL_DIR))

# ถ้ามี ก็ list ไฟล์ออกมาดู
if os.path.isdir(MODEL_DIR):
    print("ไฟล์ข้างใน:")
    for f in os.listdir(MODEL_DIR):
        print(" -", f)

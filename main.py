# ==============================================
# 🚀 Cyberbullying Classification (Full Enhanced Version)
# ==============================================
import pandas as pd
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder

from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

# ==============================================
# 📦 เตรียม NLTK
# ==============================================
nltk.download('stopwords')
nltk.download('wordnet')

stop_words = set(stopwords.words("english"))
lemmatizer = WordNetLemmatizer()

# ==============================================
# 🧹 ฟังก์ชันทำความสะอาดข้อความ
# ==============================================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = re.sub(r'\@\w+|\#','', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = ' '.join(lemmatizer.lemmatize(w) for w in text.split() if w not in stop_words)
    return text

# ==============================================
# 📂 โหลดข้อมูล
# ==============================================
df = pd.read_csv("data/cyberbullying_tweets.csv")
print("✅ ขนาดข้อมูล:", df.shape)
print(df.head())

# ==============================================
# 🔧 เตรียมข้อมูล
# ==============================================
df['clean_text'] = df['tweet_text'].apply(clean_text)
X = df['clean_text']
y = df['cyberbullying_type']

# Encode labels เป็นตัวเลข
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# แบ่ง train/test
X_train, X_test, y_train_encoded, y_test_encoded = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

# ==============================================
# 🔠 TF-IDF Vectorizer
# ==============================================
vectorizer = TfidfVectorizer(
    max_features=20000,
    ngram_range=(1,2),
    min_df=2,
    max_df=0.9
)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# ==============================================
# ⚖️ SMOTE
# ==============================================
print("🔄 Balancing classes with SMOTE...")
smote = SMOTE(random_state=42)
X_res, y_res_encoded = smote.fit_resample(X_train_tfidf, y_train_encoded)
print("✅ ขนาดหลัง SMOTE:", X_res.shape)

# ==============================================
# ⚙️ Logistic Regression
# ==============================================
print("\n🚀 Training Logistic Regression...")
param_grid = {
    'C': [0.5, 1, 2],
    'max_iter': [1000, 2000]
}
grid_lr = GridSearchCV(
    LogisticRegression(class_weight='balanced', solver='lbfgs'),
    param_grid,
    cv=3,
    scoring='f1_macro'
)
grid_lr.fit(X_res, y_res_encoded)
lr_best = grid_lr.best_estimator_
print("✅ Best Params:", grid_lr.best_params_)

y_pred_lr = lr_best.predict(X_test_tfidf)
y_pred_lr_labels = le.inverse_transform(y_pred_lr)

print("\n✅ Logistic Regression Results:")
print(classification_report(le.inverse_transform(y_test_encoded), y_pred_lr_labels))
print("Accuracy:", accuracy_score(le.inverse_transform(y_test_encoded), y_pred_lr_labels))
print("Confusion Matrix:\n", confusion_matrix(le.inverse_transform(y_test_encoded), y_pred_lr_labels))

# ==============================================
# ⚙️ XGBoost
# ==============================================
print("\n🚀 Training XGBoost...")
xgb = XGBClassifier(
    n_estimators=300,
    learning_rate=0.1,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    eval_metric='mlogloss'
)
xgb.fit(X_res, y_res_encoded)

y_pred_xgb = xgb.predict(X_test_tfidf)
y_pred_xgb_labels = le.inverse_transform(y_pred_xgb)

print("\n✅ XGBoost Results:")
print(classification_report(le.inverse_transform(y_test_encoded), y_pred_xgb_labels))
print("Accuracy:", accuracy_score(le.inverse_transform(y_test_encoded), y_pred_xgb_labels))
print("Confusion Matrix:\n", confusion_matrix(le.inverse_transform(y_test_encoded), y_pred_xgb_labels))

# ==============================================
# 🏁 สรุปเปรียบเทียบ
# ==============================================
acc_lr = accuracy_score(le.inverse_transform(y_test_encoded), y_pred_lr_labels)
acc_xgb = accuracy_score(le.inverse_transform(y_test_encoded), y_pred_xgb_labels)

print("\n🎯 Summary:")
print(f" - Logistic Regression Accuracy: {acc_lr:.3f}")
print(f" - XGBoost Accuracy: {acc_xgb:.3f}")

if acc_xgb > acc_lr:
    print("✅ แนะนำใช้ XGBoost เป็นโมเดลหลัก (แม่นกว่า)")
else:
    print("✅ แนะนำใช้ Logistic Regression เป็นโมเดลหลัก (เร็วและแม่นดี)")

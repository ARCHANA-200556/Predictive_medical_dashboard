# phase1_model_training.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, precision_score, recall_score
import joblib
import os

# --- 1. Load Dataset ---
df = pd.read_csv("dataset/re_admissions.csv")
df = df.fillna("Unknown")

# --- 2. Preprocess Data ---
X = df.drop("readmitted", axis=1)
y = df["readmitted"]

# Encode target
encoder_y = LabelEncoder()
y = encoder_y.fit_transform(y)

# Encode categorical columns
cat_cols = X.select_dtypes(include=['object']).columns
for col in cat_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

# Scale numeric columns
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
scaler = StandardScaler()
X[num_cols] = scaler.fit_transform(X[num_cols])

# --- 3. Split Dataset ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- 4. Train Logistic Regression Model ---
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train, y_train)

# --- 5. Evaluate ---
y_pred = model.predict(X_test)
y_pred_prob = model.predict_proba(X_test)[:, 1]

print("\n📊 MODEL EVALUATION (Logistic Regression)")
print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}")
print(f"Precision: {precision_score(y_test, y_pred):.3f}")
print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
print(f"ROC-AUC:   {roc_auc_score(y_test, y_pred_prob):.3f}")

# --- 6. Save Model ---
os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/best_model.pkl")
print("\n✅ Model saved to 'models/best_model.pkl'")

# --- 7. Save processed data for later use ---
X.to_csv("dataset/processed_features.csv", index=False)
print("✅ Processed features saved to dataset/processed_features.csv")

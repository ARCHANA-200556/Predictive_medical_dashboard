# phase2_explainability.py
import shap
import pandas as pd
import joblib

# --- Load Model & Data ---
model = joblib.load("models/best_model.pkl")
X = pd.read_csv("dataset/processed_features.csv")

# Use last 20% as test
test_size = int(len(X) * 0.2)
X_test = X.tail(test_size)
X_train = X.head(len(X) - test_size)

# --- SHAP Explainability ---
print("\n🔹 SHAP Explainability (Global + Local)")

explainer = shap.LinearExplainer(model, X_train)
shap_values = explainer.shap_values(X_test)

# Global SHAP
shap.summary_plot(shap_values, X_test, feature_names=X.columns)
shap.summary_plot(shap_values, X_test, feature_names=X.columns, plot_type="bar")

# Local Explanation (one patient)
patient_index = 0
print(f"\n🔹 Local SHAP for patient {patient_index}")
shap.force_plot(
    explainer.expected_value,
    shap_values[patient_index, :],
    X_test.iloc[patient_index, :],
    matplotlib=True
)

# --- Simulation / What-if Analysis ---
print("\n🔹 Simulation (What-if Analysis)")

patient = X_test.iloc[patient_index].copy()
simulated_patient = patient.copy()

# Example: increase number of medications (if exists)
if "n_medications" in simulated_patient.index:
    simulated_patient["n_medications"] += 2

# Convert to DataFrame
patient_df = pd.DataFrame([patient], columns=X.columns)
simulated_df = pd.DataFrame([simulated_patient], columns=X.columns)

# Predictions
orig_pred = model.predict_proba(patient_df)[0][1]
sim_pred = model.predict_proba(simulated_df)[0][1]

print(f"Original Risk: {orig_pred:.2f}")
print(f"Simulated Risk: {sim_pred:.2f}")

# SHAP Force plot for simulated patient
shap_values_sim = explainer.shap_values(simulated_df)
shap.force_plot(
    explainer.expected_value,
    shap_values_sim[0],
    simulated_patient,
    matplotlib=True
)

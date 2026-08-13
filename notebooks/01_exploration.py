import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import xgboost as xgb
import shap

# -------------------------
# Paths
# -------------------------
RAW_PATH = "data/raw/crop_yield.csv"
PROCESSED_PATH = "data/processed/processed.csv"
MODEL_PATH = "models/best_model.pkl"

# -------------------------
# Load CSV dataset
# -------------------------
print("Loading dataset...")
df = pd.read_csv(RAW_PATH)
print("Dataset loaded with shape:", df.shape)

# -------------------------
# Define feature types
# -------------------------
categorical_features = ["Region", "Soil_Type", "Crop", "Fertilizer_Used", "Irrigation_Used", "Weather_Condition"]
numeric_features = ["Rainfall_mm", "Temperature_Celsius", "Days_to_Harvest"]
target = "Yield_tons_per_hectare"

df = df[categorical_features + numeric_features + [target]].dropna()

# -------------------------
# One-hot encode categorical columns
# -------------------------
df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=True)

# Save processed dataset
os.makedirs("data/processed", exist_ok=True)
df_encoded.to_csv(PROCESSED_PATH, index=False)
print(f"Processed data saved to {PROCESSED_PATH}")

# -------------------------
# EDA - Correlation heatmap (numeric features only, for readability)
# -------------------------
plt.figure(figsize=(10, 6))
sns.heatmap(df[numeric_features + [target]].corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("eda_correlation.png")
plt.close()
print("Saved correlation heatmap as eda_correlation.png")

# -------------------------
# Train-test split
# -------------------------
X = df_encoded.drop(columns=[target])
y = df_encoded[target]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------
# Train models
# -------------------------
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
    "XGBoost": xgb.XGBRegressor(n_estimators=100, random_state=42)
}

results = {}
best_model = None
best_score = -np.inf

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    r2 = r2_score(y_test, preds)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    results[name] = {"R2": r2, "MAE": mae, "RMSE": rmse}
    print(f"\n{name} Results:")
    print(f"   R2   = {r2:.4f}")
    print(f"   MAE  = {mae:.4f}")
    print(f"   RMSE = {rmse:.4f}")
    if r2 > best_score:
        best_score = r2
        best_model = model

# -------------------------
# Save best model
# -------------------------
os.makedirs("models", exist_ok=True)
joblib.dump(best_model, MODEL_PATH)
print(f"\nBest model saved to {MODEL_PATH}")

# -------------------------
# SHAP Explainability (for tree models only)
# -------------------------
if isinstance(best_model, (RandomForestRegressor, xgb.XGBRegressor)):
    sample_X = X_train.sample(min(200, len(X_train)), random_state=42)
    explainer = shap.Explainer(best_model, sample_X)
    shap_values = explainer(X_test.sample(min(200, len(X_test)), random_state=42))
    shap.summary_plot(shap_values, show=False)
    plt.savefig("shap_summary.png")
    plt.close()
    print("SHAP summary plot saved as shap_summary.png")

print("\nProject pipeline complete!")

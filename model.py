# model_predict.py
# ==============================
# Predict Diabetes, Heart Disease, or CKD using trained MLP models with
# REAL FUZZY LOGIC (Triangular Membership Functions)
# ==============================

import tensorflow as tf
import numpy as np
import joblib

# -----------------------------
# 1️⃣ Load trained models (.h5)
# -----------------------------
try:
    model_diabetes = tf.keras.models.load_model("mlp_diabetes_v3.h5")
    model_heart = tf.keras.models.load_model("mlp_heart_v3.h5")
    model_ckd = tf.keras.models.load_model("mlp_ckd_v3.h5")
except Exception as e:
    print("Error loading model:", e)
    exit()

# -----------------------------
# 2️⃣ Load scalers
# -----------------------------
try:
    scaler_diabetes = joblib.load("scaler_diabetes_v3.pkl")
    scaler_heart = joblib.load("scaler_heart_v3.pkl")
    scaler_ckd = joblib.load("scaler_ckd_v3.pkl")
except Exception as e:
    print("Error loading scaler:", e)
    exit()

# -----------------------------
# 3️⃣ Triangular Membership Function
# -----------------------------
def triangular(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    elif a < x < b:
        return (x - a) / (b - a)
    elif b <= x < c:
        return (c - x) / (c - b)
    else:
        return 0.0

# -----------------------------
# 4️⃣ Fuzzy Risk System
# -----------------------------
def fuzzy_risk_triangular(prob):
    """
    prob: neural network output in [0,1]
    returns: label + membership degrees
    """

    # Define fuzzy sets on probability
    very_low = triangular(prob, 0.0, 0.0, 0.2)
    low      = triangular(prob, 0.1, 0.3, 0.5)
    medium   = triangular(prob, 0.3, 0.5, 0.7)
    high     = triangular(prob, 0.5, 0.7, 0.9)
    very_high= triangular(prob, 0.8, 1.0, 1.0)

    memberships = {
        "Very Low": very_low,
        "Low": low,
        "Medium": medium,
        "High": high,
        "Very High": very_high
    }

    # -----------------------------
    # 5️⃣ Aggregation (MAX rule)
    # -----------------------------
    final_label = max(memberships, key=memberships.get)

    return final_label, memberships

# -----------------------------
# 6️⃣ User selects disease
# -----------------------------
print("Select disease to predict:")
print("1 - Diabetes")
print("2 - Heart Disease")
print("3 - Chronic Kidney Disease (CKD)")
disease_choice = input("Enter choice (1/2/3): ")

# -----------------------------
# 7️⃣ Input features
# -----------------------------
try:
    if disease_choice == "1":
        # CDC Diabetes (21 features)
        diabetes_cols = [
            "HighBP","HighChol","CholCheck","BMI","Smoker","Stroke","HeartDiseaseorAttack",
            "PhysActivity","Fruits","Veggies","HvyAlcoholConsump","AnyHealthcare","NoDocbcCost",
            "GenHlth","MentHlth","PhysHlth","DiffWalk","Sex","Age","Education","Income"
        ]

        print("\nEnter Diabetes features:")
        X_input = []
        for col in diabetes_cols:
            val = float(input(f"{col}: "))
            X_input.append(val)

        X_input = np.array([X_input], dtype=float)
        X_input_scaled = scaler_diabetes.transform(X_input)
        model = model_diabetes

    elif disease_choice == "2":
        heart_cols = [
            "age","sex","cp","trestbps","chol","fbs","restecg",
            "thalach","exang","oldpeak","slope","ca","thal"
        ]

        print("\nEnter Heart features:")
        X_input = []
        for col in heart_cols:
            val = float(input(f"{col}: "))
            X_input.append(val)

        X_input = np.array([X_input], dtype=float)
        X_input_scaled = scaler_heart.transform(X_input)
        model = model_heart

    elif disease_choice == "3":
        ckd_cols = [
            "bp","sg","al","su","rbc","pc","bgr","bu","sc","sod",
            "pot","hemo","pcv","wc","rc","htn"
        ]

        print("\nEnter CKD features:")
        X_input = []
        for col in ckd_cols:
            val = float(input(f"{col}: "))
            X_input.append(val)

        X_input = np.array([X_input], dtype=float)
        X_input_scaled = scaler_ckd.transform(X_input)
        model = model_ckd

    else:
        print("Invalid choice.")
        exit()

except Exception as e:
    print("Input error:", e)
    exit()

# -----------------------------
# 8️⃣ Predict
# -----------------------------
prob = float(model.predict(X_input_scaled)[0][0])

# -----------------------------
# 9️⃣ Fuzzy Inference
# -----------------------------
risk_label, memberships = fuzzy_risk_triangular(prob)

# -----------------------------
# 🔟 Output
# -----------------------------
print("\n==============================")
print("Neural Network Probability:", round(prob, 4))
print("Fuzzy Membership Degrees:")
for k, v in memberships.items():
    print(f"  {k:10s}: {v:.3f}")

print("\n✅ FINAL FUZZY RISK DECISION:", risk_label)

print("==============================")

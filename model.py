# model_predict.py
# ==============================
# Predict Diabetes, Heart Disease, or CKD using trained MLP models with scaling
# Adapted for custom CDC and cleaned heart datasets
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
# 2️⃣ Load saved scalers (.pkl)
# -----------------------------
try:
    scaler_diabetes = joblib.load("scaler_diabetes_v3.pkl")
    scaler_heart = joblib.load("scaler_heart_v3.pkl")
    scaler_ckd = joblib.load("scaler_ckd_v3.pkl")
except Exception as e:
    print("Error loading scaler:", e)
    exit()

# -----------------------------
# 3️⃣ Fuzzy Risk Function
# -----------------------------
def fuzzy_risk(prob):
    if prob < 0.1:
        return "Very Low"
    elif prob < 0.3:
        return "Low"
    elif prob < 0.5:
        return "Low-Medium"
    elif prob < 0.7:
        return "High-Medium"
    elif prob < 0.9:
        return "High"
    else:
        return "Very High"

# -----------------------------
# 4️⃣ User selects disease
# -----------------------------
print("Select disease to predict:")
print("1 - Diabetes")
print("2 - Heart Disease")
print("3 - Chronic Kidney Disease (CKD)")
disease_choice = input("Enter choice (1/2/3): ")

# -----------------------------
# 5️⃣ Input features & scale
# -----------------------------
try:
    if disease_choice == "1":
        # Diabetes (CDC BRFSS 50/50 split)
        diabetes_cols = [
            "HighBP","HighChol","CholCheck","BMI","Smoker","Stroke","HeartDiseaseorAttack",
            "PhysActivity","Fruits","Veggies","HvyAlcoholConsump","AnyHealthcare","NoDocbcCost",
            "GenHlth","MentHlth","PhysHlth","DiffWalk","Sex","Age","Education","Income"
        ]
        print("\nEnter values for Diabetes features:")
        X_input = []
        for col in diabetes_cols:
            val = input(f"{col}: ")
            try:
                val = float(val)
            except:
                val = val  # keep categorical as string
            X_input.append(val)

        # Encode categorical values if any
        X_input = np.array([X_input], dtype=object)
        # Load scaler & transform (assumes you used numeric encoding for categorical during training)
        X_input_scaled = scaler_diabetes.transform(X_input)
        model = model_diabetes

    elif disease_choice == "2":
        # Heart disease (cleaned_merged_heart_dataset.csv)
        heart_cols = [
            "age","sex","cp","trestbps","chol","fbs","restecg",
            "thalach","exang","oldpeak","slope","ca","thal"
        ]
        print("\nEnter values for Heart Disease features:")
        X_input = []
        for col in heart_cols:
            val = input(f"{col}: ")
            X_input.append(float(val))

        X_input = np.array([X_input], dtype=float)
        X_input_scaled = scaler_heart.transform(X_input)
        model = model_heart

    elif disease_choice == "3":
        # CKD remains the same
        ckd_cols = [
            "bp","sg","al","su","rbc","pc","bgr","bu","sc","sod",
            "pot","hemo","pcv","wc","rc","htn"
        ]
        print("\nEnter values for CKD features:")
        X_input = []
        for col in ckd_cols:
            val = input(f"{col}: ")
            X_input.append(float(val))

        X_input = np.array([X_input], dtype=float)
        X_input_scaled = scaler_ckd.transform(X_input)
        model = model_ckd

    else:
        print("Invalid choice. Exiting.")
        exit()

except Exception as e:
    print("Invalid input:", e)
    exit()

# -----------------------------
# 6️⃣ Make prediction
# -----------------------------
prob = model.predict(X_input_scaled)[0][0]
risk = fuzzy_risk(prob)

# -----------------------------
# 7️⃣ Display output
# -----------------------------
print("\n=== Predicted Probability & Fuzzy Risk ===")
if disease_choice == "1":
    print(f"Diabetes: Probability={prob:.2f}, Fuzzy Risk={risk}")
elif disease_choice == "2":
    print(f"Heart Disease: Probability={prob:.2f}, Fuzzy Risk={risk}")
elif disease_choice == "3":
    print(f"Chronic Kidney Disease: Probability={prob:.2f}, Fuzzy Risk={risk}")

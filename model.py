# ==============================
# HYBRID MEDICAL RISK PREDICTOR
# Neural Network + REAL Fuzzy Logic
# ==============================

import tensorflow as tf
import numpy as np
import joblib

# -----------------------------
# Load models & scalers
# -----------------------------
model_diabetes = tf.keras.models.load_model("models/dnn_diabetes_final.h5")
model_heart    = tf.keras.models.load_model("models/dnn_heart_final.h5")
model_ckd      = tf.keras.models.load_model("models/dnn_ckd_final.h5")

scaler_diabetes = joblib.load("scaler/scaler_diabetes_final.pkl")
scaler_heart    = joblib.load("scaler/scaler_heart_final.pkl")
scaler_ckd      = joblib.load("scaler/scaler_ckd_final.pkl")

# -----------------------------
# Triangular membership
# -----------------------------
def triangular(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    elif a < x < b:
        return (x - a) / (b - a)
    elif b <= x < c:
        return (c - x) / (c - b)
    return 0.0

# ======================================================
# FUZZY SYSTEMS
# ======================================================

def fuzzy_diabetes(bmi, age, highbp, phys_activity, genhlth):
    bmi_low  = triangular(bmi, 0, 18, 25)
    bmi_med  = triangular(bmi, 23, 27, 30)
    bmi_high = triangular(bmi, 28, 35, 45)

    age_young = triangular(age, 0, 0, 1)
    age_mid   = triangular(age, 1, 2, 3)
    age_old   = triangular(age, 2, 3, 4)

    health_good = triangular(genhlth, 1, 1, 3)
    health_poor = triangular(genhlth, 3, 5, 5)

    bp_yes = 1 if highbp == 1 else 0
    active = 1 if phys_activity == 1 else 0

    low = max(min(bmi_low, active), health_good)
    medium = max(min(bmi_med, age_mid), min(bmi_med, bp_yes))
    high = max(min(bmi_high, age_old), min(bp_yes, age_old), health_poor)

    risks = {"Low": low, "Medium": medium, "High": high}
    return max(risks, key=risks.get), risks


def fuzzy_heart(age, symptoms_count, risk_count):
    age_young = triangular(age, 0, 0, 1)
    age_mid   = triangular(age, 1, 2, 3)
    age_old   = triangular(age, 2, 3, 4)

    sym_low  = triangular(symptoms_count, 0, 1, 3)
    sym_high = triangular(symptoms_count, 3, 6, 8)

    risk_low  = triangular(risk_count, 0, 1, 3)
    risk_high = triangular(risk_count, 3, 5, 8)

    low = min(age_young, sym_low, risk_low)
    medium = min(age_mid, sym_low)
    high = max(min(age_old, sym_high), min(sym_high, risk_high))

    risks = {"Low": low, "Medium": medium, "High": high}
    return max(risks, key=risks.get), risks


def fuzzy_ckd(sc, bu, hemo):
    sc_high = triangular(sc, 1.0, 3.0, 10)
    bu_high = triangular(bu, 30, 80, 200)
    hemo_low = triangular(hemo, 5, 8, 11)

    high = max(min(sc_high, bu_high), min(sc_high, hemo_low))
    medium = sc_high
    low = triangular(sc, 0.4, 0.9, 1.2)

    risks = {"Low": low, "Medium": medium, "High": high}
    return max(risks, key=risks.get), risks

# ======================================================
# MAIN PROGRAM
# ======================================================
print("\nSelect Disease:")
print("1 - Diabetes")
print("2 - Heart Disease")
print("3 - Chronic Kidney Disease")
choice = input("Enter choice: ")

nn_label = ""  # Initialize

# ======================================================
# DIABETES
# ======================================================
if choice == "1":
    print("\nEnter Diabetes Data:")

    cols = [
        "HighBP","HighChol","CholCheck","BMI","Smoker","Stroke",
        "HeartDiseaseorAttack","PhysActivity","Fruits","Veggies",
        "HvyAlcoholConsump","AnyHealthcare","NoDocbcCost",
        "GenHlth","MentHlth","PhysHlth","DiffWalk","Sex",
        "Age","Education","Income"
    ]

    user = {}
    X = []
    for c in cols:
        v = float(input(f"{c}: "))
        user[c] = v
        X.append(v)

    X = np.array([X])
    Xs = scaler_diabetes.transform(X)
    prob = float(model_diabetes.predict(Xs)[0][0])

    fuzzy_label, _ = fuzzy_diabetes(
        bmi=user["BMI"],
        age=user["Age"],
        highbp=user["HighBP"],
        phys_activity=user["PhysActivity"],
        genhlth=user["GenHlth"]
    )

    # NN label interpretation
    if prob < 0.6:
        nn_label = "Low Risk"
    elif prob < 0.8:
        nn_label = "Moderate Risk"
    else:
        nn_label = "High Risk"

# ======================================================
# HEART (18 FEATURES)
# ======================================================
elif choice == "2":
    print("\nEnter Heart Disease Data (0 = No, 1 = Yes)")

    age_real = float(input("age (years): "))
    if age_real < 35:
        age = 0
    elif age_real < 50:
        age = 1
    elif age_real < 65:
        age = 2
    else:
        age = 3

    heart_cols = [
        age,
        float(input("sex: ")),
        float(input("chest_pain: ")),
        float(input("shortness_of_breath: ")),
        float(input("fatigue: ")),
        float(input("palpitations: ")),
        float(input("dizziness: ")),
        float(input("swelling: ")),
        float(input("radiating_pain: ")),
        float(input("cold_sweats: ")),
        float(input("hypertension: ")),
        float(input("cholesterol_high: ")),
        float(input("diabetes: ")),
        float(input("smoker: ")),
        float(input("obesity: ")),
        float(input("family_history: ")),
        float(input("physical_inactivity: ")),
        float(input("stress: "))
    ]

    X = np.array([heart_cols])
    Xs = scaler_heart.transform(X)
    prob = float(model_heart.predict(Xs)[0][0])

    symptoms_count = sum(heart_cols[2:10])
    risk_count = sum(heart_cols[10:])

    fuzzy_label, _ = fuzzy_heart(age, symptoms_count, risk_count)

    # NN label interpretation
    if prob < 0.6:
        nn_label = "Low Risk"
    elif prob < 0.8:
        nn_label = "Moderate Risk"
    else:
        nn_label = "High Risk"

# -----------------------------
# CKD (25 FEATURES)
# -----------------------------
elif choice == "3":
    print("\nEnter CKD Data (numeric values or 0/1 for categorical):")

    ckd_cols = [
        "age", "bp", "sg", "al", "su", "rbc", "pc", "pcc", "ba", "bgr",
        "bu", "sc", "sod", "pot", "hemo", "pcv", "wc", "rc",
        "htn", "dm", "cad", "appet", "pe", "ane", "extra_feature"
    ]

    user = {}
    X = []

    for c in ckd_cols:
        if c == "extra_feature":
            v = 0  # placeholder to match scaler features
        else:
            v = float(input(f"{c}: "))
        user[c] = v
        X.append(v)

    X = np.array([X], dtype=float)

    # Safety check
    if X.shape[1] != scaler_ckd.n_features_in_:
        raise ValueError(f"CKD input has {X.shape[1]} features but scaler expects {scaler_ckd.n_features_in_}")

    Xs = scaler_ckd.transform(X)
    prob = float(model_ckd.predict(Xs)[0][0])

    fuzzy_label, _ = fuzzy_ckd(
        sc=user["sc"],
        bu=user["bu"],
        hemo=user["hemo"]
    )

    # NN label interpretation
    if prob < 0.6:
        nn_label = "Low Risk"
    elif prob < 0.8:
        nn_label = "Moderate Risk"
    else:
        nn_label = "High Risk"

else:
    print("Invalid choice")
    exit()

# -----------------------------
# OUTPUT
# -----------------------------
print("\n==============================")
print("🧠 Neural Network Probability:", round(prob, 4), "-", nn_label)
print("🤖 Fuzzy Risk:", fuzzy_label)
print("==============================")

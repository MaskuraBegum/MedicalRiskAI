# Hybrid Medical Risk Predictor

A hybrid diagnostic system combining **Deep Neural Networks** with **Fuzzy Logic** to predict risk levels for three conditions: **Diabetes**, **Heart Disease**, and **Chronic Kidney Disease (CKD)**.
Each prediction is generated two ways — a quantitative probability from a trained DNN, and a rule-based interpretation from a fuzzy inference system — giving both a data-driven and clinically-intuitive risk assessment.

---

## 🏗️ Architecture

<!-- Add architecture image here -->
<p align="center"> <img src="assets/medicalrisk-arch.png" alt="Architecture" width="400" height="400"> </p>

---

## ⚙️ How It Works

### 1. Neural Network Layer
Three independent Keras models (`.h5`) — one per disease — trained on standardized clinical datasets, each paired with its own `StandardScaler` (`.pkl`).

| Model | Features | Output |
|---|---|---|
| Diabetes | 21 features (BMI, BP, lifestyle, etc.) | Risk probability |
| Heart Disease | 18 features (symptoms + risk factors) | Risk probability |
| CKD | 25 features (blood/urine markers) | Risk probability |

Probabilities are mapped to labels:
- `< 0.6` → Low Risk
- `0.6 – 0.8` → Moderate Risk
- `> 0.8` → High Risk

### 2. Fuzzy Logic Layer
Custom triangular membership functions evaluate domain-specific rules independently of the NN, e.g.:
- **Diabetes:** BMI, age, blood pressure, physical activity, general health
- **Heart:** age group, symptom count, cumulative risk factor count
- **CKD:** serum creatinine, blood urea, hemoglobin

Each system outputs a **Low / Medium / High** label based on maximum rule activation.

---

## 📁 Project Structure

```
models/
 ├── dnn_diabetes_final.h5
 ├── dnn_heart_final.h5
 └── dnn_ckd_final.h5
scaler/
 ├── scaler_diabetes_final.pkl
 ├── scaler_heart_final.pkl
 └── scaler_ckd_final.pkl
```

---



## 🖥️ Sample Output

<!-- Add screenshots here -->
|Select | Input Data | Result |
|---|---|---|
| ![Diabetes Output](assets/output1.png) | ![Heart Output](assets/output2.png) | ![CKD Output](assets/output3.png) |

---

## 🧰 Tech Stack

- **TensorFlow / Keras** — DNN model training & inference
- **Scikit-learn** — feature scaling
- **NumPy** — data handling
- **Joblib** — scaler serialization
- **Custom Fuzzy Logic** — triangular membership-based inference

---

## 📌 Notes

- All models expect scaled input matching their training feature order.
- The CKD pipeline includes a placeholder `extra_feature` to align input dimensions with the scaler.
- This tool is for educational/research purposes only and is **not a substitute for professional medical diagnosis**.
import pandas as pd
import joblib

# Load the trained model
model = joblib.load("prostate_cancer_model.pkl")

# Load feature names
features = joblib.load("prostate_cancer_features.pkl")

print("===== PROSTATE CANCER PREDICTION SYSTEM =====")

# Enter patient details
age = float(input("Enter Age: "))
psa = float(input("Enter PSA (ng/mL): "))
volume = float(input("Enter Prostate Volume (mL): "))
psa_density = float(input("Enter PSA Density: "))
dre = int(input("DRE Abnormal? (0 = No, 1 = Yes): "))
family_history = int(input("Family History? (0 = No, 1 = Yes): "))
previous_biopsy = int(input("Previous Biopsy? (0 = No, 1 = Yes): "))
ipss = float(input("Enter IPSS Score: "))
free_psa = float(input("Enter Free PSA Ratio: "))

# Create patient data
patient = pd.DataFrame([[
    age,
    psa,
    volume,
    psa_density,
    dre,
    family_history,
    previous_biopsy,
    ipss,
    free_psa
]], columns=features)

# Make prediction
prediction = model.predict(patient)[0]

# Prediction probability
probability = model.predict_proba(patient)[0][1]

print("\n===== PREDICTION RESULT =====")

if prediction == 1:
    print("Prediction: Cancer")
else:
    print("Prediction: No Cancer")

print("Cancer Probability:", round(probability * 100, 2), "%")
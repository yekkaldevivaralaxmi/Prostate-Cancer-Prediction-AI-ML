import pandas as pd

# Load the dataset
df = pd.read_csv("prostate_cancer_synthetic_dataset_1000.csv")

# Display the first 5 rows
print(df.head())

# Check dataset size and columns
print(df.shape)
print(df.columns)
print(df.info())

# Check the Cancer values
print(df["Cancer"].value_counts())


# Prepare the data

# Separate features and target
X = df.drop("Cancer", axis=1)
y = df["Cancer"]

# Remove Patient_ID because it is only an identifier
X = X.drop("Patient_ID", axis=1)

print("Features:")
print(X.columns)

print("Target:")
print(y.name)


# Split the data into training and testing

from sklearn.model_selection import train_test_split

# Split dataset into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)


# Train the Random Forest model

from sklearn.ensemble import RandomForestClassifier

# Create the model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

# Train the model
model.fit(X_train, y_train)

print("Model training completed successfully!")


# Test the model

from sklearn.metrics import accuracy_score

# Make predictions on test data
y_pred = model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)
print("Model Accuracy (%):", accuracy * 100)


# Classification Report

from sklearn.metrics import classification_report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Confusion Matrix

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Create confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

# Display confusion matrix
sns.heatmap(cm, annot=True, fmt="d")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Prostate Cancer Prediction - Confusion Matrix")
plt.show()


# Calculate Precision, Recall, F1-score, and ROC-AUC

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

# Probability predictions for ROC-AUC
y_prob = model.predict_proba(X_test)[:, 1]
roc_auc = roc_auc_score(y_test, y_prob)

print("\nModel Performance:")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1 Score :", f1)
print("ROC-AUC  :", roc_auc)


from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# Balance only the training data
smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train, y_train
)

print("\nClass distribution after SMOTE:")
print(y_train_smote.value_counts())

# Train improved Random Forest
improved_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight="balanced",
    random_state=42
)

improved_model.fit(X_train_smote, y_train_smote)

# Predict on untouched test data
y_pred_improved = improved_model.predict(X_test)

y_prob_improved = improved_model.predict_proba(X_test)[:, 1]

print("\n===== IMPROVED MODEL =====")

print("Accuracy :", accuracy_score(y_test, y_pred_improved))
print("Precision:", precision_score(y_test, y_pred_improved, zero_division=0))
print("Recall   :", recall_score(y_test, y_pred_improved, zero_division=0))
print("F1 Score :", f1_score(y_test, y_pred_improved, zero_division=0))
print("ROC-AUC  :", roc_auc_score(y_test, y_prob_improved))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred_improved,
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred_improved))


# Comparing with different ML model

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Logistic Regression
lr_model = LogisticRegression(
    max_iter=1000,
    class_weight="balanced",
    random_state=42
)

lr_model.fit(X_train_smote, y_train_smote)

lr_pred = lr_model.predict(X_test)
lr_prob = lr_model.predict_proba(X_test)[:, 1]

print("\n===== LOGISTIC REGRESSION =====")
print("Accuracy :", accuracy_score(y_test, lr_pred))
print("Precision:", precision_score(y_test, lr_pred, zero_division=0))
print("Recall   :", recall_score(y_test, lr_pred, zero_division=0))
print("F1 Score :", f1_score(y_test, lr_pred, zero_division=0))
print("ROC-AUC  :", roc_auc_score(y_test, lr_prob))


# Gradient Boosting
gb_model = GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.05,
    max_depth=3,
    random_state=42
)

gb_model.fit(X_train_smote, y_train_smote)

gb_pred = gb_model.predict(X_test)
gb_prob = gb_model.predict_proba(X_test)[:, 1]

print("\n===== GRADIENT BOOSTING =====")
print("Accuracy :", accuracy_score(y_test, gb_pred))
print("Precision:", precision_score(y_test, gb_pred, zero_division=0))
print("Recall   :", recall_score(y_test, gb_pred, zero_division=0))
print("F1 Score :", f1_score(y_test, gb_pred, zero_division=0))
print("ROC-AUC  :", roc_auc_score(y_test, gb_prob))


# Improved Gradient Boosting Model

improved_gb_model = GradientBoostingClassifier(
    n_estimators=200,
    learning_rate=0.03,
    max_depth=2,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)

improved_gb_model.fit(X_train_smote, y_train_smote)

# Predictions
improved_gb_pred = improved_gb_model.predict(X_test)
improved_gb_prob = improved_gb_model.predict_proba(X_test)[:, 1]

print("\n===== IMPROVED GRADIENT BOOSTING =====")

print("Accuracy :",
    accuracy_score(y_test, improved_gb_pred))

print("Precision:",
    precision_score(y_test, improved_gb_pred, zero_division=0))

print("Recall   :",
    recall_score(y_test, improved_gb_pred, zero_division=0))

print("F1 Score :",
    f1_score(y_test, improved_gb_pred, zero_division=0))

print("ROC-AUC  :",
    roc_auc_score(y_test, improved_gb_prob))


import joblib

# Save the final selected model
joblib.dump(gb_model, "prostate_cancer_model.pkl")

# Save the feature names
joblib.dump(list(X.columns), "prostate_cancer_features.pkl")

print("\nFinal model saved successfully!")
print("Model file: prostate_cancer_model.pkl")
print("Features file: prostate_cancer_features.pkl")


# Feature Importance of Final Gradient Boosting Model

import matplotlib.pyplot as plt
import pandas as pd

importance = gb_model.feature_importances_

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== FEATURE IMPORTANCE =====")
print(feature_importance)

plt.figure(figsize=(10, 6))
plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")
plt.title("Prostate Cancer Prediction - Feature Importance")
plt.gca().invert_yaxis()

plt.tight_layout()
plt.show()



# The finsl Gradient Boosting model separates cancer and non-cancer 

from sklearn.metrics import roc_curve
import matplotlib.pyplot as plt

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, gb_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"Gradient Boosting (AUC = {roc_auc_score(y_test, gb_prob):.2f})")
plt.plot([0, 1], [0, 1], linestyle="--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Prostate Cancer Prediction")
plt.legend()
plt.grid()
plt.show()


# Final confusion matrix

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

# Final Gradient Boosting Confusion Matrix
cm_final = confusion_matrix(y_test, gb_pred)

print("\n===== FINAL CONFUSION MATRIX =====")
print(cm_final)

plt.figure(figsize=(7, 5))
sns.heatmap(
    cm_final,
    annot=True,
    fmt="d",
    xticklabels=["No Cancer", "Cancer"],
    yticklabels=["No Cancer", "Cancer"]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Final Gradient Boosting - Confusion Matrix")
plt.show()

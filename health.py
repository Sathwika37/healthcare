# ================================
# Healthcare Readmission Prediction
# ================================

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier

# ------------------------
# 1. LOAD DATASET
# ------------------------
df = pd.read_csv("healthcare_readmission.csv")

print("Dataset Shape:", df.shape)
print(df.head())

# ------------------------
# 2. BASIC CLEANING
# ------------------------

# Drop duplicate rows
df.drop_duplicates(inplace=True)

# Fill missing numerical values with median
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill missing categorical values with mode
cat_cols = df.select_dtypes(include=["object"]).columns
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

# ------------------------
# 3. ENCODE CATEGORICAL DATA
# ------------------------
le = LabelEncoder()

for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# ------------------------
# 4. FEATURE / TARGET SPLIT
# ------------------------
X = df.drop("Readmitted", axis=1)
y = df["Readmitted"]

# ------------------------
# 5. TRAIN-TEST SPLIT
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------
# 6. FEATURE SCALING
# ------------------------
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ------------------------
# 7. MODEL TRAINING
# ------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    random_state=42
)

model.fit(X_train, y_train)

# ------------------------
# 8. PREDICTION
# ------------------------
y_pred = model.predict(X_test)

# ------------------------
# 9. EVALUATION
# ------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ------------------------
# 10. SINGLE PATIENT PREDICTION
# ------------------------
sample_patient = X_test[0].reshape(1, -1)
prediction = model.predict(sample_patient)

print("\nSample Patient Readmission Prediction:", 
      "Yes" if prediction[0] == 1 else "No")
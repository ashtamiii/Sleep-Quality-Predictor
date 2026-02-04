import pandas as pd
import numpy as np
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load dataset
df = pd.read_csv("data/sleep_data.csv")

# Drop unnecessary columns
df.drop(columns=["Person ID", "Blood Pressure"], inplace=True)

# Convert Quality of Sleep into classes
def sleep_label(q):
    if q >= 7:
        return "Good"
    elif q >= 5:
        return "Average"
    else:
        return "Poor"

df["Sleep_Quality_Label"] = df["Quality of Sleep"].apply(sleep_label)
df.drop(columns=["Quality of Sleep"], inplace=True)

# Encode categorical columns
categorical_cols = ["Gender", "Occupation", "BMI Category", "Sleep Disorder"]

encoder = LabelEncoder()
for col in categorical_cols:
    df[col] = encoder.fit_transform(df[col])

# Encode target
df["Sleep_Quality_Label"] = encoder.fit_transform(df["Sleep_Quality_Label"])

# Split features and target
X = df.drop("Sleep_Quality_Label", axis=1)
y = df["Sleep_Quality_Label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Evaluate
pred = model.predict(X_test)
accuracy = accuracy_score(y_test, pred)

print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save model
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/sleep_model.pkl")

print(" Model saved successfully")

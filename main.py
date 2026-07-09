import pandas as pd

columns = [
    "Pregnancies",
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI",
    "DiabetesPedigreeFunction",
    "Age",
    "Outcome"
]

df = pd.read_csv("diabetes.csv",)
print(df.columns)

print("First 5 Rows:")
print(df.head())
print(df.columns)
print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())
import matplotlib.pyplot as plt

# Histogram of Glucose
plt.figure(figsize=(8,5))
plt.hist(df["Glucose"], bins=20)
plt.title("Glucose Distribution")
plt.xlabel("Glucose Level")
plt.ylabel("Number of Patients")
plt.show()

# Diabetes Count
plt.figure(figsize=(6,4))
df["Outcome"].value_counts().plot(kind="bar")
plt.title("Diabetes Outcome")
plt.xlabel("Outcome (0 = No Diabetes, 1 = Diabetes)")
plt.ylabel("Count")
plt.show()
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix

# Features (Input)
X = df.drop("Outcome", axis=1)

# Target (Output)
y = df["Outcome"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create model
model = LogisticRegression(max_iter=1000)

# Train model
model.fit(X_train, y_train)

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\nModel Accuracy:", accuracy)

# Confusion Matrix
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# New Patient Data
new_patient = [[2, 120, 70, 20, 79, 25.5, 0.35, 30]]

prediction = model.predict(new_patient)

if prediction[0] == 1:
    print("\nPrediction: Diabetic")
else:
    print("\nPrediction: Not Diabetic")
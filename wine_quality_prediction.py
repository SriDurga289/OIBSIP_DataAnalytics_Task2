# Wine Quality Prediction using Machine Learning

# Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Machine Learning libraries
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# ----------------------------
# 1. Load Dataset
# ----------------------------

df = pd.read_csv("WineQT.csv")

print("First 5 Rows:")
print(df.head())


# ----------------------------
# 2. Dataset Information
# ----------------------------

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
print(df.info())


# ----------------------------
# 3. Check Missing Values
# ----------------------------

print("\nMissing Values:")
print(df.isnull().sum())


# ----------------------------
# 4. Correlation Heatmap
# ----------------------------

plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()


# ----------------------------
# 5. Wine Quality Distribution
# ----------------------------

plt.figure(figsize=(8,5))
sns.countplot(x="quality", data=df)
plt.title("Wine Quality Distribution")
plt.xlabel("Quality")
plt.ylabel("Count")
plt.show()


# ----------------------------
# 6. Alcohol vs Quality
# ----------------------------

plt.figure(figsize=(8,5))
sns.barplot(x="quality", y="alcohol", data=df)
plt.title("Alcohol vs Wine Quality")
plt.show()


# ----------------------------
# 7. Prepare Data
# ----------------------------

# Features
X = df.drop("quality", axis=1)

# Target
y = df["quality"]


# ----------------------------
# 8. Split Dataset
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)


# ----------------------------
# 9. Random Forest Classifier
# ----------------------------

rf = RandomForestClassifier(random_state=42)

rf.fit(X_train, y_train)

rf_pred = rf.predict(X_test)

rf_accuracy = accuracy_score(y_test, rf_pred)

print("\nRandom Forest Accuracy:")
print(rf_accuracy)


# ----------------------------
# 10. SGD Classifier
# ----------------------------

sgd = SGDClassifier(random_state=42)

sgd.fit(X_train, y_train)

sgd_pred = sgd.predict(X_test)

sgd_accuracy = accuracy_score(y_test, sgd_pred)

print("\nSGD Classifier Accuracy:")
print(sgd_accuracy)


# ----------------------------
# 11. Support Vector Classifier
# ----------------------------

svc = SVC()

svc.fit(X_train, y_train)

svc_pred = svc.predict(X_test)

svc_accuracy = accuracy_score(y_test, svc_pred)

print("\nSupport Vector Classifier Accuracy:")
print(svc_accuracy)


# ----------------------------
# 12. Accuracy Comparison
# ----------------------------

results = pd.DataFrame({
    "Model": [
        "Random Forest",
        "SGD Classifier",
        "Support Vector Classifier"
    ],
    "Accuracy": [
        rf_accuracy,
        sgd_accuracy,
        svc_accuracy
    ]
})

print("\nModel Comparison:")
print(results)


# ----------------------------
# 13. Best Model Evaluation
# ----------------------------

print("\nRandom Forest Classification Report:")
print(classification_report(y_test, rf_pred))


print("\nConfusion Matrix:")
print(confusion_matrix(y_test, rf_pred))


# ----------------------------
# 14. Final Message
# ----------------------------

print("\nWine Quality Prediction Project Completed Successfully!")
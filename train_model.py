# Train the final app model using the same Titanic data and feature order as Project 04.
# Run this script in an environment with internet access the first time the dataset is fetched.
import joblib
import pandas as pd
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["pclass", "sex", "age", "fare"]
df = sns.load_dataset("titanic")[["survived", *FEATURES]].dropna().copy()
df["sex"] = (df["sex"] == "female").astype(int)

X = df[FEATURES]
y = df["survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = DecisionTreeClassifier(max_depth=4, random_state=42)
model.fit(X_train, y_train)
joblib.dump(model, "model.joblib")
print("Saved model.joblib from the Titanic dataset.")

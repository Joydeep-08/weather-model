import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder
import pickle

# ─────────────────────────────────────────
# 1. Load dataset
# ─────────────────────────────────────────
df = pd.read_csv("weather_dataset.csv")

# Map the actual CSV columns to the 6 features your form uses
# We average the 9am/3pm readings to get a single daily value
df["Humidity"]   = (df["Humidity9am"]  + df["Humidity3pm"])  / 2
df["Pressure"]   = (df["Pressure9am"]  + df["Pressure3pm"])  / 2
df["WindSpeed"]  = (df["WindSpeed9am"] + df["WindSpeed3pm"]) / 2
df["CloudCover"] = (df["Cloud9am"]     + df["Cloud3pm"])     / 2

features = ["MinTemp", "MaxTemp", "Humidity", "Pressure", "WindSpeed", "CloudCover"]
target   = "RainTomorrow"

# Drop rows with missing values in our columns
df = df[features + [target]].dropna()

# Encode target: Yes → 1, No → 0
le = LabelEncoder()
df[target] = le.fit_transform(df[target])

X = df[features]
y = df[target]

# ─────────────────────────────────────────
# 2. Split into train / test
# ─────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ─────────────────────────────────────────
# 3. Train Random Forest model
# ─────────────────────────────────────────
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ─────────────────────────────────────────
# 4. Evaluate
# ─────────────────────────────────────────
y_pred = model.predict(X_test)
print("Accuracy:", round(accuracy_score(y_test, y_pred) * 100, 2), "%")
print("\nDetailed Report:")
print(classification_report(y_test, y_pred, target_names=["No Rain", "Rain"]))

# ─────────────────────────────────────────
# 5. Save trained model
# ─────────────────────────────────────────
with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("\nModel saved as model.pkl ✓")
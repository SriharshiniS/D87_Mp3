import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
data = pd.read_csv("machine_data.csv")

# Features & target
X = data.drop("Failure", axis=1)
y = data["Failure"]

# Train model
model = RandomForestClassifier()
model.fit(X, y)

# Save model
joblib.dump(model, "machine_model.pkl")

print("Model trained & saved!")
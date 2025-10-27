import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# ---------------------------
# Load dataset
# ---------------------------
file_name = "copy of water_data 1.csv"
data = pd.read_csv(file_name)

# ---------------------------
# Select 6 input features and target
# ---------------------------
features = ['pH', 'E.C', 'TDS', 'Na', 'K', 'Ca']
target = 'T.H'

# Drop missing values
data = data[features + [target]].dropna()

# ---------------------------
# Split data
# ---------------------------
X = data[features]
y = data[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# ---------------------------
# Scale features
# ---------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------
# Train model
# ---------------------------
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

# ---------------------------
# Evaluate model
# ---------------------------
y_pred = model.predict(X_test_scaled)
print("✅ Model trained successfully!")
print("R² Score:", r2_score(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))

# ---------------------------
# Save model and scaler
# ---------------------------
joblib.dump(model, 'hydro_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("✅ Model and Scaler saved successfully!")

# ---------------------------
# Exampl

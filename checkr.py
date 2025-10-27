import joblib

scaler = joblib.load('scaler.pkl')
print("✅ Scaler expects features:", scaler.n_features_in_)

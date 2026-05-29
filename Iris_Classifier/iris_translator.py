import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler

# =========================
# Load dataset
# =========================
data = load_iris()
X = data.data
y = data.target

# =========================
# Normalize (same as training)
# =========================
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# Voltage mapping
# =========================
VREF = 1.0   # keep 0–1 domain (recommended)
# If you want hardware-like:
# VREF = 2.5

X_voltage = X_scaled * VREF

# =========================
# Save
# =========================
np.savez(
    "iris_voltage_data.npz",
    X_voltage=X_voltage,
    y=y,
    X_min=scaler.data_min_,
    X_max=scaler.data_max_
)

print("Saved: iris_voltage_data.npz")
print("Shape:", X_voltage.shape)
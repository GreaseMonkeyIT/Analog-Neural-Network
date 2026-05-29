import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

# ==============================
# Load dataset
# ==============================
data = load_iris()
X = data.data
y = data.target

# ==============================
# Normalize (0–1)
# ==============================
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

X_min = scaler.data_min_
X_max = scaler.data_max_

# ==============================
# Train-test split
# ==============================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)

X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)
y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

# ==============================
# Model (ANALOG-FRIENDLY)
# ==============================
class IrisNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(4, 6)
        self.act = nn.Tanh()
        self.fc2 = nn.Linear(6, 3)

    def forward(self, x):
        x = self.fc1(x)

        # scale before tanh → prevents saturation
        x = 0.7 * x

        x = self.act(x)

        x = self.fc2(x)   # IMPORTANT: keep linear
        return x

model = IrisNN()

# ==============================
# Training (STABILIZED)
# ==============================
criterion = nn.CrossEntropyLoss()

optimizer = optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=1e-3   # L2 regularization (IMPORTANT)
)

for epoch in range(800):   # slightly reduced (converges faster)
    optimizer.zero_grad()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    loss.backward()
    optimizer.step()

# ==============================
# Accuracy
# ==============================
with torch.no_grad():
    train_preds = model(X_train).argmax(dim=1)
    test_preds = model(X_test).argmax(dim=1)

    train_acc = (train_preds == y_train).float().mean()
    test_acc = (test_preds == y_test).float().mean()

print("Train Accuracy:", train_acc.item())
print("Test Accuracy :", test_acc.item())

# ==============================
# Extract weights
# ==============================
W1 = model.fc1.weight.detach().numpy()
b1 = model.fc1.bias.detach().numpy()

W2 = model.fc2.weight.detach().numpy()
b2 = model.fc2.bias.detach().numpy()

print("\nW1:\n", W1)
print("\nb1:\n", b1)
print("\nW2:\n", W2)
print("\nb2:\n", b2)

# ==============================
# Save everything
# ==============================
np.savez("iris_weights.npz",
         W1=W1, b1=b1,
         W2=W2, b2=b2,
         X_min=X_min,
         X_max=X_max)
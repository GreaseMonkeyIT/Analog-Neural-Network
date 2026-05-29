import torch
import torch.nn as nn
import torch.optim as optim

# XOR dataset
X = torch.tensor([
    [0., 0.],
    [0., 1.],
    [1., 0.],
    [1., 1.]
])

y = torch.tensor([
    [0.],
    [1.],
    [1.],
    [0.]
])

# Model
model = nn.Sequential(
    nn.Linear(2, 3),
    nn.Tanh(),
    nn.Linear(3, 1),
    nn.Sigmoid()
)

optimizer = optim.Adam(model.parameters(), lr=0.05)
loss_fn = nn.BCELoss()

# Training
for epoch in range(2000):
    pred = model(X)
    loss = loss_fn(pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(epoch, loss.item())

# Test
with torch.no_grad():
    pred = model(X)
    print("\nFinal Predictions:")
    print(pred)

# Print weights (IMPORTANT for SPICE mapping)
print("\nWeights and Biases:")
for name, param in model.named_parameters():
    print(name, param.data)
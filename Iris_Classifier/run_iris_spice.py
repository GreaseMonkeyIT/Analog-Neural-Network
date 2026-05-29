import numpy as np
import subprocess
import torch
from sklearn.datasets import load_iris
from sklearn.preprocessing import MinMaxScaler
import os

# =========================
# Load data
# =========================
data = load_iris()
X = data.data
y = data.target

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)

# =========================
# Load weights
# =========================
w = np.load("iris_weights.npz")
W1, b1 = w["W1"], w["b1"]
W2, b2 = w["W2"], w["b2"]

# =========================
# Torch reference
# =========================
class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(4,6)
        self.act = torch.nn.Tanh()
        self.fc2 = torch.nn.Linear(6,3)

    def forward(self,x):
        return self.fc2(self.act(0.7 * self.fc1(x)))

model = Net()
model.fc1.weight.data = torch.tensor(W1)
model.fc1.bias.data   = torch.tensor(b1)
model.fc2.weight.data = torch.tensor(W2)
model.fc2.bias.data   = torch.tensor(b2)
model.eval()

# =========================
# Expression builder
# =========================
def expr(w, nodes, b):
    return " + ".join([f"({wi})*V({ni},0)" for wi,ni in zip(w,nodes)]) + f" + ({b})"

# =========================
# Build SPICE inline
# =========================
def build_netlist(x):

    net = "* iris\n"

    # inputs
    for i in range(4):
        net += f"Vx{i} x{i} 0 DC {x[i]}\n"

    # hidden
    for i in range(6):
        e = expr(W1[i], [f"x{j}" for j in range(4)], b1[i])
        net += f"Bz{i} z{i} 0 V = {e}\n"
        net += f"Bh{i} h{i} 0 V = tanh(0.7*V(z{i},0))\n"

    # output
    for i in range(3):
        e = expr(W2[i], [f"h{j}" for j in range(6)], b2[i])
        net += f"By{i} y{i} 0 V = {e}\n"

    # output ONLY y's
    net += """
.option filetype=ascii
.control
op
wrdata out.txt V(y0) V(y1) V(y2)
quit
.endc
.end
"""
    return net

# =========================
# Run SPICE
# =========================
def run_spice(x):

    if os.path.exists("out.txt"):
        os.remove("out.txt")

    with open("temp.cir","w") as f:
        f.write(build_netlist(x))

    subprocess.run(["ngspice","-b","temp.cir"],
                   stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL)

    data = np.loadtxt("out.txt")

    return data[-1]  # last line = y0,y1,y2

# =========================
# Test
# =========================
for i in range(5):

    x = X_scaled[i]

    t = model(torch.tensor(x,dtype=torch.float32)).detach().numpy()
    s = run_spice(x)

    print("\nSample", i)
    print("Torch :", t)
    print("SPICE :", s)
    print("Error :", np.abs(t-s))
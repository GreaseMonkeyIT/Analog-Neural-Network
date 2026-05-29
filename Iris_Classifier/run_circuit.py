import numpy as np
import subprocess
import os

# =========================
# XOR-style parser (unchanged)
# =========================
def parse_ngspice_ascii_raw(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    n_vars = None
    var_names = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("No. Variables:"):
            n_vars = int(line.split(":")[1])

        elif line.startswith("Variables:"):
            for j in range(1, n_vars + 1):
                parts = lines[i + j].strip().split()
                var_names.append(parts[1])
            i += n_vars

        elif line.startswith("Values:"):
            i += 1
            break

        i += 1

    data = []

    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        parts = line.split()

        if len(parts) >= 2:
            row = [float(parts[1])]

            for k in range(1, n_vars):
                i += 1
                row.append(float(lines[i].strip()))

            data.append(row)

        i += 1

    data = np.array(data)

    result = {}
    for idx, name in enumerate(var_names):
        result[name] = data[:, idx]

    return result


# =========================
# Load dataset
# =========================
data = np.load("iris_voltage_data.npz")
X = data["X_voltage"]
y_true = data["y"]

SPICE_FILE = "iris_nn_circuit.spice"


# =========================
# Inject inputs
# =========================
def inject_inputs(x):

    with open(SPICE_FILE, "r") as f:
        lines = f.readlines()

    new_lines = []

    for line in lines:
        if line.startswith("V1 "):
            new_lines.append(f"V1 x1 0 DC {x[0]}\n")
        elif line.startswith("V2 "):
            new_lines.append(f"V2 x2 0 DC {x[1]}\n")
        elif line.startswith("V3 "):
            new_lines.append(f"V3 x3 0 DC {x[2]}\n")
        elif line.startswith("V4 "):
            new_lines.append(f"V4 x4 0 DC {x[3]}\n")
        else:
            new_lines.append(line)

    with open("temp.spice", "w") as f:
        f.writelines(new_lines)


# =========================
# Run SPICE + parse output
# =========================
def run_spice():

    if os.path.exists("out.txt"):
        os.remove("out.txt")

    subprocess.run(
        ["ngspice", "-b", "temp.spice"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )

    if not os.path.exists("out.txt"):
        raise RuntimeError("out.txt not created")

    data = parse_ngspice_ascii_raw("out.txt")

    # robust key handling
    key_map = {k.lower(): k for k in data.keys()}

    return np.array([
        data[key_map['v(out0)']][0],
        data[key_map['v(out1)']][0],
        data[key_map['v(out2)']][0]
    ])


# =========================
# Inference loop
# =========================
preds = []

for i in range(len(X)):

    inject_inputs(X[i])
    out = run_spice()

    pred = np.argmax(out)
    preds.append(pred)

    print(f"{i:3d} | OUT={out} | Pred={pred} | True={y_true[i]}")

preds = np.array(preds)
accuracy = np.mean(preds == y_true)

print("\nFinal Accuracy:", accuracy)
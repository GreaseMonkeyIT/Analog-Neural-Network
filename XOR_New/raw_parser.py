import numpy as np

def parse_ngspice_ascii_raw(filepath):
    with open(filepath, 'r') as f:
        lines = f.readlines()

    # --- Step 1: find metadata ---
    n_vars = None
    n_points = None
    var_names = []

    i = 0
    while i < len(lines):
        line = lines[i].strip()

        if line.startswith("No. Variables:"):
            n_vars = int(line.split(":")[1])

        elif line.startswith("No. Points:"):
            n_points = int(line.split(":")[1])

        elif line.startswith("Variables:"):
            for j in range(1, n_vars + 1):
                parts = lines[i + j].strip().split()
                var_names.append(parts[1])  # e.g., time, v(a), etc.
            i += n_vars

        elif line.startswith("Values:"):
            i += 1
            break

        i += 1

    # --- Step 2: parse values ---
    data = []

    while i < len(lines):
        line = lines[i].strip()

        if not line:
            i += 1
            continue

        parts = line.split()

        # First line: index + first value
        if len(parts) >= 2:
            row = [float(parts[1])]

            # Next (n_vars - 1) lines contain remaining values
            for k in range(1, n_vars):
                i += 1
                row.append(float(lines[i].strip()))

            data.append(row)

        i += 1

    data = np.array(data)

    # --- Step 3: map to dictionary ---
    result = {}
    for idx, name in enumerate(var_names):
        result[name] = data[:, idx]

    return result


# ===== Usage =====

data = parse_ngspice_ascii_raw("neuron_o.txt")

# Auto-detect axis
if 'time' in data:
    x_axis = data['time']
elif 'v(v-sweep)' in data:
    x_axis = data['v(v-sweep)']
else:
    raise KeyError("No valid axis found")

va   = data['v(a)']
vb   = data['v(b)']
vout = data['v(out)']

print("Samples:", len(x_axis))
print("Vout range:", vout.min(), vout.max())

import matplotlib.pyplot as plt

plt.scatter(va, vb, c=vout, cmap='viridis')
plt.colorbar(label='Vout')
plt.xlabel('Va')
plt.ylabel('Vb')
plt.title('Neuron Output Surface')
plt.show()
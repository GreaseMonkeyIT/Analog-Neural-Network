# Analog Neural Network — XOR & Iris Classifier

A hardware implementation of neural networks using analog circuits. Weights are trained in software (PyTorch), then mapped directly to resistor networks and op-amp behavioral sources in SPICE — no digital compute involved in inference.

**1st Prize — GENESIS 2026**

---

## Concept

A digital neural network computes `output = activation(W·x + b)`. An analog circuit can do the same thing:

- **Weighted sum** → resistor network (Kirchhoff's current law)
- **Negative weights** → voltage inverter (E-source)
- **Bias** → DC voltage source through a resistor
- **Activation (tanh)** → behavioral voltage source: `V = tanh(k · V(SUM))`

The result is a network where inference is computed passively in silicon — no clock, no ADC, no processor.

---

## Projects

### XOR (`XOR_New/`)

A 2→3→1 network trained to compute XOR.

**Training (`xor_train.py`)**
- Framework: PyTorch
- Architecture: `Linear(2,3) → Tanh → Linear(3,1) → Sigmoid`
- Loss: BCELoss, Optimizer: Adam (lr=0.05), Epochs: 2000

**Circuit**
- Individual neuron SPICE files: `neuron_l1_h1.spice`, `neuron_l1_h2.spice`, `neuron_l1_h3.spice`, `neuron_o.spice`
- Final assembled network: `neuron_main.net`
- The early neuron files use a 0–5V input domain (preliminary, pre-normalization). The final assembled circuit uses a normalized 0–1V domain.
- Visualization scripts: `visualizer.py`, `visualizer_app.py`

---

### Iris Classifier (`Iris_Classifier/`)

A 4→6→3 network trained on the UCI Iris dataset (3-class classification).

**Training (`nn_model.py`)**
- Framework: PyTorch + scikit-learn
- Architecture: `Linear(4,6) → scale(0.7) → Tanh → Linear(6,3)`
- The 0.7 pre-scaling before tanh keeps pre-activations in the linear region and prevents saturation
- Output layer is linear (logits) — CrossEntropyLoss handles softmax internally
- Inputs normalized to 0–1 via MinMaxScaler; normalization parameters saved alongside weights

**Weight export**
- `iris_weights.npz` — W1, b1, W2, b2, X_min, X_max
- `numpy_converter.py` — exports weights to CSV for manual circuit entry
- `iris_translator.py` — maps dataset inputs to 0–1V voltage range (VREF=1.0)

**Circuit (`iris_nn_circuit.spice`)**
- 6 hidden neurons, each with 4 resistor inputs + 1 bias resistor (5kΩ reference)
- Resistor values derived from trained weights: `R = 1 / |w|` (scaled to practical range)
- Negative weights: E-source inverter before the resistor
- Hidden activation: `V = 2.5 + 2.5 * tanh(0.5 * V(SUM))` — outputs in 0–5V range, centered at 2.5V
- Output layer: centered hidden outputs (subtract 2.5V) → weighted resistor sum → linear gain (×3)
- Simulated in ngspice

**Validation**
- `run_iris_spice.py` — builds the network as inline ngspice B-sources, runs OP analysis per sample, compares against PyTorch reference output
- `run_circuit.py` — drives `iris_nn_circuit.spice` with all 150 samples, reports full dataset accuracy

---

## File Structure

```
ANN/
├── XOR_New/
│   ├── xor_train.py              # PyTorch training
│   ├── neuron_l1_h1.spice        # Hidden neuron H1 (standalone test)
│   ├── neuron_l1_h2.spice        # Hidden neuron H2 (standalone test)
│   ├── neuron_l1_h3.spice        # Hidden neuron H3 (standalone test)
│   ├── neuron_o.spice            # Output neuron + full assembled sweep
│   ├── neuron_main.net           # Complete XOR network netlist
│   ├── raw_parser.py             # Parses ngspice ASCII .raw files
│   ├── visualizer.py             # Static output plot
│   └── visualizer_app.py         # Interactive sweep visualizer
│
└── Iris_Classifier/
    ├── nn_model.py               # PyTorch training
    ├── iris_translator.py        # Maps inputs to voltage domain
    ├── numpy_converter.py        # Exports weights to CSV
    ├── iris_nn_circuit.spice     # Full analog circuit (resistor network)
    ├── run_iris_spice.py         # B-source behavioral validation
    ├── run_circuit.py            # Full accuracy test on circuit
    ├── iris_weights.npz          # Saved weights + normalization params
    ├── iris_voltage_data.npz     # Voltage-mapped input dataset
    ├── iris_weights/             # Per-matrix CSV weight files
    └── iris_voltage/             # Per-split CSV voltage data
```

---

## Dependencies

```
torch
numpy
scikit-learn
ngspice        # for running .spice files
```

Install Python deps:
```bash
pip install torch numpy scikit-learn
```

---

## Running

**Train XOR:**
```bash
cd XOR_New
python xor_train.py
```

**Train Iris + export weights:**
```bash
cd Iris_Classifier
python nn_model.py
python iris_translator.py
```

**Validate against behavioral SPICE:**
```bash
cd Iris_Classifier
python run_iris_spice.py      # first 5 samples, prints torch vs SPICE error
```

**Full circuit accuracy:**
```bash
cd Iris_Classifier
python run_circuit.py         # all 150 samples against iris_nn_circuit.spice
```

import numpy as np
import matplotlib.pyplot as plt
import subprocess
import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.patches as patches

SPICE_FILE = "neuron_o_visual.spice"
DATA_FILE = "neuron_sweep.txt"

# ==============================
# Run SPICE
# ==============================
def run_spice():
    subprocess.run(["ngspice", "-b", SPICE_FILE], stdout=subprocess.DEVNULL)

# ==============================
# Load data
# ==============================
def load_data():
    data = np.loadtxt(DATA_FILE, skiprows=1)

    return {
        "Va": data[:,1],
        "Vb": data[:,2],
        "h1": data[:,3],
        "h2": data[:,4],
        "h3": data[:,5],
        "o":  data[:,6],
    }

# ==============================
# Grid prep
# ==============================
def prepare_grids():
    global grids, A_vals, B_vals

    Va = current_data["Va"]
    Vb = current_data["Vb"]

    A_vals = np.unique(Va)
    B_vals = np.unique(Vb)

    grids = {}
    for key in ["h1","h2","h3","o"]:
        Z = current_data[key]
        grids[key] = Z.reshape(len(A_vals), len(B_vals))

# ==============================
# Plot 4 panels
# ==============================
def plot_all():
    global axes, images, highlight_boxes

    fig.clear()

    keys = ["h1","h2","h3","o"]
    titles = ["H1","H2","H3","OUT"]

    axes = []
    images = {}
    highlight_boxes = {}

    for i, key in enumerate(keys):
        ax = fig.add_subplot(2,2,i+1)
        axes.append(ax)

        Zg = grids[key]

        im = ax.imshow(
            Zg,
            origin='lower',
            extent=[B_vals.min()*5, B_vals.max()*5,
                    A_vals.min()*5, A_vals.max()*5],
            aspect='equal'
        )

        ax.set_box_aspect(1)
        ax.set_title(titles[i])
        ax.set_xlabel("Vb (V)")
        ax.set_ylabel("Va (V)")
        
        images[key] = im

        # empty rectangle placeholder
        rect = patches.Rectangle((0,0), 0, 0,
                                 linewidth=2,
                                 edgecolor='white',
                                 facecolor='none')
        ax.add_patch(rect)
        highlight_boxes[key] = rect

    fig.tight_layout()
    canvas.draw()

# ==============================
# Find nearest grid index
# ==============================
def get_index(A, B):
    i = np.argmin(np.abs(A_vals - A))
    j = np.argmin(np.abs(B_vals - B))
    return i, j

# ==============================
# Update highlight
# ==============================
def update_highlight(A, B):
    i = np.argmin(np.abs(A_vals - A))
    j = np.argmin(np.abs(B_vals - B))

    # grid spacing
    dA = (A_vals[1] - A_vals[0]) * 5
    dB = (B_vals[1] - B_vals[0]) * 5

    # shift from center → bottom-left corner
    A_edge = (A_vals[i] * 5) - dA/2
    B_edge = (B_vals[j] * 5) - dB/2

    for rect in highlight_boxes.values():
        rect.set_xy((B_edge, A_edge))
        rect.set_width(dB)
        rect.set_height(dA)

    canvas.draw_idle()

# ==============================
# Lookup
# ==============================
def lookup(A, B):
    Va = current_data["Va"]
    Vb = current_data["Vb"]

    dist = (Va - A)**2 + (Vb - B)**2
    idx = np.argmin(dist)

    return current_data["o"][idx]

# ==============================
# Run + Evaluate
# ==============================
def run_and_eval():
    global current_data

    if current_data is None:
        run_spice()
        current_data = load_data()
        prepare_grids()
        plot_all()

    A = slider_A.get()
    B = slider_B.get()

    Vout = lookup(A, B)

    # convert to volts
    A_v = A * 5
    B_v = B * 5

    output_label.config(
        text=f"Va = {A_v:.2f} V\nVb = {B_v:.2f} V\nVout = {Vout:.3f} V"
    )

    update_highlight(A, B)

# ==============================
# UI Layout
# ==============================
root = tk.Tk()
root.title("Analog NN Visualizer")

# ---- Main split ----
main_frame = tk.Frame(root)
main_frame.pack(fill="both", expand=True)

left_frame = tk.Frame(main_frame)
left_frame.pack(side="left", fill="y", padx=10)

right_frame = tk.Frame(main_frame)
right_frame.pack(side="right", fill="both", expand=True)

# ---- Left panel ----
slider_A = tk.Scale(left_frame, from_=0, to=1, resolution=0.01,
                    orient="horizontal", label="Va (0–1)")
slider_B = tk.Scale(left_frame, from_=0, to=1, resolution=0.01,
                    orient="horizontal", label="Vb (0–1)")

slider_A.pack(fill="x")
slider_B.pack(fill="x")

run_btn = tk.Button(left_frame, text="Run + Evaluate", command=run_and_eval)
run_btn.pack(pady=10)

output_label = tk.Label(left_frame, text="Press Run", justify="left")
output_label.pack()

# ---- Plot area ----
fig = plt.figure(figsize=(6,6))
canvas = FigureCanvasTkAgg(fig, master=right_frame)
canvas.get_tk_widget().pack(fill="both", expand=True)

# ==============================
# Globals
# ==============================
current_data = None
grids = {}
axes = []
images = {}
highlight_boxes = {}

# ==============================
# Run
# ==============================
root.mainloop()
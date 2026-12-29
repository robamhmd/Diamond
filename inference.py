"""Run the saved Keras model with NumPy, so the online app does not need TensorFlow."""
import io
import zipfile

import h5py
import numpy as np

LAYERS = ["dense", "dense_1", "dense_2", "dense_3"]  # 128, 64, 32, 1 neurons


def load_weights(path):
    """A .keras file is a zip archive; read the trained weights stored inside it."""
    with zipfile.ZipFile(path) as archive:
        data = io.BytesIO(archive.read("model.weights.h5"))
    with h5py.File(data, "r") as f:
        return [(f[f"layers/{n}/vars/0"][()], f[f"layers/{n}/vars/1"][()]) for n in LAYERS]


def forward(weights, x):
    """ReLU after each hidden layer, linear output (same as the Keras model)."""
    for kernel, bias in weights[:-1]:
        x = np.maximum(x @ kernel + bias, 0)
    kernel, bias = weights[-1]
    return x @ kernel + bias

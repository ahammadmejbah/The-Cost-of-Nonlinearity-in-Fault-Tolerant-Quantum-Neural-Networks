"""Number formats of the released circuits and the ideal functions they approximate."""
import numpy as np

from .qasm import register_value

IDEAL = {
    "sigmoid": lambda x: 1.0 / (1.0 + np.exp(-x)),
    "tanh": np.tanh,
    "relu": lambda x: np.maximum(x, 0.0),
}


def function_of(name):
    """The activation a circuit implements, from its file name (sigmoid_..., tanh_..., relu_...)."""
    fn = name.split("_")[0]
    if fn not in IDEAL:
        raise ValueError(f"unknown activation in file name: {name}")
    return fn


def decode(circuit, state):
    """Input and output of a simulated circuit as real numbers, for every input.

    The format follows Sec. 3 of the paper: the input is an n-bit two's-complement
    register with f = n - 6 fractional bits. The output register is read as
      - ReLU: unsigned, with the input's f fractional bits;
      - sigmoid: unsigned, every bit fractional (P = width);
      - tanh with an out_sign qubit: two's complement of (out_sign, out), P = width
        (Lemma 3: appending the sign gives -y - ulp);
      - tanh without one (hard and table circuits): two's complement of out, P = width - 1.
    """
    x_reg = circuit.registers["x"]
    n = len(x_reg)
    f = n - 6
    x = register_value(state, x_reg, signed=True) / 2.0 ** f
    out_reg = circuit.registers["out"]
    w = len(out_reg)
    fn = function_of(circuit.name)
    if fn == "relu":
        y = register_value(state, out_reg) / 2.0 ** f
    elif fn == "sigmoid":
        y = register_value(state, out_reg) / 2.0 ** w
    elif "out_sign" in circuit.registers:
        y = register_value(state, out_reg) / 2.0 ** w - register_value(state, circuit.registers["out_sign"])
    else:
        y = register_value(state, out_reg, signed=True) / 2.0 ** (w - 1)
    return x, y

"""
Part 1: the learning slowdown (Chapter 3 of Nielsen's
"Neural Networks and Deep Learning").

A single sigmoid neuron with one input is trained to turn the input 1
into the output 0, using gradient descent on the quadratic cost
C = (y - a)^2 / 2 with learning rate 0.15 for 300 epochs. It starts in
two places:

    Case 1: weight 0.6, bias 0.9  -> starting output about 0.82
    Case 2: weight 2.0, bias 2.0  -> starting output about 0.98

With quadratic cost, dC/dw = (a - y) * sigma'(z) * x. When the output is
close to 1, sigma'(z) is close to 0, so the gradient is tiny and the
neuron barely learns.

The script then swaps in the cross-entropy cost (learning rate 0.005,
as in the chapter). Its gradient is dC/dw = (a - y) * x: the sigma'(z)
term cancels, so the neuron learns fastest when it is most wrong.

Results
-------
The quadratic-cost graphs match the chapter. Starting from w = 0.6,
b = 0.9, the neuron learns right away. Starting from w = b = 2.0, it is
much *more* wrong, yet after 150 epochs its cost has only dropped from
0.482 to 0.436. The cost only falls sharply around epoch 200, because
sigma'(z) is about 0 while the output is stuck near 1. Switching to
cross-entropy removes sigma'(z) from the gradient, and the cost starts
falling from the very first epoch.

Outputs: part1_learning_slowdown.png, part1_cross_entropy_fix.png

Usage:  python3 part1_learning_slowdown.py
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

X = 1.0          # the single training input
Y = 0.0          # the desired output
EPOCHS = 300
STARTS = [(0.6, 0.9), (2.0, 2.0)]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def train_neuron(w, b, eta, epochs=EPOCHS, cost="quadratic", x=X, y=Y):
    """Gradient descent on one sigmoid neuron. Returns the cost and the
    output at every epoch (epoch 0 is the starting point)."""
    costs, outputs = [], []
    for _ in range(epochs + 1):
        a = sigmoid(w * x + b)
        if cost == "quadratic":
            costs.append(0.5 * (y - a) ** 2)
            delta = (a - y) * a * (1 - a)      # (a - y) * sigma'(z)
        else:                                   # cross-entropy
            costs.append(-(y * np.log(a) + (1 - y) * np.log(1 - a)))
            delta = a - y                       # sigma'(z) cancels out
        outputs.append(a)
        w -= eta * delta * x
        b -= eta * delta
    return np.array(costs), np.array(outputs)


def plot_quadratic(runs):
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for col, ((w, b), (c, a)) in enumerate(zip(STARTS, runs)):
        axes[0, col].plot(c, color="#2e78d2", lw=2)
        axes[0, col].set_title(f"Starting weight {w}, bias {b} "
                               f"(initial output {a[0]:.2f})")
        axes[0, col].set_ylim(0, 0.5)
        axes[0, col].set_ylabel("Cost")
        axes[1, col].plot(a, color="#d1495b", lw=2)
        axes[1, col].set_ylim(0, 1)
        axes[1, col].set_ylabel("Output")
        axes[1, col].set_xlabel("Epoch")
    for ax in axes.flat:
        ax.set_xlim(0, EPOCHS)
        ax.grid(alpha=0.3)
    fig.suptitle("Learning slowdown: one sigmoid neuron, quadratic cost, "
                 "η = 0.15", fontsize=13)
    fig.tight_layout()
    path = os.path.join(HERE, "part1_learning_slowdown.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"Saved {os.path.basename(path)}")


def plot_cross_entropy(runs):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, (w, b), (c, a) in zip(axes, STARTS, runs):
        ax.plot(c, color="#2a8a57", lw=2)
        ax.set_title(f"Starting weight {w}, bias {b}")
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, EPOCHS)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Cost")
    fig.suptitle("Same neuron with cross-entropy cost, η = 0.005 — "
                 "no slowdown", fontsize=13)
    fig.tight_layout()
    path = os.path.join(HERE, "part1_cross_entropy_fix.png")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"Saved {os.path.basename(path)}")


def main():
    print("Quadratic cost, eta = 0.15")
    quad = [train_neuron(w, b, eta=0.15) for w, b in STARTS]
    for (w, b), (c, a) in zip(STARTS, quad):
        print(f"  w={w}, b={b}: output {a[0]:.3f} -> {a[-1]:.3f}, "
              f"cost {c[0]:.4f} -> {c[-1]:.4f}, "
              f"cost after 150 epochs {c[150]:.4f}")
    plot_quadratic(quad)

    print("Cross-entropy cost, eta = 0.005")
    xent = [train_neuron(w, b, eta=0.005, cost="cross-entropy")
            for w, b in STARTS]
    for (w, b), (c, a) in zip(STARTS, xent):
        print(f"  w={w}, b={b}: output {a[0]:.3f} -> {a[-1]:.3f}")
    plot_cross_entropy(xent)


if __name__ == "__main__":
    main()

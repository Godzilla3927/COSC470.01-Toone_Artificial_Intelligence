"""
Part 2: when does overfitting begin? (Chapter 3 of Nielsen's
"Neural Networks and Deep Learning").

Three networks are trained on MNIST and checked after every epoch:

    Experiment | Training data  | L2 regularization
    -----------+----------------+------------------
         A     |  1,000 images  | none (lambda = 0)
         B     |  1,000 images  | lambda = 5
         C     | 50,000 images  | lambda = 5

All three use the same settings: a 784-30-10 network (nn/network2.py),
cross-entropy cost, learning rate 0.5, mini-batch size 10, 400 epochs,
random seed 470, evaluated on the 10,000 MNIST test images.

Results
-------
                              A              B              C
    Min eval cost (epoch)     0.760 (6)      0.947 (275)    0.810 (1)
    Best test acc (epoch)     87.68% (20)    88.13% (160)   96.61% (134)
    Final test accuracy       87.12%         87.25%         95.93%
    Final training accuracy   100.00%        95.30%         96.99%
    Train acc first hits 100% epoch 19       never          never
    Final train - test gap    12.9 pts       8.1 pts        1.1 pts

Experiment A (1,000 images, no regularization): overfitting begins
around epoch 15-20. Evaluation cost bottoms out at epoch 6 (0.760) and
then climbs steadily to 1.167 at epoch 400. Test accuracy peaks at
epoch 20 (87.68%) and then drifts down slightly (87.12% at the end).
Training accuracy hits 100% at epoch 19 and stays there, while training
cost keeps falling toward 0. From about epoch 20 on, the network is
just memorizing its 1,000 images. Going by the evaluation cost,
overfitting starts even earlier, around epoch 6-15, which matches
Nielsen's point that cost and accuracy disagree a little about the
exact moment.

Experiment B (1,000 images, lambda = 5): regularization stops the
memorizing. Training accuracy never reaches 100%; it levels off around
95%, so the train-test gap shrinks from 12.9 to 8.1 points. Evaluation
cost no longer rises; it hovers around 1.0 for all 400 epochs. The
catch is noise: lambda = 5 is a heavy penalty for only 1,000 images,
because the weight decay per step, 1 - eta*lambda/n, scales with 1/n.
Test accuracy bounces around a lot (mean 85.9% +/- 1.1 over the last
100 epochs). Its best epoch (88.13%) beats A, but on average it is
similar to A. With this little data, regularization prevents
overfitting but can't make up for the missing data.

Experiment C (50,000 images, lambda = 5): essentially no overfitting.
Training accuracy (about 97%) and test accuracy (about 96%) stay within
about 1 point of each other for all 400 epochs. Test accuracy is about
9 points higher than A or B, and the curve is smooth and flat after
about epoch 20. Evaluation cost is lowest at epoch 1 (0.810) and then
stays flat at about 0.95-0.97 rather than climbing like A's. Part of
that early rise is the L2 term (lambda/2n) * sum(w^2), computed with
n = 10,000 test images, which grows as the weights settle into their
regularized size. It isn't a sign of overfitting.

Conclusion: with 1,000 training images and no regularization,
overfitting sets in after only about 15-20 epochs, the point where the
network has memorized the training set. L2 regularization keeps the
network from memorizing but doesn't add accuracy. More data is what
actually fixes the problem: with 50x more images the train/test gap
nearly disappears and accuracy jumps from about 87% to about 96%.

Outputs: part2_training_cost.png, part2_training_accuracy.png,
         part2_evaluation_cost.png, part2_evaluation_accuracy.png

Usage:  python3 part2_overfitting.py              (about 10 minutes)
        python3 part2_overfitting.py --epochs 30  (quick check)
"""

import argparse
import os
import random
import sys
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO_ROOT)

from nn import mnist_loader, network2  # noqa: E402

MNIST_PATH = os.path.join(REPO_ROOT, "nn", "mnist.pkl.gz")

EXPERIMENTS = {
    "A": {"n_train": 1000, "lmbda": 0.0, "label": "A: 1,000 images, no regularization"},
    "B": {"n_train": 1000, "lmbda": 5.0, "label": "B: 1,000 images, λ = 5"},
    "C": {"n_train": 50000, "lmbda": 5.0, "label": "C: 50,000 images, λ = 5"},
}
COLORS = {"A": "#d1495b", "B": "#2e78d2", "C": "#2a8a57"}

ETA = 0.5
MINI_BATCH = 10
HIDDEN = 30
SEED = 470


def run(name, epochs, training_data, test_data):
    cfg = EXPERIMENTS[name]
    random.seed(SEED)
    np.random.seed(SEED)
    net = network2.Network([784, HIDDEN, 10], cost=network2.CrossEntropyCost)
    print(f"\n=== Experiment {cfg['label']} | {epochs} epochs ===", flush=True)
    start = time.time()
    ec, ea, tc, ta = net.SGD(training_data[:cfg["n_train"]], epochs, MINI_BATCH, ETA,
                             lmbda=cfg["lmbda"], evaluation_data=test_data,
                             monitor_evaluation_cost=True,
                             monitor_evaluation_accuracy=True,
                             monitor_training_cost=True,
                             monitor_training_accuracy=True)
    print(f"Experiment {name} done in {time.time() - start:.0f} s", flush=True)
    return {**cfg, "n_eval": len(test_data),
            "evaluation_cost": ec, "evaluation_accuracy": ea,
            "training_cost": tc, "training_accuracy": ta}


def plot_metric(runs, key, title, ylabel, filename, percent=False, log=False):
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for name, r in runs.items():
        vals = np.array(r[key], dtype=float)
        if percent:
            n = r["n_train"] if key.startswith("training") else r["n_eval"]
            vals = 100 * vals / n
        ax.plot(range(1, len(vals) + 1), vals, label=r["label"],
                color=COLORS[name], lw=1.6)
    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel(ylabel)
    ax.set_xlim(1, max(len(r[key]) for r in runs.values()))
    if log:
        ax.set_yscale("log")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, filename), dpi=110, bbox_inches="tight")
    print(f"Saved {filename}")


def summarize(runs):
    rows = {}
    for name, r in runs.items():
        ec = np.array(r["evaluation_cost"])
        ea = 100 * np.array(r["evaluation_accuracy"]) / r["n_eval"]
        ta = 100 * np.array(r["training_accuracy"]) / r["n_train"]
        hit_100 = np.where(ta >= 100)[0]
        rows[name] = {
            "min eval cost (epoch)": f"{ec.min():.3f} ({int(ec.argmin()) + 1})",
            "final eval cost": f"{ec[-1]:.3f}",
            "best test acc (epoch)": f"{ea.max():.2f}% ({int(ea.argmax()) + 1})",
            "final test acc": f"{ea[-1]:.2f}%",
            "final train acc": f"{ta[-1]:.2f}%",
            "train acc first 100%": str(int(hit_100[0]) + 1) if len(hit_100) else "never",
            "final train-test gap": f"{ta[-1] - ea[-1]:.2f} pts",
        }
    print()
    print(f"{'':26s}" + "".join(f"{n:>16s}" for n in rows))
    for row in next(iter(rows.values())):
        print(f"{row:26s}" + "".join(f"{rows[n][row]:>16s}" for n in rows))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=400)
    args = p.parse_args()

    training_data, _, test_data = mnist_loader.load_data_wrapper(MNIST_PATH)
    training_data, test_data = list(training_data), list(test_data)

    runs = {name: run(name, args.epochs, training_data, test_data)
            for name in EXPERIMENTS}

    plot_metric(runs, "training_cost", "Cost on the training data",
                "Cost (log scale)", "part2_training_cost.png", log=True)
    plot_metric(runs, "training_accuracy", "Accuracy on the training data",
                "Accuracy (%)", "part2_training_accuracy.png", percent=True)
    plot_metric(runs, "evaluation_cost", "Cost on the evaluation (test) data",
                "Cost", "part2_evaluation_cost.png")
    plot_metric(runs, "evaluation_accuracy", "Accuracy on the evaluation (test) data",
                "Accuracy (%)", "part2_evaluation_accuracy.png", percent=True)
    summarize(runs)


if __name__ == "__main__":
    main()

"""
network2.py
~~~~~~~~~~~

An improved version of the Chapter 1 network, following Chapter 3 of
Michael Nielsen's "Neural Networks and Deep Learning":

  * cross-entropy cost (or quadratic cost, selectable)
  * L2 regularization (weight decay) controlled by ``lmbda``
  * weights initialized with variance 1/n_in
  * monitoring of cost and accuracy on the training and evaluation data
    after every epoch

The math is the same as Nielsen's network2.py, but each mini-batch is
processed as one matrix (columns = examples) instead of one example at
a time, which makes the 50,000-image experiment run many times faster.
"""

import json
import random

import numpy as np


#### Cost functions

class QuadraticCost(object):

    @staticmethod
    def fn(a, y):
        """Total cost over the columns of ``a`` / ``y``."""
        return 0.5 * np.sum((a - y) ** 2)

    @staticmethod
    def delta(z, a, y):
        """Output-layer error: (a - y) * sigma'(z)."""
        return (a - y) * sigmoid_prime(z)


class CrossEntropyCost(object):

    @staticmethod
    def fn(a, y):
        """Total cost over the columns of ``a`` / ``y``.  nan_to_num
        handles the 0 * log(0) case."""
        return np.sum(np.nan_to_num(-y * np.log(a) - (1 - y) * np.log(1 - a)))

    @staticmethod
    def delta(z, a, y):
        """Output-layer error.  The sigma'(z) term cancels, which is
        exactly why cross-entropy avoids the learning slowdown."""
        return a - y


#### Network

class Network(object):

    def __init__(self, sizes, cost=CrossEntropyCost):
        self.num_layers = len(sizes)
        self.sizes = sizes
        self.cost = cost
        self.default_weight_initializer()

    def default_weight_initializer(self):
        """Gaussian weights with mean 0 and std 1/sqrt(n_in); Gaussian
        biases with mean 0 and std 1."""
        self.biases = [np.random.randn(y, 1) for y in self.sizes[1:]]
        self.weights = [np.random.randn(y, x) / np.sqrt(x)
                        for x, y in zip(self.sizes[:-1], self.sizes[1:])]

    def feedforward(self, a):
        """Return the output for input ``a`` (a column, or a matrix
        whose columns are inputs)."""
        for b, w in zip(self.biases, self.weights):
            a = sigmoid(np.dot(w, a) + b)
        return a

    def SGD(self, training_data, epochs, mini_batch_size, eta,
            lmbda=0.0,
            evaluation_data=None,
            monitor_evaluation_cost=False,
            monitor_evaluation_accuracy=False,
            monitor_training_cost=False,
            monitor_training_accuracy=False,
            verbose=True):
        """Mini-batch stochastic gradient descent.

        ``training_data`` is a list of (x, y) with y one-hot.
        ``evaluation_data`` is a list of (x, y) with y an integer label
        (the format of MNIST validation/test data).

        Returns four per-epoch lists: evaluation cost, evaluation
        accuracy (count correct), training cost, training accuracy
        (count correct).  Lists that aren't monitored are empty."""
        training_data = list(training_data)
        n = len(training_data)
        X_train, Y_train = _stack(training_data)
        if evaluation_data is not None:
            evaluation_data = list(evaluation_data)
            X_eval, y_eval = _stack_labels(evaluation_data)
            n_eval = len(evaluation_data)

        evaluation_cost, evaluation_accuracy = [], []
        training_cost, training_accuracy = [], []
        for j in range(epochs):
            perm = np.random.permutation(n)
            for k in range(0, n, mini_batch_size):
                idx = perm[k:k + mini_batch_size]
                self.update_mini_batch(X_train[:, idx], Y_train[:, idx],
                                       eta, lmbda, n)
            msg = [f"Epoch {j + 1:3d}"]
            if monitor_training_cost:
                c = self.total_cost(X_train, Y_train, lmbda)
                training_cost.append(c)
                msg.append(f"train cost {c:.4f}")
            if monitor_training_accuracy:
                a = self.accuracy(X_train, Y_train.argmax(axis=0))
                training_accuracy.append(a)
                msg.append(f"train acc {a}/{n}")
            if monitor_evaluation_cost:
                c = self.total_cost(X_eval, _one_hot(y_eval), lmbda)
                evaluation_cost.append(c)
                msg.append(f"eval cost {c:.4f}")
            if monitor_evaluation_accuracy:
                a = self.accuracy(X_eval, y_eval)
                evaluation_accuracy.append(a)
                msg.append(f"eval acc {a}/{n_eval}")
            if verbose:
                print(" | ".join(msg), flush=True)
        return evaluation_cost, evaluation_accuracy, \
            training_cost, training_accuracy

    def update_mini_batch(self, X, Y, eta, lmbda, n):
        """One gradient step on the mini-batch whose inputs are the
        columns of ``X`` and targets the columns of ``Y``.  ``n`` is
        the size of the full training set (used by L2 decay)."""
        m = X.shape[1]
        nabla_b, nabla_w = self.backprop(X, Y)
        self.weights = [(1 - eta * (lmbda / n)) * w - (eta / m) * nw
                        for w, nw in zip(self.weights, nabla_w)]
        self.biases = [b - (eta / m) * nb
                       for b, nb in zip(self.biases, nabla_b)]

    def backprop(self, X, Y):
        """Gradients of the cost summed over the mini-batch."""
        nabla_b = [None] * len(self.biases)
        nabla_w = [None] * len(self.weights)
        activation = X
        activations = [X]
        zs = []
        for b, w in zip(self.biases, self.weights):
            z = np.dot(w, activation) + b
            zs.append(z)
            activation = sigmoid(z)
            activations.append(activation)
        delta = self.cost.delta(zs[-1], activations[-1], Y)
        nabla_b[-1] = delta.sum(axis=1, keepdims=True)
        nabla_w[-1] = np.dot(delta, activations[-2].T)
        for l in range(2, self.num_layers):
            delta = np.dot(self.weights[-l + 1].T, delta) * sigmoid_prime(zs[-l])
            nabla_b[-l] = delta.sum(axis=1, keepdims=True)
            nabla_w[-l] = np.dot(delta, activations[-l - 1].T)
        return nabla_b, nabla_w

    def accuracy(self, X, labels):
        """Number of inputs (columns of X) classified correctly."""
        return int(np.sum(self.feedforward(X).argmax(axis=0) == labels))

    def total_cost(self, X, Y, lmbda):
        """Average cost over the data set plus the L2 term
        (lambda / 2n) * sum(w^2), as in Nielsen's network2."""
        n = X.shape[1]
        cost = self.cost.fn(self.feedforward(X), Y) / n
        cost += 0.5 * (lmbda / n) * sum(np.linalg.norm(w) ** 2 for w in self.weights)
        return cost

    def save(self, filename):
        data = {"sizes": self.sizes,
                "weights": [w.tolist() for w in self.weights],
                "biases": [b.tolist() for b in self.biases],
                "cost": self.cost.__name__}
        with open(filename, "w") as f:
            json.dump(data, f)


#### Helpers

def _stack(data):
    X = np.hstack([x for x, _ in data])
    Y = np.hstack([y for _, y in data])
    return X, Y


def _stack_labels(data):
    X = np.hstack([x for x, _ in data])
    y = np.array([int(label) for _, label in data])
    return X, y


def _one_hot(labels):
    Y = np.zeros((10, len(labels)))
    Y[labels, np.arange(len(labels))] = 1.0
    return Y


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1 - s)

"""A tiny multilayer perceptron in plain Python.

Two inputs, one or two tanh hidden layers, a sigmoid output, binary
cross-entropy loss and backprop written out by hand. No numpy, no framework,
no dependencies: the whole network fits on a page, which is the point.
"""

from __future__ import annotations

import math
import random

__all__ = ["MLP", "sigmoid", "bce_loss"]


def sigmoid(z):
    """Numerically stable logistic function."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def bce_loss(p, label, eps=1e-12):
    """Binary cross-entropy for a single prediction."""
    p = min(max(p, eps), 1.0 - eps)
    return -(label * math.log(p) + (1.0 - label) * math.log(1.0 - p))


class MLP:
    """A binary classifier over the plane.

    Inputs are two coordinates, output is P(label = 1). Weights are He-scaled
    for the tanh layers, trained with minibatch SGD and momentum.
    """

    def __init__(self, hidden=(12, 12), seed=0):
        hidden = tuple(int(h) for h in hidden)
        if not hidden or any(h < 1 for h in hidden):
            raise ValueError("hidden must be one or more positive layer sizes")
        self.sizes = (2,) + hidden + (1,)
        rng = random.Random(seed)
        self.weights = []
        self.biases = []
        for fan_in, fan_out in zip(self.sizes, self.sizes[1:]):
            scale = math.sqrt(2.0 / fan_in)
            self.weights.append(
                [[rng.gauss(0.0, scale) for _ in range(fan_in)] for _ in range(fan_out)]
            )
            self.biases.append([0.0] * fan_out)
        self.velocity_w = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
        self.velocity_b = [[0.0 for _ in row] for row in self.biases]

    # -- inference ---------------------------------------------------------

    def forward(self, x, y):
        """Return every layer's activations; the last layer is [probability]."""
        acts = [x, y]
        layers = []
        last = len(self.weights) - 1
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            out = []
            for row, bias in zip(W, b):
                z = bias
                for w, a in zip(row, acts):
                    z += w * a
                out.append(sigmoid(z) if i == last else math.tanh(z))
            layers.append(out)
            acts = out
        return layers

    def predict(self, x, y):
        """P(label = 1) for a point."""
        return self.forward(x, y)[-1][0]

    def loss(self, points, labels):
        total = 0.0
        for (x, y), label in zip(points, labels):
            total += bce_loss(self.predict(x, y), label)
        return total / max(len(points), 1)

    def accuracy(self, points, labels):
        if not points:
            return 0.0
        hits = 0
        for (x, y), label in zip(points, labels):
            hits += int((self.predict(x, y) >= 0.5) == (label == 1))
        return hits / len(points)

    # -- learning ----------------------------------------------------------

    def gradients(self, x, y, label):
        """Analytic gradients for one sample: (dW, db)."""
        layers = self.forward(x, y)
        gw = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
        gb = [[0.0 for _ in row] for row in self.biases]
        # sigmoid + cross-entropy: dL/dz = p - y
        delta = [layers[-1][0] - label]
        for i in range(len(self.weights) - 1, -1, -1):
            inputs = [x, y] if i == 0 else layers[i - 1]
            for j, d in enumerate(delta):
                gb[i][j] = d
                grows = gw[i][j]
                for k, a in enumerate(inputs):
                    grows[k] = d * a
            if i > 0:
                prev = layers[i - 1]
                new_delta = []
                for k in range(len(prev)):
                    s = 0.0
                    for j, d in enumerate(delta):
                        s += self.weights[i][j][k] * d
                    new_delta.append(s * (1.0 - prev[k] * prev[k]))
                delta = new_delta
        return gw, gb

    def step(self, points, labels, lr, batch, rng, momentum=0.9):
        """One minibatch SGD step with momentum."""
        n = len(points)
        batch = max(1, min(batch, n))
        idx = rng.sample(range(n), batch)
        gw = [[[0.0 for _ in row] for row in layer] for layer in self.weights]
        gb = [[0.0 for _ in row] for row in self.biases]
        for i in idx:
            x, y = points[i]
            gwi, gbi = self.gradients(x, y, labels[i])
            for li in range(len(gw)):
                for j in range(len(gw[li])):
                    row, srow = gw[li][j], gwi[li][j]
                    for k in range(len(row)):
                        row[k] += srow[k]
                    gb[li][j] += gbi[li][j]
        scale = lr / batch
        for li in range(len(self.weights)):
            for j in range(len(self.weights[li])):
                for k in range(len(self.weights[li][j])):
                    v = momentum * self.velocity_w[li][j][k] - scale * gw[li][j][k]
                    self.velocity_w[li][j][k] = v
                    self.weights[li][j][k] += v
                v = momentum * self.velocity_b[li][j] - scale * gb[li][j]
                self.velocity_b[li][j] = v
                self.biases[li][j] += v

    def fit(self, points, labels, epochs=300, lr=0.35, batch=24, seed=0,
            every=10, on_epoch=None):
        """Train and return a history of {epoch, loss, accuracy} records."""
        rng = random.Random(seed + 7919)
        history = []
        for epoch in range(1, epochs + 1):
            self.step(points, labels, lr, batch, rng)
            if epoch % every == 0 or epoch == epochs:
                record = {
                    "epoch": epoch,
                    "loss": self.loss(points, labels),
                    "accuracy": self.accuracy(points, labels),
                }
                history.append(record)
                if on_epoch is not None:
                    on_epoch(record)
        return history

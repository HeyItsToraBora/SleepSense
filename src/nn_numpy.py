"""
A neural network written from scratch with NumPy.

This is the same network as the lecture notebook (neural_network.ipynb):
  forward propagation -> loss -> backpropagation -> update parameters
with a few upgrades so it works on real data:
  * any number of inputs / hidden neurons / outputs
  * He initialisation instead of "* 0.01" (the tiny weights are why the lecture
    XOR example got stuck at a loss of ~0.48 and predicted [0 0 1 0])
  * sigmoid output for 2 classes, softmax output for 3+ classes
  * mini-batch gradient descent + L2 regularisation
  * save()/load() so the web app can reuse the trained model
"""
import json
import numpy as np


# STEP 1: Activation functions (same as the lecture)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def relu(z):
    return np.maximum(0, z)


def softmax(z):
    z = z - z.max(axis=0, keepdims=True)          # numerical stability
    e = np.exp(z)
    return e / e.sum(axis=0, keepdims=True)


class NumpyNeuralNetwork:
    """2-layer network: input -> ReLU hidden layer -> sigmoid/softmax output.

    Data layout follows the lecture: each COLUMN is one example,
    so X has shape (n_features, m) and Y has shape (n_outputs, m).
    """

    def __init__(self, input_size, hidden_size, output_size, seed=1):
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.history = []
        # STEP 2: Initialize weights and biases (He initialisation)
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.standard_normal((hidden_size, input_size)) * np.sqrt(2 / input_size),
            "b1": np.zeros((hidden_size, 1)),
            "W2": rng.standard_normal((output_size, hidden_size)) * np.sqrt(2 / hidden_size),
            "b2": np.zeros((output_size, 1)),
        }

    # STEP 3: Forward propagation
    def forward(self, X):
        p = self.params
        Z1 = p["W1"] @ X + p["b1"]
        A1 = relu(Z1)
        Z2 = p["W2"] @ A1 + p["b2"]
        A2 = sigmoid(Z2) if self.output_size == 1 else softmax(Z2)
        return A2, (Z1, A1, A2)

    # STEP 4: Loss (binary or categorical cross-entropy)
    def loss(self, Y, A2, l2=0.0):
        m = Y.shape[1]
        A2 = np.clip(A2, 1e-12, 1 - 1e-12)
        if self.output_size == 1:
            ce = -np.sum(Y * np.log(A2) + (1 - Y) * np.log(1 - A2)) / m
        else:
            ce = -np.sum(Y * np.log(A2)) / m
        reg = l2 / (2 * m) * (np.sum(self.params["W1"] ** 2) + np.sum(self.params["W2"] ** 2))
        return ce + reg

    # STEP 5: Backpropagation (dZ2 = A2 - Y works for sigmoid+BCE and softmax+CCE)
    def backward(self, X, Y, cache, l2=0.0):
        Z1, A1, A2 = cache
        m = X.shape[1]
        W2 = self.params["W2"]
        dZ2 = A2 - Y
        dW2 = dZ2 @ A1.T / m + l2 / m * W2
        db2 = dZ2.sum(axis=1, keepdims=True) / m
        dZ1 = (W2.T @ dZ2) * (Z1 > 0)
        dW1 = dZ1 @ X.T / m + l2 / m * self.params["W1"]
        db1 = dZ1.sum(axis=1, keepdims=True) / m
        return {"dW1": dW1, "db1": db1, "dW2": dW2, "db2": db2}

    # STEP 6: Update weights and biases
    def update(self, grads, lr):
        for k in ("W1", "b1", "W2", "b2"):
            self.params[k] -= lr * grads["d" + k]

    # STEP 7: Train
    def fit(self, X, Y, epochs=2000, learning_rate=0.05, batch_size=64, l2=1e-3,
            X_val=None, Y_val=None, verbose_every=0, seed=0):
        rng = np.random.default_rng(seed)
        m = X.shape[1]
        for epoch in range(epochs):
            order = rng.permutation(m)
            for start in range(0, m, batch_size):
                idx = order[start:start + batch_size]
                A2, cache = self.forward(X[:, idx])
                grads = self.backward(X[:, idx], Y[:, idx], cache, l2)
                self.update(grads, learning_rate)
            if epoch % 10 == 0 or epoch == epochs - 1:
                row = {"epoch": epoch, "loss": float(self.loss(Y, self.forward(X)[0], l2)),
                       "acc": float(np.mean(self.predict(X) == self._labels(Y)))}
                if X_val is not None:
                    row["val_loss"] = float(self.loss(Y_val, self.forward(X_val)[0], l2))
                    row["val_acc"] = float(np.mean(self.predict(X_val) == self._labels(Y_val)))
                self.history.append(row)
                if verbose_every and epoch % verbose_every == 0:
                    print(row)
        return self

    # STEP 8: Predict
    def predict_proba(self, X):
        return self.forward(X)[0]

    def predict(self, X):
        A2 = self.predict_proba(X)
        if self.output_size == 1:
            return (A2 > 0.5).astype(int).ravel()
        return A2.argmax(axis=0)

    def _labels(self, Y):
        return Y.astype(int).ravel() if self.output_size == 1 else Y.argmax(axis=0)

    # Saving so the web app can load the trained network
    def save(self, path, extra=None):
        np.savez(path, **self.params,
                 meta=json.dumps({"sizes": [self.input_size, self.hidden_size, self.output_size],
                                  "extra": extra or {}}))

    @classmethod
    def load(cls, path):
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        net = cls(*meta["sizes"])
        for k in ("W1", "b1", "W2", "b2"):
            net.params[k] = d[k]
        net.extra = meta["extra"]
        return net


def one_hot(y, n_classes):
    Y = np.zeros((n_classes, len(y)))
    Y[np.asarray(y), np.arange(len(y))] = 1
    return Y


if __name__ == "__main__":
    # The lecture XOR example now converges.
    X = np.array([[0, 0, 1, 1], [0, 1, 0, 1]], dtype=float)
    Y = np.array([[0, 1, 1, 0]], dtype=float)
    net = NumpyNeuralNetwork(2, 8, 1).fit(X, Y, epochs=3000, learning_rate=0.1, batch_size=4, l2=0)
    print("XOR predictions:", net.predict(X), "expected:", Y.ravel().astype(int))

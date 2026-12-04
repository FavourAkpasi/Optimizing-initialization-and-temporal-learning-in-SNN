"""Linear readout on spike counts: class-weighted ridge regression, closed form.

The reservoir is frozen, so the readout is the only thing fitted. It maps the
N spike counts of a sequence to C class scores; the predicted class is the one
with the highest score.

Procedure for one run (one dataset, N, generator, seed):

    1. Split TRAIN with the seed into a fitting portion (80%) and a validation
       portion (20%), stratified by class. TEST is not touched.
    2. Standardize each neuron's spike count with the mean and std of the
       fitting portion (a neuron that never varies gets std 1).
    3. For each lambda in the grid (1e-5 ... 1e5), fit the readout on the fitting portion and
       score Macro-F1 on the validation portion. Keep the best lambda (ties go
       to the LARGER lambda, the simpler readout).
    4. That readout is evaluated once on TEST.

The closed form. With features X (n x N) plus a column of ones for the bias,
one-hot targets Y (n x C), and per-sample weights D = diag(w):

    W = (X^T D X + lambda * R)^-1  X^T D Y

R is the identity except for a 0 on the bias entry, so the bias is not shrunk.
The class weights w = n / (C * n_c) (n_c = samples of the sample's class in
the fitting portion) make every class count equally in the fit, as Macro-F1
does in the evaluation.
"""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

LAMBDAS = tuple(10.0 ** k for k in range(-5, 6))   # 1e-5 ... 1e5 (pilot: 1e-3 was hit)
VAL_FRACTION = 0.2


def stratified_split(y, seed, val_fraction=VAL_FRACTION):
    """Indices (fit, val) of a stratified split of the training set."""
    idx = np.arange(len(y))
    fit_idx, val_idx = train_test_split(idx, test_size=val_fraction,
                                        stratify=np.asarray(y), random_state=int(seed))
    return np.sort(fit_idx), np.sort(val_idx)


def class_weights(y, num_classes):
    """Per-sample weights n / (C * n_c)."""
    y = np.asarray(y)
    counts = np.bincount(y, minlength=num_classes).astype(np.float64)
    per_class = len(y) / (num_classes * np.maximum(counts, 1.0))
    return per_class[y]


class RidgeReadout:
    """Standardization + class-weighted ridge, fitted in closed form."""

    def __init__(self, lam):
        self.lam = float(lam)

    def fit(self, x, y, num_classes):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y)
        self.num_classes = num_classes
        self.mean = x.mean(axis=0)
        std = x.std(axis=0)
        self.std = np.where(std > 0, std, 1.0)

        xa = self._augment(x)                                   # (n, N+1)
        targets = np.eye(num_classes)[y]                        # (n, C)
        w = class_weights(y, num_classes)[:, None]              # (n, 1)
        reg = self.lam * np.eye(xa.shape[1])
        reg[-1, -1] = 0.0                                       # bias not shrunk
        self.weights = np.linalg.solve(xa.T @ (w * xa) + reg, xa.T @ (w * targets))
        return self

    def _augment(self, x):
        z = (np.asarray(x, dtype=np.float64) - self.mean) / self.std
        return np.hstack([z, np.ones((len(z), 1))])

    def scores(self, x):
        return self._augment(x) @ self.weights                  # (n, C)

    def predict(self, x):
        return self.scores(x).argmax(axis=1)


def classification_metrics(y_true, y_pred):
    """Macro-F1 (primary metric) and accuracy."""
    return {
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


def fit_readout(x_train, y_train, num_classes, seed, lambdas=LAMBDAS):
    """Steps 1-3: split, pick lambda on validation, return the fitted readout.

    Returns (readout, info) where info holds the chosen lambda, its validation
    Macro-F1, and the validation Macro-F1 of every lambda in the grid.
    """
    if isinstance(x_train, torch.Tensor):
        x_train = x_train.numpy()
    y_train = np.asarray(y_train)
    fit_idx, val_idx = stratified_split(y_train, seed)

    best, best_f1, val_scores = None, -1.0, {}
    for lam in lambdas:
        readout = RidgeReadout(lam).fit(x_train[fit_idx], y_train[fit_idx], num_classes)
        f1 = classification_metrics(y_train[val_idx], readout.predict(x_train[val_idx]))["macro_f1"]
        val_scores[lam] = f1
        if f1 >= best_f1:                    # >= : ties go to the larger lambda
            best, best_f1 = readout, f1

    return best, {"lambda": best.lam, "val_macro_f1": best_f1, "val_scores": val_scores}

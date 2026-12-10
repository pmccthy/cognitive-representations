"""Decoding a label (e.g. a network's variant) from one feature vector per network, balanced and with permutation tests.

Used by the decoding notebooks. Every decoder:

- draws the same number of networks from every variant (the fewest any variant has), and for a target with fewer
  classes than variants (e.g. "has a BG layer") the same number per class, spread evenly over the variants in the
  class; this is repeated `n_draws` times with different networks where some are left out;
- fits standardisation + L2 logistic regression (C = 0.1) in stratified k-fold cross-validation (k = 5, or the size
  of the smallest class if that is smaller), so every network is predicted by a model that never saw it;
- scores the recall of each class and their mean (balanced accuracy; the classes are balanced anyway), averaged
  over the draws; chance is 1 / number of classes;
- tests it against `n_perm` label shuffles: each shuffle permutes the labels within one draw (taking the draws in
  turn) and reruns the whole cross-validation. p = (1 + shuffles scoring at least the real mean) / (1 + n_perm),
  for the balanced accuracy and for each class's recall. A shuffle is one draw while the real score is a mean over
  draws, whose spread is smaller, so these p-values err on the conservative side.
"""

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.linalg import orthogonal_procrustes
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C = 0.1


def fdr(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    ranked = p[order] * len(p) / np.arange(1, len(p) + 1)
    q = np.empty_like(ranked)
    q[order] = np.minimum(np.minimum.accumulate(ranked[::-1])[::-1], 1)
    return q


def stars(q):
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def balanced_draws(y, groups, n_draws=10, seed=0):
    """Network indices for each draw: equal numbers from every group (variant), and equal numbers per class of y,
    spread as evenly as possible over the groups within each class."""
    y, groups = np.asarray(y, dtype=object), np.asarray(groups, dtype=object)
    per_group = pd.Series(groups).value_counts()
    m = per_group.min()
    classes = sorted(set(y))
    members = {c: sorted(set(groups[y == c])) for c in classes}
    n_class = min(m * len(members[c]) for c in classes)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_draws):
        idx = []
        for c in classes:
            vs = members[c]
            quota = np.full(len(vs), n_class // len(vs))
            quota[rng.choice(len(vs), n_class % len(vs), replace=False)] += 1
            for v, q in zip(vs, quota):
                idx.extend(rng.choice(np.flatnonzero(groups == v), q, replace=False))
        draws.append(np.sort(np.array(idx)))
    return draws


def _model():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=5000))


def cv_predict(features, y, seed, transform=None):
    """Cross-validated predictions. features: [networks, ...]; transform(train, test) -> (train, test) is applied
    within each fold (e.g. an alignment fitted on the training networks only)."""
    y = np.asarray(y, dtype=object)
    folds = min(5, pd.Series(y).value_counts().min())
    pred = np.empty(len(y), dtype=object)
    for train, test in StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y.astype(str)):
        a, b = features[train], features[test]
        if transform is not None:
            a, b = transform(a, b)
        model = _model().fit(a.reshape(len(a), -1), y[train].astype(str))
        pred[test] = model.predict(b.reshape(len(b), -1))
    return pred


def _recalls(y, pred, classes):
    y, pred = np.asarray(y).astype(str), np.asarray(pred).astype(str)
    return np.array([np.mean(pred[y == str(c)] == str(c)) for c in classes])


def _real(features, y, idx, seed, transform):
    return cv_predict(features[idx], y[idx], seed, transform)


def _confusion(y, pred, classes):
    """Rows: true class, columns: predicted, each row summing to 1 (the diagonal is the recalls)."""
    labels = [str(c) for c in classes]
    cm = confusion_matrix(np.asarray(y).astype(str), np.asarray(pred).astype(str), labels=labels).astype(float)
    return cm / np.maximum(cm.sum(1, keepdims=True), 1)


def _null(features, y, idx, seed, transform, classes):
    """One label shuffle: the whole cross-validation rerun; returns its row-normalised confusion matrix."""
    yp = np.random.default_rng(seed).permutation(y[idx])
    return _confusion(yp, cv_predict(features[idx], yp, seed, transform), classes)


def decode(features, labels, groups, n_perm=200, n_draws=10, transform=None, classes=None, n_jobs=-1):
    """Balanced, cross-validated decoding of labels (one per network) from features, with permutation tests.
    groups: each network's variant. classes: order of the classes in the outputs (default sorted).
    Returns a dict: accuracy (balanced, mean over draws), chance, null (mean shuffled accuracy), p, classes,
    null_scores (each shuffle's balanced accuracy) and null_recall (each shuffle's recall per class),
    cell_p / cell_q (each confusion-matrix cell vs its shuffled null; q: FDR over the diagonal and, separately,
    over the other cells),
    recall and class_p / class_q (per class), confusion (rows: true class, summed over draws, rows sum to 1),
    networks (per draw) and per_class."""
    y = np.asarray(labels, dtype=object)
    classes = list(classes) if classes is not None else sorted(set(y), key=str)
    classes = [c for c in classes if c in set(y)]
    draws = balanced_draws(y, groups, n_draws)
    par = Parallel(n_jobs=n_jobs)
    preds = par(delayed(_real)(features, y, idx, d, transform) for d, idx in enumerate(draws))
    recall = np.array([_recalls(y[idx], p, classes) for idx, p in zip(draws, preds)]).mean(0)
    cm = sum(confusion_matrix(y[idx].astype(str), p.astype(str), labels=[str(c) for c in classes])
             for idx, p in zip(draws, preds))
    null_cm = np.array(par(delayed(_null)(features, y, draws[k % len(draws)], 10_000 + k, transform, classes)
                           for k in range(n_perm)))                              # [shuffles, classes, classes]
    null = np.diagonal(null_cm, axis1=1, axis2=2)                                # [shuffles, classes]: recalls
    accuracy = recall.mean()
    class_p = (1 + (null >= recall).sum(0)) / (1 + n_perm)
    cm = cm / cm.sum(1, keepdims=True)
    # every cell of the confusion matrix against its own null (one-sided, more often than under shuffling), with
    # Benjamini-Hochberg FDR over the diagonal, and separately over the other cells
    cell_p = (1 + (null_cm >= cm - 1e-12).sum(0)) / (1 + n_perm)
    diag = np.eye(len(classes), dtype=bool)
    cell_q = np.empty_like(cell_p)
    cell_q[diag], cell_q[~diag] = fdr(cell_p[diag]), fdr(cell_p[~diag])
    return {"accuracy": accuracy, "chance": 1 / len(classes), "null": null.mean(),
            "p": (1 + (null.mean(1) >= accuracy).sum()) / (1 + n_perm),
            "classes": classes, "recall": recall, "class_p": class_p, "class_q": fdr(class_p),
            "confusion": cm, "networks": len(draws[0]), "cell_p": cell_p, "cell_q": cell_q,
            "null_scores": null.mean(1), "null_recall": null,
            "per_class": len(draws[0]) // len(classes)}


# ---- Procrustes alignment of PC configurations (conditions × PCs), fitted on the training networks only ----

def unit(p):
    p = p - p.mean(0)
    return p / np.linalg.norm(p)


def align(Ps, ref):
    return np.stack([p @ orthogonal_procrustes(p, ref)[0] for p in Ps])


def gpa_reference(Ps, n_iter=20):
    """Generalised Procrustes analysis: the mean configuration of the networks aligned to it, found iteratively."""
    ref = Ps[0]
    for _ in range(n_iter):
        new = unit(align(Ps, ref).mean(0))
        if np.abs(new - ref).max() < 1e-10:
            break
        ref = new
    return ref


def procrustes(train, test):
    ref = gpa_reference(train)
    return align(train, ref), align(test, ref)

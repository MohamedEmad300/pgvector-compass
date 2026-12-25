"""Human-readable decision path for one prediction."""
from __future__ import annotations

import numpy as np

from src.selector.predict import FastTree


def decision_path(tree: FastTree, x) -> list[dict]:
    steps = []
    nodes = tree.path(x)
    for a, b in zip(nodes[:-1], nodes[1:]):
        f = tree.feature_names[tree.feature[a]]
        thr = tree.threshold[a]
        went_left = b == tree.left[a]
        steps.append({"node": a, "feature": f, "value": float(x[tree.feature[a]]), "threshold": float(thr),
                      "condition": f"{f} {'<=' if went_left else '>'} {thr:.3f}"})
    leaf = nodes[-1]
    counts = tree.value[leaf]
    frac = counts / counts.sum() if counts.sum() else counts
    steps.append({"node": leaf, "leaf": True,
                  "training_class_mix": {c: round(float(p), 3) for c, p in zip(tree.classes, frac)},
                  "prediction": tree.classes[int(np.argmax(counts))]})
    return steps

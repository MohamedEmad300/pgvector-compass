"""Dependency-light inference for a fitted DecisionTreeClassifier.

sklearn's predict() spends ~0.1-0.5 ms on input validation for a single row, which is comparable
to a fast exact query. Walking the fitted tree arrays directly costs a few microseconds and gives
identical predictions (verified in tests/test_selector.py).
"""
from __future__ import annotations

import time

import numpy as np


class FastTree:
    def __init__(self, clf, feature_names: list[str]):
        t = clf.tree_
        self.left = t.children_left.tolist()
        self.right = t.children_right.tolist()
        self.feature = t.feature.tolist()
        self.threshold = t.threshold.tolist()
        self.value = t.value[:, 0, :]
        self.classes = list(clf.classes_)
        self.feature_names = feature_names

    def path(self, x) -> list[int]:
        node, nodes = 0, [0]
        while self.left[node] != -1:
            node = self.left[node] if x[self.feature[node]] <= self.threshold[node] else self.right[node]
            nodes.append(node)
        return nodes

    def predict_one(self, x) -> str:
        node = 0
        left, right, feat, thr = self.left, self.right, self.feature, self.threshold
        while left[node] != -1:
            node = left[node] if x[feat[node]] <= thr[node] else right[node]
        return self.classes[int(np.argmax(self.value[node]))]

    def timed_predict(self, x) -> tuple[str, float]:
        t0 = time.perf_counter()
        y = self.predict_one(x)
        return y, (time.perf_counter() - t0) * 1000.0

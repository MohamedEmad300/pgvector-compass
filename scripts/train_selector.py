"""Build the feature dataset from the main benchmark, run grouped CV on the TRAINING partition,
fit the final Decision Tree and save model + metadata.

Outputs: data/processed/feature_dataset.parquet, results/processed/cv_results.csv,
         artifacts/models/selector.joblib, results/metadata/model_metadata.json
Usage: python scripts/train_selector.py
"""
import _bootstrap  # noqa: F401

import time

import joblib
import numpy as np

from src.common import MODELS, RESULTS_META, RESULTS_PROC, load_config, now_iso, write_json
from src.selector.dataset import build_feature_dataset
from src.selector.predict import FastTree
from src.selector.train import cross_validate, fit, select_params


def main():
    cfg = load_config()
    t0 = time.time()
    df = build_feature_dataset(cfg)
    print(f"feature dataset: {len(df)} instances ({time.time() - t0:.1f}s)")
    print("label distribution by split:\n", df.groupby("split").label.value_counts().unstack(fill_value=0))

    features = cfg["selector"]["features"]
    train = df[df.split == "train"].reset_index(drop=True)
    cv = cross_validate(train, features, cfg)
    cv.to_csv(RESULTS_PROC / "cv_results.csv", index=False)
    params = select_params(cv)
    print("selected params:", params)

    clf = fit(train, features, params, cfg["seed"])
    fast = FastTree(clf, features)
    X = train[features].to_numpy(float)
    assert all(fast.predict_one(x) == p for x, p in zip(X, clf.predict(X))), "FastTree mismatch"

    joblib.dump({"model": clf, "features": features, "params": params, "created": now_iso()},
                MODELS / "selector.joblib")
    best_cv = cv.groupby(["max_depth", "min_samples_leaf", "class_weight"]).mean(numeric_only=True)
    write_json(RESULTS_META / "model_metadata.json", {
        "model": "sklearn.tree.DecisionTreeClassifier", "params": params, "random_state": cfg["seed"],
        "features": features, "classes": list(clf.classes_), "depth": int(clf.get_depth()),
        "n_leaves": int(clf.get_n_leaves()),
        "feature_importances": dict(zip(features, map(float, clf.feature_importances_))),
        "training_split": {"n_instances": len(train), "n_queries": int(train.query_id.nunique()),
                           "label_counts": train.label.value_counts().to_dict()},
        "cv": {"scheme": f"GroupKFold(n_splits={cfg['selector']['cv_folds']}) by query_id, training partition only",
               "selection_objective": "mean penalised latency (miss => + exact latency)",
               "best_mean_penalised_ms": float(best_cv.mean_penalised_ms.min()),
               "best_mean_accuracy": float(best_cv.accuracy.max())},
        "labels": {"tie_tolerance": cfg["labels"]["tie_tolerance"], "tie_preference": cfg["labels"]["tie_preference"],
                   "recall_target": cfg["workload"]["recall_target"]},
        "artifact": str(MODELS / "selector.joblib"), "created": now_iso(),
    })
    print("train accuracy:", float(np.mean(clf.predict(X) == train.label)))


if __name__ == "__main__":
    main()

"""Paths, configuration loading and small JSON helpers shared by all modules."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]

CONFIG = ROOT / "config"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RESULTS_RAW = ROOT / "results" / "raw"
RESULTS_PROC = ROOT / "results" / "processed"
RESULTS_META = ROOT / "results" / "metadata"
MODELS = ROOT / "artifacts" / "models"
FIGURES = ROOT / "artifacts" / "figures"
REPORTS = ROOT / "artifacts" / "reports"

for _d in (DATA_RAW, DATA_PROC, RESULTS_RAW, RESULTS_PROC, RESULTS_META, MODELS, FIGURES, REPORTS):
    _d.mkdir(parents=True, exist_ok=True)

# Keep every cache / temp file on the project drive, never on C:.
_CACHE = ROOT / ".cache"
for _var, _sub in (("TEMP", "tmp"), ("TMP", "tmp"), ("MPLCONFIGDIR", "mpl"), ("JOBLIB_TEMP_FOLDER", "tmp")):
    (_CACHE / _sub).mkdir(parents=True, exist_ok=True)
    os.environ[_var] = str(_CACHE / _sub)


def load_config(name: str = "benchmark") -> dict:
    with open(CONFIG / f"{name}.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


class _Encoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, cls=_Encoder)


def read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

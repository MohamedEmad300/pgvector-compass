"""Execution strategies and their session settings.

Each strategy runs against its own table (see src/database/schema.py), so the access path is
forced by construction. The plan of every executed configuration is still validated.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

from src.common import RESULTS_META, read_json
from src.database.schema import HNSW_INDEX, IVF_INDEX

STRATEGIES = ("P1_exact", "P2_hnsw", "P3_ivfflat")
DEFAULT_BASELINES = ("D0_default", "D1_default_iter")


@dataclass(frozen=True)
class Strategy:
    name: str             # P1_exact, P2_hnsw, P3_ivfflat, D0_default, D1_default_iter
    table: str
    settings: tuple = field(default_factory=tuple)   # ((guc, value), ...) applied with SET LOCAL
    expect: str | None = None                        # 'exact' | 'hnsw' | 'ivfflat' | None (any)

    @property
    def config_id(self) -> str:
        tuned = {k: v for k, v in self.settings if k.startswith(("hnsw.", "ivfflat."))
                 and not k.endswith("iterative_scan")}
        if not tuned:
            return self.name
        return self.name + "[" + ",".join(f"{k.split('.')[1]}={v}" for k, v in tuned.items()) + "]"


def exact() -> Strategy:
    return Strategy("P1_exact", "items_exact", (), "exact")


def hnsw(ef_search: int, max_scan_tuples: int, scan_mem_multiplier: float = 2) -> Strategy:
    return Strategy("P2_hnsw", "items_hnsw", (
        ("enable_seqscan", "off"),
        ("hnsw.ef_search", str(ef_search)),
        ("hnsw.iterative_scan", "relaxed_order"),
        ("hnsw.max_scan_tuples", str(max_scan_tuples)),
        ("hnsw.scan_mem_multiplier", str(scan_mem_multiplier)),
    ), "hnsw")


def ivfflat(probes: int, max_probes: int) -> Strategy:
    return Strategy("P3_ivfflat", "items_ivf", (
        ("enable_seqscan", "off"),
        ("ivfflat.probes", str(probes)),
        ("ivfflat.iterative_scan", "relaxed_order"),
        ("ivfflat.max_probes", str(max_probes)),
    ), "ivfflat")


def default_plain() -> Strategy:
    return Strategy("D0_default", "items_default", (), None)


def default_iterative() -> Strategy:
    return Strategy("D1_default_iter", "items_default", (
        ("hnsw.iterative_scan", "relaxed_order"),
        ("ivfflat.iterative_scan", "relaxed_order"),
    ), None)


def tuning_grid(cfg: dict) -> list[Strategy]:
    hg, ig = cfg["tuning"]["hnsw_grid"], cfg["tuning"]["ivfflat_grid"]
    out = [hnsw(ef, mst, hg.get("scan_mem_multiplier", 2))
           for ef, mst in itertools.product(hg["ef_search"], hg["max_scan_tuples"])]
    out += [ivfflat(p, mp) for p, mp in itertools.product(ig["probes"], ig["max_probes"]) if mp >= p]
    return out


FROZEN_PATH = RESULTS_META / "ann_config.json"


def frozen_strategies() -> dict[str, Strategy]:
    """The three strategies with ANN parameters frozen by scripts/select_ann_config.py."""
    if not FROZEN_PATH.exists():
        raise FileNotFoundError(f"{FROZEN_PATH} missing: run scripts/select_ann_config.py after tuning.")
    fz = read_json(FROZEN_PATH)
    h, i = fz["P2_hnsw"]["params"], fz["P3_ivfflat"]["params"]
    return {
        "P1_exact": exact(),
        "P2_hnsw": hnsw(h["ef_search"], h["max_scan_tuples"], h.get("scan_mem_multiplier", 2)),
        "P3_ivfflat": ivfflat(i["probes"], i["max_probes"]),
    }


def classify_path(index_names: set[str]) -> str:
    if index_names & set(HNSW_INDEX.values()):
        return "hnsw"
    if index_names & set(IVF_INDEX.values()):
        return "ivfflat"
    return "exact"

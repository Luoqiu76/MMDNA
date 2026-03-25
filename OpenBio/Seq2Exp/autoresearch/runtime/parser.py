from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional


def _safe_get(data: Dict[str, Any], *path: str) -> Any:
    cur: Any = data
    for part in path:
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def parse_quick_metrics(metrics_path: Path) -> Dict[str, Optional[float]]:
    if not metrics_path.exists():
        return {
            "val_mse": None,
            "test_mse": None,
            "test_mae": None,
            "test_pearson": None,
        }
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "val_mse": _safe_float(_safe_get(data, "final_val", "val/mse")),
        "test_mse": _safe_float(_safe_get(data, "final_test", "test/mse")),
        "test_mae": _safe_float(_safe_get(data, "final_test", "test/mae")),
        "test_pearson": _safe_float(_safe_get(data, "final_test", "test/peasonr")),
    }


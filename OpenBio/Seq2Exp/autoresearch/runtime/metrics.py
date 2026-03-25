from __future__ import annotations

from typing import Dict, Optional


def summarize_case(metrics: Dict[str, Optional[float]]) -> str:
    return (
        f"val_mse={_fmt(metrics.get('val_mse'))} "
        f"test_mse={_fmt(metrics.get('test_mse'))} "
        f"test_mae={_fmt(metrics.get('test_mae'))} "
        f"test_pearson={_fmt(metrics.get('test_pearson'))}"
    )


def _fmt(value: Optional[float]) -> str:
    if value is None:
        return "n/a"
    return f"{value:.6f}"


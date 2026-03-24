#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Infer convergence step from val/mse snapshots and emit target_step."
    )
    parser.add_argument("--metrics", type=str, required=True, help="Path to quick_loss_metrics.json (stage A).")
    parser.add_argument("--output", type=str, required=True, help="Path to convergence_decision.json.")
    parser.add_argument("--improve-threshold", type=float, default=0.005, help="Relative improvement threshold.")
    parser.add_argument("--patience-checks", type=int, default=4, help="Consecutive checks for plateau.")
    parser.add_argument("--step-margin-ratio", type=float, default=1.10, help="Target step multiplier.")
    parser.add_argument("--round-to", type=int, default=50, help="Round target step to this multiple.")
    parser.add_argument("--min-step", type=int, default=200, help="Minimum target step.")
    parser.add_argument("--max-step", type=int, default=2000, help="Maximum target step.")
    return parser.parse_args()


def extract_snapshots(metrics: Dict) -> List[Tuple[int, float]]:
    val_snapshots = metrics.get("val_snapshots", []) or []
    points: List[Tuple[int, float]] = []
    for item in val_snapshots:
        step = item.get("global_step")
        mse = item.get("val/mse")
        if step is None or mse is None:
            continue
        points.append((int(step), float(mse)))
    return points


def infer_converged_step(
    points: List[Tuple[int, float]], threshold: float, patience_checks: int
) -> Tuple[int, Dict]:
    if not points:
        return 0, {
            "reason": "no_val_snapshots",
            "plateau_start_index": None,
            "improvements": [],
        }

    running_best = points[0][1]
    improvements: List[float] = [0.0]

    for _, mse in points[1:]:
        prev_best = running_best
        running_best = min(running_best, mse)
        if prev_best <= 0:
            improvements.append(0.0)
        else:
            improvements.append((prev_best - running_best) / prev_best)

    streak = 0
    plateau_start_idx = None
    for idx in range(1, len(improvements)):
        if improvements[idx] < threshold:
            streak += 1
            if streak >= patience_checks:
                plateau_start_idx = idx - patience_checks + 1
                break
        else:
            streak = 0

    if plateau_start_idx is None:
        return points[-1][0], {
            "reason": "no_plateau_detected_fallback_to_last_step",
            "plateau_start_index": None,
            "improvements": improvements,
        }

    converged_step = points[plateau_start_idx][0]
    return converged_step, {
        "reason": "plateau_detected",
        "plateau_start_index": plateau_start_idx,
        "improvements": improvements,
    }


def main() -> None:
    args = parse_args()

    metrics_path = Path(args.metrics)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not metrics_path.exists():
        raise FileNotFoundError(f"Metrics file not found: {metrics_path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    points = extract_snapshots(metrics)
    converged_step, extra = infer_converged_step(
        points=points,
        threshold=float(args.improve_threshold),
        patience_checks=int(args.patience_checks),
    )

    raw_target = int(math.ceil(float(converged_step) * float(args.step_margin_ratio)))
    round_to = max(int(args.round_to), 1)
    target_step = int(math.ceil(raw_target / round_to) * round_to)
    target_step = max(int(args.min_step), min(int(args.max_step), target_step))

    payload = {
        "metrics_path": str(metrics_path),
        "num_val_snapshots": len(points),
        "improve_threshold": float(args.improve_threshold),
        "patience_checks": int(args.patience_checks),
        "step_margin_ratio": float(args.step_margin_ratio),
        "round_to": int(args.round_to),
        "min_step": int(args.min_step),
        "max_step": int(args.max_step),
        "converged_step": int(converged_step),
        "target_step": int(target_step),
        "details": extra,
        "val_snapshots": [{"step": s, "val/mse": m} for s, m in points],
    }
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[Convergence Inference]")
    print(f"  metrics={metrics_path}")
    print(f"  snapshots={len(points)}")
    print(f"  converged_step={converged_step}")
    print(f"  target_step={target_step}")
    print(f"  output={output_path}")


if __name__ == "__main__":
    main()


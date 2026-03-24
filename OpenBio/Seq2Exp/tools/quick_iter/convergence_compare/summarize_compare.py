#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Optional


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize baseline vs my_model comparison results.")
    parser.add_argument("--baseline-metrics", type=str, required=True)
    parser.add_argument("--my-model-metrics", type=str, required=True)
    parser.add_argument("--decision", type=str, default="")
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--output-md", type=str, required=True)
    return parser.parse_args()


def read_json(path: Path) -> Dict:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_metric(d: Dict, path: str) -> Optional[float]:
    cur = d
    for p in path.split("."):
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    try:
        return float(cur)
    except (TypeError, ValueError):
        return None


def collect(metrics: Dict) -> Dict[str, Optional[float]]:
    return {
        "test_mse": get_metric(metrics, "final_test.test/mse"),
        "test_mae": get_metric(metrics, "final_test.test/mae"),
        "test_pearson": get_metric(metrics, "final_test.test/peasonr"),
        "val_mse": get_metric(metrics, "final_val.val/mse"),
        "val_mae": get_metric(metrics, "final_val.val/mae"),
        "val_pearson": get_metric(metrics, "final_val.val/peasonr"),
        "train_mean_loss": get_metric(metrics, "train.mean_loss"),
        "train_latest_window_mean": get_metric(metrics, "train.latest_window_mean"),
        "train_num_steps": get_metric(metrics, "train.num_steps"),
    }


def delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None:
        return None
    return a - b


def main() -> None:
    args = parse_args()
    baseline_metrics_path = Path(args.baseline_metrics)
    my_model_metrics_path = Path(args.my_model_metrics)
    decision_path = Path(args.decision) if args.decision else None

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)

    baseline_metrics = read_json(baseline_metrics_path)
    my_model_metrics = read_json(my_model_metrics_path)
    decision = read_json(decision_path) if decision_path else {}

    b = collect(baseline_metrics)
    m = collect(my_model_metrics)

    summary = {
        "baseline_metrics_path": str(baseline_metrics_path),
        "my_model_metrics_path": str(my_model_metrics_path),
        "decision_path": str(decision_path) if decision_path else "",
        "decision": decision,
        "baseline": b,
        "my_model": m,
        "delta_my_minus_baseline": {
            "test_mse": delta(m["test_mse"], b["test_mse"]),
            "test_mae": delta(m["test_mae"], b["test_mae"]),
            "test_pearson": delta(m["test_pearson"], b["test_pearson"]),
            "val_mse": delta(m["val_mse"], b["val_mse"]),
            "val_mae": delta(m["val_mae"], b["val_mae"]),
            "val_pearson": delta(m["val_pearson"], b["val_pearson"]),
            "train_mean_loss": delta(m["train_mean_loss"], b["train_mean_loss"]),
            "train_latest_window_mean": delta(m["train_latest_window_mean"], b["train_latest_window_mean"]),
        },
    }
    output_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    def fmt(v: Optional[float]) -> str:
        if v is None:
            return "NA"
        return f"{v:.6f}"

    md_lines = [
        "# Baseline vs MyModel 对比汇总",
        "",
        f"- baseline_metrics: `{baseline_metrics_path}`",
        f"- my_model_metrics: `{my_model_metrics_path}`",
    ]
    if decision_path:
        md_lines.append(f"- decision: `{decision_path}`")
    if decision:
        md_lines.append(f"- target_step: `{decision.get('target_step')}`")
    md_lines.extend(
        [
            "",
            "| 指标 | Baseline | MyModel | Δ(My-Baseline) |",
            "|---|---:|---:|---:|",
            f"| test/mse | {fmt(b['test_mse'])} | {fmt(m['test_mse'])} | {fmt(summary['delta_my_minus_baseline']['test_mse'])} |",
            f"| test/mae | {fmt(b['test_mae'])} | {fmt(m['test_mae'])} | {fmt(summary['delta_my_minus_baseline']['test_mae'])} |",
            f"| test/pearson | {fmt(b['test_pearson'])} | {fmt(m['test_pearson'])} | {fmt(summary['delta_my_minus_baseline']['test_pearson'])} |",
            f"| val/mse | {fmt(b['val_mse'])} | {fmt(m['val_mse'])} | {fmt(summary['delta_my_minus_baseline']['val_mse'])} |",
            f"| val/mae | {fmt(b['val_mae'])} | {fmt(m['val_mae'])} | {fmt(summary['delta_my_minus_baseline']['val_mae'])} |",
            f"| val/pearson | {fmt(b['val_pearson'])} | {fmt(m['val_pearson'])} | {fmt(summary['delta_my_minus_baseline']['val_pearson'])} |",
            f"| train.mean_loss | {fmt(b['train_mean_loss'])} | {fmt(m['train_mean_loss'])} | {fmt(summary['delta_my_minus_baseline']['train_mean_loss'])} |",
            f"| train.latest_window_mean | {fmt(b['train_latest_window_mean'])} | {fmt(m['train_latest_window_mean'])} | {fmt(summary['delta_my_minus_baseline']['train_latest_window_mean'])} |",
            "",
        ]
    )
    output_md.write_text("\n".join(md_lines), encoding="utf-8")

    print("[Compare Summary]")
    print(f"  output_json={output_json}")
    print(f"  output_md={output_md}")


if __name__ == "__main__":
    main()


#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class RunResult:
    case_name: str
    run_name: str
    status: str
    return_code: int
    duration_sec: float
    run_dir: Path
    test_mse: Optional[float]
    val_mse: Optional[float]
    train_mean_loss: Optional[float]
    train_latest_window_mean: Optional[float]
    best_ckpt_path: str
    quick_info_path: str
    metrics_path: str


def _safe_get(d: Dict[str, Any], path: List[str]) -> Any:
    cur: Any = d
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    return cur


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _resolve_ckpt(run_dir: Path, ckpt_path: str) -> str:
    if not ckpt_path:
        return ""
    p = Path(ckpt_path)
    if p.is_absolute():
        return str(p)
    return str((run_dir / p).resolve())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze GST overnight sweep results.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--run-root", type=str, default="outputs/quick_iter")
    parser.add_argument("--summary-csv", type=str, default="outputs/quick_iter/overnight_summary.csv")
    parser.add_argument("--summary-md", type=str, default="outputs/quick_iter/overnight_summary.md")
    parser.add_argument("--baseline-test-mse", type=float, default=6.065195560455322)
    return parser.parse_args()


def build_results(manifest: Dict[str, Any], repo_root: Path, run_root: Path) -> List[RunResult]:
    results: List[RunResult] = []
    for rec in manifest.get("runs", []):
        run_name = str(rec.get("run_name", ""))
        run_dir = run_root / run_name
        quick_info_path = run_dir / "quick_run_info.json"
        metrics_path = run_dir / "quick_loss_metrics.json"
        metrics = _read_json(metrics_path)

        ckpt_raw = str(_safe_get(metrics, ["checkpoint", "best_model_path"]) or "")
        best_ckpt = _resolve_ckpt(run_dir, ckpt_raw)

        test_mse = _safe_get(metrics, ["final_test", "test/mse"])
        val_mse = _safe_get(metrics, ["final_val", "val/mse"])
        train_mean_loss = _safe_get(metrics, ["train", "mean_loss"])
        train_latest_window_mean = _safe_get(metrics, ["train", "latest_window_mean"])

        results.append(
            RunResult(
                case_name=str(rec.get("case_name", "")),
                run_name=run_name,
                status=str(rec.get("status", "unknown")),
                return_code=int(rec.get("return_code", -1)),
                duration_sec=float(rec.get("duration_sec", 0.0)),
                run_dir=run_dir,
                test_mse=float(test_mse) if test_mse is not None else None,
                val_mse=float(val_mse) if val_mse is not None else None,
                train_mean_loss=float(train_mean_loss) if train_mean_loss is not None else None,
                train_latest_window_mean=(
                    float(train_latest_window_mean) if train_latest_window_mean is not None else None
                ),
                best_ckpt_path=best_ckpt,
                quick_info_path=str(quick_info_path),
                metrics_path=str(metrics_path),
            )
        )
    return results


def sort_results(rows: List[RunResult]) -> List[RunResult]:
    def score(x: RunResult):
        is_ok = 0 if x.status == "ok" else 1
        test = x.test_mse if x.test_mse is not None else float("inf")
        val = x.val_mse if x.val_mse is not None else float("inf")
        tw = x.train_latest_window_mean if x.train_latest_window_mean is not None else float("inf")
        return (is_ok, test, val, tw)

    return sorted(rows, key=score)


def write_csv(path: Path, rows: List[RunResult], baseline: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "rank",
        "case_name",
        "run_name",
        "status",
        "return_code",
        "duration_sec",
        "test/mse",
        "val/mse",
        "train.mean_loss",
        "train.latest_window_mean",
        "beat_baseline",
        "best_ckpt_path",
        "run_dir",
        "quick_info_path",
        "metrics_path",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for idx, r in enumerate(rows, start=1):
            writer.writerow(
                {
                    "rank": idx,
                    "case_name": r.case_name,
                    "run_name": r.run_name,
                    "status": r.status,
                    "return_code": r.return_code,
                    "duration_sec": round(r.duration_sec, 3),
                    "test/mse": r.test_mse,
                    "val/mse": r.val_mse,
                    "train.mean_loss": r.train_mean_loss,
                    "train.latest_window_mean": r.train_latest_window_mean,
                    "beat_baseline": bool(r.test_mse is not None and r.test_mse < baseline),
                    "best_ckpt_path": r.best_ckpt_path,
                    "run_dir": str(r.run_dir),
                    "quick_info_path": r.quick_info_path,
                    "metrics_path": r.metrics_path,
                }
            )


def write_md(path: Path, rows: List[RunResult], baseline: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok_rows = [r for r in rows if r.status == "ok" and r.test_mse is not None]
    beat_rows = [r for r in ok_rows if r.test_mse is not None and r.test_mse < baseline]

    lines: List[str] = []
    lines.append("# GST 夜间 quick_iter 汇总")
    lines.append("")
    lines.append(f"- baseline `test/mse`: `{baseline}`")
    lines.append(f"- 总实验数: `{len(rows)}`")
    lines.append(f"- 成功数: `{sum(1 for r in rows if r.status == 'ok')}`")
    lines.append(f"- 失败数: `{sum(1 for r in rows if r.status != 'ok')}`")
    lines.append("")

    if len(rows) > 0:
        best = rows[0]
        lines.append("## 最优结果")
        lines.append(
            f"- `{best.run_name}` | case=`{best.case_name}` | "
            f"test/mse=`{best.test_mse}` | val/mse=`{best.val_mse}`"
        )
        lines.append(f"- best_ckpt: `{best.best_ckpt_path}`")
        lines.append("")

    lines.append("## 排行前 10")
    lines.append("")
    lines.append("| rank | run_name | case | status | test/mse | val/mse | train.latest_window_mean |")
    lines.append("|---:|---|---|---|---:|---:|---:|")
    for idx, r in enumerate(rows[:10], start=1):
        lines.append(
            f"| {idx} | {r.run_name} | {r.case_name} | {r.status} | "
            f"{r.test_mse if r.test_mse is not None else 'NA'} | "
            f"{r.val_mse if r.val_mse is not None else 'NA'} | "
            f"{r.train_latest_window_mean if r.train_latest_window_mean is not None else 'NA'} |"
        )
    lines.append("")

    if beat_rows:
        lines.append("## 结论")
        lines.append(f"- 达标（`test/mse < {baseline}`）实验数: `{len(beat_rows)}`")
        lines.append(f"- 建议主结果: `{beat_rows[0].run_name}`（test/mse 最低）")
    else:
        lines.append("## 结论")
        lines.append(f"- 暂无实验达到 baseline（阈值 `{baseline}`）")
        lines.append("- 最接近 baseline 的前三组如下：")
        for r in ok_rows[:3]:
            lines.append(f"  - `{r.run_name}` | case=`{r.case_name}` | test/mse=`{r.test_mse}`")
        lines.append("- 下一轮建议：优先在 top3 相近配置上继续调 `num_latent_tokens` 与 `optimizer.lr`。")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]

    manifest_path = Path(args.manifest)
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    if not manifest_path.exists():
        raise FileNotFoundError(f"manifest 不存在: {manifest_path}")

    run_root = Path(args.run_root)
    if not run_root.is_absolute():
        run_root = repo_root / run_root

    summary_csv = Path(args.summary_csv)
    if not summary_csv.is_absolute():
        summary_csv = repo_root / summary_csv
    summary_md = Path(args.summary_md)
    if not summary_md.is_absolute():
        summary_md = repo_root / summary_md

    manifest = _read_json(manifest_path)
    rows = build_results(manifest, repo_root, run_root)
    rows = sort_results(rows)

    write_csv(summary_csv, rows, args.baseline_test_mse)
    write_md(summary_md, rows, args.baseline_test_mse)

    print("[Analyze Done]")
    print(f"  manifest={manifest_path}")
    print(f"  summary_csv={summary_csv}")
    print(f"  summary_md={summary_md}")
    if rows:
        r = rows[0]
        print(
            f"  best={r.run_name} case={r.case_name} status={r.status} "
            f"test/mse={r.test_mse} val/mse={r.val_mse}"
        )


if __name__ == "__main__":
    main()


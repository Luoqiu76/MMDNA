#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


CATEGORY_MAP = {
    "GatedMultiKernelSpanModel": "pooling",
    "PeakWeightedSpanModel": "pooling",
    "DeformableSpanConvModel": "tokenization",
    "DualStreamLateFuseModel": "fusion",
    "EpiGateModulationModel": "fusion",
    "ConflictAwareFuseModel": "fusion",
    "AdaptiveDepthRouterModel": "routing",
    "PeakDensityAdaptiveScaleModel": "tokenization",
    "RegionAwareCompressionModel": "compression",
    "MaskPriorCompressionModel": "compression",
    "RoleSplitLatentModel": "aggregation",
    "ScaleMixtureAggregatorModel": "aggregation",
    "CenterProtectedScaleMixtureModel": "aggregation",
    "SignalConditionedScaleMixtureModel": "aggregation",
    "DistalSignalPruningModel": "filtering",
    "PromoterDistalBudgetedModel": "aggregation",
}


@dataclass
class LeaderboardRow:
    run_name: str
    round_idx: int
    case_name: str
    model_name: str
    variant_name: str
    run_kind: str
    status: str
    return_code: int
    gpu_id: str
    duration_sec: Optional[float]
    test_mse: Optional[float]
    val_mse: Optional[float]
    test_mae: Optional[float]
    test_pearson: Optional[float]
    train_mean_loss: Optional[float]
    train_latest_window_mean: Optional[float]
    best_ckpt_path: str
    run_dir: str
    metrics_path: str
    error_type: str
    category: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze prototype search results.")
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--leaderboard-csv", type=str, default="")
    parser.add_argument("--leaderboard-md", type=str, default="")
    return parser.parse_args()


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _safe_get(data: Dict[str, Any], *path: str) -> Any:
    cur: Any = data
    for part in path:
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _resolve_leaderboard_paths(args: argparse.Namespace, manifest_path: Path) -> tuple[Path, Path]:
    repo_root = Path(__file__).resolve().parents[3]
    run_dir = manifest_path.parent
    csv_path = Path(args.leaderboard_csv) if args.leaderboard_csv else run_dir / "leaderboard.csv"
    md_path = Path(args.leaderboard_md) if args.leaderboard_md else run_dir / "leaderboard.md"
    if not csv_path.is_absolute():
        csv_path = repo_root / csv_path
    if not md_path.is_absolute():
        md_path = repo_root / md_path
    return csv_path, md_path


def _build_rows(manifest: Dict[str, Any], manifest_path: Path) -> List[LeaderboardRow]:
    rows: List[LeaderboardRow] = []
    for rec in manifest.get("runs", []):
        if rec.get("run_kind") == "smoke":
            continue
        metrics_path = Path(str(rec.get("metrics_path", "")))
        if metrics_path and not metrics_path.is_absolute():
            metrics_path = (manifest_path.parent / metrics_path).resolve()
        metrics = _read_json(metrics_path) if str(metrics_path) else {}

        test_mse = _safe_get(metrics, "final_test", "test/mse")
        val_mse = _safe_get(metrics, "final_val", "val/mse")
        test_mae = _safe_get(metrics, "final_test", "test/mae")
        test_pearson = _safe_get(metrics, "final_test", "test/peasonr")
        train_mean_loss = _safe_get(metrics, "train", "mean_loss")
        train_latest_window_mean = _safe_get(metrics, "train", "latest_window_mean")
        best_ckpt_path = str(_safe_get(metrics, "checkpoint", "best_model_path") or "")

        model_name = str(rec.get("model_name", ""))
        rows.append(
            LeaderboardRow(
                run_name=str(rec.get("run_name", "")),
                round_idx=int(rec.get("round_idx", 0)),
                case_name=str(rec.get("case_name", "")),
                model_name=model_name,
                variant_name=str(rec.get("variant_name", "")),
                run_kind=str(rec.get("run_kind", "")),
                status=str(rec.get("status", "unknown")),
                return_code=int(rec.get("return_code", -1)),
                gpu_id=str(rec.get("gpu_id", "")),
                duration_sec=(
                    float(rec["duration_sec"]) if rec.get("duration_sec") is not None else None
                ),
                test_mse=float(test_mse) if test_mse is not None else None,
                val_mse=float(val_mse) if val_mse is not None else None,
                test_mae=float(test_mae) if test_mae is not None else None,
                test_pearson=float(test_pearson) if test_pearson is not None else None,
                train_mean_loss=float(train_mean_loss) if train_mean_loss is not None else None,
                train_latest_window_mean=(
                    float(train_latest_window_mean) if train_latest_window_mean is not None else None
                ),
                best_ckpt_path=best_ckpt_path,
                run_dir=str(rec.get("run_dir", "")),
                metrics_path=str(metrics_path),
                error_type=str(rec.get("error_type", "")),
                category=CATEGORY_MAP.get(model_name, "unknown"),
            )
        )
    return rows


def _sort_rows(rows: List[LeaderboardRow]) -> List[LeaderboardRow]:
    def key_fn(row: LeaderboardRow) -> tuple[float, float, float, int]:
        status_penalty = 0 if row.status == "ok" else 1
        test_mse = row.test_mse if row.test_mse is not None else float("inf")
        val_mse = row.val_mse if row.val_mse is not None else float("inf")
        train_latest = row.train_latest_window_mean if row.train_latest_window_mean is not None else float("inf")
        return (status_penalty, test_mse, val_mse, train_latest)

    return sorted(rows, key=key_fn)


def _write_csv(path: Path, rows: List[LeaderboardRow], baseline_test_mse: float, target_test_mse: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "rank",
                "round",
                "case_name",
                "model_name",
                "variant_name",
                "run_name",
                "run_kind",
                "status",
                "gpu_id",
                "test/mse",
                "delta_vs_baseline_auxloss",
                "val/mse",
                "test/mae",
                "test/peasonr",
                "train.mean_loss",
                "train.latest_window_mean",
                "duration_sec",
                "best_ckpt_path",
                "category",
                "error_type",
                "run_dir",
                "metrics_path",
            ]
        )
        for idx, row in enumerate(rows, start=1):
            delta = None
            if row.test_mse is not None:
                delta = row.test_mse - baseline_test_mse
            writer.writerow(
                [
                    idx,
                    row.round_idx,
                    row.case_name,
                    row.model_name,
                    row.variant_name,
                    row.run_name,
                    row.run_kind,
                    row.status,
                    row.gpu_id,
                    row.test_mse,
                    delta,
                    row.val_mse,
                    row.test_mae,
                    row.test_pearson,
                    row.train_mean_loss,
                    row.train_latest_window_mean,
                    row.duration_sec,
                    row.best_ckpt_path,
                    row.category,
                    row.error_type,
                    row.run_dir,
                    row.metrics_path,
                ]
            )


def _write_md(
    path: Path,
    rows: List[LeaderboardRow],
    baseline_test_mse: float,
    target_test_mse: float,
    manifest: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok_rows = [row for row in rows if row.status == "ok" and row.test_mse is not None]
    winners = [row for row in ok_rows if row.test_mse is not None and row.test_mse < target_test_mse]
    current_best_proto_mse = float(manifest.get("current_best_proto_mse", 0.2953847647))
    plain_caduceus_l6_mse = float(manifest.get("plain_caduceus_l6_mse", 0.3239744604))
    historical_champion_mse = manifest.get("historical_champion_mse")
    anchor_test_mse = manifest.get("anchor_test_mse")

    lines: List[str] = []
    lines.append("# Prototype Search Summary")
    lines.append("")
    lines.append(f"- baseline_auxloss `test/mse`: `{baseline_test_mse:.9f}`")
    lines.append(f"- target `test/mse`: `{target_test_mse:.9f}`")
    lines.append(f"- current_best_proto `test/mse`: `{current_best_proto_mse:.9f}`")
    lines.append(f"- plain_caduceus_l6 `test/mse`: `{plain_caduceus_l6_mse:.9f}`")
    if historical_champion_mse is not None:
        lines.append(f"- historical_champion `test/mse`: `{float(historical_champion_mse):.9f}`")
    if anchor_test_mse is not None:
        lines.append(f"- bs1_anchor `test/mse`: `{float(anchor_test_mse):.9f}`")
    lines.append(f"- total runs (excluding smoke): `{len(rows)}`")
    lines.append(f"- successful runs: `{len(ok_rows)}`")
    lines.append(f"- failed runs: `{sum(1 for row in rows if row.status != 'ok')}`")
    lines.append("")

    if rows:
        best = rows[0]
        lines.append("## Best Run")
        lines.append(
            f"- `{best.run_name}` | model=`{best.model_name}` | "
            f"variant=`{best.variant_name or 'base'}` | status=`{best.status}`"
        )
        lines.append(
            f"- `test/mse={best.test_mse}` | `val/mse={best.val_mse}` | "
            f"`test/mae={best.test_mae}` | `test/peasonr={best.test_pearson}`"
        )
        lines.append("")

    lines.append("## Top 10")
    lines.append("")
    lines.append("| rank | round | model | variant | status | test/mse | val/mse | train.latest_window_mean |")
    lines.append("|---:|---:|---|---|---|---:|---:|---:|")
    for idx, row in enumerate(rows[:10], start=1):
        lines.append(
            f"| {idx} | {row.round_idx} | {row.model_name} | {row.variant_name or 'base'} | "
            f"{row.status} | {row.test_mse if row.test_mse is not None else 'NA'} | "
            f"{row.val_mse if row.val_mse is not None else 'NA'} | "
            f"{row.train_latest_window_mean if row.train_latest_window_mean is not None else 'NA'} |"
        )
    lines.append("")

    lines.append("## Category View")
    lines.append("")
    lines.append("| category | best model | best test/mse | runs |")
    lines.append("|---|---|---:|---:|")
    categories = sorted({row.category for row in rows})
    for category in categories:
        cat_rows = [row for row in ok_rows if row.category == category]
        if not cat_rows:
            lines.append(f"| {category} | NA | NA | 0 |")
            continue
        cat_best = sorted(cat_rows, key=lambda row: row.test_mse if row.test_mse is not None else float('inf'))[0]
        lines.append(f"| {category} | {cat_best.model_name} | {cat_best.test_mse} | {len(cat_rows)} |")
    lines.append("")

    if winners:
        lines.append("## Verdict")
        lines.append(f"- runs beating target: `{len(winners)}`")
        lines.append(f"- recommended winner: `{winners[0].run_name}`")
    else:
        lines.append("## Verdict")
        lines.append("- no run beat the target threshold")
        lines.append("- nearest three runs:")
        for row in ok_rows[:3]:
            lines.append(
                f"  - `{row.run_name}` | model=`{row.model_name}` | "
                f"test/mse=`{row.test_mse}` | val/mse=`{row.val_mse}`"
            )
    lines.append("")
    lines.append("## Manifest")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(
        {
            "search_id": manifest.get("search_id"),
            "controller_session": manifest.get("controller_session"),
            "worker_sessions": manifest.get("worker_sessions"),
            "completed_rounds": manifest.get("completed_rounds"),
        },
        ensure_ascii=False,
        indent=2,
    ))
    lines.append("```")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = _read_json(manifest_path)
    if not manifest:
        raise FileNotFoundError(f"manifest 不存在或无法解析: {manifest_path}")

    baseline_test_mse = float(manifest.get("baseline_test_mse", 0.0))
    target_test_mse = float(manifest.get("target_test_mse", baseline_test_mse))
    csv_path, md_path = _resolve_leaderboard_paths(args, manifest_path)

    rows = _sort_rows(_build_rows(manifest, manifest_path))
    _write_csv(csv_path, rows, baseline_test_mse, target_test_mse)
    _write_md(md_path, rows, baseline_test_mse, target_test_mse, manifest)

    print("[Analyze Done]")
    print(f"  manifest={manifest_path}")
    print(f"  leaderboard_csv={csv_path}")
    print(f"  leaderboard_md={md_path}")
    if rows:
        best = rows[0]
        print(
            f"  best={best.run_name} model={best.model_name} status={best.status} "
            f"test/mse={best.test_mse} val/mse={best.val_mse}"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


CURRENT_BEST = {
    "mse": 0.2756849229,
    "mae": 0.4347685874,
    "pearson": 0.7466719747,
}
BASELINE_2P = {
    "mse": 0.2976706856,
    "mae": 0.4511062944,
    "pearson": 0.7781126404,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    return parser.parse_args()


def _beats_current_best(rec: Dict[str, Any]) -> bool:
    return (
        rec.get("test_mse") is not None
        and rec.get("test_mae") is not None
        and rec.get("test_pearson") is not None
        and float(rec["test_mse"]) < CURRENT_BEST["mse"]
        and float(rec["test_mae"]) < CURRENT_BEST["mae"]
        and float(rec["test_pearson"]) > CURRENT_BEST["pearson"]
    )


def _beats_baseline_2p(rec: Dict[str, Any]) -> bool:
    return (
        rec.get("test_mse") is not None
        and rec.get("test_mae") is not None
        and rec.get("test_pearson") is not None
        and float(rec["test_mse"]) < BASELINE_2P["mse"]
        and float(rec["test_mae"]) < BASELINE_2P["mae"]
        and float(rec["test_pearson"]) > BASELINE_2P["pearson"]
    )


def _sort_key(rec: Dict[str, Any]):
    pearson = float(rec.get("test_pearson", float("-inf")))
    mse = float(rec.get("test_mse", float("inf")))
    mae = float(rec.get("test_mae", float("inf")))
    return (
        0 if _beats_current_best(rec) else 1,
        0 if _beats_baseline_2p(rec) else 1,
        -pearson,
        mse,
        mae,
    )


def main() -> None:
    args = parse_args()
    manifest_path = Path(args.manifest).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs = [r for r in manifest.get("runs", []) if r.get("status") == "ok"]
    runs.sort(key=_sort_key)

    csv_path = manifest_path.with_name("leaderboard.csv")
    md_path = manifest_path.with_name("leaderboard.md")

    fieldnames = [
        "run_name",
        "case_name",
        "model_name",
        "group",
        "variant_name",
        "status",
        "test_mse",
        "test_mae",
        "test_pearson",
        "val_mse",
        "train_mean_loss",
        "train_latest_window_mean",
        "beats_current_best_all",
        "beats_baseline_2p_all",
        "run_dir",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in runs:
            row = {k: rec.get(k) for k in fieldnames}
            row["beats_current_best_all"] = _beats_current_best(rec)
            row["beats_baseline_2p_all"] = _beats_baseline_2p(rec)
            writer.writerow(row)

    lines: List[str] = []
    lines.append("# MM Tokenize 0323 Summary")
    lines.append("")
    lines.append(f"- current_best target: `mse<{CURRENT_BEST['mse']}` `mae<{CURRENT_BEST['mae']}` `pearson>{CURRENT_BEST['pearson']}`")
    lines.append(f"- baseline 2% target: `mse<{BASELINE_2P['mse']}` `mae<{BASELINE_2P['mae']}` `pearson>{BASELINE_2P['pearson']}`")
    lines.append(f"- successful runs: `{len(runs)}`")
    lines.append("")
    if runs:
        best = runs[0]
        lines.append("## Best Run")
        lines.append(
            f"- `{best['run_name']}` | model=`{best['model_name']}` | "
            f"`test/mse={best.get('test_mse')}` | `test/mae={best.get('test_mae')}` | "
            f"`test/peasonr={best.get('test_pearson')}`"
        )
        lines.append("")
    lines.append("## Top 10")
    lines.append("")
    lines.append("| rank | model | variant | test/mse | test/mae | test/pearson | val/mse | beats current best | beats baseline 2% |")
    lines.append("|---:|---|---|---:|---:|---:|---:|---|---|")
    for idx, rec in enumerate(runs[:10], start=1):
        lines.append(
            f"| {idx} | {rec.get('model_name')} | {rec.get('variant_name','')} | "
            f"{rec.get('test_mse')} | {rec.get('test_mae')} | {rec.get('test_pearson')} | "
            f"{rec.get('val_mse')} | {_beats_current_best(rec)} | {_beats_baseline_2p(rec)} |"
        )
    lines.append("")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[Analyze Done] manifest={manifest_path}")
    print(f"  leaderboard_csv={csv_path}")
    print(f"  leaderboard_md={md_path}")
    if runs:
        print(
            f"  best={runs[0]['run_name']} model={runs[0]['model_name']} "
            f"test/mse={runs[0].get('test_mse')} test/mae={runs[0].get('test_mae')} "
            f"test/peasonr={runs[0].get('test_pearson')}"
        )


if __name__ == "__main__":
    main()


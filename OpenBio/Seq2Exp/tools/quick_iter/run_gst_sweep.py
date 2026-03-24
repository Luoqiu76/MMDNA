#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List


@dataclass
class SweepCase:
    name: str
    overrides: List[str]


def default_cases() -> List[SweepCase]:
    # 参数消融矩阵（不做 seed 扫描）：
    # 1) span_sizes / stride_ratio
    # 2) num_latent_tokens
    # 3) pre/post backbone layers
    # 4) optimizer.lr
    return [
        SweepCase(
            "baseline_gst",
            [
                "model.num_latent_tokens=32",
                "model.stride_ratio=0.5",
                "model.span_sizes=[8,16,32,64]",
                "optimizer.lr=5e-4",
                "model.pre_token_backbone.config.n_layer=8",
            ],
        ),

        # ===== span 数量/尺度 =====
        SweepCase(
            "span_2_scales",
            [
                "model.span_sizes=[16,32]",
                "model.stride_ratio=0.5",
            ],
        ),
        SweepCase(
            "span_3_scales",
            [
                "model.span_sizes=[8,32,128]",
                "model.stride_ratio=0.5",
            ],
        ),
        SweepCase(
            "span_5_scales",
            [
                "model.span_sizes=[8,16,32,64,128]",
                "model.stride_ratio=0.5",
            ],
        ),
        SweepCase("span_dense_stride025", ["model.span_sizes=[8,16,32,64]", "model.stride_ratio=0.25"]),

        # ===== latent token 数量 =====
        SweepCase("latent_16", ["model.num_latent_tokens=16"]),
        SweepCase("latent_48", ["model.num_latent_tokens=48"]),
        SweepCase("latent_64", ["model.num_latent_tokens=64"]),

        # ===== backbone 层数 =====
        SweepCase("pre_layer_4", ["model.pre_token_backbone.config.n_layer=4"]),
        SweepCase("pre_layer_12", ["model.pre_token_backbone.config.n_layer=12"]),
        SweepCase("post_layer_2", ["model.post_token_backbone_layers=2"]),
        SweepCase("post_layer_8", ["model.post_token_backbone_layers=8"]),
        SweepCase(
            "pre4_post2",
            [
                "model.pre_token_backbone.config.n_layer=4",
                "model.post_token_backbone_layers=2",
            ],
        ),

        # ===== 学习率 =====
        SweepCase(
            "lr_low",
            [
                "optimizer.lr=3e-4",
            ],
        ),
        SweepCase(
            "lr_high",
            [
                "optimizer.lr=8e-4",
            ],
        ),
    ]


def load_cases_from_json(path: Path) -> List[SweepCase]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases: List[SweepCase] = []
    for row in data:
        cases.append(SweepCase(name=str(row["name"]), overrides=[str(x) for x in row.get("overrides", [])]))
    return cases


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run overnight GST quick-iter sweep.")
    parser.add_argument("--python-bin", type=str, default="python")
    parser.add_argument("--gpu-ids", type=str, default=os.environ.get("CUDA_VISIBLE_DEVICES", "0"))
    parser.add_argument("--run-root", type=str, default="outputs/quick_iter")
    parser.add_argument("--run-prefix", type=str, default="gst_overnight")
    parser.add_argument("--manifest-out", type=str, default="")
    parser.add_argument("--matrix-json", type=str, default="", help="Optional custom matrix JSON.")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke-only", action="store_true", help="Only run first case.")
    parser.add_argument("--smoke-steps", type=int, default=3, help="Used when --smoke-only.")

    # 固定公共配置（可通过脚本顶部统一调整）。
    parser.add_argument("--single-cv", type=int, default=11)
    parser.add_argument("--expr-type", type=str, default="CAGE")
    parser.add_argument("--cell-type", type=str, default="GM12878")
    parser.add_argument("--data-folder", type=str, default="/data1/ytshi/GeneExp")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--batch-size-eval", type=int, default=1)
    parser.add_argument(
        "--task-config",
        type=str,
        default="gene_pred",
        help="Hydra task 配置名。gene_pred 对应 task._name_=gene_expression。",
    )

    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--val-check-interval", type=str, default="10")
    parser.add_argument("--limit-train-batches", type=int, default=200)
    parser.add_argument("--limit-val-batches", type=float, default=0.1)
    parser.add_argument("--limit-test-batches", type=float, default=0.1)

    parser.add_argument("--window-size", type=int, default=20)
    parser.add_argument("--num-bins", type=int, default=10)
    parser.add_argument("--print-every", type=int, default=10)
    return parser.parse_args()


def build_common_overrides(args: argparse.Namespace) -> List[str]:
    return [
        "experiment=hg38/gene_express",
        "model=genomic_span_tokenizer",
        f"task={args.task_config}",
        f"train.single_CV={args.single_cv}",
        f"dataset.expr_type={args.expr_type}",
        f"dataset.cell_type={args.cell_type}",
        f"dataset.data_folder={args.data_folder}",
        f"dataset.batch_size={args.batch_size}",
        f"dataset.batch_size_eval={args.batch_size_eval}",
        # 避免 DictConfig 直接传到 PostTokenBackbone.backbone_type 导致 .lower 报错；
        # 这里显式选择 caduceus，并给一个默认层数（后续 case 可覆盖）。
        "model.post_token_backbone=caduceus",
        "+model.post_token_backbone_layers=4",
    ]


def run_one_case(
    *,
    repo_root: Path,
    args: argparse.Namespace,
    case: SweepCase,
    index: int,
    total: int,
    run_name: str,
) -> Dict[str, object]:
    cmd: List[str] = [
        args.python_bin,
        "tools/quick_iter/run_quick_experiment.py",
        "--python-bin",
        args.python_bin,
        "--run-root",
        args.run_root,
        "--run-name",
        run_name,
        "--max-steps",
        str(args.max_steps),
        "--val-check-interval",
        str(args.val_check_interval),
        "--limit-train-batches",
        str(args.limit_train_batches),
        "--limit-val-batches",
        str(args.limit_val_batches),
        "--limit-test-batches",
        str(args.limit_test_batches),
        "--window-size",
        str(args.window_size),
        "--num-bins",
        str(args.num_bins),
        "--print-every",
        str(args.print_every),
        "--overrides",
    ]
    cmd.extend(build_common_overrides(args))
    cmd.extend(case.overrides)

    print(f"\n[Sweep {index}/{total}] {case.name}")
    print("  run_name:", run_name)
    print("  cmd:", " ".join(cmd))

    if args.dry_run:
        return {
            "case_name": case.name,
            "run_name": run_name,
            "status": "dry_run",
            "return_code": 0,
            "duration_sec": 0.0,
            "command": cmd,
        }

    start = time.time()
    proc = subprocess.run(cmd, cwd=str(repo_root))
    duration = float(time.time() - start)
    status = "ok" if proc.returncode == 0 else "failed"
    return {
        "case_name": case.name,
        "run_name": run_name,
        "status": status,
        "return_code": int(proc.returncode),
        "duration_sec": duration,
        "command": cmd,
    }


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    run_root = Path(args.run_root)
    if not run_root.is_absolute():
        run_root = repo_root / run_root
    run_root.mkdir(parents=True, exist_ok=True)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_ids)
    print(f"[Sweep] repo={repo_root}")
    print(f"[Sweep] python={args.python_bin}")
    print(f"[Sweep] cuda_visible_devices={os.environ.get('CUDA_VISIBLE_DEVICES', '')}")
    print(f"[Sweep] run_root={run_root}")

    if args.matrix_json:
        cases = load_cases_from_json(Path(args.matrix_json))
    else:
        cases = default_cases()

    if args.smoke_only and len(cases) > 0:
        cases = cases[:1]
        args.max_steps = int(args.smoke_steps)
        args.limit_train_batches = int(args.smoke_steps)
        args.val_check_interval = "1"
        args.limit_val_batches = min(float(args.limit_val_batches), 0.05)
        args.limit_test_batches = min(float(args.limit_test_batches), 0.05)
        print(
            f"[Sweep] smoke_only=True max_steps={args.max_steps} "
            f"limit_train_batches={args.limit_train_batches}"
        )

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_tag = f"{args.run_prefix}_{ts}"
    manifest_path = Path(args.manifest_out) if args.manifest_out else (run_root / f"{run_tag}_manifest.json")
    if not manifest_path.is_absolute():
        manifest_path = repo_root / manifest_path
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    records: List[Dict[str, object]] = []
    total = len(cases)
    for i, case in enumerate(cases, start=1):
        run_name = f"{run_tag}_{i:02d}_{case.name}"
        rec = run_one_case(
            repo_root=repo_root,
            args=args,
            case=case,
            index=i,
            total=total,
            run_name=run_name,
        )
        records.append(rec)

    payload = {
        "time": datetime.now().isoformat(),
        "repo_root": str(repo_root),
        "run_root": str(run_root),
        "run_tag": run_tag,
        "gpu_ids": str(args.gpu_ids),
        "common_overrides": build_common_overrides(args),
        "cases": [{"name": c.name, "overrides": c.overrides} for c in cases],
        "runs": records,
    }
    manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    ok_num = sum(1 for r in records if r["status"] == "ok")
    fail_num = sum(1 for r in records if r["status"] == "failed")
    print("\n[Sweep Done]")
    print(f"  ok={ok_num} failed={fail_num} total={len(records)}")
    print(f"  manifest={manifest_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import List

import hydra
from omegaconf import OmegaConf


def register_resolvers() -> None:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("div_up", lambda x, y: (x + y - 1) // y, replace=True)
    OmegaConf.register_new_resolver("min", lambda x, y: min([x, y]), replace=True)


def compose_cfg(config_dir: Path, config_name: str, overrides: List[str]):
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(config_name=config_name, overrides=overrides)
    return cfg


def summarize_metrics(metrics_path: Path) -> None:
    if not metrics_path.exists():
        print(f"[Warn] 指标文件不存在: {metrics_path}")
        return
    data = json.loads(metrics_path.read_text(encoding="utf-8"))

    print("\n[Quick Summary]")
    if "train" in data:
        t = data["train"]
        print(f"  train.num_steps={t.get('num_steps')}")
        print(f"  train.first_loss={t.get('first_loss')}")
        print(f"  train.last_loss={t.get('last_loss')}")
        print(f"  train.mean_loss={t.get('mean_loss')}")
        print(f"  train.latest_window_mean={t.get('latest_window_mean')}")
        bins = t.get("bin_means", [])
        if bins:
            bins_str = " -> ".join(f"{x:.4f}" for x in bins)
            print(f"  train.bin_means={bins_str}")

    final_val = data.get("final_val", {})
    final_test = data.get("final_test", {})
    if final_val:
        print("  final_val:")
        for k, v in sorted(final_val.items()):
            print(f"    {k}={v:.6f}")
    if final_test:
        print("  final_test:")
        for k, v in sorted(final_test.items()):
            print(f"    {k}={v:.6f}")


def write_run_metadata(
    path: Path,
    *,
    cmd: List[str],
    overrides: List[str],
    quick_overrides: List[str],
    base_max_steps,
    quick_steps: int,
    args: argparse.Namespace,
    repo_root: Path,
) -> None:
    payload = {
        "time": datetime.now().isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "repo_root": str(repo_root),
        "args": vars(args),
        "base_overrides": overrides,
        "quick_overrides": quick_overrides,
        "base_max_steps": base_max_steps,
        "quick_steps": quick_steps,
        "command": cmd,
        "command_string": " ".join(shlex.quote(c) for c in cmd),
        "env": {
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", ""),
            "CONDA_DEFAULT_ENV": os.environ.get("CONDA_DEFAULT_ENV", ""),
            "WANDB_MODE": os.environ.get("WANDB_MODE", ""),
        },
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run short (%-scale) training for fast model iteration.")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--config-name", type=str, default="config")
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=["experiment=hg38/gene_express", "model=gene_express_bimamba_MI_RNP"],
        help="基础 overrides，例如 experiment=... model=... dataset.data_folder=...",
    )
    parser.add_argument("--ratio", type=float, default=0.01, help="快速实验 step 比例（相对原 trainer.max_steps）")
    parser.add_argument("--min-steps", type=int, default=50, help="quick 模式最小 step")
    parser.add_argument("--max-steps", type=int, default=0, help=">0 时直接指定 quick max_steps")
    parser.add_argument(
        "--val-check-interval",
        type=str,
        default="end",
        help="验证间隔；支持整数step（推荐 quick 模式）或 0~1 小数比例",
    )
    parser.add_argument("--limit-val-batches", type=float, default=0.1, help="快速实验验证集采样比例")
    parser.add_argument("--limit-test-batches", type=float, default=0.1, help="快速实验测试集采样比例")
    parser.add_argument(
        "--limit-train-batches",
        type=int,
        default=0,
        help="每个 epoch 允许的 train batch 数；0 表示自动使用 quick_steps",
    )
    parser.add_argument("--window-size", type=int, default=20, help="loss 窗口均值大小")
    parser.add_argument("--num-bins", type=int, default=10, help="loss 分段均值段数")
    parser.add_argument("--print-every", type=int, default=10, help="每多少 step 打印一次窗口均值")
    parser.add_argument("--run-root", type=str, default="outputs/quick_iter")
    parser.add_argument("--run-name", type=str, default="")
    parser.add_argument("--python-bin", type=str, default="python")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    import sys

    sys.path.insert(0, str(repo_root))
    register_resolvers()

    config_dir = Path(args.config_dir)
    if not config_dir.is_absolute():
        config_dir = repo_root / config_dir
    if not config_dir.exists():
        raise FileNotFoundError(f"配置目录不存在: {config_dir}")

    base_cfg = compose_cfg(config_dir=config_dir, config_name=args.config_name, overrides=args.overrides)
    base_max_steps = OmegaConf.to_container(base_cfg, resolve=True).get("trainer", {}).get("max_steps", None)

    if args.max_steps > 0:
        quick_steps = int(args.max_steps)
    else:
        if base_max_steps is None:
            quick_steps = int(args.min_steps)
        else:
            quick_steps = max(int(args.min_steps), int(float(base_max_steps) * float(args.ratio)))

    run_name = args.run_name or datetime.now().strftime("quick_%Y%m%d_%H%M%S")
    run_root = Path(args.run_root)
    if not run_root.is_absolute():
        run_root = repo_root / run_root
    run_dir = run_root / run_name
    metrics_file = run_dir / "quick_loss_metrics.json"

    # 将 val_check_interval 字符串转成最合适的字面量
    vci_raw = str(args.val_check_interval).strip().lower()
    if vci_raw in {"end", "last", "final"}:
        # quick 模式默认只在末尾校验一次，避免训练进度条被 val 阶段“冲快”
        _vci = int(quick_steps)
    else:
        try:
            if "." in vci_raw:
                _vci = float(vci_raw)
            else:
                _vci = int(vci_raw)
        except ValueError:
            raise ValueError(f"--val-check-interval 格式非法: {args.val_check_interval}")

    limit_train_batches = int(args.limit_train_batches) if int(args.limit_train_batches) > 0 else int(quick_steps)

    quick_overrides = list(args.overrides) + [
        "wandb.mode=offline",
        "wandb.group=quick_iter",
        f"wandb.name={run_name}",
        f"hydra.run.dir={run_dir.as_posix()}",
        "train.test=True",
        "callbacks.model_checkpoint.save_top_k=1",
        "callbacks.model_checkpoint.save_last=True",
        "callbacks.model_checkpoint.filename=best",
        "callbacks.model_checkpoint_every_epoch.save_top_k=0",
        "callbacks.model_checkpoint_every_epoch.save_last=False",
        f"trainer.max_steps={quick_steps}",
        "trainer.max_epochs=null",
        f"trainer.limit_train_batches={limit_train_batches}",
        f"trainer.val_check_interval={_vci}",
        f"trainer.limit_val_batches={args.limit_val_batches}",
        f"+trainer.limit_test_batches={args.limit_test_batches}",
        "+trainer.enable_progress_bar=False",
        "+callbacks.quick_loss_trend.window_size=" + str(args.window_size),
        "+callbacks.quick_loss_trend.num_bins=" + str(args.num_bins),
        "+callbacks.quick_loss_trend.print_every_n_steps=" + str(args.print_every),
        "+callbacks.quick_loss_trend.print_val_every_check=True",
        "+callbacks.quick_loss_trend.output_file=quick_loss_metrics.json",
    ]

    cmd = [args.python_bin, "-u", "-m", "train"] + quick_overrides
    print("[QuickRun Config]")
    print(f"  base_max_steps={base_max_steps}")
    print(f"  quick_steps={quick_steps}")
    print(f"  run_dir={run_dir}")
    print(f"  metrics_file={metrics_file}")
    print(f"  cmd={' '.join(cmd)}")

    if args.dry_run:
        return

    run_dir.mkdir(parents=True, exist_ok=True)
    write_run_metadata(
        run_dir / "quick_run_info.json",
        cmd=cmd,
        overrides=list(args.overrides),
        quick_overrides=quick_overrides,
        base_max_steps=base_max_steps,
        quick_steps=quick_steps,
        args=args,
        repo_root=repo_root,
    )
    (run_dir / "run_command.sh").write_text(
        "#!/usr/bin/env bash\n" + " ".join(shlex.quote(c) for c in cmd) + "\n",
        encoding="utf-8",
    )

    env = os.environ.copy()
    env["WANDB_DIR"] = str(run_dir / "wandb")
    env["PYTHONUNBUFFERED"] = "1"

    stdout_path = run_dir / "train_stdout.log"
    with stdout_path.open("w", encoding="utf-8") as logf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(repo_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="")
            logf.write(line)
        proc.wait()

    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    summarize_metrics(metrics_file)


if __name__ == "__main__":
    main()

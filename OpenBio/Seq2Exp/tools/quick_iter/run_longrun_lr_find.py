from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import importlib.util
import json
import os
import shlex
import sys
from pathlib import Path
from typing import Any, Dict, List

PREFERRED_PYTHON = Path("/home/ytshi/.conda/envs/GeneExp/bin/python")


def _ensure_runtime_python() -> None:
    if not PREFERRED_PYTHON.exists():
        return
    if Path(sys.executable).resolve() == PREFERRED_PYTHON.resolve():
        return
    os.execv(str(PREFERRED_PYTHON), [str(PREFERRED_PYTHON), __file__, *sys.argv[1:]])


_ensure_runtime_python()

import hydra
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from pytorch_lightning.tuner.tuning import Tuner

SCRIPT_PATH = Path(__file__).resolve()
SEQ2EXP_ROOT = SCRIPT_PATH.parents[2]
if str(SEQ2EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(SEQ2EXP_ROOT))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def now_stamp() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def slugify(text: str) -> str:
    safe = []
    for ch in text:
        if ch.isalnum() or ch in {"-", "_"}:
            safe.append(ch)
        else:
            safe.append("_")
    out = "".join(safe).strip("_")
    while "__" in out:
        out = out.replace("__", "_")
    return out or "run"


def load_org_module(script_path: Path):
    script_path = script_path.resolve()
    module_name = f"lr_find_org_{hashlib.sha1(str(script_path).encode('utf-8')).hexdigest()[:10]}"
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"无法加载 org 脚本：{script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对 longrun org 脚本执行独立 lr_find。")
    parser.add_argument("--org-script", required=True, help="目标 org train.py 的绝对路径")
    parser.add_argument(
        "--output-root",
        default=str(SEQ2EXP_ROOT / "tools" / "outputs" / "quick_iter" / "lr_find"),
        help="lr_find 输出根目录",
    )
    parser.add_argument("--run-name-prefix", default="longrun_lr_find", help="输出目录前缀")
    parser.add_argument("--min-lr", type=float, default=1e-6, help="lr_find 最小 lr")
    parser.add_argument("--max-lr", type=float, default=1e-2, help="lr_find 最大 lr")
    parser.add_argument("--num-training", type=int, default=120, help="lr_find 训练步数")
    parser.add_argument(
        "--mode",
        choices=["exponential", "linear"],
        default="exponential",
        help="lr_find 增长模式",
    )
    parser.add_argument(
        "--early-stop-threshold",
        type=float,
        default=4.0,
        help="损失相对最优值恶化多少倍后提前停止",
    )
    parser.add_argument("--skip-begin", type=int, default=10, help="建议 lr 时跳过前几个点")
    parser.add_argument("--skip-end", type=int, default=1, help="建议 lr 时跳过后几个点")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="附加 Hydra override，可重复传入，如 --set dataset.cell_type=K562",
    )
    parser.add_argument("--seed", type=int, default=None, help="覆盖 train.seed")
    parser.add_argument("--dry-run", action="store_true", help="只解析配置，不实际执行 lr_find")
    return parser.parse_args()


def resolve_run_dir(args: argparse.Namespace, org_module) -> Path:
    org_name = getattr(org_module, "ORG_NAME", "unknown_org")
    prefix = slugify(args.run_name_prefix)
    suffix = slugify(org_name)
    return ensure_dir(Path(args.output_root) / f"{prefix}_{suffix}_{now_stamp()}")


def build_overrides(org_module, run_name: str, run_dir: Path, extra_overrides: List[str]) -> List[str]:
    if not hasattr(org_module, "experiment_overrides"):
        raise RuntimeError("目标 org 脚本没有 experiment_overrides(run_name, run_dir) 接口，无法复用原配置。")
    overrides = list(org_module.experiment_overrides(run_name, run_dir))
    overrides.extend(extra_overrides)
    return overrides


def process_config(org_module, overrides: List[str]):
    if hasattr(org_module, "register_resolvers"):
        org_module.register_resolvers()
    config = org_module.compose_cfg(overrides)
    config = org_module.utils.train.process_config(config)
    return config


def build_lr_find_trainer(config):
    trainer_cfg = copy.deepcopy(config.trainer)
    trainer_cfg.devices = 1
    trainer_cfg.num_nodes = 1
    trainer_cfg.num_sanity_val_steps = 0
    trainer_cfg.enable_progress_bar = False
    trainer_cfg.limit_val_batches = 0.0
    trainer_cfg.check_val_every_n_epoch = 10**9
    trainer_cfg.val_check_interval = 1.0
    if "strategy" in trainer_cfg:
        del trainer_cfg["strategy"]
    if not torch.cuda.is_available():
        trainer_cfg.accelerator = "cpu"
        trainer_cfg.precision = 32
    return hydra.utils.instantiate(trainer_cfg, callbacks=[], logger=False)


def build_model(org_module, config):
    if config.train.seed is not None:
        pl.seed_everything(config.train.seed, workers=True)

    if config.train.single_CV:
        config.dataset.k_fold = int(config.train.single_CV)

    model = org_module.OrgLightningModule(config)
    pretrained_path = config.train.get("pretrained_model_path", None)
    if pretrained_path:
        model = org_module.OrgLightningModule.load_from_checkpoint(
            pretrained_path,
            config=config,
            strict=config.train.pretrained_model_strict_load,
        )
    return model


def write_curve(path: Path, lrs: List[float], losses: List[float]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["index", "lr", "loss"])
        for idx, (lr, loss) in enumerate(zip(lrs, losses)):
            writer.writerow([idx, lr, loss])


def serialize_config(config) -> Dict[str, Any]:
    return OmegaConf.to_container(config, resolve=True)


def main() -> int:
    args = parse_args()
    org_script = Path(args.org_script).resolve()
    if not org_script.exists():
        raise SystemExit(f"找不到 org 脚本：{org_script}")

    org_module = load_org_module(org_script)
    run_dir = resolve_run_dir(args, org_module)
    run_name = run_dir.name

    extra_overrides = list(args.set)
    if args.seed is not None:
        extra_overrides.append(f"train.seed={int(args.seed)}")

    overrides = build_overrides(org_module, run_name, run_dir, extra_overrides)
    config = process_config(org_module, overrides)

    metadata = {
        "org_script": str(org_script),
        "run_dir": str(run_dir),
        "run_name": run_name,
        "min_lr": float(args.min_lr),
        "max_lr": float(args.max_lr),
        "num_training": int(args.num_training),
        "mode": args.mode,
        "early_stop_threshold": float(args.early_stop_threshold),
        "skip_begin": int(args.skip_begin),
        "skip_end": int(args.skip_end),
        "extra_overrides": extra_overrides,
        "resolved_overrides": overrides,
        "command": " ".join(shlex.quote(p) for p in sys.argv),
    }
    ensure_dir(run_dir)
    (run_dir / "run_command.sh").write_text("#!/usr/bin/env bash\n" + metadata["command"] + "\n", encoding="utf-8")
    (run_dir / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "resolved_config.json").write_text(
        json.dumps(serialize_config(config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if args.dry_run:
        print(json.dumps(metadata, ensure_ascii=False, indent=2))
        return 0

    trainer = build_lr_find_trainer(config)
    model = build_model(org_module, config)
    tuner = Tuner(trainer)
    try:
        lr_finder = tuner.lr_find(
            model,
            min_lr=args.min_lr,
            max_lr=args.max_lr,
            num_training=args.num_training,
            mode=args.mode,
            early_stop_threshold=args.early_stop_threshold,
            update_attr=False,
        )
    except RuntimeError as exc:
        message = str(exc)
        if "Expected x.is_cuda() to be true" in message:
            raise SystemExit(
                "当前模型依赖 CUDA-only 算子，lr_find 不能在 CPU 上执行。"
                "请使用 GPU 运行，或不要覆盖 trainer.accelerator=cpu。"
            ) from exc
        raise
    if lr_finder is None:
        raise SystemExit("lr_find 没有返回结果。")

    lrs = list(lr_finder.results.get("lr", []))
    losses = list(lr_finder.results.get("loss", []))
    curve_path = run_dir / "lr_find_curve.tsv"
    write_curve(curve_path, lrs, losses)

    valid_pairs = [(float(lr), float(loss)) for lr, loss in zip(lrs, losses) if loss is not None]
    if not valid_pairs:
        raise SystemExit("lr_find 没有产生有效曲线点。")

    min_loss_lr, min_loss_value = min(valid_pairs, key=lambda pair: pair[1])
    try:
        suggested_lr = lr_finder.suggestion(skip_begin=args.skip_begin, skip_end=args.skip_end)
    except Exception:
        suggested_lr = None

    summary = {
        **metadata,
        "suggested_lr": suggested_lr,
        "min_loss_lr": min_loss_lr,
        "min_loss_value": min_loss_value,
        "num_points": len(valid_pairs),
        "curve_file": str(curve_path),
    }
    (run_dir / "lr_find_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        "[LRFind] "
        f"run_dir={run_dir} "
        f"suggested_lr={suggested_lr} "
        f"min_loss_lr={min_loss_lr:.8g} "
        f"min_loss={min_loss_value:.6f} "
        f"num_points={len(valid_pairs)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

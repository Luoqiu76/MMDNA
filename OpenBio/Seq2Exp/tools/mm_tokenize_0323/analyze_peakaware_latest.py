#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from omegaconf import OmegaConf


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train import SequenceLightningModule  # noqa: E402
from src.models.sequence.GenomicMultimodalFamilyBase import signal_strength_map  # noqa: E402


@dataclass
class StateSummary:
    name: str
    ckpt_path: str
    split: str
    num_samples: int
    mse: float
    mae: float
    pearson: float
    pred_mean: float
    pred_std: float
    pred_min: float
    pred_max: float
    target_mean: float
    target_std: float
    unique_preds_6dp: int
    pred_to_target_std_ratio: float
    hidden_std_mean: float
    final_tokens_std_mean: float
    pooled_tokens_std_mean: float
    boundary_mean_mean: float
    boundary_std_mean: float
    segmentation_mean_mean: float
    segmentation_std_mean: float
    span_importance_std_mean: float
    signal_strength_std_mean: float
    signal_boundary_corr_mean: float
    likely_failure_modes: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose PeakAware collapse by comparing latest and best checkpoints.")
    parser.add_argument(
        "--latest-run-dir",
        default="/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_mm_tokenize_0323/20260323_lmmtok_peakaware_bs8_50k_resume_evalsafe",
        help="Latest PeakAware run dir.",
    )
    parser.add_argument(
        "--reference-run-dir",
        default="/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_mm_tokenize_0323/20260323_lmmtok_peakaware_bs8_50k",
        help="Reference PeakAware run dir containing the best checkpoint.",
    )
    parser.add_argument("--latest-ckpt", default="", help="Explicit latest ckpt path; default is latest run checkpoints/last.ckpt.")
    parser.add_argument("--reference-ckpt", default="", help="Explicit reference/best ckpt path; default resolves from reference run.")
    parser.add_argument("--split", default="val", choices=["val", "test"], help="Which split to analyze.")
    parser.add_argument("--device", default="cuda", help="cuda, cpu, or auto.")
    parser.add_argument("--max-batches", type=int, default=64, help="0 means full split.")
    parser.add_argument("--force-batch-size-eval", type=int, default=1)
    parser.add_argument("--force-num-workers", type=int, default=0)
    parser.add_argument("--output-root", default="outputs/diagnostics/peakaware_latest")
    return parser.parse_args()


def repo_root() -> Path:
    return PROJECT_ROOT


def read_cfg(run_dir: Path):
    config_json = run_dir / "config.json"
    if config_json.exists():
        return OmegaConf.create(json.loads(config_json.read_text(encoding="utf-8")))
    hydra_cfg = run_dir / ".hydra" / "config.yaml"
    if hydra_cfg.exists():
        return OmegaConf.load(hydra_cfg)
    raise FileNotFoundError(f"未找到 config.json/.hydra/config.yaml: {run_dir}")


def prepare_cfg(cfg, split: str, batch_size_eval: int, num_workers: int):
    cfg = OmegaConf.create(OmegaConf.to_container(cfg, resolve=False))
    cfg.train.only_test = False
    cfg.train.test = False
    cfg.train.ckpt = None
    cfg.train.remove_val_loader_in_eval = split != "val"
    cfg.train.remove_test_loader_in_eval = split != "test"
    cfg.trainer.devices = 1
    if "strategy" in cfg.trainer:
        del cfg.trainer["strategy"]
    cfg.wandb = None
    cfg.dataset.batch_size_eval = int(batch_size_eval)
    cfg.loader.num_workers = int(num_workers)
    return cfg


def resolve_latest_ckpt(run_dir: Path, explicit: str = "") -> Path:
    if explicit:
        return Path(explicit).resolve()
    ckpt = run_dir / "checkpoints" / "last.ckpt"
    if ckpt.exists():
        return ckpt.resolve()
    raise FileNotFoundError(f"未找到 latest last.ckpt: {ckpt}")


def resolve_reference_ckpt(run_dir: Path, explicit: str = "") -> Path:
    if explicit:
        return Path(explicit).resolve()
    candidates = sorted((run_dir / "checkpoints" / "val").glob("*.ckpt"))
    if candidates:
        return candidates[0].resolve()
    best_candidates = sorted((run_dir / "checkpoints").glob("best*.ckpt"))
    if best_candidates:
        return best_candidates[0].resolve()
    raise FileNotFoundError(f"未找到 reference best ckpt: {run_dir}")


def move_to_device(x: Any, device: torch.device) -> Any:
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, tuple):
        return tuple(move_to_device(v, device) for v in x)
    if isinstance(x, list):
        return [move_to_device(v, device) for v in x]
    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}
    return x


def resolve_eval_loader(module: SequenceLightningModule, split: str):
    loaders = module.val_dataloader() if split == "val" else module.test_dataloader()
    if isinstance(loaders, list):
        return loaders[0]
    return loaders


def model_inputs_from_batch(batch: Sequence[Any]) -> Dict[str, Any]:
    seqs, bio_mask, peak_mask, rna_feat, signals, mask_regions, _, _ = batch
    return {
        "seqs": seqs,
        "signals": signals,
        "mask_regions": mask_regions,
        "bio_mask": bio_mask,
        "peak_mask": peak_mask,
        "rna_feat": rna_feat,
        "return_dict": True,
    }


def safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    if np.allclose(a.std(), 0.0) or np.allclose(b.std(), 0.0):
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def np_stats(values: Sequence[float]) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()), float(arr.std())


def load_module(cfg, ckpt_path: Path, device: torch.device) -> SequenceLightningModule:
    module = SequenceLightningModule(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    module.load_state_dict(state_dict, strict=False)
    module.to(device)
    module.eval()
    return module


def detect_failure_modes(summary: Dict[str, float]) -> List[str]:
    issues: List[str] = []
    pred_std = float(summary["pred_std"])
    target_std = float(summary["target_std"])
    boundary_std = float(summary["boundary_std_mean"])
    seg_std = float(summary["segmentation_std_mean"])
    pooled_std = float(summary["pooled_tokens_std_mean"])
    final_std = float(summary["final_tokens_std_mean"])
    signal_corr = float(summary["signal_boundary_corr_mean"])

    if target_std > 0.0 and pred_std / max(target_std, 1e-8) < 0.10:
        issues.append("输出方差极低，接近常数预测塌缩")
    if boundary_std < 0.03:
        issues.append("boundary_probs 几乎无波动，边界头接近常数")
    if seg_std < 0.05:
        issues.append("segmentation_logits 方差很低，分段头可能已塌缩")
    if pooled_std < 0.05 and final_std < 0.08:
        issues.append("post-token 表示方差偏低，聚合后表示可能同质化")
    if abs(signal_corr) < 0.05:
        issues.append("boundary 与 signal_strength 相关性很弱，peak-aware 分支可能没有真正利用 signal")
    if not issues:
        issues.append("未检测到显著塌缩信号，需结合更长窗口或更多 batch 复核")
    return issues


def analyze_state(
    name: str,
    cfg,
    ckpt_path: Path,
    split: str,
    device: torch.device,
    max_batches: int,
) -> Tuple[StateSummary, List[Dict[str, Any]]]:
    module = load_module(cfg, ckpt_path, device)
    dataloader = resolve_eval_loader(module, split)

    preds: List[float] = []
    targets: List[float] = []
    rows: List[Dict[str, Any]] = []

    hidden_stds: List[float] = []
    final_token_stds: List[float] = []
    pooled_token_stds: List[float] = []
    boundary_means: List[float] = []
    boundary_stds: List[float] = []
    segmentation_means: List[float] = []
    segmentation_stds: List[float] = []
    span_importance_stds: List[float] = []
    signal_strength_stds: List[float] = []
    signal_boundary_corrs: List[float] = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(dataloader):
            if max_batches > 0 and batch_idx >= max_batches:
                break
            batch = move_to_device(batch, device)
            inputs = model_inputs_from_batch(batch)
            outputs = module.model(**inputs)

            logits = outputs["logits"].detach().flatten().cpu().float().numpy()
            target = batch[-2].detach().flatten().cpu().float().numpy()
            eids = batch[-1]

            hidden = outputs["hidden_states"].detach().cpu().float()
            final_tokens = outputs["final_tokens"].detach().cpu().float()
            pooled_tokens = outputs["pooled_tokens"].detach().cpu().float()
            boundary_probs = outputs.get("boundary_probs")
            segmentation_logits = outputs.get("segmentation_logits")
            span_importance = outputs.get("span_importance")

            bio_mask = batch[1].detach()
            peak_mask = batch[2].detach()
            signals = batch[4].detach()
            mask_regions = batch[5].detach()
            sig_strength = signal_strength_map(
                signals,
                peak_mask=peak_mask,
                bio_mask=bio_mask,
                mask_regions=mask_regions,
            ).detach().cpu().float()

            bsz = int(len(logits))
            for i in range(bsz):
                pred_i = float(logits[i])
                target_i = float(target[i])
                eid_i = str(eids[i]) if isinstance(eids, (list, tuple)) else str(eids)

                preds.append(pred_i)
                targets.append(target_i)

                hidden_std = float(hidden[i].std().item())
                final_std = float(final_tokens[i].std().item())
                pooled_std = float(pooled_tokens[i].std().item())
                signal_std = float(sig_strength[i].std().item())

                hidden_stds.append(hidden_std)
                final_token_stds.append(final_std)
                pooled_token_stds.append(pooled_std)
                signal_strength_stds.append(signal_std)

                boundary_mean = 0.0
                boundary_std = 0.0
                boundary_signal_corr = 0.0
                if torch.is_tensor(boundary_probs):
                    boundary_vec = boundary_probs[i].detach().cpu().float()
                    boundary_mean = float(boundary_vec.mean().item())
                    boundary_std = float(boundary_vec.std().item())
                    boundary_np = boundary_vec.numpy()
                    signal_np = sig_strength[i].numpy()
                    boundary_signal_corr = safe_corr(boundary_np, signal_np)
                    boundary_means.append(boundary_mean)
                    boundary_stds.append(boundary_std)
                    signal_boundary_corrs.append(boundary_signal_corr)

                seg_mean = 0.0
                seg_std = 0.0
                if torch.is_tensor(segmentation_logits):
                    seg_vec = segmentation_logits[i].detach().cpu().float()
                    seg_mean = float(seg_vec.mean().item())
                    seg_std = float(seg_vec.std().item())
                    segmentation_means.append(seg_mean)
                    segmentation_stds.append(seg_std)

                span_std = 0.0
                if torch.is_tensor(span_importance):
                    span_std = float(span_importance[i].detach().cpu().float().std().item())
                    span_importance_stds.append(span_std)

                rows.append(
                    {
                        "batch_idx": batch_idx,
                        "sample_idx": i,
                        "eid": eid_i,
                        "pred": pred_i,
                        "target": target_i,
                        "abs_error": abs(pred_i - target_i),
                        "hidden_std": hidden_std,
                        "final_tokens_std": final_std,
                        "pooled_tokens_std": pooled_std,
                        "boundary_mean": boundary_mean,
                        "boundary_std": boundary_std,
                        "segmentation_mean": seg_mean,
                        "segmentation_std": seg_std,
                        "span_importance_std": span_std,
                        "signal_strength_std": signal_std,
                        "signal_boundary_corr": boundary_signal_corr,
                    }
                )

    preds_np = np.asarray(preds, dtype=np.float64)
    targets_np = np.asarray(targets, dtype=np.float64)
    mse = float(np.mean((preds_np - targets_np) ** 2)) if preds_np.size else 0.0
    mae = float(np.mean(np.abs(preds_np - targets_np))) if preds_np.size else 0.0
    pearson = safe_corr(preds_np, targets_np)

    summary_payload = {
        "pred_std": float(preds_np.std()) if preds_np.size else 0.0,
        "target_std": float(targets_np.std()) if targets_np.size else 0.0,
        "boundary_std_mean": np_stats(boundary_stds)[0],
        "segmentation_std_mean": np_stats(segmentation_stds)[0],
        "pooled_tokens_std_mean": np_stats(pooled_token_stds)[0],
        "final_tokens_std_mean": np_stats(final_token_stds)[0],
        "signal_boundary_corr_mean": np_stats(signal_boundary_corrs)[0],
    }

    summary = StateSummary(
        name=name,
        ckpt_path=str(ckpt_path),
        split=split,
        num_samples=int(preds_np.size),
        mse=mse,
        mae=mae,
        pearson=pearson,
        pred_mean=float(preds_np.mean()) if preds_np.size else 0.0,
        pred_std=float(preds_np.std()) if preds_np.size else 0.0,
        pred_min=float(preds_np.min()) if preds_np.size else 0.0,
        pred_max=float(preds_np.max()) if preds_np.size else 0.0,
        target_mean=float(targets_np.mean()) if targets_np.size else 0.0,
        target_std=float(targets_np.std()) if targets_np.size else 0.0,
        unique_preds_6dp=int(np.unique(np.round(preds_np, 6)).size) if preds_np.size else 0,
        pred_to_target_std_ratio=float(preds_np.std() / max(targets_np.std(), 1e-8)) if preds_np.size else 0.0,
        hidden_std_mean=np_stats(hidden_stds)[0],
        final_tokens_std_mean=np_stats(final_token_stds)[0],
        pooled_tokens_std_mean=np_stats(pooled_token_stds)[0],
        boundary_mean_mean=np_stats(boundary_means)[0],
        boundary_std_mean=np_stats(boundary_stds)[0],
        segmentation_mean_mean=np_stats(segmentation_means)[0],
        segmentation_std_mean=np_stats(segmentation_stds)[0],
        span_importance_std_mean=np_stats(span_importance_stds)[0],
        signal_strength_std_mean=np_stats(signal_strength_stds)[0],
        signal_boundary_corr_mean=np_stats(signal_boundary_corrs)[0],
        likely_failure_modes=detect_failure_modes(summary_payload),
    )
    return summary, rows


def compare_states(latest: StateSummary, reference: StateSummary) -> Dict[str, Any]:
    latest_dict = latest.__dict__
    ref_dict = reference.__dict__
    compare_keys = [
        "mse",
        "mae",
        "pearson",
        "pred_std",
        "pred_to_target_std_ratio",
        "hidden_std_mean",
        "final_tokens_std_mean",
        "pooled_tokens_std_mean",
        "boundary_std_mean",
        "segmentation_std_mean",
        "signal_boundary_corr_mean",
    ]
    deltas = {f"delta_{k}": float(latest_dict[k] - ref_dict[k]) for k in compare_keys}

    findings: List[str] = []
    if latest.pred_std < 0.5 * max(reference.pred_std, 1e-8):
        findings.append("latest checkpoint 的输出方差远小于 reference，存在明显输出塌缩。")
    if latest.boundary_std_mean < 0.5 * max(reference.boundary_std_mean, 1e-8):
        findings.append("latest checkpoint 的 boundary 分数方差明显下降，边界头趋于常数。")
    if latest.segmentation_std_mean < 0.5 * max(reference.segmentation_std_mean, 1e-8):
        findings.append("latest checkpoint 的 segmentation logits 方差明显下降，分段头趋于平坦。")
    if latest.pooled_tokens_std_mean < 0.7 * max(reference.pooled_tokens_std_mean, 1e-8):
        findings.append("latest checkpoint 的 pooled token 表示方差下降，token 聚合后出现同质化。")
    if latest.signal_boundary_corr_mean < reference.signal_boundary_corr_mean - 0.05:
        findings.append("latest checkpoint 对 signal 的利用减弱，boundary 与 signal_strength 的相关性下降。")
    if not findings:
        findings.append("latest 与 reference 差异不表现为单一方差坍缩，需结合更长窗口继续看。")

    return {
        "latest_name": latest.name,
        "reference_name": reference.name,
        **deltas,
        "findings": findings,
    }


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    rows = list(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summary_to_dict(summary: StateSummary) -> Dict[str, Any]:
    return {
        key: (list(value) if isinstance(value, tuple) else value)
        for key, value in summary.__dict__.items()
    }


def write_markdown(
    output_path: Path,
    latest: StateSummary,
    reference: StateSummary,
    comparison: Dict[str, Any],
) -> None:
    lines = [
        "# PeakAware Collapse Diagnosis",
        "",
        f"- 生成时间: {datetime.utcnow().isoformat()}Z",
        f"- latest ckpt: `{latest.ckpt_path}`",
        f"- reference ckpt: `{reference.ckpt_path}`",
        f"- split: `{latest.split}`",
        "",
        "## Latest",
        f"- samples: `{latest.num_samples}`",
        f"- mse/mae/pearson: `{latest.mse:.6f}` / `{latest.mae:.6f}` / `{latest.pearson:.6f}`",
        f"- pred mean/std/min/max: `{latest.pred_mean:.6f}` / `{latest.pred_std:.6f}` / `{latest.pred_min:.6f}` / `{latest.pred_max:.6f}`",
        f"- target mean/std: `{latest.target_mean:.6f}` / `{latest.target_std:.6f}`",
        f"- unique preds (6dp): `{latest.unique_preds_6dp}`",
        f"- pred/target std ratio: `{latest.pred_to_target_std_ratio:.6f}`",
        f"- hidden/final/pooled std: `{latest.hidden_std_mean:.6f}` / `{latest.final_tokens_std_mean:.6f}` / `{latest.pooled_tokens_std_mean:.6f}`",
        f"- boundary mean/std: `{latest.boundary_mean_mean:.6f}` / `{latest.boundary_std_mean:.6f}`",
        f"- segmentation mean/std: `{latest.segmentation_mean_mean:.6f}` / `{latest.segmentation_std_mean:.6f}`",
        f"- span_importance std mean: `{latest.span_importance_std_mean:.6f}`",
        f"- signal_strength std mean: `{latest.signal_strength_std_mean:.6f}`",
        f"- signal-boundary corr mean: `{latest.signal_boundary_corr_mean:.6f}`",
        "",
        "Latest failure modes:",
    ]
    for item in latest.likely_failure_modes:
        lines.append(f"- {item}")
    lines += [
        "",
        "## Reference",
        f"- mse/mae/pearson: `{reference.mse:.6f}` / `{reference.mae:.6f}` / `{reference.pearson:.6f}`",
        f"- pred std: `{reference.pred_std:.6f}`",
        f"- boundary std: `{reference.boundary_std_mean:.6f}`",
        f"- segmentation std: `{reference.segmentation_std_mean:.6f}`",
        f"- pooled std: `{reference.pooled_tokens_std_mean:.6f}`",
        f"- signal-boundary corr: `{reference.signal_boundary_corr_mean:.6f}`",
        "",
        "## Comparison Findings",
    ]
    for item in comparison["findings"]:
        lines.append(f"- {item}")
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    latest_run_dir = Path(args.latest_run_dir).resolve()
    reference_run_dir = Path(args.reference_run_dir).resolve()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    if device_name == "cpu":
        raise RuntimeError("PeakAware 诊断当前不支持 CPU：底层 Caduceus/Mamba causal_conv1d 需要 CUDA。请改用 --device cuda。")
    device = torch.device(device_name)

    latest_cfg = prepare_cfg(read_cfg(latest_run_dir), args.split, args.force_batch_size_eval, args.force_num_workers)
    latest_ckpt = resolve_latest_ckpt(latest_run_dir, args.latest_ckpt)
    reference_ckpt = resolve_reference_ckpt(reference_run_dir, args.reference_ckpt)

    output_root = Path(args.output_root)
    if not output_root.is_absolute():
        output_root = (repo_root() / output_root).resolve()
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_dir = output_root / f"peakaware_latest_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    latest_summary, latest_rows = analyze_state(
        "latest_last",
        latest_cfg,
        latest_ckpt,
        args.split,
        device,
        args.max_batches,
    )
    reference_summary, reference_rows = analyze_state(
        "reference_best",
        latest_cfg,
        reference_ckpt,
        args.split,
        device,
        args.max_batches,
    )
    comparison = compare_states(latest_summary, reference_summary)

    write_json(output_dir / "latest_summary.json", summary_to_dict(latest_summary))
    write_json(output_dir / "reference_summary.json", summary_to_dict(reference_summary))
    write_json(output_dir / "comparison.json", comparison)
    write_csv(output_dir / "latest_samples.csv", latest_rows)
    write_csv(output_dir / "reference_samples.csv", reference_rows)
    write_markdown(output_dir / "summary.md", latest_summary, reference_summary, comparison)

    print(json.dumps(
        {
            "output_dir": str(output_dir),
            "latest_summary": summary_to_dict(latest_summary),
            "reference_summary": summary_to_dict(reference_summary),
            "comparison": comparison,
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()

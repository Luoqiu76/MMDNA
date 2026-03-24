#!/usr/bin/env python
from __future__ import annotations

import argparse
import inspect
import json
import socket
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf


def register_resolvers() -> None:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("div_up", lambda x, y: (x + y - 1) // y, replace=True)
    OmegaConf.register_new_resolver("min", lambda x, y: min([x, y]), replace=True)


@dataclass
class SampleRecord:
    global_index: int
    eid: str
    pred: float
    target: float
    abs_error: float
    sq_error: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Gradient-based attribution analysis on test set.")
    parser.add_argument("--run-dir", type=str, default="", help="quick_iter run 目录；可自动读取 base_overrides 和 checkpoint。")
    parser.add_argument("--ckpt", type=str, default="", help="显式 checkpoint 路径；为空时自动从 run-dir 推断。")
    parser.add_argument("--config-dir", type=str, default="configs")
    parser.add_argument("--config-name", type=str, default="config")
    parser.add_argument("--overrides", nargs="*", default=[], help="未提供 run-dir 时，显式传入 Hydra overrides。")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"])
    parser.add_argument("--python-note", type=str, default="", help="写入 metadata 的备注字段。")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-root", type=str, default="outputs/attribution_analysis")
    parser.add_argument("--num-examples-per-group", type=int, default=8, help="correct/wrong 各选多少样本做梯度。")
    parser.add_argument("--max-samples", type=int, default=0, help="0 表示扫完整个 split；>0 表示仅扫前 N 个样本。")
    parser.add_argument("--top-k-windows", type=int, default=10)
    parser.add_argument("--window-size", type=int, default=512)
    parser.add_argument("--window-stride", type=int, default=256)
    parser.add_argument("--top-k-spans", type=int, default=10)
    parser.add_argument("--center-len", type=int, default=2000)
    parser.add_argument("--signal-weight-bio-mask", type=float, default=0.5)
    parser.add_argument("--signal-weight-mask-region", type=float, default=0.25)
    parser.add_argument("--force-batch-size-eval", type=int, default=1)
    parser.add_argument("--force-num-workers", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def compose_cfg(config_dir: Path, config_name: str, overrides: Sequence[str]):
    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(config_name=config_name, overrides=list(overrides))
    return cfg


def load_resolved_cfg_from_run_dir(run_dir: Path) -> Tuple[Optional[Any], str]:
    config_json = run_dir / "config.json"
    if config_json.exists():
        payload = json.loads(config_json.read_text(encoding="utf-8"))
        return OmegaConf.create(payload), str(config_json)

    hydra_cfg = run_dir / ".hydra" / "config.yaml"
    if hydra_cfg.exists():
        return OmegaConf.load(hydra_cfg), str(hydra_cfg)

    return None, ""


def load_run_overrides(run_dir: Path) -> List[str]:
    quick_info = run_dir / "quick_run_info.json"
    if not quick_info.exists():
        raise FileNotFoundError(f"未找到 quick_run_info.json: {quick_info}")
    payload = json.loads(quick_info.read_text(encoding="utf-8"))
    return [str(v) for v in payload.get("base_overrides", [])]


def ensure_safe_overrides(overrides: Sequence[str]) -> List[str]:
    safe = list(overrides)
    if not any(str(item).startswith("train.gpu_mem=") for item in safe):
        safe.append("train.gpu_mem=25")
    return safe


def find_checkpoint(run_dir: Path, explicit_ckpt: str = "") -> Path:
    if explicit_ckpt:
        ckpt_path = Path(explicit_ckpt)
        return ckpt_path if ckpt_path.is_absolute() else (repo_root() / ckpt_path).resolve()

    metrics_path = run_dir / "quick_loss_metrics.json"
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        best_path = str(payload.get("checkpoint", {}).get("best_model_path", "") or "")
        if best_path:
            best = Path(best_path)
            if not best.is_absolute():
                best = (run_dir / best).resolve()
            if best.exists():
                return best

    checkpoint_dir = run_dir / "checkpoints"
    if checkpoint_dir.exists():
        candidates = sorted(checkpoint_dir.glob("best*.ckpt")) + sorted(checkpoint_dir.glob("*.ckpt"))
        if candidates:
            return candidates[0].resolve()

    raise FileNotFoundError(f"无法在 {run_dir} 自动找到 checkpoint。")


def resolve_run_name(args: argparse.Namespace, run_dir: Optional[Path]) -> str:
    if run_dir is not None:
        return run_dir.name
    return datetime.now().strftime("ad_hoc_%Y%m%d_%H%M%S")


def output_dir_for(output_root: str, run_name: str, split: str) -> Path:
    root = Path(output_root)
    if not root.is_absolute():
        root = (repo_root() / root).resolve()
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return root / f"{run_name}_{split}_{stamp}"


def sample_id_to_str(eid: Any) -> str:
    if isinstance(eid, str):
        return eid
    if isinstance(eid, bytes):
        return eid.decode()
    if isinstance(eid, torch.Tensor):
        if eid.ndim == 0:
            return str(eid.item())
        return str(eid.detach().cpu().tolist())
    if isinstance(eid, (list, tuple)) and len(eid) == 1:
        return sample_id_to_str(eid[0])
    return str(eid)


def maybe_tensor_to_numpy(x: Optional[torch.Tensor]) -> Optional[np.ndarray]:
    if x is None:
        return None
    return x.detach().cpu().float().numpy()


def supports_keyword(fn: Any, name: str) -> bool:
    try:
        return name in inspect.signature(fn).parameters
    except Exception:
        return False


def prediction_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        for key in ("logits", "pred_expr", "pred", "prediction"):
            if key in output and isinstance(output[key], torch.Tensor):
                return output[key]
        raise TypeError(f"dict 输出里找不到预测张量，可用 keys={list(output.keys())}")
    if isinstance(output, (tuple, list)) and output:
        return prediction_tensor(output[0])
    raise TypeError(f"无法从输出类型 {type(output)} 中提取预测张量。")


def move_to_device(x: Any, device: torch.device) -> Any:
    if isinstance(x, torch.Tensor):
        return x.to(device)
    if isinstance(x, list):
        return [move_to_device(v, device) for v in x]
    if isinstance(x, tuple):
        return tuple(move_to_device(v, device) for v in x)
    if isinstance(x, dict):
        return {k: move_to_device(v, device) for k, v in x.items()}
    return x


def batch_length(batch: Sequence[Any]) -> int:
    for item in batch:
        if isinstance(item, torch.Tensor):
            return int(item.shape[0])
        if isinstance(item, (list, tuple)):
            return len(item)
    raise ValueError("无法从 batch 推断 batch_size。")


def slice_batch(batch: Sequence[Any], idx: int) -> Tuple[Any, ...]:
    sliced: List[Any] = []
    for item in batch:
        if isinstance(item, torch.Tensor):
            sliced.append(item[idx:idx + 1])
        elif isinstance(item, list):
            sliced.append([item[idx]])
        elif isinstance(item, tuple):
            sliced.append((item[idx],))
        else:
            sliced.append(item)
    return tuple(sliced)


def build_signal_strength(
    signals: torch.Tensor,
    peak_mask: Optional[torch.Tensor],
    bio_mask: Optional[torch.Tensor],
    mask_regions: Optional[torch.Tensor],
    bio_weight: float,
    region_weight: float,
) -> torch.Tensor:
    strength = torch.relu(signals).sum(dim=-1)
    if peak_mask is not None:
        peak = peak_mask.sum(dim=-1) if peak_mask.dim() == 3 else peak_mask
        strength = strength + peak.to(strength.dtype)
    if bio_mask is not None:
        bio = bio_mask.sum(dim=-1) if bio_mask.dim() == 3 else bio_mask
        strength = strength + float(bio_weight) * bio.to(strength.dtype)
    if mask_regions is not None:
        region = mask_regions.sum(dim=-1) if mask_regions.dim() == 3 else mask_regions
        strength = strength + float(region_weight) * region.to(strength.dtype)
    return strength


def center_bounds(length: int, center_len: int) -> Tuple[int, int]:
    keep = max(1, min(int(center_len), int(length)))
    start = max(0, (int(length) - keep) // 2)
    end = min(int(length), start + keep)
    return start, end


def safe_ratio(numer: float, denom: float) -> float:
    if abs(float(denom)) < 1e-12:
        return 0.0
    return float(numer) / float(denom)


def safe_corrcoef(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    if np.allclose(a.std(), 0.0) or np.allclose(b.std(), 0.0):
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def tensor_window_summaries(
    attr: torch.Tensor,
    signal_strength: torch.Tensor,
    peak_mask: Optional[torch.Tensor],
    bio_mask: Optional[torch.Tensor],
    center_start: int,
    center_end: int,
    *,
    window_size: int,
    window_stride: int,
    top_k: int,
) -> List[Dict[str, Any]]:
    length = int(attr.numel())
    if length == 0:
        return []

    peak_vec = None if peak_mask is None else (peak_mask.sum(dim=-1) if peak_mask.dim() == 2 else peak_mask)
    bio_vec = None if bio_mask is None else (bio_mask.sum(dim=-1) if bio_mask.dim() == 2 else bio_mask)
    summaries: List[Dict[str, Any]] = []
    for start in range(0, max(1, length - window_size + 1), max(1, window_stride)):
        end = min(length, start + int(window_size))
        attr_slice = attr[start:end]
        signal_slice = signal_strength[start:end]
        overlap = max(0, min(end, center_end) - max(start, center_start))
        peak_mean = float(peak_vec[start:end].float().mean().item()) if peak_vec is not None else 0.0
        bio_mean = float(bio_vec[start:end].float().mean().item()) if bio_vec is not None else 0.0
        summaries.append(
            {
                "start": start,
                "end": end,
                "attr_sum": float(attr_slice.sum().item()),
                "attr_mean": float(attr_slice.mean().item()),
                "signal_mean": float(signal_slice.mean().item()),
                "center_overlap_ratio": safe_ratio(overlap, max(1, end - start)),
                "peak_mean": peak_mean,
                "bio_mean": bio_mean,
            }
        )

    summaries.sort(key=lambda x: x["attr_sum"], reverse=True)
    return summaries[:top_k]


def span_summaries_from_metadata(
    attr: torch.Tensor,
    signal_strength: torch.Tensor,
    span_metadata: Dict[str, torch.Tensor],
    center_start: int,
    center_end: int,
    *,
    top_k: int,
) -> List[Dict[str, Any]]:
    starts = span_metadata.get("starts")
    ends = span_metadata.get("ends")
    scale_ids = span_metadata.get("scale_ids")
    if starts is None or ends is None or scale_ids is None:
        return []

    summaries: List[Dict[str, Any]] = []
    for start_t, end_t, scale_t in zip(starts, ends, scale_ids):
        start = int(start_t.item())
        end = int(end_t.item())
        if end <= start:
            continue
        attr_slice = attr[start:end]
        signal_slice = signal_strength[start:end]
        overlap = max(0, min(end, center_end) - max(start, center_start))
        summaries.append(
            {
                "start": start,
                "end": end,
                "scale_id": int(scale_t.item()),
                "attr_sum": float(attr_slice.sum().item()),
                "attr_mean": float(attr_slice.mean().item()),
                "signal_mean": float(signal_slice.mean().item()),
                "center_overlap_ratio": safe_ratio(overlap, max(1, end - start)),
            }
        )

    summaries.sort(key=lambda x: x["attr_sum"], reverse=True)
    return summaries[:top_k]


def try_model_return_dict(
    model: torch.nn.Module,
    inputs: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    if not supports_keyword(model.forward, "return_dict"):
        return None
    try:
        with torch.no_grad():
            outputs = model(return_dict=True, **inputs)
        return outputs if isinstance(outputs, dict) else None
    except Exception:
        return None


def locate_best_model_path(run_dir: Path, ckpt_path: Path) -> str:
    try:
        return str(ckpt_path.relative_to(run_dir))
    except Exception:
        return str(ckpt_path)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize_group(rows: Sequence[Dict[str, Any]], group_name: str) -> Dict[str, Any]:
    if not rows:
        return {"group": group_name, "count": 0}

    def mean_of(key: str) -> float:
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        return float(np.mean(values)) if values else 0.0

    return {
        "group": group_name,
        "count": len(rows),
        "mean_abs_error": mean_of("abs_error"),
        "mean_sq_error": mean_of("sq_error"),
        "mean_pred": mean_of("pred"),
        "mean_target": mean_of("target"),
        "mean_center_attr_ratio": mean_of("center_attr_ratio"),
        "mean_peak_attr_ratio": mean_of("peak_attr_ratio"),
        "mean_bio_attr_ratio": mean_of("bio_attr_ratio"),
        "mean_includelist_attr_ratio": mean_of("includelist_attr_ratio"),
        "mean_blacklist_attr_ratio": mean_of("blacklist_attr_ratio"),
        "mean_attr_signal_corr": mean_of("attr_signal_corr"),
        "mean_top_window_center_overlap": mean_of("top_window_center_overlap"),
        "mean_top_window_signal_mean": mean_of("top_window_signal_mean"),
    }


def load_lightning_module(cfg, device: torch.device, ckpt_path: Path):
    import sys

    root = repo_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from train import SequenceLightningModule

    module = SequenceLightningModule(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    module.load_state_dict(state_dict, strict=False)
    module.to(device)
    module.eval()
    return module


def resolve_eval_dataloader(module, split: str):
    if split == "test":
        loaders = module.test_dataloader()
    else:
        loaders = module.val_dataloader()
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
    }


def first_pass_predictions(
    module,
    dataloader,
    *,
    device: torch.device,
    split: str,
    max_samples: int,
) -> List[SampleRecord]:
    del split
    records: List[SampleRecord] = []
    global_idx = 0

    with torch.no_grad():
        for batch in dataloader:
            batch = move_to_device(batch, device)
            bsz = batch_length(batch)
            inputs = model_inputs_from_batch(batch)
            output = module.model(**inputs)
            pred = prediction_tensor(output).detach().flatten()
            target = batch[-2].detach().flatten()
            eids = batch[-1]
            for i in range(bsz):
                pred_i = float(pred[i].item())
                target_i = float(target[i].item())
                eid_i = sample_id_to_str(eids[i] if isinstance(eids, (list, tuple)) else eids)
                abs_error = abs(pred_i - target_i)
                records.append(
                    SampleRecord(
                        global_index=global_idx,
                        eid=eid_i,
                        pred=pred_i,
                        target=target_i,
                        abs_error=abs_error,
                        sq_error=(pred_i - target_i) ** 2,
                    )
                )
                global_idx += 1
                if max_samples > 0 and global_idx >= max_samples:
                    return records
    return records


def select_records(records: Sequence[SampleRecord], num_examples_per_group: int) -> Tuple[List[SampleRecord], List[SampleRecord]]:
    ordered = sorted(records, key=lambda r: (r.abs_error, r.sq_error))
    correct = ordered[:num_examples_per_group]
    wrong = list(reversed(ordered[-num_examples_per_group:])) if ordered else []
    return correct, wrong


def analyze_selected_records(
    module,
    dataloader,
    selected_records: Dict[int, Tuple[str, SampleRecord]],
    *,
    device: torch.device,
    output_dir: Path,
    center_len: int,
    window_size: int,
    window_stride: int,
    top_k_windows: int,
    top_k_spans: int,
    signal_weight_bio_mask: float,
    signal_weight_mask_region: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    detailed_rows: List[Dict[str, Any]] = []
    global_idx = 0

    for batch in dataloader:
        bsz = batch_length(batch)
        for i in range(bsz):
            record_pair = selected_records.get(global_idx)
            global_idx += 1
            if record_pair is None:
                continue

            group_name, sample_record = record_pair
            sample_batch = slice_batch(batch, i)
            sample_batch = move_to_device(sample_batch, device)

            inputs = model_inputs_from_batch(sample_batch)
            seqs = inputs["seqs"]
            signals = inputs["signals"]
            if isinstance(seqs, torch.Tensor) and seqs.is_floating_point():
                inputs["seqs"] = seqs.clone().detach().requires_grad_(True)
            if isinstance(signals, torch.Tensor) and signals.is_floating_point():
                inputs["signals"] = signals.clone().detach().requires_grad_(True)
            model_output = module.model(**inputs)
            pred = prediction_tensor(model_output).flatten()[0]
            module.model.zero_grad(set_to_none=True)
            pred.backward()

            seq_attr: Optional[torch.Tensor] = None
            seq_tensor = inputs["seqs"]
            if isinstance(seq_tensor, torch.Tensor) and seq_tensor.grad is not None:
                grad = seq_tensor.grad[0]
                value = seq_tensor.detach()[0]
                seq_attr = (grad * value).abs().sum(dim=-1) if grad.ndim == 2 else (grad * value).abs()

            signal_attr: Optional[torch.Tensor] = None
            signal_tensor = inputs["signals"]
            if isinstance(signal_tensor, torch.Tensor) and signal_tensor.grad is not None:
                grad = signal_tensor.grad[0]
                value = signal_tensor.detach()[0]
                signal_attr = (grad * value).abs().sum(dim=-1) if grad.ndim == 2 else (grad * value).abs()

            if seq_attr is None and signal_attr is None:
                raise RuntimeError("当前样本没有可用梯度归因；seq 和 signal 都没有梯度。")

            if signal_attr is None:
                signal_attr = torch.zeros_like(seq_attr)
            if seq_attr is None:
                seq_attr = torch.zeros_like(signal_attr)

            combined_attr = seq_attr + signal_attr
            length = int(combined_attr.numel())
            center_start, center_end = center_bounds(length, center_len)

            bio_mask = sample_batch[1][0].detach()
            peak_mask = sample_batch[2][0].detach()
            signals_raw = sample_batch[4][0].detach()
            mask_regions = sample_batch[5][0].detach()
            signal_strength = build_signal_strength(
                signals_raw.unsqueeze(0),
                peak_mask.unsqueeze(0),
                bio_mask.unsqueeze(0),
                mask_regions.unsqueeze(0),
                bio_weight=signal_weight_bio_mask,
                region_weight=signal_weight_mask_region,
            )[0]

            center_mask = torch.zeros(length, dtype=torch.bool, device=combined_attr.device)
            center_mask[center_start:center_end] = True
            peak_vec = peak_mask if peak_mask.ndim == 1 else peak_mask.sum(dim=-1)
            bio_vec = bio_mask.sum(dim=-1) if bio_mask.ndim == 2 else bio_mask
            include_vec = mask_regions[:, 0] if mask_regions.ndim == 2 else mask_regions
            blacklist_vec = mask_regions[:, 1] if mask_regions.ndim == 2 else torch.zeros_like(include_vec)

            total_attr = float(combined_attr.sum().item()) + 1e-12
            center_attr_ratio = safe_ratio(float(combined_attr[center_mask].sum().item()), total_attr)
            peak_attr_ratio = safe_ratio(float((combined_attr * peak_vec.float()).sum().item()), total_attr)
            bio_attr_ratio = safe_ratio(float((combined_attr * bio_vec.float()).sum().item()), total_attr)
            includelist_attr_ratio = safe_ratio(float((combined_attr * include_vec.float()).sum().item()), total_attr)
            blacklist_attr_ratio = safe_ratio(float((combined_attr * blacklist_vec.float()).sum().item()), total_attr)
            attr_np = maybe_tensor_to_numpy(combined_attr)
            signal_np = maybe_tensor_to_numpy(signal_strength)
            attr_signal_corr = safe_corrcoef(
                attr_np if attr_np is not None else np.array([], dtype=np.float32),
                signal_np if signal_np is not None else np.array([], dtype=np.float32),
            )

            windows = tensor_window_summaries(
                combined_attr,
                signal_strength,
                peak_vec,
                bio_vec,
                center_start,
                center_end,
                window_size=window_size,
                window_stride=window_stride,
                top_k=top_k_windows,
            )
            top_window = windows[0] if windows else {}

            extra_outputs = try_model_return_dict(module.model, {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in inputs.items()})
            spans = []
            if extra_outputs is not None and isinstance(extra_outputs, dict) and "span_metadata" in extra_outputs:
                spans = span_summaries_from_metadata(
                    combined_attr,
                    signal_strength,
                    extra_outputs["span_metadata"],
                    center_start,
                    center_end,
                    top_k=top_k_spans,
                )

            npz_path = output_dir / "raw_arrays" / f"{group_name}_{sample_record.global_index:05d}_{sample_record.eid}.npz"
            npz_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                npz_path,
                seq_attr=maybe_tensor_to_numpy(seq_attr),
                signal_attr=maybe_tensor_to_numpy(signal_attr),
                combined_attr=maybe_tensor_to_numpy(combined_attr),
                signal_strength=maybe_tensor_to_numpy(signal_strength),
                peak_mask=maybe_tensor_to_numpy(peak_vec),
                bio_mask=maybe_tensor_to_numpy(bio_vec),
                includelist=maybe_tensor_to_numpy(include_vec),
                blacklist=maybe_tensor_to_numpy(blacklist_vec),
                center_mask=maybe_tensor_to_numpy(center_mask.float()),
            )

            row = {
                "group": group_name,
                "sample_index": sample_record.global_index,
                "eid": sample_record.eid,
                "pred": sample_record.pred,
                "target": sample_record.target,
                "abs_error": sample_record.abs_error,
                "sq_error": sample_record.sq_error,
                "center_attr_ratio": center_attr_ratio,
                "peak_attr_ratio": peak_attr_ratio,
                "bio_attr_ratio": bio_attr_ratio,
                "includelist_attr_ratio": includelist_attr_ratio,
                "blacklist_attr_ratio": blacklist_attr_ratio,
                "attr_signal_corr": attr_signal_corr,
                "top_window_start": top_window.get("start"),
                "top_window_end": top_window.get("end"),
                "top_window_center_overlap": top_window.get("center_overlap_ratio"),
                "top_window_signal_mean": top_window.get("signal_mean"),
                "raw_array_path": str(npz_path),
            }
            rows.append(row)
            detailed_rows.append(
                {
                    **row,
                    "top_windows": windows,
                    "top_spans": spans,
                    "center_start": center_start,
                    "center_end": center_end,
                    "supports_return_dict": extra_outputs is not None,
                }
            )

    return rows, detailed_rows


def write_markdown_summary(
    path: Path,
    *,
    metadata: Dict[str, Any],
    group_summaries: Sequence[Dict[str, Any]],
    top_correct: Sequence[Dict[str, Any]],
    top_wrong: Sequence[Dict[str, Any]],
) -> None:
    lines: List[str] = []
    lines.append("# Test Attribution Summary")
    lines.append("")
    lines.append(f"- run_name: `{metadata['run_name']}`")
    lines.append(f"- split: `{metadata['split']}`")
    lines.append(f"- ckpt: `{metadata['ckpt_path']}`")
    lines.append(f"- device: `{metadata['device']}`")
    lines.append(f"- total_samples_scanned: `{metadata['num_scanned_samples']}`")
    lines.append(f"- selected_per_group: `{metadata['num_examples_per_group']}`")
    lines.append("")
    lines.append("## Group Summary")
    lines.append("")
    lines.append("| group | count | mean_abs_error | mean_center_attr_ratio | mean_peak_attr_ratio | mean_bio_attr_ratio | mean_attr_signal_corr |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for row in group_summaries:
        lines.append(
            f"| {row.get('group', '')} | {row.get('count', 0)} | "
            f"{row.get('mean_abs_error', 0.0):.6f} | {row.get('mean_center_attr_ratio', 0.0):.6f} | "
            f"{row.get('mean_peak_attr_ratio', 0.0):.6f} | {row.get('mean_bio_attr_ratio', 0.0):.6f} | "
            f"{row.get('mean_attr_signal_corr', 0.0):.6f} |"
        )
    lines.append("")
    lines.append("## Best Predicted Samples")
    lines.append("")
    for row in top_correct:
        lines.append(
            f"- `{row['eid']}` | abs_error={row['abs_error']:.6f} | "
            f"center_attr_ratio={row['center_attr_ratio']:.6f} | attr_signal_corr={row['attr_signal_corr']:.6f}"
        )
    lines.append("")
    lines.append("## Worst Predicted Samples")
    lines.append("")
    for row in top_wrong:
        lines.append(
            f"- `{row['eid']}` | abs_error={row['abs_error']:.6f} | "
            f"center_attr_ratio={row['center_attr_ratio']:.6f} | attr_signal_corr={row['attr_signal_corr']:.6f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    root = repo_root()
    register_resolvers()

    run_dir = Path(args.run_dir).resolve() if args.run_dir else None
    base_overrides = list(args.overrides)
    cfg = None
    cfg_source = ""
    if run_dir is not None:
        base_overrides = load_run_overrides(run_dir)
        cfg, cfg_source = load_resolved_cfg_from_run_dir(run_dir)
    if cfg is None:
        if not base_overrides:
            raise ValueError("必须提供 --run-dir 或 --overrides。")
        base_overrides = ensure_safe_overrides(base_overrides)

        config_dir = Path(args.config_dir)
        if not config_dir.is_absolute():
            config_dir = (root / config_dir).resolve()
        cfg = compose_cfg(config_dir=config_dir, config_name=args.config_name, overrides=base_overrides)
        cfg_source = "hydra_compose"

    # 离线分析尽量保守，避免额外占用资源。
    OmegaConf.update(cfg, "dataset.batch_size_eval", int(args.force_batch_size_eval), force_add=True)
    OmegaConf.update(cfg, "loader.num_workers", int(args.force_num_workers), force_add=True)
    OmegaConf.update(cfg, "loader.pin_memory", False, force_add=True)
    OmegaConf.update(cfg, "train.gpu_mem", 25, force_add=True)
    if "dataset" in cfg and "num_workers" in cfg.dataset:
        OmegaConf.update(cfg, "dataset.num_workers", int(args.force_num_workers), force_add=True)
    if "dataset" in cfg and "pin_memory" in cfg.dataset:
        OmegaConf.update(cfg, "dataset.pin_memory", False, force_add=True)

    resolved_run_name = resolve_run_name(args, run_dir)
    out_dir = output_dir_for(args.output_root, resolved_run_name, args.split)
    if run_dir is not None:
        ckpt_path = find_checkpoint(run_dir, explicit_ckpt=args.ckpt)
    elif args.ckpt:
        ckpt_path = Path(args.ckpt).resolve()
    else:
        raise ValueError("未提供 --run-dir 时，必须显式提供 --ckpt。")
    device = torch.device(args.device)

    metadata = {
        "time": datetime.now().isoformat(),
        "host": socket.gethostname(),
        "run_name": resolved_run_name,
        "run_dir": str(run_dir) if run_dir is not None else "",
        "ckpt_path": str(ckpt_path),
        "cfg_source": cfg_source,
        "split": args.split,
        "device": str(device),
        "base_overrides": base_overrides,
        "python_note": args.python_note,
        "num_examples_per_group": int(args.num_examples_per_group),
        "window_size": int(args.window_size),
        "window_stride": int(args.window_stride),
        "top_k_windows": int(args.top_k_windows),
        "top_k_spans": int(args.top_k_spans),
        "center_len": int(args.center_len),
    }

    if args.dry_run:
        write_json(out_dir / "metadata.json", metadata)
        print(f"[DryRun] output_dir={out_dir}")
        print(f"[DryRun] ckpt={ckpt_path}")
        return

    module = load_lightning_module(cfg, device=device, ckpt_path=ckpt_path)
    dataloader = resolve_eval_dataloader(module, args.split)

    records = first_pass_predictions(
        module,
        dataloader,
        device=device,
        split=args.split,
        max_samples=int(args.max_samples),
    )
    if not records:
        raise RuntimeError("没有拿到任何样本记录。")

    correct_records, wrong_records = select_records(records, int(args.num_examples_per_group))
    selected = {rec.global_index: ("correct", rec) for rec in correct_records}
    selected.update({rec.global_index: ("wrong", rec) for rec in wrong_records})

    # 重新构建一个 dataloader，避免前一个迭代器状态影响。
    dataloader = resolve_eval_dataloader(module, args.split)
    group_rows, detailed_rows = analyze_selected_records(
        module,
        dataloader,
        selected,
        device=device,
        output_dir=out_dir,
        center_len=int(args.center_len),
        window_size=int(args.window_size),
        window_stride=int(args.window_stride),
        top_k_windows=int(args.top_k_windows),
        top_k_spans=int(args.top_k_spans),
        signal_weight_bio_mask=float(args.signal_weight_bio_mask),
        signal_weight_mask_region=float(args.signal_weight_mask_region),
    )

    group_rows_sorted = sorted(group_rows, key=lambda x: (x["group"], x["abs_error"]))
    correct_rows = [row for row in group_rows_sorted if row["group"] == "correct"]
    wrong_rows = [row for row in group_rows_sorted if row["group"] == "wrong"]
    group_summaries = [
        summarize_group(correct_rows, "correct"),
        summarize_group(wrong_rows, "wrong"),
    ]

    metadata["num_scanned_samples"] = len(records)
    metadata["best_model_path"] = locate_best_model_path(run_dir, ckpt_path) if run_dir is not None else str(ckpt_path)

    out_dir.mkdir(parents=True, exist_ok=True)
    write_json(out_dir / "metadata.json", metadata)
    write_csv(out_dir / "prediction_table.csv", [record.__dict__ for record in records])
    write_csv(out_dir / "selected_examples.csv", group_rows_sorted)
    write_jsonl(out_dir / "selected_examples.jsonl", detailed_rows)
    write_json(out_dir / "group_summary.json", group_summaries)
    write_markdown_summary(
        out_dir / "summary.md",
        metadata=metadata,
        group_summaries=group_summaries,
        top_correct=correct_rows,
        top_wrong=wrong_rows,
    )

    print(f"[Attribution] output_dir={out_dir}")
    print(f"[Attribution] scanned_samples={len(records)}")
    print(f"[Attribution] correct_examples={len(correct_rows)} wrong_examples={len(wrong_rows)}")


if __name__ == "__main__":
    main()

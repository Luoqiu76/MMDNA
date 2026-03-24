#!/usr/bin/env python
"""
dataset_viz: 分层查看数据集内容（与 train.py 的数据入口保持一致）。

目标：
1. 按 Hydra 配置构建真实 dataset / dataloader；
2. 先给出全局结构（split 长度、batch 结构、shape/dtype）；
3. 再下钻到单条样本，打印每个字段的详细信息；
4. 对长 DNA 序列给出前/中/后窗口，便于快速理解“位置-信号-标签”的对应关系。
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import hydra
import numpy as np
import torch
from omegaconf import OmegaConf


def register_resolvers() -> None:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("div_up", lambda x, y: (x + y - 1) // y, replace=True)
    OmegaConf.register_new_resolver("min", lambda x, y: min([x, y]), replace=True)


def summarize_tensor(t: torch.Tensor, max_elems: int = 8) -> str:
    shape = tuple(t.shape)
    msg = f"Tensor(shape={shape}, dtype={t.dtype}"
    if t.device.type != "cpu":
        msg += f", device={t.device}"
    if t.numel() > 0 and (t.dtype.is_floating_point or t.dtype in (torch.int8, torch.int16, torch.int32, torch.int64)):
        td = t.detach()
        msg += (
            f", min={td.min().item():.4g}, max={td.max().item():.4g}, mean={td.float().mean().item():.4g}"
        )
    msg += ")"
    if t.ndim == 1 and t.numel() <= max_elems:
        msg += f" values={t.detach().cpu().tolist()}"
    return msg


def as_tensor(x: Any) -> torch.Tensor | None:
    if torch.is_tensor(x):
        return x
    try:
        return torch.as_tensor(x)
    except Exception:
        return None


def decode_dna_if_possible(x: Any, window: int = 40) -> str | None:
    """
    支持两种常见 DNA 表示：
    1) (L,4) one-hot
    2) (L,) 0~3 token id
    """
    t = as_tensor(x)
    if t is None:
        return None
    if t.ndim == 2 and t.shape[-1] == 4:
        ids = t.argmax(dim=-1).detach().cpu().long().tolist()
    elif t.ndim == 1:
        ids = t.detach().cpu().long().tolist()
        if len(ids) == 0 or min(ids) < 0 or max(ids) > 3:
            return None
    else:
        return None
    vocab = {0: "A", 1: "C", 2: "G", 3: "T"}
    seq = "".join(vocab.get(int(i), "N") for i in ids)
    if len(seq) <= window * 3:
        return seq
    mid = len(seq) // 2
    return f"{seq[:window]} ... {seq[mid-window//2:mid+window//2]} ... {seq[-window:]}"


def line_preview_1d(t: torch.Tensor, n: int = 12) -> str:
    v = t.detach().cpu()
    if v.numel() <= n * 3:
        return np.array2string(v.numpy(), precision=4, threshold=v.numel())
    mid = v.numel() // 2
    left = v[:n].numpy()
    center = v[max(0, mid - n // 2): mid + n // 2].numpy()
    right = v[-n:].numpy()
    return (
        f"head={np.array2string(left, precision=4)} | "
        f"mid={np.array2string(center, precision=4)} | "
        f"tail={np.array2string(right, precision=4)}"
    )


def print_tree(obj: Any, prefix: str = "", depth: int = 0, max_depth: int = 4) -> None:
    if depth > max_depth:
        print(f"{prefix}... (max_depth reached)")
        return

    if torch.is_tensor(obj):
        print(f"{prefix}{summarize_tensor(obj)}")
        return
    if isinstance(obj, dict):
        print(f"{prefix}dict(keys={list(obj.keys())})")
        for k, v in obj.items():
            print_tree(v, prefix=f"{prefix}  [{k}] ", depth=depth + 1, max_depth=max_depth)
        return
    if isinstance(obj, (list, tuple)):
        print(f"{prefix}{type(obj).__name__}(len={len(obj)})")
        for i, v in enumerate(obj):
            print_tree(v, prefix=f"{prefix}  [{i}] ", depth=depth + 1, max_depth=max_depth)
        return
    print(f"{prefix}{type(obj).__name__}: {obj}")


def iter_loader_batches(loader: Iterable, n: int) -> List[Any]:
    out = []
    it = iter(loader)
    for _ in range(n):
        try:
            out.append(next(it))
        except StopIteration:
            break
    return out


def pick_split_dataset(dm: Any, split: str) -> Any:
    if split == "train":
        d = dm.dataset_train
    elif split == "val":
        d = dm.dataset_val
    elif split == "test":
        d = dm.dataset_test
    else:
        raise ValueError(split)
    if isinstance(d, (list, tuple)) and len(d) > 0:
        print(f"[Warn] split={split} 是 list，默认取第 0 个子数据集。")
        return d[0]
    return d


def get_loader(dm: Any, split: str, loader_cfg: Dict[str, Any]):
    if split == "train":
        return dm.train_dataloader(**loader_cfg)
    if split == "val":
        return dm.val_dataloader(**loader_cfg)
    if split == "test":
        return dm.test_dataloader(**loader_cfg)
    raise ValueError(split)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect dataset/batch/sample structure with train.py-compatible config.")
    parser.add_argument("--config-dir", type=str, default="configs", help="Hydra 配置目录")
    parser.add_argument("--config-name", type=str, default="config", help="Hydra 主配置名（不带 .yaml）")
    parser.add_argument(
        "--overrides",
        nargs="*",
        default=["experiment=hg38/gene_express", "model=gene_express_bi_mamba"],
        help="Hydra overrides，例如 experiment=hg38/gene_express model=gene_express_bi_mamba",
    )
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--batches", type=int, default=2, help="打印多少个 batch 的结构")
    parser.add_argument("--sample-index", type=int, default=0, help="查看该 split 中的第几条样本")
    parser.add_argument("--sample-depth", type=int, default=5, help="单样本递归打印深度")
    parser.add_argument("--dna-window", type=int, default=48, help="DNA 前中后窗口长度")
    parser.add_argument("--loader-batch-size", type=int, default=0, help=">0 时覆盖 loader.batch_size")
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

    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        cfg = hydra.compose(config_name=args.config_name, overrides=args.overrides)

    cfg_resolved = OmegaConf.to_container(cfg, resolve=True)
    dataset_cfg = dict(cfg_resolved["dataset"])
    loader_cfg = dict(cfg_resolved.get("loader", {}) or {})
    if args.loader_batch_size > 0:
        loader_cfg["batch_size"] = args.loader_batch_size

    from src.dataloaders import SequenceDataset

    ds_name = dataset_cfg["_name_"]
    ds_cls = SequenceDataset.registry[ds_name]
    dm = ds_cls(**dataset_cfg)
    try:
        dm.setup()
    except FileNotFoundError as e:
        print("[Error] 数据文件不存在，dataset 初始化失败。")
        print(f"  missing: {e}")
        if "data_dir" in dataset_cfg:
            print(f"  dataset.data_dir={dataset_cfg.get('data_dir')}")
        if "data_folder" in dataset_cfg:
            print(f"  dataset.data_folder={dataset_cfg.get('data_folder')}")
        print("  建议：在 overrides 里补齐数据路径，例如 dataset.data_dir=/your/data/path")
        raise

    train_len = len(dm.dataset_train) if dm.dataset_train is not None else 0
    val_len = len(dm.dataset_val) if dm.dataset_val is not None else 0
    test_len = len(dm.dataset_test) if dm.dataset_test is not None else 0

    print("[Config]")
    print(f"  overrides={args.overrides}")
    print(f"  dataset={ds_name}")
    print(f"  split={args.split}")
    print(f"  loader_cfg={loader_cfg}")

    print("\n[Dataset Overview]")
    print(f"  train_len={train_len}")
    print(f"  val_len={val_len}")
    print(f"  test_len={test_len}")

    loader = get_loader(dm, args.split, loader_cfg)
    batches = iter_loader_batches(loader, max(1, args.batches))

    print("\n[Batch Structure]")
    for i, b in enumerate(batches):
        print(f"\n- batch[{i}]")
        print_tree(b, prefix="  ", max_depth=3)

    split_dataset = pick_split_dataset(dm, args.split)
    if split_dataset is None:
        print("\n[Sample Detail]\n  split dataset is None")
        return
    n = len(split_dataset)
    idx = max(0, min(args.sample_index, n - 1))
    sample = split_dataset[idx]

    print("\n[Sample Detail]")
    print(f"  split={args.split}, index={idx}, total={n}")
    print_tree(sample, prefix="  ", max_depth=max(1, args.sample_depth))

    # 额外深挖：尝试在样本中找到“可能的 DNA 序列字段”并给出可读窗口
    dna_candidates: List[torch.Tensor] = []

    def collect_tensors(x: Any) -> None:
        if torch.is_tensor(x):
            dna_candidates.append(x)
            return
        if isinstance(x, dict):
            for v in x.values():
                collect_tensors(v)
            return
        if isinstance(x, (list, tuple)):
            for v in x:
                collect_tensors(v)

    collect_tensors(sample)
    shown = 0
    for t in dna_candidates:
        if t.ndim not in (1, 2):
            continue
        if t.ndim == 2 and t.shape[-1] not in (4,):
            continue
        dna_text = decode_dna_if_possible(t, window=args.dna_window)
        if dna_text is None:
            continue
        print("\n[DNA Preview]")
        print(f"  tensor={summarize_tensor(t)}")
        print(f"  decoded={dna_text}")
        if t.ndim == 1:
            print(f"  token_id_snippet={line_preview_1d(t)}")
        shown += 1
        if shown >= 2:
            break


if __name__ == "__main__":
    main()

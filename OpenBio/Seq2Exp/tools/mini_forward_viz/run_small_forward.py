#!/usr/bin/env python
"""
mini_forward_viz: 小样本可收敛性训练脚本（非侵入式）。

用途：
1. 不改 train.py；
2. 直接读取 configs/model/*.yaml 实例化模型；
3. 构造几十个固定小样本，反复训练；
4. 观察 loss 是否持续下降，快速验证“模型+优化器+前向路径”是否可学。
"""

from __future__ import annotations

import argparse
import importlib
import re
from pathlib import Path
from typing import Any, Dict, Tuple

import torch
import torch.nn.functional as F
import yaml

MODEL_REGISTRY = {
    "EPInformer": "src.models.sequence.EPInformer.EPInformer_v2",
    "GeneExpBiMamba": "src.models.sequence.GeneExpformer.GeneExpBiMamba",
    "GeneExpMamba": "src.models.sequence.GeneExpformer.GeneExpMamba",
    "GeneExpHyena": "src.models.sequence.GeneExpformer.GeneExpHyena",
    "BiMambaMIRNP": "src.models.sequence.GeneExpformer.GeneBiMambaMIRNP",
    "Enformer": "src.models.sequence.Enformer.GeneEnformer",
    "GenomicSpanTokenizer": "src.models.sequence.GenomicSpanTokenizer.GenomicSpanTokenizerModel",
}


def import_from_path(path: str) -> Any:
    module_name, obj_name = path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, obj_name)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def resolve_local_model_defaults(cfg: Dict[str, Any], model_dir: Path) -> Dict[str, Any]:
    defaults = cfg.get("defaults", [])
    if not isinstance(defaults, list):
        return cfg
    for item in defaults:
        if not isinstance(item, dict):
            continue
        for key, value in item.items():
            if not isinstance(key, str) or not isinstance(value, str):
                continue
            if not key.startswith("/model@"):
                continue
            alias = key.split("@", 1)[1]
            ref_file = model_dir / f"{value}.yaml"
            if ref_file.exists():
                cfg[alias] = load_yaml(ref_file)
    return cfg


def _is_unresolved_interpolation(v: Any) -> bool:
    if not isinstance(v, str):
        return False
    return re.fullmatch(r"\s*\$\{[^}]+\}\s*", v) is not None


def sanitize_cfg_for_standalone(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    独立脚本直接读 model yaml 时，清理未解析的 Hydra 插值（${...}）。

    关键规则：
    - `${dataset.pretrained_model}` -> `False`（防止触发下载）
    - `${dataset.pretrained_model_name}` -> `None`
    - `${.x}` / `${..y}` 这类本地引用会尽量解析成真实值
    - 其他未知插值保持原样（避免误伤必须字段）
    """
    replaced = 0
    resolved_local = 0
    coerced_numeric = 0

    def _parse_expr(v: str) -> str | None:
        m = re.fullmatch(r"\s*\$\{([^}]+)\}\s*", v)
        if m is None:
            return None
        return m.group(1).strip()

    def _resolve_local_ref(expr: str, ctx_stack: list[Dict[str, Any]]) -> Any:
        # 支持 ${.a} / ${..b.c}
        if not expr.startswith("."):
            return None
        dot_count = 0
        while dot_count < len(expr) and expr[dot_count] == ".":
            dot_count += 1
        path = expr[dot_count:]
        if dot_count <= 0 or path == "":
            return None
        # dot_count=1 -> 当前父 dict；dot_count=2 -> 上一级父 dict
        if dot_count > len(ctx_stack):
            return None
        node: Any = ctx_stack[-dot_count]
        for p in path.split("."):
            if not isinstance(node, dict) or p not in node:
                return None
            node = node[p]
        return node

    def _coerce_numeric_string(v: str) -> Any:
        nonlocal coerced_numeric
        s = v.strip()
        # 跳过明显非纯数字字段（如 "2,2,1"）
        if "," in s:
            return v
        if re.fullmatch(r"[+-]?\d+", s):
            coerced_numeric += 1
            return int(s)
        if re.fullmatch(r"[+-]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][+-]?\d+)?", s):
            coerced_numeric += 1
            return float(s)
        return v

    def _walk(x: Any, parent_key: str | None = None, ctx_stack: list[Dict[str, Any]] | None = None) -> Any:
        nonlocal replaced
        nonlocal resolved_local
        if ctx_stack is None:
            ctx_stack = []
        if isinstance(x, dict):
            out: Dict[str, Any] = {}
            for k, v in x.items():
                out[k] = _walk(v, k, ctx_stack + [x])
            return out
        if isinstance(x, list):
            return [_walk(v, parent_key, ctx_stack) for v in x]

        if isinstance(x, str):
            expr = _parse_expr(x)
            if expr is None:
                return _coerce_numeric_string(x)

            if expr == "dataset.pretrained_model":
                replaced += 1
                return False
            if expr == "dataset.pretrained_model_name":
                replaced += 1
                return None

            ref_value = _resolve_local_ref(expr, ctx_stack)
            if ref_value is not None and ref_value != x:
                resolved_local += 1
                return _walk(ref_value, parent_key, ctx_stack)
            return _coerce_numeric_string(x)
        return x

    out_cfg = _walk(cfg)
    if replaced > 0 or resolved_local > 0 or coerced_numeric > 0:
        print(
            f"[ConfigSanitizer] replaced_pretrained={replaced}, "
            f"resolved_local_refs={resolved_local}, "
            f"coerced_numeric_strings={coerced_numeric}"
        )
    return out_cfg


def instantiate_model_from_cfg(cfg: Dict[str, Any]) -> torch.nn.Module:

    model_name = cfg.get("_name_", None)
    if model_name is None:
        raise ValueError("模型配置缺少 `_name_`。")

    model_path = None
    try:
        from src.utils import registry  # type: ignore

        model_path = registry.model.get(model_name, None)
    except Exception:
        model_path = MODEL_REGISTRY.get(model_name, None)
    if model_path is None:
        raise ValueError(f"模型 `{model_name}` 不在可用 registry 中。")

    cls = import_from_path(model_path)

    if isinstance(cfg.get("config"), dict) and "_target_" in cfg["config"]:
        cfg_obj_cls = import_from_path(cfg["config"]["_target_"])
        cfg_kwargs = {k: v for k, v in cfg["config"].items() if k != "_target_"}
        # 兜底：避免未解析的 dataset 插值触发预训练下载逻辑
        if cfg_kwargs.get("pretrained_model", None) == "${dataset.pretrained_model}":
            cfg_kwargs["pretrained_model"] = False
        if cfg_kwargs.get("pretrained_model_name", None) == "${dataset.pretrained_model_name}":
            cfg_kwargs["pretrained_model_name"] = None
        cfg_obj = cfg_obj_cls(**cfg_kwargs)
        kwargs = {k: v for k, v in cfg.items() if k not in {"_name_", "config", "defaults"}}
        return cls(config=cfg_obj, **kwargs)

    kwargs = {k: v for k, v in cfg.items() if k not in {"_name_", "defaults"}}
    return cls(**kwargs)


def teacher_target(
    seqs: torch.Tensor,
    signals: torch.Tensor,
    rna_feat: torch.Tensor | None,
) -> torch.Tensor:
    """
    构造可学习的稳定回归目标：y = f(seqs, signals, rna_feat)。
    shape: (N, 1)
    """
    seq_term = seqs.float().mean(dim=(1, 2))
    sig_term = signals.float().mean(dim=(1, 2))
    if rna_feat is not None:
        rna_term = rna_feat.float().mean(dim=1)
    else:
        rna_term = torch.zeros_like(seq_term)
    y = 0.7 * seq_term + 0.2 * sig_term + 0.1 * rna_term
    return y.unsqueeze(-1)


def build_tiny_dataset(
    model_cfg: Dict[str, Any],
    n_samples: int,
    seq_len: int,
    device: torch.device,
) -> Dict[str, torch.Tensor | None]:
    model_name = model_cfg.get("_name_", "")

    if model_name == "GenomicSpanTokenizer":
        seq_in_dim = int(model_cfg.get("seq_in_dim", 4))
        epi_in_dim = int(model_cfg.get("epi_in_dim", 3))
        rna_feat_dim = int(model_cfg.get("rna_feat_dim", 9))
        use_rna_feat = bool(model_cfg.get("use_rna_feat", True))

        token_ids = torch.randint(0, seq_in_dim, (n_samples, seq_len), device=device)
        seqs = F.one_hot(token_ids, num_classes=seq_in_dim).float()
        signals = torch.randn(n_samples, seq_len, epi_in_dim, device=device)
        rna_feat = torch.randn(n_samples, rna_feat_dim, device=device) if use_rna_feat else None
        target = teacher_target(seqs, signals, rna_feat)
        return {
            "seqs": seqs,
            "signals": signals,
            "rna_feat": rna_feat,
            "bio_mask": None,
            "target": target,
        }

    if model_name in {"GeneExpBiMamba", "BiMambaMIRNP"}:
        cfg = model_cfg.get("config", {})
        base_size = int(cfg.get("base_size", 4))
        signal_size = int(cfg.get("signal_size", 3))
        rna_feat_dim = int(cfg.get("rna_feat_dim", 9))
        use_rna = bool(cfg.get("useRNAFeat", True))

        seqs = torch.randn(n_samples, seq_len, base_size, device=device)
        signals = torch.randn(n_samples, seq_len, signal_size, device=device)
        rna_feat = torch.randn(n_samples, rna_feat_dim, device=device) if use_rna else None
        bio_mask = torch.ones(n_samples, seq_len, 2, device=device)
        target = teacher_target(seqs, signals, rna_feat)
        mask_regions = torch.zeros(n_samples, seq_len, 2, device=device)
        return {
            "seqs": seqs,
            "signals": signals,
            "rna_feat": rna_feat,
            "bio_mask": bio_mask,
            "mask_regions": mask_regions,
            "target": target,
        }

    raise NotImplementedError(
        f"当前仅支持 GeneExpBiMamba / BiMambaMIRNP / GenomicSpanTokenizer。收到: {model_name}"
    )


def forward_logits(
    model: torch.nn.Module,
    model_name: str,
    seqs: torch.Tensor,
    signals: torch.Tensor,
    rna_feat: torch.Tensor | None,
    bio_mask: torch.Tensor | None,
    mask_regions: torch.Tensor | None = None,
) -> torch.Tensor:
    if model_name == "GenomicSpanTokenizer":
        logits = model(
            seqs=seqs,
            signals=signals,
            rna_feat=rna_feat,
            return_dict=False,
        )
        return logits.float()

    if model_name == "GeneExpBiMamba":
        logits = model(
            seqs=seqs,
            signals=signals,
            rna_feat=rna_feat,
            bio_mask=bio_mask,
            return_dict=False,
        )
        return logits.float()

    if model_name == "BiMambaMIRNP":
        out = model(
            seqs=seqs,
            signals=signals,
            rna_feat=rna_feat,
            bio_mask=bio_mask,
            mask_regions=mask_regions,
        )
        if isinstance(out, (tuple, list)) and len(out) > 0:
            return out[0].float()
        return out.float()

    raise NotImplementedError(model_name)


def run_one_repeat(
    model_cfg: Dict[str, Any],
    device: torch.device,
    n_samples: int,
    seq_len: int,
    batch_size: int,
    steps: int,
    lr: float,
    weight_decay: float,
    grad_clip: float,
    seed: int,
    log_interval: int,
) -> Tuple[float, float, float]:
    torch.manual_seed(seed)
    model = instantiate_model_from_cfg(model_cfg).to(device)
    model_name = model_cfg.get("_name_", "")

    tiny = build_tiny_dataset(model_cfg, n_samples=n_samples, seq_len=seq_len, device=device)
    seqs_all = tiny["seqs"]
    signals_all = tiny["signals"]
    rna_all = tiny["rna_feat"]
    bio_mask_all = tiny["bio_mask"]
    mask_regions_all = tiny.get("mask_regions", None)
    target_all = tiny["target"]

    assert isinstance(seqs_all, torch.Tensor)
    assert isinstance(signals_all, torch.Tensor)
    assert isinstance(target_all, torch.Tensor)

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = torch.nn.MSELoss()
    model.train()

    with torch.no_grad():
        init_logits = forward_logits(
            model=model,
            model_name=model_name,
            seqs=seqs_all,
            signals=signals_all,
            rna_feat=rna_all,
            bio_mask=bio_mask_all,
            mask_regions=mask_regions_all,
        )
        init_loss = loss_fn(init_logits, target_all).item()

    print(
        f"[Repeat seed={seed}] start | samples={n_samples} seq_len={seq_len} "
        f"batch={batch_size} steps={steps} init_loss={init_loss:.6f}"
    )

    for step in range(1, steps + 1):
        idx = torch.randint(0, n_samples, (batch_size,), device=device)
        seqs = seqs_all[idx]
        signals = signals_all[idx]
        target = target_all[idx]
        rna_feat = rna_all[idx] if isinstance(rna_all, torch.Tensor) else None
        bio_mask = bio_mask_all[idx] if isinstance(bio_mask_all, torch.Tensor) else None
        mask_regions = mask_regions_all[idx] if isinstance(mask_regions_all, torch.Tensor) else None

        optim.zero_grad(set_to_none=True)
        logits = forward_logits(
            model=model,
            model_name=model_name,
            seqs=seqs,
            signals=signals,
            rna_feat=rna_feat,
            bio_mask=bio_mask,
            mask_regions=mask_regions,
        )
        loss = loss_fn(logits, target)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optim.step()

        if step == 1 or step % log_interval == 0 or step == steps:
            print(f"  step {step:04d} | train_batch_mse={loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        final_logits = forward_logits(
            model=model,
            model_name=model_name,
            seqs=seqs_all,
            signals=signals_all,
            rna_feat=rna_all,
            bio_mask=bio_mask_all,
            mask_regions=mask_regions_all,
        )
        final_loss = loss_fn(final_logits, target_all).item()

    improve = (init_loss - final_loss) / max(init_loss, 1e-12)
    print(
        f"[Repeat seed={seed}] end   | final_fullset_mse={final_loss:.6f} "
        f"improve={improve * 100:.2f}%"
    )
    return init_loss, final_loss, improve


def main() -> None:
    parser = argparse.ArgumentParser(description="Tiny-sample overfit training to check convergence.")
    parser.add_argument("--model-cfg", type=str, required=True, help="模型配置路径")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--samples", type=int, default=32, help="小样本总数")
    parser.add_argument("--seq-len", type=int, default=128, help="序列长度")
    parser.add_argument("--batch-size", type=int, default=8, help="训练 batch 大小")
    parser.add_argument("--steps", type=int, default=200, help="每次 repeat 的训练步数")
    parser.add_argument("--repeats", type=int, default=3, help="重复训练次数（不同随机种子）")
    parser.add_argument("--seed", type=int, default=2026, help="基础随机种子")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-2, help="权重衰减")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="梯度裁剪；<=0 表示关闭")
    parser.add_argument("--log-interval", type=int, default=20, help="日志步长")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    import sys

    sys.path.insert(0, str(repo_root))

    model_cfg_path = Path(args.model_cfg)
    if not model_cfg_path.is_absolute():
        model_cfg_path = repo_root / model_cfg_path
    if not model_cfg_path.exists():
        raise FileNotFoundError(f"模型配置不存在: {model_cfg_path}")

    model_cfg = load_yaml(model_cfg_path)
    model_cfg = resolve_local_model_defaults(model_cfg, repo_root / "configs" / "model")
    model_cfg = sanitize_cfg_for_standalone(model_cfg)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    model_name = model_cfg.get("_name_", "Unknown")
    print(f"[Model] {model_name}")
    print(f"[Config] {model_cfg_path}")
    print(f"[Device] {device}")

    results = []
    for i in range(args.repeats):
        seed_i = args.seed + i
        init_loss, final_loss, improve = run_one_repeat(
            model_cfg=model_cfg,
            device=device,
            n_samples=args.samples,
            seq_len=args.seq_len,
            batch_size=args.batch_size,
            steps=args.steps,
            lr=args.lr,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=seed_i,
            log_interval=max(1, args.log_interval),
        )
        results.append((init_loss, final_loss, improve))

    mean_init = sum(r[0] for r in results) / len(results)
    mean_final = sum(r[1] for r in results) / len(results)
    mean_improve = sum(r[2] for r in results) / len(results)
    success = sum(1 for _, _, imp in results if imp > 0.3)

    print("\n[Summary]")
    print(f"  repeats={len(results)}")
    print(f"  mean_init_mse={mean_init:.6f}")
    print(f"  mean_final_mse={mean_final:.6f}")
    print(f"  mean_improve={mean_improve * 100:.2f}%")
    print(f"  success(improve>30%)={success}/{len(results)}")


if __name__ == "__main__":
    main()

"""
GenomicMultimodalFamilyBase.py
==============================

12 个多模态 DNA 原型模型的共享底座。

设计目标：
1. 统一 gene_expression 接口；
2. 统一复用现有 GST 的 backbone / post-token backbone；
3. 让每个新模型只修改一个中间思想，而不是重写整条预测链路。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.sequence.GenomicSpanTokenizer import (  # noqa: E402
    CrossAttentionBlock,
    GenomicBackbone,
    LatentTokenAggregator,
    PostTokenBackbone,
    _compute_span_starts,
    _compute_stride,
    _resolve_caduceus_from_model_cfg,
)


def build_span_metadata(
    sequence_length: int,
    span_sizes: Sequence[int],
    stride_ratio: float,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    """构造多尺度 span 元数据。"""
    starts_all: List[int] = []
    ends_all: List[int] = []
    scale_ids_all: List[int] = []
    counts_per_scale: List[int] = []

    for scale_id, span_size in enumerate(span_sizes):
        starts = _compute_span_starts(sequence_length, int(span_size), float(stride_ratio))
        counts_per_scale.append(len(starts))
        for start in starts:
            end = min(start + int(span_size), sequence_length)
            starts_all.append(start)
            ends_all.append(end)
            scale_ids_all.append(scale_id)

    return {
        "starts": torch.tensor(starts_all, dtype=torch.long, device=device),
        "ends": torch.tensor(ends_all, dtype=torch.long, device=device),
        "scale_ids": torch.tensor(scale_ids_all, dtype=torch.long, device=device),
        "counts_per_scale": torch.tensor(counts_per_scale, dtype=torch.long, device=device),
    }


def empty_feature(batch_size: int, sequence_length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """生成形状为 (B, L, 0) 的空特征。"""
    return torch.empty(batch_size, sequence_length, 0, device=device, dtype=dtype)


def signal_strength_map(
    signals: torch.Tensor,
    peak_mask: Optional[torch.Tensor] = None,
    bio_mask: Optional[torch.Tensor] = None,
    mask_regions: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    从多通道 epi 信号构造一个逐 bp 强度图。

    返回：
    - strength.shape = (B, L)
    """
    strength = torch.relu(signals).sum(dim=-1)

    if peak_mask is not None:
        if peak_mask.dim() == 3:
            peak_mask = peak_mask.sum(dim=-1)
        strength = strength + peak_mask.to(strength.dtype)
    if bio_mask is not None:
        if bio_mask.dim() == 3:
            bio_mask = bio_mask.sum(dim=-1)
        strength = strength + 0.5 * bio_mask.to(strength.dtype)
    if mask_regions is not None:
        if mask_regions.dim() == 3:
            mask_regions = mask_regions.sum(dim=-1)
        strength = strength + 0.25 * mask_regions.to(strength.dtype)

    return strength


def split_by_scale(x: torch.Tensor, counts_per_scale: torch.Tensor) -> List[torch.Tensor]:
    """按尺度把拼接后的 token 序列切开。"""
    outputs: List[torch.Tensor] = []
    start = 0
    for count in counts_per_scale.tolist():
        end = start + int(count)
        outputs.append(x[:, start:end, :])
        start = end
    return outputs


def unfold_scale_windows(
    hidden_states_cf: torch.Tensor,
    span_size: int,
    stride_ratio: float,
) -> Tuple[torch.Tensor, List[int]]:
    """
    返回单一尺度的窗口张量。

    输入：
    - hidden_states_cf: (B, D, L)

    输出：
    - windows: (B, D, N, span)
    - starts: 对应每个窗口的起点列表
    """
    batch_size, hidden_dim, sequence_length = hidden_states_cf.shape
    starts = _compute_span_starts(sequence_length, span_size, stride_ratio)

    if sequence_length <= span_size:
        windows = hidden_states_cf.mean(dim=-1).view(batch_size, hidden_dim, 1, 1)
        return windows, [0]

    stride = _compute_stride(span_size, stride_ratio)
    windows = hidden_states_cf.unfold(dimension=2, size=span_size, step=stride)
    last_regular_start = sequence_length - span_size
    if starts[-1] != last_regular_start:
        tail = hidden_states_cf[..., starts[-1]:starts[-1] + span_size].unsqueeze(2)
        windows = torch.cat([windows, tail], dim=2)
    return windows, starts


def mean_pool_multiscale(
    hidden_states: torch.Tensor,
    span_sizes: Sequence[int],
    stride_ratio: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """标准 mean multi-scale pooling。"""
    hidden_states_cf = hidden_states.transpose(1, 2)
    pooled: List[torch.Tensor] = []
    metadata = build_span_metadata(hidden_states.size(1), span_sizes, stride_ratio, hidden_states.device)

    for span_size in span_sizes:
        windows, _ = unfold_scale_windows(hidden_states_cf, int(span_size), float(stride_ratio))
        pooled.append(windows.mean(dim=-1).transpose(1, 2))
    return torch.cat(pooled, dim=1), metadata


def weighted_pool_multiscale(
    hidden_states: torch.Tensor,
    weights: torch.Tensor,
    span_sizes: Sequence[int],
    stride_ratio: float,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """带逐 bp 权重的 multi-scale pooling。"""
    hidden_states_cf = hidden_states.transpose(1, 2)
    weights_cf = weights.unsqueeze(1)
    pooled: List[torch.Tensor] = []
    metadata = build_span_metadata(hidden_states.size(1), span_sizes, stride_ratio, hidden_states.device)

    for span_size in span_sizes:
        windows, _ = unfold_scale_windows(hidden_states_cf, int(span_size), float(stride_ratio))
        weight_windows, _ = unfold_scale_windows(weights_cf, int(span_size), float(stride_ratio))
        norm = weight_windows.sum(dim=-1, keepdim=False).clamp_min(eps)
        pooled_scale = (windows * weight_windows).sum(dim=-1) / norm
        pooled.append(pooled_scale.transpose(1, 2))

    return torch.cat(pooled, dim=1), metadata


def avg_over_windows(values: torch.Tensor, span_sizes: Sequence[int], stride_ratio: float) -> torch.Tensor:
    """
    对逐位置标量图做多尺度窗口均值，输出 shape=(B, N_spans)。
    values.shape = (B, L)
    """
    values_cf = values.unsqueeze(1)
    outputs: List[torch.Tensor] = []
    for span_size in span_sizes:
        windows, _ = unfold_scale_windows(values_cf, int(span_size), float(stride_ratio))
        outputs.append(windows.mean(dim=-1).squeeze(1))
    return torch.cat(outputs, dim=1)


def center_interval(sequence_length: int, center_keep_len: int) -> Tuple[int, int]:
    """返回序列中心区域的 [start, end) 区间。"""
    keep_len = max(1, min(int(center_keep_len), int(sequence_length)))
    start = max(0, (int(sequence_length) - keep_len) // 2)
    end = min(int(sequence_length), start + keep_len)
    return start, end


def span_overlap_ratio(
    span_metadata: Dict[str, torch.Tensor],
    region_start: int,
    region_end: int,
) -> torch.Tensor:
    """计算每个 span 与给定区间的 overlap ratio。"""
    starts = span_metadata["starts"].to(dtype=torch.float32)
    ends = span_metadata["ends"].to(dtype=torch.float32)
    overlap_start = torch.maximum(starts, torch.full_like(starts, float(region_start)))
    overlap_end = torch.minimum(ends, torch.full_like(ends, float(region_end)))
    overlap = (overlap_end - overlap_start).clamp_min(0.0)
    span_length = (ends - starts).clamp_min(1.0)
    return overlap / span_length


def span_scale_mask(
    span_metadata: Dict[str, torch.Tensor],
    span_sizes: Sequence[int],
    allowed_span_sizes: Sequence[int],
) -> torch.Tensor:
    """返回哪些 span 属于允许的尺度集合。"""
    allowed = {int(v) for v in allowed_span_sizes}
    counts = span_metadata["counts_per_scale"].tolist()
    mask = torch.zeros(int(span_metadata["starts"].numel()), dtype=torch.bool, device=span_metadata["starts"].device)
    offset = 0
    for scale_id, count in enumerate(counts):
        if int(span_sizes[scale_id]) in allowed:
            mask[offset:offset + int(count)] = True
        offset += int(count)
    return mask


def select_spans(
    span_embeddings: torch.Tensor,
    span_metadata: Dict[str, torch.Tensor],
    keep_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """按 keep_mask 过滤 span，并重建 counts_per_scale。"""
    keep_mask = keep_mask.to(dtype=torch.bool, device=span_embeddings.device)
    if keep_mask.ndim != 1 or keep_mask.numel() != span_embeddings.size(1):
        raise ValueError("keep_mask 必须是一维且长度与 span 数一致。")

    filtered_embeddings = span_embeddings[:, keep_mask, :]
    filtered_starts = span_metadata["starts"][keep_mask]
    filtered_ends = span_metadata["ends"][keep_mask]
    filtered_scale_ids = span_metadata["scale_ids"][keep_mask]
    counts = []
    for scale_id in range(int(span_metadata["counts_per_scale"].numel())):
        counts.append(int((filtered_scale_ids == scale_id).sum().item()))
    filtered_metadata = {
        "starts": filtered_starts,
        "ends": filtered_ends,
        "scale_ids": filtered_scale_ids,
        "counts_per_scale": torch.tensor(counts, dtype=torch.long, device=span_embeddings.device),
    }
    return filtered_embeddings, filtered_metadata


def split_vector_by_scale(values: torch.Tensor, counts_per_scale: torch.Tensor) -> List[torch.Tensor]:
    """按尺度切分 shape=(B, N) 的标量向量。"""
    outputs: List[torch.Tensor] = []
    start = 0
    for count in counts_per_scale.tolist():
        end = start + int(count)
        outputs.append(values[:, start:end])
        start = end
    return outputs


class PrototypePredictionHead(nn.Module):
    """统一的表达预测头。"""

    def __init__(self, d_model: int, dropout: float, use_rna_feat: bool, rna_feat_dim: int, num_outputs: int) -> None:
        super().__init__()
        head_input_dim = d_model + (rna_feat_dim if use_rna_feat else 0)
        self.use_rna_feat = use_rna_feat
        self.net = nn.Sequential(
            nn.LayerNorm(head_input_dim),
            nn.Linear(head_input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_outputs),
        )

    def forward(self, pooled_tokens: torch.Tensor, rna_feat: Optional[torch.Tensor]) -> torch.Tensor:
        if self.use_rna_feat:
            if rna_feat is None:
                raise ValueError("use_rna_feat=True 时必须提供 rna_feat。")
            pooled_tokens = torch.cat([pooled_tokens, rna_feat], dim=-1)
        return self.net(pooled_tokens).float()


class GenomicMultimodalPrototypeBase(nn.Module):
    """
    所有新原型模型的共享骨架。

    子类只需要实现：
    - `compute_tokens(...) -> (tokens, aux)`

    约定：
    - tokens.shape = (B, N_tokens, D)
    """

    def __init__(
        self,
        seq_in_dim: int = 4,
        epi_in_dim: int = 3,
        d_model: int = 128,
        span_sizes: Sequence[int] = (8, 16, 32, 64),
        stride_ratio: float = 0.5,
        num_latent_tokens: int = 32,
        backbone_layers: int = 4,
        dropout: float = 0.1,
        num_outputs: int = 1,
        use_rna_feat: bool = True,
        rna_feat_dim: int = 9,
        pre_token_backbone: Optional[Dict[str, Any]] = None,
        post_token_backbone: Any = "caduceus",
        post_token_backbone_layers: int = 2,
        post_token_num_heads: int = 4,
        num_attention_heads: int = 4,
        cross_attention_layers: int = 1,
        self_attention_layers: int = 1,
        create_default_backbone: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        self.unused_kwargs = dict(kwargs)
        self.seq_in_dim = seq_in_dim
        self.epi_in_dim = epi_in_dim
        self.d_model = d_model
        self.d_output = num_outputs
        self.num_outputs = num_outputs
        self.use_rna_feat = use_rna_feat
        self.rna_feat_dim = rna_feat_dim
        self.span_sizes = tuple(int(v) for v in span_sizes)
        self.stride_ratio = float(stride_ratio)
        self.num_latent_tokens = int(num_latent_tokens)
        self.num_attention_heads = int(num_attention_heads)
        self.dropout = float(dropout)

        resolved_backbone_name, resolved_backbone_layers, resolved_d_model = _resolve_caduceus_from_model_cfg(
            pre_token_backbone,
            default_layers=backbone_layers,
            default_d_model=d_model,
        )
        if resolved_d_model != d_model:
            raise ValueError(
                f"pre_token_backbone 的 d_model={resolved_d_model} 与当前 d_model={d_model} 不一致。"
            )

        resolved_post_type = post_token_backbone
        resolved_post_layers = post_token_backbone_layers
        if post_token_backbone is not None and not isinstance(post_token_backbone, str):
            resolved_post_type, resolved_post_layers, resolved_post_d_model = _resolve_caduceus_from_model_cfg(
                post_token_backbone,
                default_layers=post_token_backbone_layers,
                default_d_model=d_model,
            )
            if resolved_post_d_model != d_model:
                raise ValueError(
                    f"post_token_backbone 的 d_model={resolved_post_d_model} 与当前 d_model={d_model} 不一致。"
                )

        self.backbone = None
        if create_default_backbone:
            self.backbone = GenomicBackbone(
                seq_in_dim=seq_in_dim,
                epi_in_dim=epi_in_dim,
                d_model=d_model,
                n_layers=resolved_backbone_layers,
                dropout=dropout,
                backbone_name=resolved_backbone_name,
            )
        self.default_aggregator = LatentTokenAggregator(
            d_model=d_model,
            num_latent_tokens=num_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=num_attention_heads,
            dropout=dropout,
        )
        self.post_token_backbone = PostTokenBackbone(
            d_model=d_model,
            backbone_type=resolved_post_type,
            num_layers=resolved_post_layers,
            num_heads=post_token_num_heads,
            dropout=dropout,
        )
        self.head = PrototypePredictionHead(
            d_model=d_model,
            dropout=dropout,
            use_rna_feat=use_rna_feat,
            rna_feat_dim=rna_feat_dim,
            num_outputs=num_outputs,
        )

    def compute_hidden_states(self, seqs: torch.Tensor, signals: torch.Tensor) -> Dict[str, torch.Tensor]:
        """默认共享一个多模态 backbone。"""
        if self.backbone is None:
            raise RuntimeError("当前模型未创建默认 backbone，需要子类自行重写 compute_hidden_states。")
        hidden_states = self.backbone(seqs, signals)
        return {"hidden_states": hidden_states}

    def compute_tokens(
        self,
        hidden_bundle: Dict[str, torch.Tensor],
        seqs: torch.Tensor,
        signals: torch.Tensor,
        bio_mask: Optional[torch.Tensor],
        peak_mask: Optional[torch.Tensor],
        mask_regions: Optional[torch.Tensor],
        return_dict: bool,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        raise NotImplementedError

    def forward(
        self,
        seqs: torch.Tensor,
        signals: torch.Tensor,
        rna_feat: Optional[torch.Tensor] = None,
        bio_mask: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        mask_regions: Optional[torch.Tensor] = None,
        return_dict: bool = False,
        **kwargs,
    ):
        del kwargs
        hidden_bundle = self.compute_hidden_states(seqs, signals)
        tokens, aux = self.compute_tokens(
            hidden_bundle=hidden_bundle,
            seqs=seqs,
            signals=signals,
            bio_mask=bio_mask,
            peak_mask=peak_mask,
            mask_regions=mask_regions,
            return_dict=return_dict,
        )
        final_tokens = self.post_token_backbone(tokens)
        pooled_tokens = final_tokens.mean(dim=1)
        logits = self.head(pooled_tokens, rna_feat)

        if not return_dict:
            return logits

        output: Dict[str, Any] = {
            "logits": logits,
            "tokens": tokens,
            "final_tokens": final_tokens,
            "pooled_tokens": pooled_tokens,
        }
        output.update(hidden_bundle)
        output.update(aux)
        return output


def build_random_inputs(
    batch_size: int = 2,
    sequence_length: int = 512,
    epi_in_dim: int = 3,
    rna_feat_dim: int = 9,
    device: Optional[torch.device] = None,
) -> Dict[str, torch.Tensor]:
    """统一生成 demo / smoke 输入。"""
    device = device or torch.device("cpu")
    token_ids = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    seqs = F.one_hot(token_ids, num_classes=4).float()
    signals = torch.randn(batch_size, sequence_length, epi_in_dim, device=device)
    rna_feat = torch.randn(batch_size, rna_feat_dim, device=device)
    bio_mask = (torch.rand(batch_size, sequence_length, 2, device=device) > 0.8).float()
    peak_mask = (torch.rand(batch_size, sequence_length, device=device) > 0.9).float()
    mask_regions = (torch.rand(batch_size, sequence_length, 2, device=device) > 0.85).float()
    return {
        "seqs": seqs,
        "signals": signals,
        "rna_feat": rna_feat,
        "bio_mask": bio_mask,
        "peak_mask": peak_mask,
        "mask_regions": mask_regions,
    }


def run_demo_for_model(model_cls: type[nn.Module], title: str) -> None:
    """给具体模型类复用的最小 demo。"""
    torch.manual_seed(7)
    attempted_devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        attempted_devices.append(torch.device("cuda"))

    last_error = None
    outputs = None
    used_device = None
    for device in attempted_devices:
        try:
            inputs = build_random_inputs(device=device)
            model = model_cls(epi_in_dim=inputs["signals"].size(-1)).to(device)
            outputs = model(return_dict=True, **inputs)
            used_device = device
            break
        except RuntimeError as exc:
            last_error = exc
            if device.type != "cpu":
                raise
    if outputs is None:
        raise last_error if last_error is not None else RuntimeError("demo forward 失败。")

    print(f"=== {title} Demo ===")
    print(f"device: {used_device}")
    for key, value in outputs.items():
        if torch.is_tensor(value):
            print(f"{key}: {tuple(value.shape)}")
        elif isinstance(value, dict):
            formatted = {
                sub_key: tuple(sub_value.shape) if torch.is_tensor(sub_value) else type(sub_value).__name__
                for sub_key, sub_value in value.items()
            }
            print(f"{key}: {formatted}")
        else:
            print(f"{key}: {type(value).__name__}")

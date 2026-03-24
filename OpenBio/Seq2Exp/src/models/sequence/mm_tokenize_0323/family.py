from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

_PROJECT_ROOT = Path(__file__).resolve().parents[4]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.sequence.PromoterDistalBudgetedModel import PromoterDistalBudgetedModel  # noqa: E402
from src.models.sequence.GenomicMultimodalFamilyBase import (  # noqa: E402
    PrototypePredictionHead,
    avg_over_windows,
    center_interval,
    mean_pool_multiscale,
    select_spans,
    signal_strength_map,
    span_overlap_ratio,
    span_scale_mask,
    split_by_scale,
    weighted_pool_multiscale,
)
from src.models.sequence.GenomicSpanTokenizer import (  # noqa: E402
    GenomicBackbone,
    LatentTokenAggregator,
    PostTokenBackbone,
    _resolve_caduceus_from_model_cfg,
)


def _safe_mean(x: torch.Tensor) -> torch.Tensor:
    if x.numel() == 0:
        return torch.zeros((), device=x.device, dtype=x.dtype)
    return x.mean()


def _gelu(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.erf(x / math.sqrt(2.0)))


def _align_sequence_target(target: torch.Tensor, length: int) -> torch.Tensor:
    if target.dim() != 2:
        raise ValueError(f"Expected 2D target, got shape {tuple(target.shape)}")
    if target.size(1) == length:
        return target
    aligned = F.adaptive_avg_pool1d(target.unsqueeze(1), length).squeeze(1)
    return aligned.clamp(0.0, 1.0)


def _sanitize_tensor(
    x: Optional[torch.Tensor],
    *,
    nan: float = 0.0,
    posinf: float = 1.0e4,
    neginf: float = -1.0e4,
    clamp: Optional[Tuple[float, float]] = None,
) -> Optional[torch.Tensor]:
    if x is None:
        return None
    x = torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)
    if clamp is not None:
        x = x.clamp(*clamp)
    return x


def _topk_mask(scores: torch.Tensor, keep_ratio: float) -> torch.Tensor:
    keep_ratio = float(max(0.0, min(1.0, keep_ratio)))
    batch, length = scores.shape
    if keep_ratio >= 1.0:
        return torch.ones_like(scores, dtype=torch.bool)
    if keep_ratio <= 0.0:
        return torch.zeros_like(scores, dtype=torch.bool)
    k = max(1, int(round(length * keep_ratio)))
    topk = torch.topk(scores, k=k, dim=1).indices
    mask = torch.zeros_like(scores, dtype=torch.bool)
    mask.scatter_(1, topk, True)
    return mask


@dataclass
class TokenizerOutput:
    span_embeddings: torch.Tensor
    span_metadata: Dict[str, torch.Tensor]
    span_importance: torch.Tensor
    boundary_probs: Optional[torch.Tensor]
    segmentation_logits: Optional[torch.Tensor]
    segmentation_target: Optional[torch.Tensor]
    signal_recon_pred: Optional[torch.Tensor]
    signal_recon_target: Optional[torch.Tensor]
    merge_recon_pred: Optional[torch.Tensor]
    merge_recon_target: Optional[torch.Tensor]
    distal_keep_mask: Optional[torch.Tensor]
    extra: Dict[str, Any]


class PromoterDistalBudgetedAnchorModel(PromoterDistalBudgetedModel):
    """Wrap the current best model so it works with the new task/loss stack."""

    def forward(self, *args, return_dict: bool = False, **kwargs):
        if return_dict:
            return super().forward(*args, return_dict=True, **kwargs)
        logits = super().forward(*args, return_dict=False, **kwargs)
        zero = logits.new_zeros(())
        aux = {
            "signal_recon_loss": zero,
            "segmentation_loss": zero,
            "merge_recon_loss": zero,
            "boundary_entropy_loss": zero,
            "aux_model_name": self.__class__.__name__,
        }
        return logits, aux, None


class MMTokenize0323BudgetedBase(nn.Module):
    """
    Independent tokenizer family built on top of the current best promoter/distal budgeted backend.

    Design choices:
    - keep current best branch budget and head style fixed;
    - only replace tokenizer / merge / routing / aux heads;
    - always return `(logits, aux_info, None)` for the new task.
    """

    variant_name = "base"
    uses_signal_recon = False
    uses_segmentation = False
    uses_merge_recon = False
    uses_boundary_entropy = False
    merge_variant = False
    pruning_variant = False
    allocator_variant = False
    center_protected = False
    cross_attn_variant = False
    moe_variant = False
    variate_variant = False
    motif_variant = False
    hierarchical_variant = False
    gated_conv_variant = False
    mamba_variant = False
    adaptive_mask_variant = False

    def __init__(
        self,
        seq_in_dim: int = 4,
        epi_in_dim: int = 3,
        d_model: int = 128,
        span_sizes: Sequence[int] = (4, 8, 16, 32, 64),
        stride_ratio: float = 0.5,
        promoter_latent_tokens: int = 16,
        distal_latent_tokens: int = 16,
        promoter_span_sizes: Sequence[int] = (4, 8, 16),
        distal_span_sizes: Sequence[int] = (16, 32, 64),
        center_keep_len: int = 2000,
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
        boundary_hidden_dim: int = 64,
        boundary_downsample: int = 128,
        merge_ratio: float = 0.5,
        token_budget: int = 32,
        merge_window: int = 2,
        boundary_dilation: int = 8,
        boundary_num_experts: int = 5,
        aux_mask_quantile: float = 0.8,
        signal_recon_weight: float = 0.1,
        segmentation_weight: float = 0.1,
        merge_recon_weight: float = 0.05,
        boundary_entropy_weight: float = 0.01,
        **kwargs,
    ) -> None:
        super().__init__()
        del kwargs
        self.seq_in_dim = int(seq_in_dim)
        self.epi_in_dim = int(epi_in_dim)
        self.d_model = int(d_model)
        self.span_sizes = tuple(int(v) for v in span_sizes)
        self.stride_ratio = float(stride_ratio)
        self.promoter_latent_tokens = int(promoter_latent_tokens)
        self.distal_latent_tokens = int(distal_latent_tokens)
        self.promoter_span_sizes = tuple(int(v) for v in promoter_span_sizes)
        self.distal_span_sizes = tuple(int(v) for v in distal_span_sizes)
        self.center_keep_len = int(center_keep_len)
        self.dropout = float(dropout)
        self.num_outputs = int(num_outputs)
        self.use_rna_feat = bool(use_rna_feat)
        self.rna_feat_dim = int(rna_feat_dim)
        self.num_attention_heads = int(num_attention_heads)
        self.boundary_hidden_dim = int(boundary_hidden_dim)
        self.boundary_downsample = int(boundary_downsample)
        self.merge_ratio = float(merge_ratio)
        self.token_budget = int(token_budget)
        self.merge_window = int(merge_window)
        self.boundary_dilation = int(boundary_dilation)
        self.boundary_num_experts = int(boundary_num_experts)
        self.aux_mask_quantile = float(aux_mask_quantile)
        self.signal_recon_weight = float(signal_recon_weight)
        self.segmentation_weight = float(segmentation_weight)
        self.merge_recon_weight = float(merge_recon_weight)
        self.boundary_entropy_weight = float(boundary_entropy_weight)

        resolved_backbone_name, resolved_backbone_layers, resolved_d_model = _resolve_caduceus_from_model_cfg(
            pre_token_backbone,
            default_layers=backbone_layers,
            default_d_model=d_model,
        )
        if resolved_d_model != d_model:
            raise ValueError("pre_token_backbone d_model mismatch")

        resolved_post_type = post_token_backbone
        resolved_post_layers = post_token_backbone_layers
        if post_token_backbone is not None and not isinstance(post_token_backbone, str):
            resolved_post_type, resolved_post_layers, resolved_post_d_model = _resolve_caduceus_from_model_cfg(
                post_token_backbone,
                default_layers=post_token_backbone_layers,
                default_d_model=d_model,
            )
            if resolved_post_d_model != d_model:
                raise ValueError("post_token_backbone d_model mismatch")

        self.backbone = GenomicBackbone(
            seq_in_dim=seq_in_dim,
            epi_in_dim=epi_in_dim,
            d_model=d_model,
            n_layers=resolved_backbone_layers,
            dropout=dropout,
            backbone_name=resolved_backbone_name,
        )
        self.promoter_aggregator = LatentTokenAggregator(
            d_model=d_model,
            num_latent_tokens=self.promoter_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=num_attention_heads,
            dropout=dropout,
        )
        self.distal_aggregator = LatentTokenAggregator(
            d_model=d_model,
            num_latent_tokens=self.distal_latent_tokens,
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

        base_feature_dim = d_model + epi_in_dim + 2
        self.boundary_input = nn.Linear(base_feature_dim, boundary_hidden_dim)
        self.boundary_conv = nn.Conv1d(boundary_hidden_dim, boundary_hidden_dim, kernel_size=3, padding=1)
        self.gated_dilated_conv = nn.Conv1d(
            boundary_hidden_dim,
            boundary_hidden_dim * 2,
            kernel_size=3,
            padding=boundary_dilation,
            dilation=boundary_dilation,
        )
        self.boundary_out = nn.Linear(boundary_hidden_dim, 1)
        self.cross_boundary_out = nn.Linear(d_model, 1)
        self.router = nn.Linear(boundary_hidden_dim, self.boundary_num_experts)
        self.expert_heads = nn.ModuleList(
            [nn.Linear(boundary_hidden_dim, 1) for _ in range(self.boundary_num_experts)]
        )

        self.signal_embed = nn.Linear(epi_in_dim, d_model)
        self.signal_cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=max(1, min(num_attention_heads, 4)),
            dropout=dropout,
            batch_first=True,
        )

        self.variate_heads = nn.ModuleList(
            [nn.Linear(d_model + 3, 1) for _ in range(self.epi_in_dim)]
        )
        self.motif_conv = nn.Conv1d(seq_in_dim, 1, kernel_size=11, padding=5, bias=False)
        self.mamba_dwconv = nn.Conv1d(
            boundary_hidden_dim,
            boundary_hidden_dim,
            kernel_size=17,
            padding=8,
            groups=boundary_hidden_dim,
        )
        self.mamba_pwconv = nn.Conv1d(boundary_hidden_dim, boundary_hidden_dim, kernel_size=1)
        self.merge_gate = nn.Sequential(
            nn.Linear(d_model * 2 + 1, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.span_score_head = nn.Sequential(
            nn.Linear(d_model + 2, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.segmentation_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, 1),
        )
        self.signal_recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, epi_in_dim),
        )

    def _aggregate_or_zero(
        self,
        aggregator: LatentTokenAggregator,
        embeddings: torch.Tensor,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
        num_tokens: int,
    ) -> torch.Tensor:
        if embeddings.size(1) == 0:
            return torch.zeros(batch_size, num_tokens, self.d_model, device=device, dtype=dtype)
        tokens, _ = aggregator(embeddings)
        return tokens

    def _center_mask(self, seq_len: int, device: torch.device, batch_size: int) -> torch.Tensor:
        center_start, center_end = center_interval(seq_len, self.center_keep_len)
        pos = torch.arange(seq_len, device=device)
        mask = ((pos >= center_start) & (pos < center_end)).float()
        return mask.unsqueeze(0).expand(batch_size, -1)

    def _feature_stack(
        self,
        hidden_states: torch.Tensor,
        signals: torch.Tensor,
        signal_strength: torch.Tensor,
        center_mask: torch.Tensor,
    ) -> torch.Tensor:
        return torch.cat(
            [hidden_states, signals, signal_strength.unsqueeze(-1), center_mask.unsqueeze(-1)],
            dim=-1,
        )

    def _base_boundary(self, hidden_states, signals, signal_strength, center_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        feats = self._feature_stack(hidden_states, signals, signal_strength, center_mask)
        h = _gelu(self.boundary_input(feats))
        conv = self.boundary_conv(h.transpose(1, 2)).transpose(1, 2)
        h = _gelu(h + conv)
        logits = self.boundary_out(h).squeeze(-1)
        return h, torch.sigmoid(logits)

    def _signal_cosine_boundary(self, hidden_states, signals, signal_strength, center_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        h, base_probs = self._base_boundary(hidden_states, signals, signal_strength, center_mask)
        normed = F.normalize(h, dim=-1)
        sim = (normed[:, 1:] * normed[:, :-1]).sum(dim=-1)
        local_break = torch.zeros_like(base_probs)
        local_break[:, 1:] = 1.0 - sim
        probs = (0.5 * base_probs + 0.5 * local_break).clamp(0.0, 1.0)
        return h, probs

    def _gated_conv_boundary(self, hidden_states, signals, signal_strength, center_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self._base_boundary(hidden_states, signals, signal_strength, center_mask)
        gated = self.gated_dilated_conv(h.transpose(1, 2)).transpose(1, 2)
        feat, gate = gated.chunk(2, dim=-1)
        mix = torch.tanh(feat) * torch.sigmoid(gate + signal_strength.unsqueeze(-1))
        probs = torch.sigmoid(self.boundary_out(mix).squeeze(-1))
        return mix, probs

    def _cross_attn_boundary(self, hidden_states, signals, signal_strength, center_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        downsample = max(8, self.boundary_downsample)
        seq_ds = F.avg_pool1d(hidden_states.transpose(1, 2), kernel_size=downsample, stride=downsample, ceil_mode=True).transpose(1, 2)
        sig_ds = F.avg_pool1d(self.signal_embed(signals).transpose(1, 2), kernel_size=downsample, stride=downsample, ceil_mode=True).transpose(1, 2)
        attn_out, _ = self.signal_cross_attn(seq_ds, sig_ds, sig_ds)
        logits_ds = self.cross_boundary_out(_gelu(attn_out)).transpose(1, 2)
        logits = F.interpolate(logits_ds, size=hidden_states.size(1), mode="linear", align_corners=False).squeeze(1)
        probs = torch.sigmoid(logits)
        return attn_out, probs

    def _moe_boundary(self, hidden_states, signals, signal_strength, center_mask) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, _ = self._base_boundary(hidden_states, signals, signal_strength, center_mask)
        router = torch.softmax(self.router(h), dim=-1)
        expert_scores = [torch.sigmoid(head(h)).squeeze(-1) for head in self.expert_heads]
        probs = sum(router[..., idx] * expert_scores[idx] for idx in range(self.boundary_num_experts))
        return h, probs, router

    def _variate_boundary(self, hidden_states, signals, signal_strength, center_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        shared = self._base_boundary(hidden_states, signals, signal_strength, center_mask)[0]
        scores = []
        for idx, head in enumerate(self.variate_heads):
            feats = torch.cat(
                [hidden_states, signals[..., idx:idx + 1], signal_strength.unsqueeze(-1), center_mask.unsqueeze(-1)],
                dim=-1,
            )
            scores.append(torch.sigmoid(head(feats)).squeeze(-1))
        probs = torch.stack(scores, dim=-1).mean(dim=-1)
        probs = torch.nan_to_num(probs, nan=0.5, posinf=1.0, neginf=0.0)
        return shared, probs

    def _motif_boundary(self, seqs, hidden_states, signals, signal_strength, center_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self._base_boundary(hidden_states, signals, signal_strength, center_mask)
        motif = self.motif_conv(seqs.transpose(1, 2)).transpose(1, 2).squeeze(-1)
        probs = torch.sigmoid(self.boundary_out(h).squeeze(-1) + motif)
        return h, probs

    def _mamba_boundary(self, hidden_states, signals, signal_strength, center_mask) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self._base_boundary(hidden_states, signals, signal_strength, center_mask)
        conv_in = h.transpose(1, 2)
        mixed = self.mamba_pwconv(_gelu(self.mamba_dwconv(conv_in))).transpose(1, 2)
        probs = torch.sigmoid(self.boundary_out(mixed).squeeze(-1))
        return mixed, probs

    def _build_segmentation_target(
        self,
        signal_strength: torch.Tensor,
        peak_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if peak_mask is not None:
            if peak_mask.dim() == 3:
                peak_mask = peak_mask.sum(dim=-1)
            return (peak_mask > 0).float()
        threshold = torch.quantile(signal_strength.detach(), self.aux_mask_quantile)
        return (signal_strength >= threshold).float()

    def _soft_merge_scale(self, scale_embeddings: torch.Tensor, scale_scores: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if scale_embeddings.size(1) <= 1:
            zero = scale_embeddings.new_zeros(())
            return scale_embeddings, zero

        current = scale_embeddings[:, :-1, :]
        nxt = scale_embeddings[:, 1:, :]
        score_pair = scale_scores[:, 1:].unsqueeze(-1)
        gate_in = torch.cat([current, nxt, score_pair], dim=-1)
        gate = torch.sigmoid(self.merge_gate(gate_in)) * self.merge_ratio
        merged_core = (1.0 - gate) * current + gate * 0.5 * (current + nxt)
        last = scale_embeddings[:, -1:, :]
        merged = torch.cat([merged_core, last], dim=1)
        merge_loss = F.mse_loss(merged[:, :-1, :], scale_embeddings[:, :-1, :].detach())
        return merged, merge_loss

    def _budgeted_span_mask(self, span_scores: torch.Tensor, promote_ratio: float) -> torch.Tensor:
        return _topk_mask(span_scores, promote_ratio)

    def _tokenize(
        self,
        seqs: torch.Tensor,
        hidden_states: torch.Tensor,
        signals: torch.Tensor,
        bio_mask: Optional[torch.Tensor],
        peak_mask: Optional[torch.Tensor],
        mask_regions: Optional[torch.Tensor],
    ) -> TokenizerOutput:
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        center_mask = self._center_mask(seq_len, device, batch_size)
        signal_strength = signal_strength_map(signals, peak_mask=peak_mask, bio_mask=bio_mask, mask_regions=mask_regions)

        boundary_probs = None
        router_probs = None
        boundary_features = hidden_states
        if self.cross_attn_variant:
            boundary_features, boundary_probs = self._cross_attn_boundary(hidden_states, signals, signal_strength, center_mask)
        elif self.moe_variant:
            boundary_features, boundary_probs, router_probs = self._moe_boundary(hidden_states, signals, signal_strength, center_mask)
        elif self.variate_variant:
            boundary_features, boundary_probs = self._variate_boundary(hidden_states, signals, signal_strength, center_mask)
        elif self.motif_variant:
            boundary_features, boundary_probs = self._motif_boundary(seqs, hidden_states, signals, signal_strength, center_mask)
        elif self.mamba_variant:
            boundary_features, boundary_probs = self._mamba_boundary(hidden_states, signals, signal_strength, center_mask)
        elif self.gated_conv_variant:
            boundary_features, boundary_probs = self._gated_conv_boundary(hidden_states, signals, signal_strength, center_mask)
        else:
            boundary_features, boundary_probs = self._signal_cosine_boundary(hidden_states, signals, signal_strength, center_mask)

        if self.hierarchical_variant:
            _, global_probs = self._cross_attn_boundary(hidden_states, signals, signal_strength, center_mask)
            boundary_probs = (0.65 * boundary_probs + 0.35 * global_probs).clamp(0.0, 1.0)

        if self.center_protected:
            boundary_probs = boundary_probs * (1.0 - 0.5 * center_mask)

        pool_weights = 1.0 + boundary_probs
        span_embeddings, span_metadata = weighted_pool_multiscale(
            hidden_states,
            weights=pool_weights,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        span_scores = avg_over_windows(boundary_probs + 0.5 * signal_strength, self.span_sizes, self.stride_ratio)

        extra: Dict[str, Any] = {
            "boundary_probs": boundary_probs,
        }
        if router_probs is not None:
            extra["router_probs"] = router_probs

        merge_recon_loss = hidden_states.new_zeros(())
        distal_keep_mask = None
        if self.merge_variant or self.pruning_variant:
            per_scale_embeddings = split_by_scale(span_embeddings, span_metadata["counts_per_scale"])
            per_scale_scores = split_by_scale(span_scores.unsqueeze(-1), span_metadata["counts_per_scale"])
            merged_scales = []
            merged_targets = []
            for emb_scale, score_scale in zip(per_scale_embeddings, per_scale_scores):
                merged_scale, merge_loss = self._soft_merge_scale(emb_scale, score_scale.squeeze(-1))
                merge_recon_loss = merge_recon_loss + merge_loss
                merged_scales.append(merged_scale)
                merged_targets.append(emb_scale)
            span_embeddings = torch.cat(merged_scales, dim=1)
            extra["raw_span_embeddings"] = torch.cat(merged_targets, dim=1)

        if self.pruning_variant:
            center_start, center_end = center_interval(seq_len, self.center_keep_len)
            overlap_ratio = span_overlap_ratio(span_metadata, center_start, center_end)
            center_span_mask = overlap_ratio > 0.0
            non_center = ~center_span_mask
            non_center_scores = span_scores.masked_fill(~non_center.unsqueeze(0), -1e4)
            keep_non_center = _topk_mask(non_center_scores, 0.25)
            distal_keep_mask = center_span_mask.unsqueeze(0) | keep_non_center

        if self.allocator_variant:
            center_start, center_end = center_interval(seq_len, self.center_keep_len)
            overlap_ratio = span_overlap_ratio(span_metadata, center_start, center_end)
            center_span_mask = overlap_ratio > 0.0
            allocator_in = torch.cat(
                [span_embeddings, span_scores.unsqueeze(-1), overlap_ratio.view(1, -1, 1).expand(batch_size, -1, -1)],
                dim=-1,
            )
            alloc_scores = torch.sigmoid(self.span_score_head(allocator_in).squeeze(-1))
            promoter_scores = alloc_scores.masked_fill(~center_span_mask.unsqueeze(0), -1e4)
            distal_scores = alloc_scores.masked_fill(center_span_mask.unsqueeze(0), -1e4)
            promoter_weights = torch.softmax(promoter_scores, dim=1)
            distal_weights = torch.softmax(distal_scores, dim=1)
            span_embeddings = span_embeddings * (1.0 + promoter_weights.unsqueeze(-1) + distal_weights.unsqueeze(-1))
            extra["promoter_allocation"] = promoter_weights
            extra["distal_allocation"] = distal_weights

        segmentation_logits = None
        segmentation_target = None
        if self.uses_segmentation:
            segmentation_logits = self.segmentation_head(boundary_features if boundary_features.size(-1) == self.d_model else hidden_states).squeeze(-1)
            segmentation_target = self._build_segmentation_target(signal_strength, peak_mask)
            if self.adaptive_mask_variant:
                segmentation_target = segmentation_target * (signal_strength >= torch.quantile(signal_strength.detach(), self.aux_mask_quantile)).float()

        signal_recon_pred = None
        signal_recon_target = None
        if self.uses_signal_recon:
            signal_recon_pred = self.signal_recon_head(hidden_states)
            signal_recon_target = signals

        if self.uses_merge_recon and extra.get("raw_span_embeddings") is not None:
            merge_recon_pred = span_embeddings
            merge_recon_target = extra["raw_span_embeddings"].detach()
        else:
            merge_recon_pred = None
            merge_recon_target = None

        span_importance = torch.sigmoid(span_scores)
        return TokenizerOutput(
            span_embeddings=span_embeddings,
            span_metadata=span_metadata,
            span_importance=span_importance,
            boundary_probs=boundary_probs,
            segmentation_logits=segmentation_logits,
            segmentation_target=segmentation_target,
            signal_recon_pred=signal_recon_pred,
            signal_recon_target=signal_recon_target,
            merge_recon_pred=merge_recon_pred,
            merge_recon_target=merge_recon_target,
            distal_keep_mask=distal_keep_mask,
            extra=extra,
        )

    def _build_branch_tokens(
        self,
        tokenized: TokenizerOutput,
        hidden_states: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        batch_size = hidden_states.size(0)
        device = hidden_states.device
        dtype = hidden_states.dtype
        center_start, center_end = center_interval(hidden_states.size(1), self.center_keep_len)
        overlap_ratio = span_overlap_ratio(tokenized.span_metadata, center_start, center_end)
        center_mask = overlap_ratio > 0.0

        promoter_mask = center_mask & span_scale_mask(
            tokenized.span_metadata, self.span_sizes, self.promoter_span_sizes
        )
        distal_mask = (~center_mask) & span_scale_mask(
            tokenized.span_metadata, self.span_sizes, self.distal_span_sizes
        )

        if tokenized.distal_keep_mask is not None:
            distal_mask = distal_mask & tokenized.distal_keep_mask[0]

        promoter_embeddings, promoter_metadata = select_spans(
            tokenized.span_embeddings, tokenized.span_metadata, promoter_mask
        )
        distal_embeddings, distal_metadata = select_spans(
            tokenized.span_embeddings, tokenized.span_metadata, distal_mask
        )

        promoter_scale = tokenized.span_importance[:, promoter_mask]
        distal_scale = tokenized.span_importance[:, distal_mask]
        if promoter_embeddings.size(1) > 0:
            promoter_embeddings = promoter_embeddings * (0.5 + promoter_scale.unsqueeze(-1))
        if distal_embeddings.size(1) > 0:
            distal_embeddings = distal_embeddings * (0.5 + distal_scale.unsqueeze(-1))

        promoter_tokens = self._aggregate_or_zero(
            self.promoter_aggregator,
            promoter_embeddings,
            batch_size,
            device,
            dtype,
            self.promoter_latent_tokens,
        )
        distal_tokens = self._aggregate_or_zero(
            self.distal_aggregator,
            distal_embeddings,
            batch_size,
            device,
            dtype,
            self.distal_latent_tokens,
        )
        aux = {
            "promoter_metadata": promoter_metadata,
            "distal_metadata": distal_metadata,
            "center_overlap_ratio": overlap_ratio,
        }
        return promoter_tokens, distal_tokens, aux

    def _compute_aux_losses(
        self,
        tokenized: TokenizerOutput,
    ) -> Dict[str, torch.Tensor]:
        device = tokenized.span_embeddings.device
        dtype = tokenized.span_embeddings.dtype
        zero = torch.zeros((), device=device, dtype=dtype)

        signal_recon_loss = zero
        segmentation_loss = zero
        merge_recon_loss = zero
        boundary_entropy_loss = zero

        if tokenized.signal_recon_pred is not None and tokenized.signal_recon_target is not None:
            signal_recon_loss = F.mse_loss(tokenized.signal_recon_pred, tokenized.signal_recon_target)
        if tokenized.segmentation_logits is not None and tokenized.segmentation_target is not None:
            seg_target = _align_sequence_target(
                tokenized.segmentation_target,
                tokenized.segmentation_logits.size(1),
            )
            segmentation_loss = F.binary_cross_entropy_with_logits(
                tokenized.segmentation_logits,
                seg_target,
            )
        if tokenized.merge_recon_pred is not None and tokenized.merge_recon_target is not None:
            merge_recon_loss = F.mse_loss(tokenized.merge_recon_pred, tokenized.merge_recon_target)
        elif self.merge_variant or self.pruning_variant:
            merge_recon_loss = zero
        if self.uses_boundary_entropy and tokenized.boundary_probs is not None:
            probs = tokenized.boundary_probs.clamp(1e-5, 1 - 1e-5)
            entropy = -(probs * probs.log() + (1.0 - probs) * (1.0 - probs).log())
            boundary_entropy_loss = entropy.mean()

        return {
            "signal_recon_loss": signal_recon_loss,
            "segmentation_loss": segmentation_loss,
            "merge_recon_loss": merge_recon_loss,
            "boundary_entropy_loss": boundary_entropy_loss,
        }

    def compute_hidden_states(self, seqs: torch.Tensor, signals: torch.Tensor) -> torch.Tensor:
        return self.backbone(seqs, signals)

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
        hidden_states = _sanitize_tensor(self.compute_hidden_states(seqs, signals), nan=0.0, posinf=1.0e3, neginf=-1.0e3)
        tokenized = self._tokenize(
            seqs=seqs,
            hidden_states=hidden_states,
            signals=signals,
            bio_mask=bio_mask,
            peak_mask=peak_mask,
            mask_regions=mask_regions,
        )
        tokenized.span_embeddings = _sanitize_tensor(tokenized.span_embeddings, nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(-1.0e3, 1.0e3))
        tokenized.span_importance = _sanitize_tensor(tokenized.span_importance, nan=0.0, posinf=1.0, neginf=0.0, clamp=(0.0, 1.0))
        tokenized.boundary_probs = _sanitize_tensor(tokenized.boundary_probs, nan=0.5, posinf=1.0, neginf=0.0, clamp=(0.0, 1.0))
        tokenized.segmentation_logits = _sanitize_tensor(tokenized.segmentation_logits, nan=0.0, posinf=20.0, neginf=-20.0, clamp=(-20.0, 20.0))
        tokenized.signal_recon_pred = _sanitize_tensor(tokenized.signal_recon_pred, nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(-1.0e3, 1.0e3))
        tokenized.merge_recon_pred = _sanitize_tensor(tokenized.merge_recon_pred, nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(-1.0e3, 1.0e3))
        promoter_tokens, distal_tokens, branch_aux = self._build_branch_tokens(tokenized, hidden_states)
        promoter_tokens = _sanitize_tensor(promoter_tokens, nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(-1.0e3, 1.0e3))
        distal_tokens = _sanitize_tensor(distal_tokens, nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(-1.0e3, 1.0e3))
        tokens = torch.cat([promoter_tokens, distal_tokens], dim=1)
        tokens = _sanitize_tensor(tokens, nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(-1.0e3, 1.0e3))
        final_tokens = _sanitize_tensor(self.post_token_backbone(tokens), nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(-1.0e3, 1.0e3))
        pooled_tokens = _sanitize_tensor(final_tokens.mean(dim=1), nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(-1.0e3, 1.0e3))
        logits = _sanitize_tensor(self.head(pooled_tokens, rna_feat), nan=0.0, posinf=50.0, neginf=-50.0, clamp=(-50.0, 50.0))
        aux_losses = self._compute_aux_losses(tokenized)
        aux_losses = {k: _sanitize_tensor(v, nan=0.0, posinf=1.0e3, neginf=-1.0e3, clamp=(0.0, 1.0e3)) for k, v in aux_losses.items()}
        aux_payload: Dict[str, Any] = {
            **aux_losses,
            "aux_model_name": self.__class__.__name__,
            "variant_name": self.variant_name,
        }
        aux_payload.update(branch_aux)
        aux_payload.update(tokenized.extra)

        if not return_dict:
            return logits, aux_payload, None

        output: Dict[str, Any] = {
            "logits": logits,
            "tokens": tokens,
            "final_tokens": final_tokens,
            "pooled_tokens": pooled_tokens,
            "hidden_states": hidden_states,
            "span_embeddings": tokenized.span_embeddings,
            "span_metadata": tokenized.span_metadata,
            "span_importance": tokenized.span_importance,
            "boundary_probs": tokenized.boundary_probs,
            "segmentation_logits": tokenized.segmentation_logits,
            "segmentation_target": tokenized.segmentation_target,
            "signal_recon_pred": tokenized.signal_recon_pred,
            "signal_recon_target": tokenized.signal_recon_target,
            "merge_recon_pred": tokenized.merge_recon_pred,
            "merge_recon_target": tokenized.merge_recon_target,
            "aux_losses": aux_losses,
        }
        output.update(aux_payload)
        return output


class SignalConditionedCosineBoundaryChunkerModel(MMTokenize0323BudgetedBase):
    variant_name = "signal_conditioned_cosine_boundary_chunker"


class MultiModalToMeSoftMergerModel(MMTokenize0323BudgetedBase):
    variant_name = "multimodal_tome_soft_merger"
    merge_variant = True
    uses_merge_recon = True


class SignalGatedMoEBoundaryRouterModel(MMTokenize0323BudgetedBase):
    variant_name = "signal_gated_moe_boundary_router"
    moe_variant = True


class PromoterCenterProtectedDifferentiableSegmenterModel(MMTokenize0323BudgetedBase):
    variant_name = "promoter_center_protected_differentiable_segmenter"
    center_protected = True
    uses_segmentation = True
    uses_boundary_entropy = True


class PeakAwareAdaptiveMaskSegmentationModel(MMTokenize0323BudgetedBase):
    variant_name = "peak_aware_adaptive_mask_segmentation"
    uses_segmentation = True
    uses_boundary_entropy = True
    adaptive_mask_variant = True


class CrossAttnSignalBoundaryPredictorModel(MMTokenize0323BudgetedBase):
    variant_name = "cross_attn_signal_boundary_predictor"
    cross_attn_variant = True


class DistalPruningSoftMergerModel(MMTokenize0323BudgetedBase):
    variant_name = "distal_pruning_soft_merger"
    merge_variant = True
    pruning_variant = True
    uses_merge_recon = True


class HierarchicalMultiResSignalChunkerModel(MMTokenize0323BudgetedBase):
    variant_name = "hierarchical_multi_res_signal_chunker"
    hierarchical_variant = True


class VariateAwareSignalTokenizerModel(MMTokenize0323BudgetedBase):
    variant_name = "variate_aware_signal_tokenizer"
    variate_variant = True


class MotifConditionedSignalMergerModel(MMTokenize0323BudgetedBase):
    variant_name = "motif_conditioned_signal_merger"
    motif_variant = True
    merge_variant = True
    uses_merge_recon = True


class SoftSegmentationHeadWithSignalReconstructionModel(MMTokenize0323BudgetedBase):
    variant_name = "soft_segmentation_head_with_signal_reconstruction"
    gated_conv_variant = True
    uses_segmentation = True
    uses_signal_recon = True
    uses_boundary_entropy = True


class BudgetedSignalTokenAllocatorModel(MMTokenize0323BudgetedBase):
    variant_name = "budgeted_signal_token_allocator"
    allocator_variant = True


class GatedConvBoundaryNetModel(MMTokenize0323BudgetedBase):
    variant_name = "gated_conv_boundary_net"
    gated_conv_variant = True


class MambaBoundaryPredictorModel(MMTokenize0323BudgetedBase):
    variant_name = "mamba_boundary_predictor"
    mamba_variant = True


class EndToEndJointTrainingSegmenterModel(MMTokenize0323BudgetedBase):
    variant_name = "end_to_end_joint_training_segmenter"
    cross_attn_variant = True
    uses_segmentation = True
    uses_signal_recon = True
    uses_boundary_entropy = True


def _run_demo(model_cls: type[nn.Module], title: str) -> None:
    torch.manual_seed(7)
    seqs = F.one_hot(torch.randint(0, 4, (2, 256)), num_classes=4).float()
    signals = torch.randn(2, 256, 3)
    rna_feat = torch.randn(2, 9)
    bio_mask = (torch.rand(2, 256, 2) > 0.85).float()
    peak_mask = (torch.rand(2, 256) > 0.9).float()
    mask_regions = (torch.rand(2, 256, 2) > 0.9).float()
    model = model_cls(epi_in_dim=signals.size(-1))
    out = model(
        seqs=seqs,
        signals=signals,
        rna_feat=rna_feat,
        bio_mask=bio_mask,
        peak_mask=peak_mask,
        mask_regions=mask_regions,
        return_dict=True,
    )
    print(f"=== {title} ===")
    for key in ["logits", "tokens", "final_tokens", "span_embeddings", "boundary_probs", "segmentation_logits"]:
        value = out.get(key)
        if torch.is_tensor(value):
            print(key, tuple(value.shape))


def demo() -> None:
    _run_demo(SignalConditionedCosineBoundaryChunkerModel, "SignalConditionedCosineBoundaryChunkerModel")


if __name__ == "__main__":
    demo()

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from src.models.sequence.GenomicMultimodalFamilyBase import (
    avg_over_windows,
    signal_strength_map,
    weighted_pool_multiscale,
)
from src.models.sequence.mm_tokenize_0323.family import (
    MMTokenize0323BudgetedBase,
    TokenizerOutput,
    _sanitize_tensor,
)


class PeakAwareResidualMaskSegmentationModel(MMTokenize0323BudgetedBase):
    """
    Residualized PeakAware variant:
    - keep the same promoter/distal budgeted backend;
    - add a small input residual path so hidden states do not collapse to all-zero
      even if the backbone becomes numerically unstable;
    - use residual boundary mixing instead of aggressive pure peak gating;
    - detach segmentation supervision from the main backbone to reduce aux-gradient
      interference on the expression path.
    """

    variant_name = "peak_aware_residual_mask_segmentation"
    uses_segmentation = True
    uses_boundary_entropy = False
    adaptive_mask_variant = True

    def __init__(
        self,
        residual_hidden_scale: float = 0.15,
        boundary_residual_floor: float = 0.25,
        span_importance_floor: float = 0.20,
        signal_mix_ratio: float = 0.35,
        segmentation_detach: bool = True,
        segmentation_weight: float = 0.03,
        boundary_entropy_weight: float = 0.0,
        aux_mask_quantile: float = 0.90,
        **kwargs,
    ) -> None:
        super().__init__(
            segmentation_weight=segmentation_weight,
            boundary_entropy_weight=boundary_entropy_weight,
            aux_mask_quantile=aux_mask_quantile,
            **kwargs,
        )
        self.residual_hidden_scale = float(residual_hidden_scale)
        self.boundary_residual_floor = float(boundary_residual_floor)
        self.span_importance_floor = float(span_importance_floor)
        self.signal_mix_ratio = float(signal_mix_ratio)
        self.segmentation_detach = bool(segmentation_detach)

        self.input_residual_proj = nn.Sequential(
            nn.Linear(self.seq_in_dim + self.epi_in_dim, self.d_model),
            nn.LayerNorm(self.d_model),
            nn.Tanh(),
        )

    def compute_hidden_states(self, seqs: torch.Tensor, signals: torch.Tensor) -> torch.Tensor:
        # Sanitize backbone output before combining, so a transient NaN does not
        # zero out the whole forward path after the residual is added.
        backbone_hidden = _sanitize_tensor(
            self.backbone(seqs, signals),
            nan=0.0,
            posinf=1.0e3,
            neginf=-1.0e3,
            clamp=(-1.0e3, 1.0e3),
        )
        residual_hidden = self.input_residual_proj(torch.cat([seqs, signals], dim=-1))
        return backbone_hidden + self.residual_hidden_scale * residual_hidden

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
        signal_strength = signal_strength_map(
            signals,
            peak_mask=peak_mask,
            bio_mask=bio_mask,
            mask_regions=mask_regions,
        )
        signal_strength = _sanitize_tensor(
            signal_strength,
            nan=0.0,
            posinf=1.0e3,
            neginf=0.0,
            clamp=(0.0, 1.0e3),
        )
        signal_norm = signal_strength / signal_strength.amax(dim=1, keepdim=True).clamp_min(1e-6)

        boundary_features, boundary_probs = self._signal_cosine_boundary(
            hidden_states,
            signals,
            signal_norm,
            center_mask,
        )
        boundary_probs = _sanitize_tensor(
            boundary_probs,
            nan=0.5,
            posinf=1.0,
            neginf=0.0,
            clamp=(0.0, 1.0),
        )
        mixed_boundary = (
            (1.0 - self.signal_mix_ratio) * boundary_probs
            + self.signal_mix_ratio * signal_norm
        ).clamp(0.0, 1.0)
        mixed_boundary = self.boundary_residual_floor + (1.0 - self.boundary_residual_floor) * mixed_boundary
        mixed_boundary = mixed_boundary.clamp(0.0, 1.0)

        pool_weights = 1.0 + mixed_boundary
        span_embeddings, span_metadata = weighted_pool_multiscale(
            hidden_states,
            weights=pool_weights,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        span_scores = avg_over_windows(
            mixed_boundary + 0.5 * signal_norm,
            self.span_sizes,
            self.stride_ratio,
        )
        span_importance = self.span_importance_floor + (1.0 - self.span_importance_floor) * torch.sigmoid(span_scores)

        seg_input = boundary_features if boundary_features.size(-1) == self.d_model else hidden_states
        if self.segmentation_detach:
            seg_input = seg_input.detach()
        segmentation_logits = self.segmentation_head(seg_input).squeeze(-1)
        segmentation_target = self._build_segmentation_target(signal_norm, peak_mask)
        high_signal = (signal_norm >= torch.quantile(signal_norm.detach(), self.aux_mask_quantile)).float()
        segmentation_target = torch.maximum(segmentation_target * high_signal, 0.15 * center_mask)

        extra: Dict[str, Any] = {
            "boundary_probs": mixed_boundary,
            "raw_boundary_probs": boundary_probs,
            "signal_strength_norm": signal_norm,
        }
        return TokenizerOutput(
            span_embeddings=span_embeddings,
            span_metadata=span_metadata,
            span_importance=span_importance,
            boundary_probs=mixed_boundary,
            segmentation_logits=segmentation_logits,
            segmentation_target=segmentation_target,
            signal_recon_pred=None,
            signal_recon_target=None,
            merge_recon_pred=None,
            merge_recon_target=None,
            distal_keep_mask=None,
            extra=extra,
        )


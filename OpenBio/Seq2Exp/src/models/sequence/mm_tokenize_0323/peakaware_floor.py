from __future__ import annotations

from typing import Optional

import torch

from src.models.sequence.GenomicMultimodalFamilyBase import (
    avg_over_windows,
    signal_strength_map,
    weighted_pool_multiscale,
)
from src.models.sequence.mm_tokenize_0323.family import (
    PeakAwareAdaptiveMaskSegmentationModel,
    TokenizerOutput,
    _sanitize_tensor,
)


class PeakAwareResidualFloorMaskSegmentationModel(PeakAwareAdaptiveMaskSegmentationModel):
    """
    Minimal anti-collapse PeakAware variant.

    Keep the original PeakAware path, but add a floor to the adaptive boundary
    weights and span importance so peak-aware gating cannot fully erase signal.
    """

    variant_name = "peak_aware_residual_floor_mask_segmentation"

    def __init__(
        self,
        boundary_residual_floor: float = 0.15,
        span_importance_floor: float = 0.10,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.boundary_residual_floor = float(boundary_residual_floor)
        self.span_importance_floor = float(span_importance_floor)

    def _tokenize(
        self,
        seqs: torch.Tensor,
        hidden_states: torch.Tensor,
        signals: torch.Tensor,
        bio_mask: Optional[torch.Tensor],
        peak_mask: Optional[torch.Tensor],
        mask_regions: Optional[torch.Tensor],
    ) -> TokenizerOutput:
        tokenized = super()._tokenize(
            seqs=seqs,
            hidden_states=hidden_states,
            signals=signals,
            bio_mask=bio_mask,
            peak_mask=peak_mask,
            mask_regions=mask_regions,
        )

        if tokenized.boundary_probs is None:
            return tokenized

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

        raw_boundary = tokenized.boundary_probs
        boundary_probs = self.boundary_residual_floor + (
            1.0 - self.boundary_residual_floor
        ) * raw_boundary
        boundary_probs = boundary_probs.clamp(0.0, 1.0)

        span_embeddings, span_metadata = weighted_pool_multiscale(
            hidden_states,
            weights=1.0 + boundary_probs,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        span_scores = avg_over_windows(
            boundary_probs + 0.5 * signal_strength,
            self.span_sizes,
            self.stride_ratio,
        )
        span_importance = self.span_importance_floor + (
            1.0 - self.span_importance_floor
        ) * torch.sigmoid(span_scores)

        tokenized.span_embeddings = span_embeddings
        tokenized.span_metadata = span_metadata
        tokenized.span_importance = span_importance
        tokenized.boundary_probs = boundary_probs
        tokenized.extra["raw_boundary_probs"] = raw_boundary
        tokenized.extra["boundary_probs"] = boundary_probs
        return tokenized

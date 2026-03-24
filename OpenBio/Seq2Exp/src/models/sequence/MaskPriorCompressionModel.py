from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.sequence.GenomicMultimodalFamilyBase import (  # noqa: E402
    GenomicMultimodalPrototypeBase,
    run_demo_for_model,
    weighted_pool_multiscale,
)


class MaskPriorCompressionModel(GenomicMultimodalPrototypeBase):
    """把 bio/peak/mask region 软先验显式注入压缩权重。"""

    def __init__(self, compression_scales=(16, 32), **kwargs) -> None:
        super().__init__(**kwargs)
        self.compression_scales = tuple(int(v) for v in compression_scales)
        self.content_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        content_scores = torch.sigmoid(self.content_head(hidden_states)).squeeze(-1)

        prior = torch.zeros_like(content_scores)
        if bio_mask is not None:
            if bio_mask.dim() == 3:
                bio_mask = bio_mask.sum(dim=-1)
            prior = prior + 0.5 * bio_mask.to(prior.dtype)
        if peak_mask is not None:
            if peak_mask.dim() == 3:
                peak_mask = peak_mask.sum(dim=-1)
            prior = prior + 1.0 * peak_mask.to(prior.dtype)
        if mask_regions is not None:
            if mask_regions.dim() == 3:
                mask_regions = mask_regions.sum(dim=-1)
            prior = prior + 0.25 * mask_regions.to(prior.dtype)

        compression_scores = 1.0 + content_scores + prior
        compressed_tokens, compression_metadata = weighted_pool_multiscale(
            hidden_states,
            weights=compression_scores,
            span_sizes=self.compression_scales,
            stride_ratio=self.stride_ratio,
        )
        latent_tokens, _ = self.default_aggregator(compressed_tokens)
        aux = {
            "content_scores": content_scores,
            "prior_scores": prior,
            "compression_scores": compression_scores,
            "compressed_tokens": compressed_tokens,
            "compression_metadata": compression_metadata,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(MaskPriorCompressionModel, "MaskPriorCompressionModel")


if __name__ == "__main__":
    demo()

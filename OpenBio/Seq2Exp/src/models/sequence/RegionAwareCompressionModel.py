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


class RegionAwareCompressionModel(GenomicMultimodalPrototypeBase):
    """先用软压缩分数汇聚长序列，再进入 latent aggregation。"""

    def __init__(self, compression_scales=(16, 32), **kwargs) -> None:
        super().__init__(**kwargs)
        self.compression_scales = tuple(int(v) for v in compression_scales)
        self.compression_head = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, 1),
        )

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        compression_scores = 1.0 + torch.sigmoid(self.compression_head(hidden_states)).squeeze(-1)
        compressed_tokens, compression_metadata = weighted_pool_multiscale(
            hidden_states,
            weights=compression_scores,
            span_sizes=self.compression_scales,
            stride_ratio=self.stride_ratio,
        )
        latent_tokens, _ = self.default_aggregator(compressed_tokens)
        aux = {
            "compression_scores": compression_scores,
            "compressed_tokens": compressed_tokens,
            "compression_metadata": compression_metadata,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(RegionAwareCompressionModel, "RegionAwareCompressionModel")


if __name__ == "__main__":
    demo()

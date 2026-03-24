from __future__ import annotations

from pathlib import Path
import sys

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.sequence.GenomicMultimodalFamilyBase import (  # noqa: E402
    GenomicMultimodalPrototypeBase,
    run_demo_for_model,
    signal_strength_map,
    weighted_pool_multiscale,
)


class PeakWeightedSpanModel(GenomicMultimodalPrototypeBase):
    """用 epi 峰值强度作为 span pooling 的软权重。"""

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        weights = 1.0 + signal_strength_map(
            signals=signals,
            peak_mask=peak_mask,
            bio_mask=bio_mask,
            mask_regions=mask_regions,
        )
        span_embeddings, span_metadata = weighted_pool_multiscale(
            hidden_states,
            weights=weights,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        latent_tokens, _ = self.default_aggregator(span_embeddings)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "peak_weights": weights,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(PeakWeightedSpanModel, "PeakWeightedSpanModel")


if __name__ == "__main__":
    demo()

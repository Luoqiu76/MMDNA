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
    mean_pool_multiscale,
    run_demo_for_model,
)


class AdaptiveDepthRouterModel(GenomicMultimodalPrototypeBase):
    """不同 span 走不同深度路径，而不是一视同仁地过同样层数。"""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.route_head = nn.Linear(self.d_model, 2)
        self.shallow_block = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model),
            nn.GELU(),
        )
        self.deep_block = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model * 2),
            nn.GELU(),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_states,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        route_scores = torch.softmax(self.route_head(span_embeddings), dim=-1)
        shallow_tokens = span_embeddings + self.shallow_block(span_embeddings)
        deep_tokens = span_embeddings + self.deep_block(span_embeddings)
        routed_tokens = (
            route_scores[..., 0:1] * shallow_tokens
            + route_scores[..., 1:2] * deep_tokens
        )
        latent_tokens, _ = self.default_aggregator(routed_tokens)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "routing_scores": route_scores,
            "routed_span_embeddings": routed_tokens,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(AdaptiveDepthRouterModel, "AdaptiveDepthRouterModel")


if __name__ == "__main__":
    demo()

from __future__ import annotations

from pathlib import Path
import sys

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.sequence.GenomicMultimodalFamilyBase import (  # noqa: E402
    GenomicMultimodalPrototypeBase,
    center_interval,
    mean_pool_multiscale,
    run_demo_for_model,
    select_spans,
    span_overlap_ratio,
    span_scale_mask,
)
from src.models.sequence.GenomicSpanTokenizer import LatentTokenAggregator  # noqa: E402


class PromoterDistalBudgetedModel(GenomicMultimodalPrototypeBase):
    """把 token 预算拆成 promoter 分支和 distal 分支。"""

    def __init__(
        self,
        center_keep_len=2000,
        promoter_latent_tokens=16,
        distal_latent_tokens=16,
        promoter_span_sizes=(4, 8, 16),
        distal_span_sizes=(16, 32, 64),
        cross_attention_layers=1,
        self_attention_layers=1,
        **kwargs,
    ) -> None:
        kwargs.pop("num_latent_tokens", None)
        total_latent_tokens = int(promoter_latent_tokens) + int(distal_latent_tokens)
        super().__init__(
            num_latent_tokens=total_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            **kwargs,
        )
        self.center_keep_len = int(center_keep_len)
        self.promoter_latent_tokens = int(promoter_latent_tokens)
        self.distal_latent_tokens = int(distal_latent_tokens)
        self.promoter_span_sizes = tuple(int(v) for v in promoter_span_sizes)
        self.distal_span_sizes = tuple(int(v) for v in distal_span_sizes)
        self.promoter_aggregator = LatentTokenAggregator(
            d_model=self.d_model,
            num_latent_tokens=self.promoter_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=self.num_attention_heads,
            dropout=self.dropout,
        )
        self.distal_aggregator = LatentTokenAggregator(
            d_model=self.d_model,
            num_latent_tokens=self.distal_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=self.num_attention_heads,
            dropout=self.dropout,
        )

    def _aggregate_or_zero(self, aggregator, embeddings, batch_size, device, dtype, num_tokens):
        if embeddings.size(1) == 0:
            return torch.zeros(batch_size, num_tokens, self.d_model, device=device, dtype=dtype)
        tokens, _ = aggregator(embeddings)
        return tokens

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_states,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        center_start, center_end = center_interval(hidden_states.size(1), self.center_keep_len)
        overlap_ratio = span_overlap_ratio(span_metadata, center_start, center_end)
        center_mask = overlap_ratio > 0.0

        promoter_mask = center_mask & span_scale_mask(span_metadata, self.span_sizes, self.promoter_span_sizes)
        distal_mask = (~center_mask) & span_scale_mask(span_metadata, self.span_sizes, self.distal_span_sizes)

        promoter_embeddings, promoter_metadata = select_spans(span_embeddings, span_metadata, promoter_mask)
        distal_embeddings, distal_metadata = select_spans(span_embeddings, span_metadata, distal_mask)

        promoter_tokens = self._aggregate_or_zero(
            self.promoter_aggregator,
            promoter_embeddings,
            hidden_states.size(0),
            hidden_states.device,
            hidden_states.dtype,
            self.promoter_latent_tokens,
        )
        distal_tokens = self._aggregate_or_zero(
            self.distal_aggregator,
            distal_embeddings,
            hidden_states.size(0),
            hidden_states.device,
            hidden_states.dtype,
            self.distal_latent_tokens,
        )
        tokens = torch.cat([promoter_tokens, distal_tokens], dim=1)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "promoter_metadata": promoter_metadata,
            "distal_metadata": distal_metadata,
            "center_overlap_ratio": overlap_ratio,
        }
        return tokens, aux


def demo() -> None:
    run_demo_for_model(PromoterDistalBudgetedModel, "PromoterDistalBudgetedModel")


if __name__ == "__main__":
    demo()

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
    avg_over_windows,
    mean_pool_multiscale,
    run_demo_for_model,
    signal_strength_map,
)
from src.models.sequence.GenomicSpanTokenizer import CrossAttentionBlock  # noqa: E402


class RoleSplitLatentModel(GenomicMultimodalPrototypeBase):
    """把 latent token 按 promoter / peak / context 分角色建模。"""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        promoter_tokens = max(1, self.num_latent_tokens // 4)
        peak_tokens = max(1, self.num_latent_tokens // 4)
        context_tokens = max(1, self.num_latent_tokens - promoter_tokens - peak_tokens)

        self.promoter_latents = nn.Parameter(torch.randn(promoter_tokens, self.d_model) * (self.d_model ** -0.5))
        self.peak_latents = nn.Parameter(torch.randn(peak_tokens, self.d_model) * (self.d_model ** -0.5))
        self.context_latents = nn.Parameter(torch.randn(context_tokens, self.d_model) * (self.d_model ** -0.5))

        self.promoter_block = CrossAttentionBlock(self.d_model, num_heads=self.num_attention_heads, dropout=self.dropout)
        self.peak_block = CrossAttentionBlock(self.d_model, num_heads=self.num_attention_heads, dropout=self.dropout)
        self.context_block = CrossAttentionBlock(self.d_model, num_heads=self.num_attention_heads, dropout=self.dropout)
        self.output_norm = nn.LayerNorm(self.d_model)

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_states,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        window_peak = avg_over_windows(
            signal_strength_map(signals, peak_mask=peak_mask, bio_mask=bio_mask, mask_regions=mask_regions),
            self.span_sizes,
            self.stride_ratio,
        )
        starts = span_metadata["starts"].to(span_embeddings.dtype)
        ends = span_metadata["ends"].to(span_embeddings.dtype)
        centers = (starts + ends) * 0.5
        promoter_center = float(hidden_states.size(1)) * 0.5
        promoter_weight = torch.exp(-((centers - promoter_center) ** 2) / (0.15 * hidden_states.size(1) ** 2))
        promoter_context = span_embeddings * (1.0 + promoter_weight.view(1, -1, 1))
        peak_context = span_embeddings * (1.0 + window_peak.unsqueeze(-1))
        context_context = span_embeddings

        batch_size = hidden_states.size(0)
        promoter_latents = self.promoter_latents.unsqueeze(0).expand(batch_size, -1, -1)
        peak_latents = self.peak_latents.unsqueeze(0).expand(batch_size, -1, -1)
        context_latents = self.context_latents.unsqueeze(0).expand(batch_size, -1, -1)

        promoter_tokens, _ = self.promoter_block(promoter_latents, promoter_context, return_attention=False)
        peak_tokens, _ = self.peak_block(peak_latents, peak_context, return_attention=False)
        context_tokens, _ = self.context_block(context_latents, context_context, return_attention=False)
        tokens = self.output_norm(torch.cat([promoter_tokens, peak_tokens, context_tokens], dim=1))
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "promoter_role_weight": promoter_weight,
            "peak_role_weight": window_peak,
        }
        return tokens, aux


def demo() -> None:
    run_demo_for_model(RoleSplitLatentModel, "RoleSplitLatentModel")


if __name__ == "__main__":
    demo()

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
    split_by_scale,
)
from src.models.sequence.GenomicSpanTokenizer import LatentTokenAggregator  # noqa: E402


class ScaleMixtureAggregatorModel(GenomicMultimodalPrototypeBase):
    """先按尺度分别聚合，再学习融合各尺度 token。"""

    def __init__(
        self,
        cross_attention_layers=1,
        self_attention_layers=1,
        scale_gate_input_dim=None,
        **kwargs,
    ) -> None:
        super().__init__(
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            **kwargs,
        )
        gate_input_dim = int(scale_gate_input_dim or self.d_model)
        self.scale_aggregators = nn.ModuleList(
            [
                LatentTokenAggregator(
                    d_model=self.d_model,
                    num_latent_tokens=self.num_latent_tokens,
                    cross_attention_layers=cross_attention_layers,
                    self_attention_layers=self_attention_layers,
                    num_heads=self.num_attention_heads,
                    dropout=self.dropout,
                )
                for _ in self.span_sizes
            ]
        )
        self.scale_gate = nn.Sequential(
            nn.LayerNorm(gate_input_dim),
            nn.Linear(gate_input_dim, len(self.span_sizes)),
        )

    def _aggregate_scale_chunks(self, per_scale_embeddings):
        per_scale_tokens = []
        scale_summaries = []
        valid_mask = []
        batch_size = per_scale_embeddings[0].size(0)
        device = per_scale_embeddings[0].device
        dtype = per_scale_embeddings[0].dtype

        for scale_embeddings, aggregator in zip(per_scale_embeddings, self.scale_aggregators):
            if scale_embeddings.size(1) == 0:
                tokens = torch.zeros(
                    batch_size,
                    self.num_latent_tokens,
                    self.d_model,
                    device=device,
                    dtype=dtype,
                )
                summary = torch.zeros(batch_size, self.d_model, device=device, dtype=dtype)
                valid = torch.zeros(batch_size, dtype=torch.bool, device=device)
            else:
                tokens, _ = aggregator(scale_embeddings)
                summary = tokens.mean(dim=1)
                valid = torch.ones(batch_size, dtype=torch.bool, device=device)
            per_scale_tokens.append(tokens)
            scale_summaries.append(summary)
            valid_mask.append(valid)

        return per_scale_tokens, torch.stack(scale_summaries, dim=1), torch.stack(valid_mask, dim=1)

    def _mix_scale_tokens(self, per_scale_tokens, scale_summaries, valid_mask, gate_input=None):
        if gate_input is None:
            gate_input = scale_summaries.mean(dim=1)
        logits = self.scale_gate(gate_input)
        logits = logits.masked_fill(~valid_mask, -1e4)
        scale_weights = torch.softmax(logits, dim=-1)
        mixed_tokens = sum(
            scale_weights[:, i].view(-1, 1, 1) * per_scale_tokens[i]
            for i in range(len(per_scale_tokens))
        )
        return mixed_tokens, scale_weights

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_states,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        per_scale_embeddings = split_by_scale(span_embeddings, span_metadata["counts_per_scale"])

        per_scale_tokens, scale_summaries, valid_mask = self._aggregate_scale_chunks(per_scale_embeddings)
        mixed_tokens, scale_weights = self._mix_scale_tokens(per_scale_tokens, scale_summaries, valid_mask)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "scale_weights": scale_weights,
        }
        return mixed_tokens, aux


def demo() -> None:
    run_demo_for_model(ScaleMixtureAggregatorModel, "ScaleMixtureAggregatorModel")


if __name__ == "__main__":
    demo()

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
    center_interval,
    mean_pool_multiscale,
    run_demo_for_model,
    select_spans,
    span_overlap_ratio,
    span_scale_mask,
    split_by_scale,
)
from src.models.sequence.GenomicSpanTokenizer import LatentTokenAggregator  # noqa: E402


class CenterProtectedScaleMixtureModel(GenomicMultimodalPrototypeBase):
    """显式保留中心 2kb 的细尺度 spans，再让 distal 区域走 scale mixture。"""

    def __init__(
        self,
        center_keep_len=2000,
        center_latent_tokens=16,
        distal_latent_tokens=16,
        center_span_sizes=(4, 8, 16, 32),
        cross_attention_layers=1,
        self_attention_layers=1,
        **kwargs,
    ) -> None:
        kwargs.pop("num_latent_tokens", None)
        total_latent_tokens = int(center_latent_tokens) + int(distal_latent_tokens)
        super().__init__(
            num_latent_tokens=total_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            **kwargs,
        )
        self.center_keep_len = int(center_keep_len)
        self.center_latent_tokens = int(center_latent_tokens)
        self.distal_latent_tokens = int(distal_latent_tokens)
        self.center_span_sizes = tuple(int(v) for v in center_span_sizes)
        self.center_aggregator = LatentTokenAggregator(
            d_model=self.d_model,
            num_latent_tokens=self.center_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=self.num_attention_heads,
            dropout=self.dropout,
        )
        self.scale_aggregators = nn.ModuleList(
            [
                LatentTokenAggregator(
                    d_model=self.d_model,
                    num_latent_tokens=self.distal_latent_tokens,
                    cross_attention_layers=cross_attention_layers,
                    self_attention_layers=self_attention_layers,
                    num_heads=self.num_attention_heads,
                    dropout=self.dropout,
                )
                for _ in self.span_sizes
            ]
        )
        self.scale_gate = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, len(self.span_sizes)),
        )

    def _aggregate_distal_scales(self, per_scale_embeddings):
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
                    self.distal_latent_tokens,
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

        scale_summaries = torch.stack(scale_summaries, dim=1)
        valid_mask = torch.stack(valid_mask, dim=1)
        logits = self.scale_gate(scale_summaries.mean(dim=1)).masked_fill(~valid_mask, -1e4)
        scale_weights = torch.softmax(logits, dim=-1)
        distal_tokens = sum(
            scale_weights[:, idx].view(-1, 1, 1) * per_scale_tokens[idx]
            for idx in range(len(per_scale_tokens))
        )
        return distal_tokens, scale_weights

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
        center_scale_mask = span_scale_mask(span_metadata, self.span_sizes, self.center_span_sizes)
        center_mask = (overlap_ratio > 0.0) & center_scale_mask
        if not bool(center_mask.any()):
            center_mask = overlap_ratio > 0.0
        distal_mask = ~center_mask

        center_embeddings, center_metadata = select_spans(span_embeddings, span_metadata, center_mask)
        center_tokens, _ = self.center_aggregator(center_embeddings)

        if bool(distal_mask.any()):
            distal_embeddings, distal_metadata = select_spans(span_embeddings, span_metadata, distal_mask)
            per_scale_embeddings = split_by_scale(distal_embeddings, distal_metadata["counts_per_scale"])
            distal_tokens, scale_weights = self._aggregate_distal_scales(per_scale_embeddings)
        else:
            distal_tokens = torch.zeros(
                hidden_states.size(0),
                self.distal_latent_tokens,
                self.d_model,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )
            scale_weights = torch.zeros(
                hidden_states.size(0),
                len(self.span_sizes),
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            )

        tokens = torch.cat([center_tokens, distal_tokens], dim=1)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "center_metadata": center_metadata,
            "center_overlap_ratio": overlap_ratio,
            "center_span_mask": center_mask,
            "distal_span_mask": distal_mask,
            "scale_weights": scale_weights,
        }
        return tokens, aux


def demo() -> None:
    run_demo_for_model(CenterProtectedScaleMixtureModel, "CenterProtectedScaleMixtureModel")


if __name__ == "__main__":
    demo()

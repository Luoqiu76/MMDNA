from __future__ import annotations

from pathlib import Path
import sys

import torch
import torch.nn as nn

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.sequence.GenomicMultimodalFamilyBase import (  # noqa: E402
    avg_over_windows,
    mean_pool_multiscale,
    run_demo_for_model,
    signal_strength_map,
    split_by_scale,
    split_vector_by_scale,
)
from src.models.sequence.ScaleMixtureAggregatorModel import ScaleMixtureAggregatorModel  # noqa: E402


class SignalConditionedScaleMixtureModel(ScaleMixtureAggregatorModel):
    """让尺度 gate 同时看 token 内容和样本级 signal summary。"""

    def __init__(self, scale_gate_hidden_dim=128, **kwargs) -> None:
        super().__init__(**kwargs)
        hidden_dim = int(scale_gate_hidden_dim)
        self.scale_gate = nn.Sequential(
            nn.LayerNorm(self.d_model + 1),
            nn.Linear(self.d_model + 1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_states,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        per_scale_embeddings = split_by_scale(span_embeddings, span_metadata["counts_per_scale"])
        per_scale_tokens, scale_summaries, valid_mask = self._aggregate_scale_chunks(per_scale_embeddings)

        signal_scores = signal_strength_map(
            signals=signals,
            peak_mask=peak_mask,
            bio_mask=bio_mask,
            mask_regions=mask_regions,
        )
        span_signal_scores = avg_over_windows(signal_scores, self.span_sizes, self.stride_ratio)
        per_scale_signal_scores = split_vector_by_scale(span_signal_scores, span_metadata["counts_per_scale"])
        signal_summaries = []
        for chunk in per_scale_signal_scores:
            if chunk.size(1) == 0:
                signal_summaries.append(torch.zeros(chunk.size(0), 1, device=chunk.device, dtype=chunk.dtype))
            else:
                signal_summaries.append(chunk.mean(dim=1, keepdim=True))
        signal_summaries = torch.stack(signal_summaries, dim=1)

        gate_features = torch.cat([scale_summaries, signal_summaries], dim=-1)
        logits = self.scale_gate(gate_features).squeeze(-1).masked_fill(~valid_mask, -1e4)
        scale_weights = torch.softmax(logits, dim=-1)
        mixed_tokens = sum(
            scale_weights[:, idx].view(-1, 1, 1) * per_scale_tokens[idx]
            for idx in range(len(per_scale_tokens))
        )
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "scale_signal_summary": signal_summaries.squeeze(-1),
            "scale_weights": scale_weights,
        }
        return mixed_tokens, aux


def demo() -> None:
    run_demo_for_model(SignalConditionedScaleMixtureModel, "SignalConditionedScaleMixtureModel")


if __name__ == "__main__":
    demo()

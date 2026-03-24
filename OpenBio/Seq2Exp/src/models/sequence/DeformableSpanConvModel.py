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


class DeformableSpanConvModel(GenomicMultimodalPrototypeBase):
    """
    用内容驱动的 shift mixing 近似可形变 receptive field。

    不学习离散边界，只在局部偏移上做软组合。
    """

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.shift_gate = nn.Linear(self.d_model, 3)
        self.mix_proj = nn.Linear(self.d_model, self.d_model)
        self.refine = nn.Conv1d(self.d_model, self.d_model, kernel_size=3, padding=1, groups=self.d_model)

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        shifted_states = [
            torch.roll(hidden_states, shifts=-1, dims=1),
            hidden_states,
            torch.roll(hidden_states, shifts=1, dims=1),
        ]
        shift_scores = torch.softmax(self.shift_gate(hidden_states), dim=-1)
        mixed_hidden = sum(shift_scores[..., i:i + 1] * shifted_states[i] for i in range(3))
        mixed_hidden = self.mix_proj(mixed_hidden)
        mixed_hidden = self.refine(mixed_hidden.transpose(1, 2)).transpose(1, 2)

        span_embeddings, span_metadata = mean_pool_multiscale(
            mixed_hidden,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        latent_tokens, _ = self.default_aggregator(span_embeddings)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "shift_scores": shift_scores,
            "deformed_hidden_states": mixed_hidden,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(DeformableSpanConvModel, "DeformableSpanConvModel")


if __name__ == "__main__":
    demo()

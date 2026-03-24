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


class GatedMultiKernelSpanModel(GenomicMultimodalPrototypeBase):
    """用多核 gated conv 替代生硬 mean pooling 前的特征提取。"""

    def __init__(self, kernel_sizes=(3, 5, 9), **kwargs) -> None:
        super().__init__(**kwargs)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes)
        self.kernel_convs = nn.ModuleList(
            [
                nn.Conv1d(
                    self.d_model,
                    self.d_model,
                    kernel_size=k,
                    padding=k // 2,
                    groups=self.d_model,
                )
                for k in self.kernel_sizes
            ]
        )
        self.output_proj = nn.ModuleList([nn.Linear(self.d_model, self.d_model) for _ in self.kernel_sizes])
        self.kernel_gate = nn.Linear(self.d_model, len(self.kernel_sizes))

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions
        hidden_states = hidden_bundle["hidden_states"]
        hidden_cf = hidden_states.transpose(1, 2)
        conv_outputs = []
        for conv, proj in zip(self.kernel_convs, self.output_proj):
            conv_hidden = conv(hidden_cf).transpose(1, 2)
            conv_outputs.append(proj(conv_hidden))

        gate = torch.softmax(self.kernel_gate(hidden_states), dim=-1)
        mixed_hidden = sum(gate[..., i:i + 1] * conv_outputs[i] for i in range(len(conv_outputs)))
        span_embeddings, span_metadata = mean_pool_multiscale(
            mixed_hidden,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        latent_tokens, _ = self.default_aggregator(span_embeddings)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "kernel_gate_mean": gate.mean(dim=1),
            "mixed_hidden_states": mixed_hidden,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(GatedMultiKernelSpanModel, "GatedMultiKernelSpanModel")


if __name__ == "__main__":
    demo()

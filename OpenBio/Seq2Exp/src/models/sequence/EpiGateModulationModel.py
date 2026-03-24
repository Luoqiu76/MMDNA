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


class EpiGateModulationModel(GenomicMultimodalPrototypeBase):
    """先由 epi 生成逐 bp gate，再调制序列 hidden states。"""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.gate_mlp = nn.Sequential(
            nn.Linear(self.epi_in_dim, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, bio_mask, peak_mask, mask_regions, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        gate = torch.sigmoid(self.gate_mlp(signals))
        modulated_hidden = hidden_states * gate
        span_embeddings, span_metadata = mean_pool_multiscale(
            modulated_hidden,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        latent_tokens, _ = self.default_aggregator(span_embeddings)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "epi_gate": gate,
            "modulated_hidden_states": modulated_hidden,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(EpiGateModulationModel, "EpiGateModulationModel")


if __name__ == "__main__":
    demo()

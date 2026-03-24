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
    empty_feature,
    mean_pool_multiscale,
    run_demo_for_model,
)
from src.models.sequence.GenomicSpanTokenizer import GenomicBackbone, _resolve_caduceus_from_model_cfg  # noqa: E402


class DualStreamLateFuseModel(GenomicMultimodalPrototypeBase):
    """DNA / epi 分开编码、分开 tokenization，最后才做融合。"""

    def __init__(self, pre_token_backbone=None, backbone_layers=4, dropout=0.1, **kwargs) -> None:
        super().__init__(
            pre_token_backbone=pre_token_backbone,
            backbone_layers=backbone_layers,
            dropout=dropout,
            create_default_backbone=False,
            **kwargs,
        )
        _, resolved_layers, resolved_d_model = _resolve_caduceus_from_model_cfg(
            pre_token_backbone,
            default_layers=backbone_layers,
            default_d_model=self.d_model,
        )
        self.seq_backbone = GenomicBackbone(
            seq_in_dim=self.seq_in_dim,
            epi_in_dim=0,
            d_model=resolved_d_model,
            n_layers=resolved_layers,
            dropout=dropout,
        )
        self.epi_backbone = GenomicBackbone(
            seq_in_dim=0,
            epi_in_dim=self.epi_in_dim,
            d_model=resolved_d_model,
            n_layers=resolved_layers,
            dropout=dropout,
        )
        self.fuse = nn.Sequential(
            nn.LayerNorm(self.d_model * 2),
            nn.Linear(self.d_model * 2, self.d_model),
            nn.GELU(),
            nn.Linear(self.d_model, self.d_model),
        )

    def compute_hidden_states(self, seqs, signals):
        batch_size, sequence_length, _ = seqs.shape
        seq_hidden = self.seq_backbone(
            seqs,
            empty_feature(batch_size, sequence_length, seqs.device, seqs.dtype),
        )
        epi_hidden = self.epi_backbone(
            empty_feature(batch_size, sequence_length, signals.device, signals.dtype),
            signals,
        )
        return {"seq_hidden_states": seq_hidden, "epi_hidden_states": epi_hidden}

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions, return_dict
        seq_spans, span_metadata = mean_pool_multiscale(
            hidden_bundle["seq_hidden_states"],
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        epi_spans, _ = mean_pool_multiscale(
            hidden_bundle["epi_hidden_states"],
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        fused_spans = self.fuse(torch.cat([seq_spans, epi_spans], dim=-1))
        latent_tokens, _ = self.default_aggregator(fused_spans)
        aux = {
            "span_metadata": span_metadata,
            "seq_span_embeddings": seq_spans,
            "epi_span_embeddings": epi_spans,
            "span_embeddings": fused_spans,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(DualStreamLateFuseModel, "DualStreamLateFuseModel")


if __name__ == "__main__":
    demo()

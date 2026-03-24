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


class ConflictAwareFuseModel(GenomicMultimodalPrototypeBase):
    """双分支残差更新后再 gated fuse，减少序列/信号梯度冲突。"""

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
        self.fuse_gate = nn.Linear(self.d_model * 2, self.d_model)
        self.fuse_proj = nn.Linear(self.d_model * 2, self.d_model)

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
        fused_input = torch.cat([seq_hidden, epi_hidden], dim=-1)
        gate = torch.sigmoid(self.fuse_gate(fused_input))
        fused_hidden = seq_hidden + gate * (self.fuse_proj(fused_input) - seq_hidden)
        return {
            "seq_hidden_states": seq_hidden,
            "epi_hidden_states": epi_hidden,
            "hidden_states": fused_hidden,
            "fusion_gate": gate,
        }

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions, return_dict
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_bundle["hidden_states"],
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        latent_tokens, _ = self.default_aggregator(span_embeddings)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "fusion_gate": hidden_bundle["fusion_gate"],
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(ConflictAwareFuseModel, "ConflictAwareFuseModel")


if __name__ == "__main__":
    demo()

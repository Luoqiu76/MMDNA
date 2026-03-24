from __future__ import annotations

from pathlib import Path
import sys

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.sequence.GenomicMultimodalFamilyBase import (  # noqa: E402
    GenomicMultimodalPrototypeBase,
    avg_over_windows,
    mean_pool_multiscale,
    run_demo_for_model,
    signal_strength_map,
    split_by_scale,
)


class PeakDensityAdaptiveScaleModel(GenomicMultimodalPrototypeBase):
    """峰值密集区偏细尺度，非峰区偏粗尺度。"""

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_states,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        density = signal_strength_map(
            signals=signals,
            peak_mask=peak_mask,
            bio_mask=bio_mask,
            mask_regions=mask_regions,
        )
        window_density = avg_over_windows(density, self.span_sizes, self.stride_ratio)
        density_norm = window_density / window_density.amax(dim=1, keepdim=True).clamp_min(1e-6)

        per_scale_tokens = split_by_scale(span_embeddings, span_metadata["counts_per_scale"])
        per_scale_density = split_by_scale(density_norm.unsqueeze(-1), span_metadata["counts_per_scale"])
        weighted_scales = []
        total_scales = len(per_scale_tokens)

        for idx, (token_chunk, density_chunk) in enumerate(zip(per_scale_tokens, per_scale_density)):
            if idx < total_scales // 2:
                scale_weight = 1.0 + density_chunk
            else:
                scale_weight = 1.0 + (1.0 - density_chunk)
            weighted_scales.append(token_chunk * scale_weight)

        scale_aware_spans = torch.cat(weighted_scales, dim=1)
        latent_tokens, _ = self.default_aggregator(scale_aware_spans)
        aux = {
            "span_embeddings": span_embeddings,
            "scale_aware_span_embeddings": scale_aware_spans,
            "span_metadata": span_metadata,
            "density_scores": density_norm,
        }
        return latent_tokens, aux


def demo() -> None:
    run_demo_for_model(PeakDensityAdaptiveScaleModel, "PeakDensityAdaptiveScaleModel")


if __name__ == "__main__":
    demo()

from __future__ import annotations

from math import ceil
from pathlib import Path
import sys

import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.models.sequence.GenomicMultimodalFamilyBase import (  # noqa: E402
    avg_over_windows,
    center_interval,
    mean_pool_multiscale,
    run_demo_for_model,
    signal_strength_map,
    span_overlap_ratio,
    split_by_scale,
    split_vector_by_scale,
)
from src.models.sequence.ScaleMixtureAggregatorModel import ScaleMixtureAggregatorModel  # noqa: E402


class DistalSignalPruningModel(ScaleMixtureAggregatorModel):
    """保留中心 spans，并按 signal 只筛选部分 distal 细尺度 spans。"""

    def __init__(
        self,
        center_keep_len=2000,
        distal_keep_ratio=0.25,
        fine_span_sizes=(4, 8, 16),
        coarse_span_sizes=(32, 64),
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.center_keep_len = int(center_keep_len)
        self.distal_keep_ratio = float(distal_keep_ratio)
        self.fine_span_sizes = tuple(int(v) for v in fine_span_sizes)
        self.coarse_span_sizes = tuple(int(v) for v in coarse_span_sizes)

    def _select_scale_indices(self, scores, center_mask, scale_size):
        num_spans = scores.numel()
        keep_mask = center_mask.clone()
        if scale_size in self.coarse_span_sizes:
            keep_mask[:] = True
            return keep_mask
        if scale_size not in self.fine_span_sizes:
            keep_mask[:] = True
            return keep_mask

        non_center = (~center_mask).nonzero(as_tuple=False).flatten()
        if non_center.numel() == 0:
            return keep_mask
        keep_k = max(1, int(ceil(non_center.numel() * self.distal_keep_ratio)))
        top_local = torch.topk(scores[non_center], k=min(keep_k, non_center.numel()), largest=True).indices
        keep_mask[non_center[top_local]] = True
        return keep_mask

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_states,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        strength = signal_strength_map(
            signals=signals,
            peak_mask=peak_mask,
            bio_mask=bio_mask,
            mask_regions=mask_regions,
        )
        span_signal_scores = avg_over_windows(strength, self.span_sizes, self.stride_ratio)
        center_start, center_end = center_interval(hidden_states.size(1), self.center_keep_len)
        overlap_ratio = span_overlap_ratio(span_metadata, center_start, center_end)
        center_mask_all = overlap_ratio > 0.0

        per_scale_embeddings = split_by_scale(span_embeddings, span_metadata["counts_per_scale"])
        per_scale_signal_scores = split_vector_by_scale(span_signal_scores, span_metadata["counts_per_scale"])
        per_scale_overlap = split_vector_by_scale(overlap_ratio.unsqueeze(0).expand(hidden_states.size(0), -1), span_metadata["counts_per_scale"])

        mixed_tokens = []
        scale_weights = []
        kept_ratios = []
        for batch_idx in range(hidden_states.size(0)):
            sample_scale_tokens = []
            sample_scale_summaries = []
            sample_valid_mask = []
            sample_kept_ratios = []
            for scale_size, embeddings_chunk, score_chunk, overlap_chunk, aggregator in zip(
                self.span_sizes,
                per_scale_embeddings,
                per_scale_signal_scores,
                per_scale_overlap,
                self.scale_aggregators,
            ):
                sample_embeddings = embeddings_chunk[batch_idx]
                sample_scores = score_chunk[batch_idx]
                sample_center_mask = overlap_chunk[batch_idx] > 0.0
                keep_mask = self._select_scale_indices(sample_scores, sample_center_mask, int(scale_size))
                sample_kept_ratios.append(float(keep_mask.float().mean().item()))

                if bool(keep_mask.any()):
                    selected_embeddings = sample_embeddings[keep_mask].unsqueeze(0)
                    tokens, _ = aggregator(selected_embeddings)
                    summary = tokens.mean(dim=1)
                    valid = torch.ones(1, dtype=torch.bool, device=sample_embeddings.device)
                else:
                    tokens = torch.zeros(
                        1,
                        self.num_latent_tokens,
                        self.d_model,
                        device=sample_embeddings.device,
                        dtype=sample_embeddings.dtype,
                    )
                    summary = torch.zeros(1, self.d_model, device=sample_embeddings.device, dtype=sample_embeddings.dtype)
                    valid = torch.zeros(1, dtype=torch.bool, device=sample_embeddings.device)
                sample_scale_tokens.append(tokens)
                sample_scale_summaries.append(summary)
                sample_valid_mask.append(valid)

            sample_summaries = torch.stack(sample_scale_summaries, dim=1)
            sample_valid = torch.stack(sample_valid_mask, dim=1)
            sample_mixed_tokens, sample_scale_weights = self._mix_scale_tokens(
                sample_scale_tokens,
                sample_summaries,
                sample_valid,
            )
            mixed_tokens.append(sample_mixed_tokens)
            scale_weights.append(sample_scale_weights)
            kept_ratios.append(sample_kept_ratios)

        tokens = torch.cat(mixed_tokens, dim=0)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "center_span_mask": center_mask_all,
            "scale_weights": torch.cat(scale_weights, dim=0),
            "kept_ratio_per_scale": torch.tensor(
                kept_ratios,
                device=hidden_states.device,
                dtype=hidden_states.dtype,
            ),
        }
        return tokens, aux


def demo() -> None:
    run_demo_for_model(DistalSignalPruningModel, "DistalSignalPruningModel")


if __name__ == "__main__":
    demo()

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ORG_DIR = Path(__file__).resolve().parent
SEQ2EXP_ROOT = ORG_DIR.parents[2]
if str(SEQ2EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(SEQ2EXP_ROOT))

from autoresearch.orgs.exp005 import train as base


def interaction_only_competitive_gated_signal_fusion(
    seq_input_embeds: base.torch.Tensor,
    signal_input_embeds: base.torch.Tensor,
    signal_mix_logit: base.torch.Tensor,
    signal_interaction_mix_logit: base.torch.Tensor,
    signal_gate_layer: base.nn.Linear,
    interaction_norm: base.nn.LayerNorm,
    interaction_scale_logit: base.torch.Tensor,
    interaction_residual_delta_logit: base.torch.Tensor,
) -> base.torch.Tensor:
    del signal_mix_logit, interaction_residual_delta_logit

    global_interaction_mix = base.torch.sigmoid(signal_interaction_mix_logit).view(1, 1, -1)
    global_interaction_mix = global_interaction_mix.to(device=seq_input_embeds.device, dtype=seq_input_embeds.dtype)
    global_interaction_scale = base.torch.sigmoid(interaction_scale_logit).view(1, 1, -1)
    global_interaction_scale = global_interaction_scale.to(
        device=seq_input_embeds.device,
        dtype=seq_input_embeds.dtype,
    )

    gate_inputs = base.torch.cat(
        [
            seq_input_embeds,
            signal_input_embeds,
            seq_input_embeds * signal_input_embeds,
            base.torch.abs(seq_input_embeds - signal_input_embeds),
        ],
        dim=-1,
    )
    token_mix_logits = signal_gate_layer(gate_inputs)
    signal_mix_logits, interaction_mix_logits = base.torch.chunk(token_mix_logits, chunks=2, dim=-1)
    interaction_competition = base.torch.softmax(
        base.torch.stack([signal_mix_logits, interaction_mix_logits], dim=-1),
        dim=-1,
    )[..., 1]
    token_interaction_mix = 0.5 * base.torch.sigmoid(interaction_mix_logits) + 0.5 * interaction_competition
    interaction_mix = global_interaction_mix * token_interaction_mix * global_interaction_scale

    interaction_raw = seq_input_embeds * signal_input_embeds
    interaction_term = interaction_norm(interaction_raw)
    return seq_input_embeds + interaction_term * interaction_mix


base.ORG_NAME = "exp004_interaction_only_probe"
base.ORG_DIR = ORG_DIR
base.CASE_NAME = "interaction_only_competitive_gate_bimamba_20k_bs8_1kstep_fullvaltest_eval24"
base.EXPERIMENT_NOTES = (
    "基于 exp005 中保留的 exp004 最简洁且效果最好的 interaction_base_competitive_gate 变体，"
    "删除 direct signal 融合项，仅保留 seq 主干与 seq*signal interaction 分支；"
    "signal 信息只通过 interaction 进入模型。预算、数据、batch、验证频率均与 exp004 主实验保持对齐。"
)
base.gated_signal_fusion = interaction_only_competitive_gated_signal_fusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="exp004 interaction-only probe")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    row = base.run_experiment(dry_run=args.dry_run)
    print(
        f"[{row['case_name']}] status={row['status']} "
        f"val_mse={base.format_metric(row.get('val_mse'))} "
        f"test_mse={base.format_metric(row.get('test_mse'))} "
        f"test_mae={base.format_metric(row.get('test_mae'))} "
        f"test_pearson={base.format_metric(row.get('test_pearson'))}"
    )
    if not args.dry_run:
        base.append_results(ORG_DIR / "results.tsv", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

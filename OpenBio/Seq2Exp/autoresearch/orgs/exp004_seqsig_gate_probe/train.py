from __future__ import annotations

import argparse
import sys
from pathlib import Path


ORG_DIR = Path(__file__).resolve().parent
SEQ2EXP_ROOT = ORG_DIR.parents[2]
if str(SEQ2EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(SEQ2EXP_ROOT))

from autoresearch.orgs.exp005 import train as base


def seqsig_only_competitive_gated_signal_fusion(
    seq_input_embeds: base.torch.Tensor,
    signal_input_embeds: base.torch.Tensor,
    signal_mix_logit: base.torch.Tensor,
    signal_interaction_mix_logit: base.torch.Tensor,
    signal_gate_layer: base.nn.Linear,
    interaction_norm: base.nn.LayerNorm,
    interaction_scale_logit: base.torch.Tensor,
) -> base.torch.Tensor:
    global_signal_mix = base.torch.sigmoid(signal_mix_logit).view(1, 1, -1)
    global_signal_mix = global_signal_mix.to(device=seq_input_embeds.device, dtype=seq_input_embeds.dtype)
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
        ],
        dim=-1,
    )
    token_mix_logits = signal_gate_layer(gate_inputs)
    signal_mix_logits, interaction_mix_logits = base.torch.chunk(token_mix_logits, chunks=2, dim=-1)
    token_signal_mix = base.torch.sigmoid(signal_mix_logits)
    interaction_competition = base.torch.softmax(
        base.torch.stack([signal_mix_logits, interaction_mix_logits], dim=-1),
        dim=-1,
    )[..., 1]
    token_interaction_mix = 0.5 * base.torch.sigmoid(interaction_mix_logits) + 0.5 * interaction_competition
    signal_mix = global_signal_mix * token_signal_mix
    interaction_mix = global_interaction_mix * token_interaction_mix * global_interaction_scale

    interaction_raw = seq_input_embeds * signal_input_embeds
    interaction_term = interaction_norm(interaction_raw)
    return seq_input_embeds + signal_input_embeds * signal_mix + interaction_term * interaction_mix


_model_mask_init = base.ModelMaskLocal.__init__
_gene_bimamba_init = base.GeneBiMambaMIRNPLocal.__init__


def _patch_gate_layer(module: base.nn.Module, config) -> None:
    if getattr(config, "interact", None) != "concat":
        return
    module.signal_gate_layer = base.nn.Linear(config.d_model * 2, config.d_model * 2)


def model_mask_init_with_seqsig_gate(self, config, **kwargs):
    _model_mask_init(self, config, **kwargs)
    _patch_gate_layer(self, config)


def gene_bimamba_init_with_seqsig_gate(self, config, **kwargs):
    _gene_bimamba_init(self, config, **kwargs)
    _patch_gate_layer(self, config)


base.ModelMaskLocal.__init__ = model_mask_init_with_seqsig_gate
base.GeneBiMambaMIRNPLocal.__init__ = gene_bimamba_init_with_seqsig_gate


base.ORG_NAME = "exp004_seqsig_gate_probe"
base.ORG_DIR = ORG_DIR
base.CASE_NAME = "seqsig_gate_competitive_interaction_bimamba_20k_bs8_1kstep_fullvaltest_eval24"
base.EXPERIMENT_NOTES = (
    "基于 exp005 中保留的 exp004 最简洁 interaction_base_competitive_gate 变体，"
    "仅把 token gate 的输入从 [h_seq, h_sig, h_seq⊙h_sig, |h_seq-h_sig|] 缩减为 [h_seq, h_sig]；"
    "其余 direct signal 分支、interaction 分支与竞争式融合骨架保持不变。预算、数据、batch、验证频率均与 exp004 主实验保持对齐。"
)
base.gated_signal_fusion = seqsig_only_competitive_gated_signal_fusion


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="exp004 seq+sig gate probe")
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

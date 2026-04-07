from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path


ORG_DIR = Path(__file__).resolve().parent
SEQ2EXP_ROOT = ORG_DIR.parents[2]
if str(SEQ2EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(SEQ2EXP_ROOT))

from autoresearch.orgs.exp005 import train as base


class ResidualSignalCalibrator(base.nn.Module):
    """在 signal 投影之后做残差校准，默认严格退化为恒等映射。"""

    def __init__(self, input_layer: base.nn.Linear, d_model: int) -> None:
        super().__init__()
        self.input_layer = input_layer
        self.delta_layer = base.nn.Linear(d_model, d_model)
        self.gate_layer = base.nn.Linear(d_model, d_model)
        base.nn.init.zeros_(self.delta_layer.weight)
        base.nn.init.zeros_(self.delta_layer.bias)
        base.nn.init.zeros_(self.gate_layer.weight)
        base.nn.init.zeros_(self.gate_layer.bias)

    def forward(self, signals: base.torch.Tensor) -> base.torch.Tensor:
        h_sig = self.input_layer(signals)
        delta = self.delta_layer(h_sig)
        gate = base.torch.tanh(self.gate_layer(h_sig))
        return h_sig + gate * delta


def competitive_gated_signal_fusion(
    seq_input_embeds: base.torch.Tensor,
    signal_input_embeds: base.torch.Tensor,
    signal_mix_logit: base.torch.Tensor,
    signal_interaction_mix_logit: base.torch.Tensor,
    signal_gate_layer: base.nn.Linear,
    interaction_norm: base.nn.LayerNorm,
    interaction_scale_logit: base.torch.Tensor,
    interaction_residual_delta_logit: base.torch.Tensor,
) -> base.torch.Tensor:
    del interaction_residual_delta_logit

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
            seq_input_embeds * signal_input_embeds,
            base.torch.abs(seq_input_embeds - signal_input_embeds),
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
    interaction_term = interaction_norm(seq_input_embeds * signal_input_embeds)
    return seq_input_embeds + signal_input_embeds * signal_mix + interaction_term * interaction_mix


class GeneBiMambaMIRNPSignalCalibrated(base.GeneBiMambaMIRNPLocal):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        if config.interact == "concat":
            raw_signal_input_layer = copy.deepcopy(self.signal_input_layer)
            self.signal_input_layer = ResidualSignalCalibrator(raw_signal_input_layer, config.d_model)


def build_local_model_signal_calibrated(model_cfg):
    model_hparams = base.OmegaConf.to_container(model_cfg, resolve=True)
    model_name = model_hparams.pop("_name_")
    if model_name != "BiMambaMIRNP":
        raise NotImplementedError(f"{base.ORG_NAME} 目前只支持本地 baseline 模型 BiMambaMIRNP，收到 {model_name}")
    config = model_hparams.pop("config")
    if isinstance(config, dict) and config.get("_target_") is not None:
        config = base.hydra.utils.instantiate(config)
    return GeneBiMambaMIRNPSignalCalibrated(config, **model_hparams)


base.ORG_NAME = "exp004_signal_calibrated_probe"
base.ORG_DIR = ORG_DIR
base.CASE_NAME = "calibrated_signal_competitive_interaction_gate_bimamba_20k_bs8_1kstep_fullvaltest_eval24"
base.EXPERIMENT_NOTES = (
    "基于 exp005 中保留的 exp004 最简洁有效的 interaction_base_competitive_gate 变体，"
    "将 signal branch 在 projection 之后先经过带 identity prior 的 residual calibrator，"
    "再参与 direct signal offset 与 seq*signal interaction；"
    "也就是 sequence 提供 canonical prior，signal 先从 observed state 校准成 effective state，"
    "再进入融合。校准形式为 h_sig_eff = h_sig + g(h_sig) ⊙ Δ(h_sig)，"
    "其中 gate 与 delta 两层均零初始化，因此默认不校准，只在必要时局部校准。"
    "预算、数据、batch、验证频率均与 exp004 主实验保持对齐。"
)
base.gated_signal_fusion = competitive_gated_signal_fusion
base.build_local_model = build_local_model_signal_calibrated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="exp004 calibrated-signal competitive interaction probe")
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

from __future__ import annotations

import sys
from pathlib import Path


ORG_DIR = Path(__file__).resolve().parent
SEQ2EXP_ROOT = ORG_DIR.parents[2]
if str(SEQ2EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(SEQ2EXP_ROOT))

from autoresearch.orgs.exp009 import train as base


def gated_signal_fusion(
    seq_input_embeds: base.torch.Tensor,
    signal_input_embeds: base.torch.Tensor,
    signal_mix_logit: base.torch.Tensor,
    signal_interaction_mix_logit: base.torch.Tensor,
    signal_gate_layer: base.nn.Linear,
    interaction_norm: base.nn.LayerNorm,
    interaction_scale_logit: base.torch.Tensor,
    interaction_residual_delta_logit: base.torch.Tensor,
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
    interaction_raw = seq_input_embeds * signal_input_embeds
    interaction_base = interaction_norm(interaction_raw)
    interaction_residual_delta = 0.1 * base.torch.tanh(interaction_residual_delta_logit).view(1, 1, -1)
    interaction_residual_delta = interaction_residual_delta.to(
        device=seq_input_embeds.device,
        dtype=seq_input_embeds.dtype,
    )
    interaction_term = interaction_base + interaction_residual_delta * (interaction_raw - interaction_base)
    return seq_input_embeds + signal_input_embeds * signal_mix + interaction_term * interaction_mix


class GeneExpBiMambaInteraction(base.CaduceusPreTrainedModel):
    def __init__(self, config: base.CaduceusConfig, device=None, dtype=None, **kwargs):
        super().__init__(config, **kwargs)
        if config.pretrained_model:
            raise NotImplementedError("当前 probe 只支持未加载预训练权重的 GeneExpBiMamba 路径。")

        self.caduceus = base.Caduceus(config, ignore_embed_layer=True)
        self.seq_input_layer = base.nn.Linear(config.base_size, config.d_model)
        if config.interact == "concat":
            self.signal_input_layer = base.nn.Linear(config.signal_size, config.d_model)
            self.signal_mix_logit = base.nn.Parameter(base.torch.zeros(config.d_model))
            self.signal_interaction_mix_logit = base.nn.Parameter(base.torch.full((config.d_model,), -2.0))
            self.signal_gate_layer = base.nn.Linear(config.d_model * 4, config.d_model * 2)
            self.signal_interaction_norm = base.nn.LayerNorm(config.d_model)
            self.signal_interaction_scale_logit = base.nn.Parameter(base.torch.full((config.d_model,), -2.5))
            self.signal_interaction_delta_logit = base.nn.Parameter(base.torch.zeros(config.d_model))

        self.pToExpr = base.nn.Sequential(
            base.nn.Linear(config.d_model + config.rna_feat_dim if config.useRNAFeat else config.d_model, config.d_model),
            base.nn.ReLU(),
            base.nn.Linear(config.d_model, config.d_model),
            base.nn.ReLU(),
            base.nn.Linear(config.d_model, 1),
        )
        self.post_init()

    def forward(
        self,
        seqs,
        signals,
        rna_feat=None,
        bio_mask=None,
        mask_regions=None,
        peak_mask=None,
        output_hidden_states=False,
        return_dict=False,
    ):
        del mask_regions, peak_mask
        seq_input_embeds = self.seq_input_layer(seqs)
        inputs_embeds = seq_input_embeds
        if self.config.interact == "concat":
            signals = signals[..., : self.config.signal_size]
            signal_input_embeds = self.signal_input_layer(signals)
            inputs_embeds = gated_signal_fusion(
                seq_input_embeds,
                signal_input_embeds,
                self.signal_mix_logit,
                self.signal_interaction_mix_logit,
                self.signal_gate_layer,
                self.signal_interaction_norm,
                self.signal_interaction_scale_logit,
                self.signal_interaction_delta_logit,
            )

        if self.config.use_bio_mask and bio_mask is not None:
            inputs_embeds = inputs_embeds * bio_mask[..., 1].unsqueeze(-1)

        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        outputs = self.caduceus(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs
        if self.config.center_len:
            start_index = (hidden_states.shape[1] - self.config.center_len) // 2
            end_index = start_index + self.config.center_len
            hidden_states = hidden_states[:, start_index:end_index, :]

        hidden_states = base.torch.mean(hidden_states, dim=1)
        p_embed = base.torch.cat([hidden_states, rna_feat], dim=-1) if self.config.useRNAFeat else hidden_states
        logits = self.pToExpr(p_embed).float()
        return logits


base.ORG_NAME = "exp009_interaction_probe"
base.ORG_DIR = ORG_DIR
base.LOCAL_BASELINE_CASE_NAME = "baseline_bimamba_signal_dualcell_parallel_20k_bs8_1kstop_sched50k_fullvaltest_eval24"
base.CASE_NAME = "bimamba_signal_bounded_centered_residual_interaction_dualcell_parallel_20k_bs8_1kstop_sched50k_fullvaltest_eval24"
base.MODEL_CONFIG_NAME = "gene_express_bi_mamba"
base.EXPERIMENT_NOTES = (
    "在 GeneExpBiMamba（Caduceus with signals）前端引入 exp004 风格的 interaction 融合："
    "把原始 seq+signal 的直接拼接投影，替换成 seq 分支、signal 分支与 seq*signal interaction 分支的竞争式门控融合；"
    "interaction 以 LayerNorm(raw interaction) 为稳定主干，再通过有界零初始化残差补回少量 raw 幅值信息。"
    "训练口径保持 exp009 baseline 不变：双细胞并行、50k scheduler、1000 step 提前停止。"
)
base.MODEL_OVERRIDES = [
    "task=gene_pred",
    "model._name_=GeneExpBiMambaInteraction",
    "model.config.n_layer=4",
]

_ORIGINAL_BUILD_LOCAL_MODEL = base.build_local_model


def build_local_model(model_cfg):
    model_name = model_cfg.get("_name_")
    if model_name == "GeneExpBiMambaInteraction":
        model_hparams = base.OmegaConf.to_container(model_cfg, resolve=True)
        model_hparams.pop("_name_", None)
        config = model_hparams.pop("config")
        if isinstance(config, dict):
            config = dict(config)
            config.pop("_target_", None)
            config = base.CaduceusConfig(**config)
        return GeneExpBiMambaInteraction(config, **model_hparams)
    return _ORIGINAL_BUILD_LOCAL_MODEL(model_cfg)


base.build_local_model = build_local_model


if __name__ == "__main__":
    raise SystemExit(base.main())

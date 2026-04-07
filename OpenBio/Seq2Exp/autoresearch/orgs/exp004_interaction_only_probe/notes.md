# exp004_interaction_only_probe

- 目标：验证去掉 direct signal 融合后，单靠 `seq*signal` interaction 是否还能保住 exp004 的主要收益。
- 口径：完全沿用 exp004 主实验配置，`GM12878`、`seq_range=20000`、`batch_size=8`、`batch_size_eval=24`、`1000 step`、`val_check_interval=200`、全量 val/test。
- 改动：仅改 `gated_signal_fusion()`，删除 `+ signal_input_embeds * signal_mix`，保留竞争式 interaction 门控。

# exp004_signal_calibrated_probe

- 目标：验证“sequence 提供 canonical prior，signal 先从 observed state 校准成 effective state，再参与 direct signal 和 interaction”的想法。
- 实现：`signal_input_layer` 之后接 residual calibrator，形式为 `h_sig_eff = h_sig + tanh(g(h_sig)) * delta(h_sig)`，两层线性均零初始化，初始严格退化回原始方法。
- 融合：保留 `interaction_base_competitive_gate` 的 direct signal 分支和竞争式 interaction 分支，只把 `h_sig` 换成 `h_sig_eff`。
- 口径：完全沿用 exp004 主实验，`GM12878`、`seq_range=20000`、`batch_size=8`、`batch_size_eval=24`、`1000 step`、全量 val/test。

本实验用于验证 exp004 的 v2 residual signal calibrator 路径在 `g=0`、`delta=0` 且两者不训练时，是否严格等价于原始 `interaction_base_competitive_gate`。

固定口径：
- 细胞系：`GM12878`
- `seq_range=20000`
- `batch_size=8`
- `batch_size_eval=24`
- `max_steps=1000`
- `val_check_interval=200`
- 全量 `val/test`

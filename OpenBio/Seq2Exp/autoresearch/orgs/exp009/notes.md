# exp009 Notes

- 这是一个双细胞并行双卡实验，`GM12878` 与 `K562` 必须同时运行，各占一张 GPU。
- 默认基线模型改为 `GeneExpBiMamba`（caduceus with signals），只把它当作比较锚点，不要求后续继续沿用旧实现。
- 当前评估口径不是“真正只训练 1000 step”，而是“训练配置按 50000 step 长跑口径组织，但在 1000 step 提前停止并取该时刻结果比较”。
- 默认 `val_check_interval=200`，因此一个完整比较 run 会看到 `200/400/.../1000` 的检查点。
- `results.tsv` 主列继续写双细胞最差值，不做平均；额外保留 `gm12878_*`、`k562_*` 与 `dualcell_gate_*` 字段。
- keep 规则不变：`GM12878` 与 `K562` 各自都必须同时优于各自 baseline，才算真正过线。
- dual-cell gate 会优先读取当前 `results.tsv` 中本地生成的 `BiMamba with signals 50k-sched + 1k-stop` baseline；如果尚未生成，则暂时回退到 2026-03-28 导入的仓库原始 5k 双细胞结果：
  - `GM12878`: `test_mse=0.2090722471`, `test_mae=0.3445743918`, `test_pearson=0.8752347827`
  - `K562`: `test_mse=0.1950469613`, `test_mae=0.3249917328`, `test_pearson=0.8555711508`
- 这个 org 的重点是验证“50k 长跑调度下的前 1k 轨迹”是否比“把任务本身改成 1k 短跑”更能筛出合适模型。

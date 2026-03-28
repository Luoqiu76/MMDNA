# exp007 Notes

- 在这里记录失败尝试、观察和下一轮计划。
- exp007 与 exp006 的核心区别是：一次实验必须并行完整跑两个细胞系，`GM12878` 与 `K562` 各自占用一张 GPU。
- 当前默认比较预算是每个细胞系 `5000 step`，默认 `val_check_interval=200`。
- `results.tsv` 只记录一行双细胞汇总结果，但不做算术平均。
- 主列 `val_mse / test_mse / test_mae / test_pearson` 写双细胞最差值，同时额外保留 `gm12878_*`、`k562_*` 和 `dualcell_gate_*` 字段。
- keep 规则是：`GM12878` 与 `K562` 各自都要同时优于各自 baseline；只要有一个细胞不过线，就不能算改进。
- 单个细胞系的详细结果不丢，保存在每次实验的 `run_dir` 下，例如 `run_dir/gm12878/` 与 `run_dir/k562/`。
- 当前默认研究模型仍是 `PromoterDistalBudgetedAnchorModel`，但 dual-cell gate 使用的 baseline 数值已经更新为 2026-03-28 导入的仓库原始 5k 双细胞结果；后续研究主线仍应优先落在显式多模态分词、token proposal、token merge/split、token routing 和 token-level 表征融合上。
- 不要把 exp007 改回单细胞版本，也不要把比较标准改回只看某一个细胞系。

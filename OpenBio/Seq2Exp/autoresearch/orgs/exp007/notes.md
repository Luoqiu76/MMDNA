# exp007 Notes

- 在这里记录失败尝试、观察和下一轮计划。
- exp007 与 exp006 的核心区别是：一次实验必须顺序完整跑两个细胞系，先 `GM12878`，再 `K562`。
- `results.tsv` 只记录一行聚合结果；默认比较口径是两个细胞系的 `val_mse / test_mse / test_mae / test_pearson` 算术平均。
- 单个细胞系的详细结果不丢，保存在每次实验的 `run_dir` 下，例如 `run_dir/gm12878/` 与 `run_dir/k562/`。
- 当前 baseline 已切换为 `PromoterDistalBudgetedAnchorModel`，但后续研究主线仍应优先落在显式多模态分词、token proposal、token merge/split、token routing 和 token-level 表征融合上。
- 不要把 exp007 改回单细胞版本，也不要把比较标准改回只看某一个细胞系。

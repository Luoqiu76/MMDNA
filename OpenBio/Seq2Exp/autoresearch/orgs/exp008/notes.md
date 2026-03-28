# exp008 Notes

- 在这里记录失败尝试、观察和下一轮计划。
- `exp008` 的默认执行方式是：`GM12878 -> K562` 顺序双细胞，单次实验只占用一张 GPU，不并行。
- 当前默认比较预算是每个细胞系 `2000 step`，`val_check_interval=200`。
- 虽然训练在 `2000 step` 停止，但 scheduler 仍按 `50000 step` 口径设置：
  - `scheduler.t_initial=45000`
  - `scheduler.warmup_t=5000`
- 当前默认研究模型是 `PromoterDistalBudgetedAnchorModel`。
- dual-cell gate 的 baseline 改为 2026-03-28 导入的仓库原始 `5k step` 双细胞结果。
- `results.tsv` 主列仍写双细胞最差值，不做算术平均。
- keep 规则仍然是：`GM12878` 与 `K562` 各自都要同时优于各自 `5k` baseline；只要有一个细胞不过线，就不能算改进。
- `results.tsv` 当前第一条数据行是从 `exp007` 结果表里直接复制过来的仓库原始 `5k` 双细胞基线行，用来做种子记录；不要手工改写它。
- 2026-03-28 第 1 轮实验想法：把当前 `HierarchicalMultiResSignalChunkerModel` 改成 `HierarchicalPeakAwareSegmenterModel`，在局部+全局边界融合上增加 peak-aware segmentation 监督与 boundary entropy 正则，优先验证短预算 `2000 step` 下边界 token proposal 是否更稳。
- 2026-03-28 第 1 轮结果观察：双细胞都没过 gate，说明只继续强化边界 proposal/segmentation 监督还不够，短预算下 token 容量分配本身可能比边界细化更关键。
- 2026-03-28 第 2 轮实验想法：做 `HierarchicalBudgetedTokenAllocatorModel`，保留 hierarchical local+global boundary token proposal，但在 span 进入 promoter/distal latent token 前加入显式 allocation，让有限 token 预算更快偏向高价值 span，验证短预算 `2000 step` 下 branch-aware token routing 是否比继续堆 boundary aux 更稳。

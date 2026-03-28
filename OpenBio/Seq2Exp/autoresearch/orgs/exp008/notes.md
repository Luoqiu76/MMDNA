# exp008 Notes

- 在这里记录失败尝试、观察和下一轮计划。
- `exp008` 的默认执行方式是：`GM12878 -> K562` 顺序双细胞，单次实验只占用一张 GPU，不并行。
- 当前默认比较预算是每个细胞系 `2000 step`，`val_check_interval=200`。
- 虽然训练在 `2000 step` 停止，但 scheduler 仍按 `50000 step` 口径设置：
  - `scheduler.t_initial=45000`
  - `scheduler.warmup_t=5000`
- 当前默认研究模型是 `PromoterDistalBudgetedAnchorModel`。
- dual-cell gate 的 baseline 改回 anchor 双细胞基线，数值来自 `exp007` 结果表中的 anchor 行。
- `results.tsv` 主列仍写双细胞最差值，不做算术平均。
- keep 规则仍然是：`GM12878` 与 `K562` 各自都要同时优于各自 anchor baseline；只要有一个细胞不过线，就不能算改进。
- `results.tsv` 当前第一条数据行是从 `exp007` loop 结果里直接复制过来的 anchor 行，用来做种子记录；不要手工改写它。

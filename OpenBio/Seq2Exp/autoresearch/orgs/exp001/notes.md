# exp001 Notes

- 在这里记录失败尝试、观察和下一轮计划。
- 2026-03-25：`fullbudget_bimamba_20k` 明显优于最初 quick baseline。原 baseline 因 `max_steps=200` 只训练了约 15 秒有效训练时间，修正为完整 300 秒预算后，`test_mse` 从 `0.258300` 降到 `0.195530`，说明先把预算吃满是当前最重要的修正。
- 2026-03-25：20k `Anchor` 在现有自跑结果里只有 `test_mse≈0.377935`，显著差于当前 full-budget BiMamba，因此下一轮不直接切母体，先继续沿 BiMamba 主线做小步研究。
- 2026-03-25：下一轮假设是“非序列模态信号很稀疏，直接逐点用原始信号可能过于脆弱”。先验分布里已有 `max_pool_size` 开关，因此先尝试给 `prior_signal` 加局部 max-pool 扩散，让峰值附近的上下文一起参与 masking 决策。

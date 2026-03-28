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

## Round 1 (2026-03-28)

- 模型想法：将 baseline 的 `PromoterDistalBudgetedAnchorModel` 切换为 `SignalGatedMoEBoundaryRouterModel`，让边界 token proposal 使用 signal-gated MoE 路由。
- 结果（run_name=`exp008_moe_boundary_router_dualcell_sequential_20k_bs8_2kstep_sched50k_fullvaltest_eval24_20260328_101901`）：
  - `GM12878`: `test_mse=0.226249`，`test_mae=0.363623`，`test_pearson=0.866709`
  - `K562`: `test_mse=0.218834`，`test_mae=0.345996`，`test_pearson=0.837719`
  - 双细胞最差主列：`test_mse=0.226249`，`test_mae=0.363623`，`test_pearson=0.837719`
- 失败原因：dual-cell gate 未通过（`GM12878` 与 `K562` 的 `test_mse/test_mae/test_pearson` 均未同时优于 5k baseline）。
- 观察：本模型分支的 `aux` 项在日志中基本为 0（`aux=0.000000`），本轮主要收益来自主回归损失，未体现额外辅助监督增益。
- 下一轮可优先尝试：保持 MoE/token proposal 主线，但切到带显式辅助监督的分支（如 segmentation/signal reconstruction）以提升短预算下的收敛质量。

## Round 2 (2026-03-28)

- 模型想法：切换到 `SoftSegmentationHeadWithSignalReconstructionModel`，在 token proposal 中启用软分段头与 signal reconstruction 辅助监督，测试短预算下是否更稳。
- 结果（run_name=`exp008_softseg_signalrecon_dualcell_sequential_20k_bs8_2kstep_sched50k_fullvaltest_eval24_20260328_113113`）：
  - `GM12878`: `test_mse=0.287638`，`test_mae=0.425214`，`test_pearson=0.846368`
  - `K562`: `test_mse=0.266724`，`test_mae=0.392707`，`test_pearson=0.812660`
  - 双细胞最差主列：`test_mse=0.287638`，`test_mae=0.425214`，`test_pearson=0.812660`
- 失败原因：dual-cell gate 未通过（两个细胞的 `test_mse/test_mae/test_pearson` 均未同时优于 5k baseline），且较 Round 1 明显退化。
- 观察：辅助项已明显激活（如 `val/signal_recon_loss` 与 `val/segmentation_loss` 非零），但当前权重下 aux 主导过强，主回归项未获益，出现泛化下滑。
- 下一轮可优先尝试：保留软分段+重建结构，但加入辅助损失门控/退火或显式上限，避免短预算阶段 aux 过强压制 `pred_loss`。

## Round 3 (2026-03-28)

- 模型想法：继续使用 `SoftSegmentationHeadWithSignalReconstructionModel`，在训练阶段加入 `aux loss cap + warmup anneal`，按 step 逐步放宽辅助损失上限，限制短预算早期 aux 对主回归项的压制。
- 结果（run_name=`exp008_softseg_signalrecon_auxcap_anneal_dualcell_sequential_20k_bs8_2kstep_sched50k_fullvaltest_eval24_20260328_121255`）：
  - `GM12878`: `test_mse=0.227104`，`test_mae=0.365044`，`test_pearson=0.866305`
  - `K562`: `test_mse=0.218747`，`test_mae=0.346268`，`test_pearson=0.837853`
  - 双细胞最差主列：`test_mse=0.227104`，`test_mae=0.365044`，`test_pearson=0.837853`
- 失败原因：dual-cell gate 仍未通过（`GM12878` 与 `K562` 的 `test_mse/test_mae/test_pearson` 仍未同时优于 5k baseline）。
- 观察：相较 Round 2，三项主指标明显回升并接近 Round 1，说明 aux 门控有效缓解了“aux 过强压制主损失”的问题；但与 5k baseline 仍有明显差距。
- 下一轮可优先尝试：保留 aux cap + warmup 框架，但把边界 proposal 从 gated-conv 切回更强的路由分支（如 MoE/cross-attn），做“边界建模增强 + 受控 aux”的组合验证。

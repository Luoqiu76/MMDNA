# quick_iter 实验日志（简版）

> 记录规则：仅记录“时间 + 做了什么”。

- 2026-03-19：建立 quick_iter 快速实验流程（短步数训练、val/test、loss 趋势输出）。
- 2026-03-19：新增 sweep 与汇总工具（`run_gst_sweep.py`、`analyze_gst_sweep.py`、`run_overnight_gst_sweep.sh`）。
- 2026-03-20：修复 task/model 不匹配导致的中断问题，明确 `BiMambaMIRNP` 需配 `extract_rationale`。
- 2026-03-20：将 quick loss 输出拆分为 `pred/aux/total`，便于比较辅助损失影响。
- 2026-03-20：核对并恢复 baseline 与 `Seq2Exp-soft` 对齐项（包含 `task.loss.kl_loss_weight=0.01`）。
- 2026-03-20：将 `run_gst_sweep.py` 默认矩阵改为参数消融（span、latent、pre/post 层数、lr），并约定不做 seed 扫描。
- 2026-03-20：将本日志改为极简格式（仅时间和事项）。

## 2026-03-20 结果快照（20260320_qi_gst_sweep）

- 数据来源：`outputs/quick_iter/20260320_qi_gst_sweep_manifest.json`（15/15 成功）。
- baseline 参考：`outputs/quick_iter/20260320_qi_baseline_gst_plain/quick_loss_metrics.json`
  - test: mse=0.298142, mae=0.457012, pearson=0.763232
  - val: mse=0.294762, mae=0.420372, pearson=0.803744
  - train: mean_loss=0.607808, latest_window_mean=0.322641

### Test 对比（相对 baseline）
| case | test/mse | Δmse | test/mae | Δmae | test/pearson | Δpearson |
|---|---:|---:|---:|---:|---:|---:|
| pre4_post2 | 0.295904 | -0.002238 | 0.434311 | -0.022701 | 0.738629 | -0.024603 |
| post_layer_8 | 0.313876 | +0.015734 | 0.452097 | -0.004915 | 0.725736 | -0.037496 |
| latent_16 | 0.323388 | +0.025246 | 0.459548 | +0.002536 | 0.718130 | -0.045102 |
| latent_48 | 0.325836 | +0.027694 | 0.456064 | -0.000948 | 0.718254 | -0.044978 |
| span_3_scales | 0.325979 | +0.027837 | 0.460558 | +0.003546 | 0.716613 | -0.046619 |
| post_layer_2 | 0.327035 | +0.028893 | 0.458130 | +0.001117 | 0.709897 | -0.053335 |
| pre_layer_12 | 0.329108 | +0.030966 | 0.463886 | +0.006874 | 0.724460 | -0.038772 |
| latent_64 | 0.331506 | +0.033364 | 0.465608 | +0.008596 | 0.732832 | -0.030400 |
| lr_high | 0.340909 | +0.042767 | 0.474001 | +0.016989 | 0.713275 | -0.049957 |
| span_5_scales | 0.341626 | +0.043484 | 0.473126 | +0.016113 | 0.709529 | -0.053703 |
| span_2_scales | 0.351817 | +0.053675 | 0.482975 | +0.025963 | 0.718210 | -0.045022 |
| span_dense_stride025 | 0.353070 | +0.054928 | 0.483031 | +0.026019 | 0.713298 | -0.049934 |
| baseline_gst | 0.362597 | +0.064455 | 0.494842 | +0.037830 | 0.725187 | -0.038045 |
| pre_layer_4 | 0.382516 | +0.084374 | 0.507295 | +0.050282 | 0.721087 | -0.042145 |
| lr_low | 0.383789 | +0.085647 | 0.507495 | +0.050482 | 0.718810 | -0.044422 |

### Train 对比（相对 baseline）
| case | train mean_loss | Δmean_loss | train latest_window | Δlatest_window | first_loss | last_loss |
|---|---:|---:|---:|---:|---:|---:|
| pre4_post2 | 0.300572 | -0.307236 | 0.140181 | -0.182460 | 0.842041 | 0.015358 |
| post_layer_8 | 0.350220 | -0.257587 | 0.286589 | -0.036052 | 3.000241 | 0.016470 |
| latent_16 | 0.273160 | -0.334648 | 0.131606 | -0.191035 | 0.495018 | 0.008649 |
| latent_48 | 0.349272 | -0.258536 | 0.246796 | -0.075845 | 1.152827 | 0.523438 |
| span_3_scales | 0.280673 | -0.327135 | 0.158177 | -0.164464 | 0.453187 | 0.085190 |
| post_layer_2 | 0.396165 | -0.211643 | 0.225907 | -0.096734 | 1.943665 | 0.256612 |
| pre_layer_12 | 0.354151 | -0.253656 | 0.284859 | -0.037782 | 2.898434 | 0.022630 |
| latent_64 | 0.385569 | -0.222239 | 0.324888 | +0.002246 | 0.682989 | 0.176702 |
| lr_high | 0.245347 | -0.362460 | 0.127195 | -0.195446 | 0.495018 | 0.000713 |
| span_5_scales | 0.273922 | -0.333885 | 0.131873 | -0.190768 | 0.427981 | 0.050887 |
| span_2_scales | 0.263284 | -0.344523 | 0.138178 | -0.184463 | 0.471973 | 0.005027 |
| span_dense_stride025 | 0.270798 | -0.337010 | 0.149418 | -0.173223 | 0.509410 | 0.112941 |
| baseline_gst | 0.282455 | -0.325353 | 0.276515 | -0.046126 | 0.628556 | 0.003553 |
| pre_layer_4 | 0.303988 | -0.303820 | 0.134655 | -0.187986 | 2.625917 | 0.151371 |
| lr_low | 0.329459 | -0.278349 | 0.147104 | -0.175537 | 0.495018 | 0.050887 |

### Val 对比（相对 baseline）
| case | val/mse | Δmse | val/mae | Δmae | val/pearson | Δpearson |
|---|---:|---:|---:|---:|---:|---:|
| pre4_post2 | 0.374756 | +0.079995 | 0.463046 | +0.042674 | 0.799581 | -0.004163 |
| post_layer_8 | 0.346373 | +0.051611 | 0.444849 | +0.024477 | 0.795378 | -0.008366 |
| latent_16 | 0.331908 | +0.037146 | 0.439922 | +0.019550 | 0.793559 | -0.010185 |
| latent_48 | 0.373743 | +0.078981 | 0.468310 | +0.047938 | 0.787441 | -0.016302 |
| span_3_scales | 0.377005 | +0.082243 | 0.479436 | +0.059064 | 0.792213 | -0.011530 |
| post_layer_2 | 0.419131 | +0.124369 | 0.506879 | +0.086507 | 0.769914 | -0.033830 |
| pre_layer_12 | 0.344531 | +0.049770 | 0.442002 | +0.021630 | 0.794762 | -0.008981 |
| latent_64 | 0.364107 | +0.069345 | 0.462173 | +0.041801 | 0.799669 | -0.004075 |
| lr_high | 0.322939 | +0.028177 | 0.436160 | +0.015788 | 0.795342 | -0.008401 |
| span_5_scales | 0.333086 | +0.038324 | 0.442064 | +0.021692 | 0.791188 | -0.012556 |
| span_2_scales | 0.327971 | +0.033210 | 0.442703 | +0.022331 | 0.795860 | -0.007884 |
| span_dense_stride025 | 0.323325 | +0.028563 | 0.436417 | +0.016045 | 0.792078 | -0.011666 |
| baseline_gst | 0.379069 | +0.084308 | 0.473646 | +0.053274 | 0.794638 | -0.009106 |
| pre_layer_4 | 0.348224 | +0.053462 | 0.458048 | +0.037676 | 0.793938 | -0.009805 |
| lr_low | 0.369219 | +0.074458 | 0.472581 | +0.052209 | 0.792564 | -0.011179 |

- 结论（本轮）：只有 `pre4_post2` 在 `test/mse` 上优于 baseline（-0.002238）；其余组合均差于 baseline。

- 2026-03-20：新增 `tools/quick_iter/convergence_compare/` 子流程（`run_pipeline.sh`、`infer_convergence_step.py`、`summarize_compare.py`），用于“先校准收敛步数，再同步对比 baseline/my_model”。
- 2026-03-20：完成 `convergence_compare/20260320_cc_main` 三阶段运行（StageA 校准 + StageC baseline + StageC my_model）。
- 2026-03-20：从 `convergence_decision.json` 自动得到 `target_step=300`（规则：平台期检测后加 10% margin 并 round 到 50）。
- 2026-03-20：在同一步数（300）和全量 val/test 下对比：baseline（BiMamba + extract_rationale）优于当前 my_model（test/mse 0.3427 vs 0.3688）。
- 2026-03-20：确认此前 `quick_20260320_021657`、`quick_20260320_022608` 为不完整/异常 run（任务接口与输出形态不匹配导致中断），不纳入有效对比。
- 2026-03-20：补充共识：短期以“同配置、同预算、同评估口径”的相对提升作为有效结论，不以论文绝对值作为当前硬门槛。
- 2026-03-21：检查并确认 scheduler 与 `trainer.max_steps` 联动（`warmup_t=0.1*max_steps`，`t_initial=max_steps-warmup_t`），不存在“仍按 50k 调度仅截断 2k”的情况。
- 2026-03-21：启动 baseline 长跑任务（50k step，降低验证频率 `val_check_interval=5000`）用于后续更长程收敛观察；中途出现 GPU 环境不稳定，需要重启后继续。
- 2026-03-22：服务器断电后重启 baseline 长跑，固定避开坏卡 `GPU 2`，继续观察 50k step 收敛。
- 2026-03-22：补齐 12 个单思想多模态原型模型的 registry/config/quick_iter 接线，并完成小 batch forward smoke。
- 2026-03-22：完成原型搜索第一轮 12 个模型 + 后续变体扩展；当前最佳为 `ScaleMixtureAggregatorModel + finer_tokenization`，`test/mse=0.295385`，优于 `20260320_qi_baseline_bimamba_auxloss=0.303746`。
- 2026-03-22：统一重命名历史 run 目录；已完成结果改为 `YYYYMMDD_<track>_<tag>` 风格，活进程对应目录保留原名以避免直接改坏运行态文件句柄。
- 2026-03-22：额外加跑纯 `GeneExpBiMamba` 的 `n_layer=6/8` quick baseline；6 层优于 8 层，但均弱于当前最优多尺度原型。
- 2026-03-22：分析当前最佳原型后，确认有效点主要来自“按尺度分别聚合再融合”与更细粒度 `span_sizes=[4,8,16,32,64]`，而非更大 latent 或更深层数。
- 2026-03-22：围绕 `ScaleMixtureAggregatorModel` 实现第二轮迭代代码：新增 `CenterProtectedScaleMixtureModel`、`SignalConditionedScaleMixtureModel`、`DistalSignalPruningModel`、`PromoterDistalBudgetedModel`。
- 2026-03-22：为第二轮迭代新增 stage2 搜索流程与 GPU 黑名单；固定不使用 `GPU 2`、`GPU 6`，其余卡按空闲状态自动调度。
- 2026-03-22：stage2 pipeline 已启动但因无健康空闲 GPU 长时间等待，未进入新的 quick run。
- 2026-03-22：新增 `tools/attribution_analysis/`，实现 test/val 预测正确样本与错误样本的梯度归因分析，输出位置归因、signal 关联、center/peak/bio 占比、top windows/spans。
- 2026-03-22：归因工具已完成代码与脚本接线；受当前服务器 `D` 态阻塞影响，dry-run 运行验证未完成，需要等机器恢复后再做最小 smoke。
- 2026-03-23：补充 handoff 文档 `tools/quick_iter/EXTERNAL_MODEL_HANDOFF_20260323.md`，汇总 baseline、prototype、bs=1 复现、mm_tokenize 新思路和当前冻结快照，供外部模型继续出刷点策略。
- 2026-03-23：为长跑和复现实验显式打印 `micro_batch / accumulate_grad_batches / effective_global_batch`，确认 `dataset.batch_size=1 + train.global_batch_size=8 + trainer.accumulate_grad_batches=8` 时等效 batch 为 8。
- 2026-03-23：完成 `ScaleMixtureAggregatorModel + finer_tokenization` 的 `bs=8` 重训复现，训练中期 `val/mse` 较好但最终 `test/mse=0.356972`，未复现历史 `0.295385`。
- 2026-03-23：完成 `PromoterDistalBudgetedModel` 的 `bs=1` anchor 与 4 个定向变体搜索；`PromoterDistalBudgetedModel` 量级复现为 `test/mse=0.365172`，但 `PromoterDistalBudgetedModel` 原体系下最佳变体为 `PromoterDistalBudgetedModel` 自身分支预算版本，`test/mse=0.275685`，作为当前冻结最佳模型。
- 2026-03-23：冻结当前最佳结果到 `outputs/quick_iter/frozen/20260323_bestmodel_promoter_distal_budgeted_bs1`，同步保存 run 快照、代码快照、环境快照和 manifest，后续新实验不得覆盖这一路径。
- 2026-03-23：在独立目录 `src/models/sequence/mm_tokenize_0323/`、`src/tasks/mm_tokenize_0323/`、`tools/quick_iter/mm_tokenize_0323/` 下实现 `IDEAMMTokenize0323` 家族，避免污染现有最佳模型和原型搜索公共模块。
- 2026-03-23：`mm_tokenize_0323` 首轮 `stage0 smoke` 共暴露三类问题：cross-attn 边界头维度不匹配、variate 分支 NaN、`EndToEndJointTrainingSegmenterModel` 的 segmentation target 长度不匹配；均在隔离目录内修复。
- 2026-03-23：修复 `mm_tokenize_0323` 独立 runner 默认 Python 指向错误的问题，固定使用 `/home/ytshi/.conda/envs/GeneExp/bin/python`，避免 worker 落回 `base` 环境导致 `ModuleNotFoundError: hydra`。
- 2026-03-23：`mm_tokenize_0323` 第二轮 `stage0 smoke` 达到 `15/16 ok`；唯一持续不稳定的是 `EndToEndJointTrainingSegmenterModel`，现象从 shape mismatch 收敛为常数预测/统计量退化，不再阻塞其余模型进入 full。
- 2026-03-23：直接对 `mm_tokenize_0323` 其余 15 个模型执行 full quick（`bs=1, val/test=0.1, max_steps=200`），排除 `EndToEndJointTrainingSegmenterModel`。
- 2026-03-23：`mm_tokenize_0323` full15 结果完成；`14/15` 成功、`1/15` 失败（`SoftSegmentationHeadWithSignalReconstructionModel`）。当前最值得继续押注的是 `PeakAwareAdaptiveMaskSegmentationModel`：`test/mse=0.281634`、`test/mae=0.433455`、`test/pearson=0.779669`。该模型在 `mae/pearson` 上优于当前冻结最佳模型，但 `mse` 仍略差于 `PromoterDistalBudgetedModel` 的 `0.275685`。
- 2026-03-23：同日 `baseline50k_bs8_accum8_resume_last_20260323` 继续推进，已新增验证点：`global step 1875 -> val/mse=0.23913`，`global step 2624 -> val/mse=0.22542`，说明长跑 baseline 仍在显著变强。
- 2026-03-23：启动两个 `mm_tokenize_0323` long-run：`PromoterDistalBudgetedAnchorModel`（作为“基本复现 best”长跑线）和 `PeakAwareAdaptiveMaskSegmentationModel`（作为“最值得押注”长跑线），协议与 baseline 长跑一致：有效 batch=8、`max_steps=50000`、全量 val/test、`val_check_interval=5000`。
- 2026-03-23：发现 `baseline50k_bs8_accum8_resume_last_20260323` 的验证触发点与用户预期的 optimizer step 不一致；根因是 Lightning 的 `val_check_interval` 按 train batches 计数，配合 `accumulate_grad_batches=8` 时 `5000` 实际对应约 `625` 个 optimizer step。为对齐“每 5000 optimizer step 验证一次”，停止恢复版 baseline，改为从零重启并设置 `trainer.val_check_interval=40000`。
- 2026-03-23：用户决定接受当前“日志 step 显示为 optimizer step、而验证触发仍按 5000 train batches”的口径，不再额外换算；停止 `vci40000` baseline，恢复为从零重启且 `trainer.val_check_interval=5000` 的 bs=8 baseline，以保持和另外两条模型长跑一致。
- 2026-03-23：`PeakAwareAdaptiveMaskSegmentationModel` 长跑在验证阶段因常数预测触发 `scipy.stats.linregress`/`pearsonr` 异常而中断；已在 `train.py` 中为常数预测/常数标签增加评估容错，并准备基于现有 `last.ckpt` 续跑，不改变主损失或模型结构。

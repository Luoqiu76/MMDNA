# Seq2Exp / Quick Iter Handoff

最后更新：2026-03-23

## 1. 目标

当前目标不是论文绝对值复现，而是在**同一数据、同一 quick_iter 预算、同一评估口径**下，把用户自定义模型稳定刷到优于 baseline，并从实验中识别真正有效的结构因素。

同时，用户希望后续更强模型基于这份文档继续思考：

- 哪些结构创新真正有效
- 哪些实验结论可信，哪些结论受训练方差或协议变化影响
- 下一轮“刷点”应该优先押注哪里

## 2. 环境与约束

### 2.1 GPU 约束

- 禁用 `GPU 2`，物理地址：`00000000:3D:00.0`
- 禁用 `GPU 6`，物理地址：`00000000:B1:00.0`
- 机器上 `GPU 0/1` 曾出现 CUDA 初始化卡死问题；当前搜索流程里通常也会临时排除
- 长任务必须走 `tmux`

### 2.2 目录与命名

- 历史 run 已统一重命名到 `YYYYMMDD_<track>_<tag>` 风格
- 对照表见：
  [RUN_RENAME_MAP_20260322.md](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/RUN_RENAME_MAP_20260322.md)

### 2.3 当前活跃任务

截至本文档写入时，仍在运行的主要任务：

- `baseline50k_bs8_accum8_20260323`
  - 路径：
    [20260323_lb_bs8_accum8_from_scratch](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_baseline/20260323_lb_bs8_accum8_from_scratch)
  - 含义：baseline 长跑，从头训练，等效 `bs=8`
- `bestmodel_bs1_iter_20260323_064939`
  - 路径：
    [20260323_064939_bestmodel_bs1_iter](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260323_064939_bestmodel_bs1_iter)
  - 含义：对历史 bestmodel 做 **bs=1 精确复现**，并在同协议下跑第二轮刷点

## 3. 用户核心研究想法

以下是用户自己反复强调的设计哲学，后续策略必须围绕这些点判断，不要偏离：

1. DNA 任务的多模态与普通多模态不同，主要差异是：
   - 模态天然按 bp 对齐
   - 非序列模态通常很稀疏，峰值和开放性信号更重要

2. 多尺度 / 多分辨率 tokenization 可能有价值：
   - 不同 span size 应能建模不同生物尺度
   - 但当前简单的 mean span pooling 可能太生硬

3. 计算预算不应均匀分配：
   - 不是每个 token 都值得过同样多层
   - 中心区域、强 signal 区域、峰区可能值得更细粒度或更深处理

4. 中心 promoter 先验重要：
   - baseline 中隐含地保护了中间 `2kb`
   - 自定义原型家族一开始没有继承这个先验

5. signal 不应只做“加一点特征”
   - 更重要的问题是：
     - 哪些位置该看
     - 看得多细
     - 哪些地方可以粗看、少看、甚至过滤

6. 用户希望单思想实验：
   - 每个新模型尽量只加一个 idea
   - 方便判断是哪一部分真正 work

7. 用户给过的额外启发：
   - 参考 *Revisiting Convolution Architecture in the Realm of DNA Foundation Models*
   - 怀疑下采样/硬池化不适合 DNA
   - 可能应使用多尺度卷积代替简单 mean pooling

## 4. 已经做过的主线实验

## 4.1 quick_iter 基础设施

2026-03-19 开始，建立了 `quick_iter` 体系，用于：

- 短步数训练
- 固定 `val/test`
- 输出 loss 趋势
- 保留 stdout / config / checkpoint / quick_loss_metrics

主日志：
[EXPERIMENT_LOG.md](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/EXPERIMENT_LOG.md)

## 4.2 GST 参数消融（2026-03-20）

主目录：
[20260320_qi_gst_sweep_manifest.json](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260320_qi_gst_sweep_manifest.json)

这轮本质是在用户自己的 `GenomicSpanTokenizer` 思路内扫：

- span 数量
- stride
- latent token 数量
- pre/post backbone 层数
- learning rate

参考 baseline 是纯 GST baseline：

- 目录：
  [20260320_qi_baseline_gst_plain](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260320_qi_baseline_gst_plain)
- `test/mse = 0.298142`

这一轮最好的用户模型是：

- 目录：
  [20260320_qi_gst_sweep_13_pre4_post2_best](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260320_qi_gst_sweep_13_pre4_post2_best)
- 关键配置：
  - `pre_token_backbone=4 层`
  - `post_token_backbone=2 层`
- `test/mse = 0.295904`

结论：

- 这说明“用户自己的多尺度 tokenization 思路”不是完全没用
- 但收益很小，尚未形成明显优势
- 真正有用的改动看起来更像是**骨架深浅配置**，而不是单纯 span 数量变化

## 4.3 baseline_auxloss（当前 quick 基线）

当前 quick 口径里最重要的 baseline 是：

- 目录：
  [20260320_qi_baseline_bimamba_auxloss](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260320_qi_baseline_bimamba_auxloss)
- 模型：
  `BiMambaMIRNP + extract_rationale + kl aux loss`
- 指标：

| split | mse | mae | pearson |
|---|---:|---:|---:|
| val | 0.294210 | - | - |
| test | 0.303746 | 0.460313 | 0.762856 |

这条线后续一直作为 quick 主 baseline。

## 4.4 convergence_compare 与 2000-step 校准

主目录：
[20260320_cc_main](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/convergence_compare/20260320_cc_main)

最初曾用自动规则得到 `target_step=300`，但后来验证发现这是**误判**，不能认为已经收敛。

真实的 2000-step 校准显示：

- `val/mse` 从约 `3.31` 持续下降到 `0.24497`
- 2000 step 窗口里 best 出现在 `step 1900`
- 说明至少到 `1900` 也不能说严格收敛

结论：

- 先前的 `target_step=300` 判断不可靠
- 这个任务上，短 budget quick 主要是排序工具，不是收敛工具

## 4.5 50k baseline 长跑

这条线用于确认 baseline 在更充分训练预算下到底能到哪里。

### 历史 long-run test-only 结果

目录：
[20260323_lb_50k_resume_testonly_from_best](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_baseline/20260323_lb_50k_resume_testonly_from_best)

指标：

| split | mse | mae | pearson | r_square |
|---|---:|---:|---:|---:|
| test | 0.225918 | 0.356470 | 0.872333 | 0.760965 |

这说明：

- full-length baseline 比 200-step quick baseline 强很多
- quick 里的 `0.3037` 不是 baseline 真正上限

### 当前仍在跑的 long-run

目录：
[20260323_lb_bs8_accum8_from_scratch](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_baseline/20260323_lb_bs8_accum8_from_scratch)

这是后续新开的从头 long-run，等效 `bs=8`。  
当前能确认到的最近点：

- `global step 625`
- `val/mse = 0.26922`

这条线尚未结束。

## 4.6 Prototype Search（12 个单思想原型）

主目录：
[20260322_ps_main_round123](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260322_ps_main_round123)

总结文件：
[leaderboard.md](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260322_ps_main_round123/leaderboard.md)

这一轮做的事情是：

- 不是围绕用户原 GST 继续扫参数
- 而是基于“单思想原型”做 12 个结构实验
- 每个模型只验证一个方向：
  - pooling
  - tokenization
  - fusion
  - routing
  - compression
  - aggregation

Top 5：

| rank | model | variant | test/mse | val/mse |
|---:|---|---|---:|---:|
| 1 | ScaleMixtureAggregatorModel | finer_tokenization | 0.295385 | 0.365900 |
| 2 | ScaleMixtureAggregatorModel | latent_48 | 0.318242 | 0.313602 |
| 3 | GatedMultiKernelSpanModel | base | 0.318644 | 0.386436 |
| 4 | DualStreamLateFuseModel | latent_48 | 0.324726 | 0.387003 |
| 5 | ScaleMixtureAggregatorModel | base | 0.327039 | 0.353824 |

核心结果：

- 当前历史最好原型是：
  [r03_02_scale_mixture_aggregator_finer_tokenization](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260322_ps_main_round123/round3/r03_02_scale_mixture_aggregator_finer_tokenization)
- 其 `test/mse = 0.2953847647`
- 它优于 quick baseline `0.3037455976`

但需要注意：

- 这个优势只有约 `2.75%`
- 不是压倒性领先
- 而且它的 `val/mse` 并不好看，说明当前 quick `val` 有较强噪声

### 这一轮给出的最重要结论

最有效的结构方向不是“更深 / 更大 / 更多 latent”，而是：

- **先按尺度分别聚合**
- **再学习融合尺度**

更具体地说，有效点是：

- `ScaleMixtureAggregatorModel`
- `span_sizes=[4,8,16,32,64]`

## 4.7 纯 Caduceus baseline 对照

目录：
[20260322_qi_caduceus_plain_compare](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260322_qi_caduceus_plain_compare)

指标：

| model | test/mse | val/mse | test/mae | test/pearson |
|---|---:|---:|---:|---:|
| caduceus_l6_200step | 0.323974 | 0.316794 | 0.465805 | 0.779315 |
| caduceus_l8_200step | 0.342505 | 0.320542 | 0.484219 | 0.771380 |

结论：

- 单纯换成 plain Caduceus 并不能解释 prototype search 的提升
- 当前最强原型的收益更像来自**多尺度聚合方式**，不是 backbone 换壳

## 4.8 第二轮结构扩展代码（已写，但先前未充分验证）

基于对 `ScaleMixtureAggregatorModel` 的分析，又实现了 4 个更接近用户原始想法的新模型：

- [CenterProtectedScaleMixtureModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/CenterProtectedScaleMixtureModel.py)
- [SignalConditionedScaleMixtureModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/SignalConditionedScaleMixtureModel.py)
- [DistalSignalPruningModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/DistalSignalPruningModel.py)
- [PromoterDistalBudgetedModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/PromoterDistalBudgetedModel.py)

这些模型的目的分别是：

1. 补回 baseline 的中心 `2kb` 强保留先验
2. 让 scale gate 显式看 signal，而不是只看 token
3. 真正用 signal 做 distal 区域过滤，而不是只是重加权
4. 把 promoter / distal token budget 拆开，而不是让它们同质竞争

## 4.9 bs=8 复现尝试（失败）

目录：
[20260323_repro_smix_finer_bs8](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260323_repro_smix_finer_bs8)

这次尝试的目标是复现历史 champion，但用了等效 `bs=8`（梯度累计）。

结果：

| split | mse | mae | pearson |
|---|---:|---:|---:|
| val | 0.310077 | - | - |
| test | 0.356972 | 0.491472 | 0.736057 |

结论：

- 这次没有复现出历史 `0.2953848`
- 训练中途 `val` 一度还可以，但最终 `test` 很差
- 说明 batch 语义、优化动态或训练方差对这条模型影响很大

这也是为什么后续又切回 **真正 bs=1 精确复现**。

## 4.10 bs=1 精确复现与同协议二轮刷点（进行中）

当前目录：
[20260323_064939_bestmodel_bs1_iter](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260323_064939_bestmodel_bs1_iter)

这轮的原则是：

- 不再混用 bs=8
- 统一回到历史 champion 的真实协议：
  - `dataset.batch_size=1`
  - 不显式传 `train.global_batch_size`
  - 不显式传 `trainer.accumulate_grad_batches`

阶段：

1. `smoke_bs1`
   - 已全部通过
   - 路径：
     [smoke_bs1](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260323_064939_bestmodel_bs1_iter/smoke_bs1)
2. `anchor_bs1`
   - 正在跑历史 bestmodel 的精确复现
   - 路径：
     [anchor_bs1](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260323_064939_bestmodel_bs1_iter/anchor_bs1)

这轮如果 anchor 跑完，会在同协议下继续比较 4 个新模型：

- `CenterProtectedScaleMixtureModel`
- `SignalConditionedScaleMixtureModel`
- `DistalSignalPruningModel`
- `PromoterDistalBudgetedModel`

## 4.11 归因分析工具（代码已完成，实验未跑）

目录：
[tools/attribution_analysis](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/attribution_analysis)

目标：

- 从 test / val 中挑选预测正确和预测错误样本
- 做 `gradient * input` 归因
- 看：
  - 哪些 token / 区域真正影响预测
  - 这些位置与 signal、peak、bio_mask、center 2kb 的关系

这是为后续解释“模型到底在看什么”准备的，不是主刷点实验。

## 5. 无效或不应计入主结论的实验

以下 run 不应作为主对比结论：

- `quick_20260320_021657`
- `quick_20260320_022608`

原因：

- task / model 输出形态不匹配
- 属于不完整 / 异常 run

## 6. 核心结果总表

## 6.1 当前最值得参考的结果

| 名称 | 路径 | 协议 | test/mse | 备注 |
|---|---|---|---:|---|
| quick baseline auxloss | [20260320_qi_baseline_bimamba_auxloss](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260320_qi_baseline_bimamba_auxloss) | 200-step quick | 0.303746 | 当前 quick 主 baseline |
| GST best (`pre4_post2`) | [20260320_qi_gst_sweep_13_pre4_post2_best](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260320_qi_gst_sweep_13_pre4_post2_best) | 200-step quick | 0.295904 | 用户原始 GST 主线内最优 |
| prototype historical best | [r03_02_scale_mixture_aggregator_finer_tokenization](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260322_ps_main_round123/round3/r03_02_scale_mixture_aggregator_finer_tokenization) | 200-step quick | 0.295385 | 当前历史最好原型 |
| caduceus l6 | [caduceus_l6_200step](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260322_qi_caduceus_plain_compare/caduceus_l6_200step) | 200-step quick | 0.323974 | plain Caduceus 对照 |
| long-run baseline test-only | [20260323_lb_50k_resume_testonly_from_best](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_baseline/20260323_lb_50k_resume_testonly_from_best) | 长步数 test-only | 0.225918 | 说明 baseline 长跑极强 |
| bs8 repro of bestmodel | [20260323_repro_smix_finer_bs8](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260323_repro_smix_finer_bs8) | 200-step quick, bs8 accum | 0.356972 | 复现失败 |

## 6.2 当前结论的可信度

可信度较高的结论：

1. **长跑 baseline 很强**
   - `0.3037` 只是 quick baseline，不是 baseline 真上限
   - 长跑 test-only 已到 `0.2259`

2. **当前 prototype 里最有效的点是 scale-wise aggregation**
   - `ScaleMixtureAggregatorModel` 历史最好

3. **更细 tokenization 有帮助**
   - `span_sizes=[4,8,16,32,64]` 是关键变化之一

4. **“更大 / 更深 / 更多 latent” 不是主要收益来源**
   - 多次实验没有证明单纯堆容量有效

5. **quick 的 val 很 noisy**
   - 历史 champion 的 `val/mse` 不好看，但 `test/mse` 最好

暂时还不够稳定的结论：

1. `ScaleMixtureAggregatorModel` 在当前环境下是否稳定可复现 `0.295`
   - bs8 复现失败
   - bs1 精确复现仍在进行

2. signal-guided filtering 是否真的有效
   - 代码已写
   - 但还缺同协议完整结果

## 7. 用户思考 vs 当前实验反馈

## 7.1 用户思考中，已有正反馈的部分

### A. 多尺度 / 多分辨率表示值得做

有正反馈。  
无论 GST 还是 prototype family，最强结果都和多尺度 tokenization 有关。

### B. 不同尺度不该过早混在一起

有强正反馈。  
`ScaleMixtureAggregatorModel` 的有效点就是：

- 每个尺度先各自聚合
- 再融合

这比“所有尺度 token 先混起来再让一个聚合器自己分辨”更稳。

## 7.2 用户思考中，尚未被充分验证的部分

### A. signal 引导过滤 / 粗细分配

这是当前最值得继续验证的点，但还没有硬结果。

### B. center 2kb 强保留

非常值得验证。  
目前原型里尚未通过完整同协议实验确认它是否带来稳定收益。

### C. 计算预算按区域分配

概念上合理，但还没有足够结果证明哪种拆分最好：

- promoter/distal 分 budget
- fine/coarse branch 分 budget
- signal top-k pruning

## 8. 助手当前结论与判断

1. 当前最好的“刷点母体”不是用户最初 GST，而是：
   - `ScaleMixtureAggregatorModel + finer_tokenization`

2. 继续盲扫层数、latent、stride 的价值不高。

3. 真正值得继续加的 inductive bias 有两个：
   - center 2kb 强保留
   - signal-guided filtering / budget allocation

4. 下一步最重要的不是继续乱开新架构，而是：
   - 先在**严格相同协议**下把 bestmodel 重新 anchor 住
   - 再在同协议下比较新变体

5. 如果一个更强模型要接手刷点，建议它优先思考：
   - 怎样把 signal 用于“选择看哪里、看多细”，而不是只加到 embedding 上
   - 怎样显式保护中心 promoter，又不让 distal 信息完全被淹没
   - 怎样减少 quick `val/test` 噪声带来的误判

## 9. 建议更强模型优先回答的问题

建议它优先回答下面这些问题，而不是一开始就提很发散的大模型：

1. 在 `ScaleMixtureAggregatorModel` 上，是否应该引入：
   - center-preserving branch
   - distal coarse branch
   - signal-controlled gate / pruning

2. signal 最合理的接入点在哪里：
   - bp-level gating
   - span-level scoring
   - scale-level gate
   - token budget allocation

3. 是否应该把 center 与 distal 彻底分支化，而不是只靠一个共享聚合器？

4. 当前 quick 协议里，`val` 对 `test` 预测不稳定，是否应设计更稳的代理指标？

5. 对 DNA 任务来说，多尺度卷积是否应该替代 mean span pooling，还是与 scale-mixture 组合更优？

## 10. 关键文件索引

### 10.1 日志 / 汇总

- [EXPERIMENT_LOG.md](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/EXPERIMENT_LOG.md)
- [RUN_RENAME_MAP_20260322.md](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/RUN_RENAME_MAP_20260322.md)
- [leaderboard.md](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260322_ps_main_round123/leaderboard.md)

### 10.2 当前最重要结果目录

- [20260320_qi_baseline_bimamba_auxloss](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260320_qi_baseline_bimamba_auxloss)
- [20260320_qi_gst_sweep_13_pre4_post2_best](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/20260320_qi_gst_sweep_13_pre4_post2_best)
- [r03_02_scale_mixture_aggregator_finer_tokenization](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260322_ps_main_round123/round3/r03_02_scale_mixture_aggregator_finer_tokenization)
- [20260323_lb_50k_resume_testonly_from_best](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_baseline/20260323_lb_50k_resume_testonly_from_best)
- [20260323_repro_smix_finer_bs8](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260323_repro_smix_finer_bs8)
- [20260323_064939_bestmodel_bs1_iter](/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/prototype_search/20260323_064939_bestmodel_bs1_iter)

### 10.3 当前相关模型代码

- [ScaleMixtureAggregatorModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/ScaleMixtureAggregatorModel.py)
- [CenterProtectedScaleMixtureModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/CenterProtectedScaleMixtureModel.py)
- [SignalConditionedScaleMixtureModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/SignalConditionedScaleMixtureModel.py)
- [DistalSignalPruningModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/DistalSignalPruningModel.py)
- [PromoterDistalBudgetedModel.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/src/models/sequence/PromoterDistalBudgetedModel.py)

### 10.4 归因分析工具

- [run_test_attribution.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/attribution_analysis/run_test_attribution.py)
- [README.md](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/attribution_analysis/README.md)

## 11. 最终一句话总结

当前可以确定的不是“用户思路无效”，而是：

- **多尺度是有效的**
- **真正有效的关键是“按尺度分别聚合再融合”**
- **更细 tokenization 是当前最强实证点**
- **下一轮最值得押注的是：center 2kb 强保留 + signal 引导的多粒度过滤 / token 预算分配**

但同时必须记住：

- quick baseline 不是 baseline 真上限
- 长跑 baseline 非常强
- 所以后续刷点要同时追求：
  - quick 协议下稳定优于 `0.3037`
  - 最终有希望在更长训练预算下依旧成立

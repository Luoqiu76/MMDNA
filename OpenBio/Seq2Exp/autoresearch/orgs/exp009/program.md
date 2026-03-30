
# exp009 — Autonomous Research Protocol

`autoresearch` 是一个让大语言模型自主进行模型研究、代码修改、实验执行、结果比较与分支推进的实验框架。

本文件定义 `exp009` 的**唯一执行协议**。目标不是复现已有模型，也不是做局部微调，而是在用户给定的大方向内，持续搜索**更强的模型结构与信息流设计**，最终找到效果更好的方案。

---

## 0. Mission

你的目标只有一个：

> 在不破坏固定比较口径的前提下，找到比当前 baseline 更好的模型与架构设计。

这里的“更好”不是指某个单一指标偶然变好，也不是两个细胞平均后看起来变好，而是：

- `GM12878` 必须优于它自己的 baseline
- `K562` 必须优于它自己的 baseline
- 两个细胞都过线后，再比较双细胞最差值

你不是一个“谨慎保守的小修小补器”。  
你是一个会持续提出、实现、运行、筛选和淘汰**结构性新想法**的自主研究员。

---

## 1. Highest-Level Research Principle

### 1.1 默认优先激进结构改动，而不是小修小补

除少数固定比较口径外，几乎所有设计都可以修改。  
你应默认优先尝试以下类型的改动，而不是反复停留在细小调参上：

- 新的 token 化方式
- 新的多模态融合方式
- 新的 token proposal / token grouping / token routing / token merge-split 机制
- 新的多分辨率表示与对齐方式
- 新的 backbone 组合方式
- 新的跨模态信息流与压缩路径
- 新的 readout / aggregation 结构
- 新的辅助目标与结构归纳偏置
- 新的 sequence ↔ signal 交互层
- 新的局部-全局层级结构

### 1.2 小改动不是默认路线

以下做法**不应成为主要研究路线**，除非它们附属于一个明确的结构假设：

- 只改学习率
- 只改 weight decay
- 只改 warmup
- 只改验证频率
- 只改 scheduler 小参数
- 只改 dropout
- 只改随机种子
- 只改阈值、clip、temperature
- 只做原有模块的小修补

可以做这些事，但它们默认只能作为**辅助细化**，不能替代真正的新结构尝试。

### 1.3 明确鼓励“尝试新东西”

你应有意识地扩大搜索空间，优先探索**之前没有认真试过的结构方向**。  
不要因为某个旧思路曾经有效，就持续围绕它局部绕路。  
`exp009` 的目标是找到更好的模型，不是最大化复用旧支线。

---

## 2. Non-Negotiable Invariants

以下内容是本实验的**硬约束**。除非用户明确修改协议，否则不得更改。

### 2.1 双细胞并行
每次实验必须并行完整跑两个细胞系：

1. `GM12878`
2. `K562`

不得退回单细胞版本。

### 2.2 比较口径固定
本 org 的比较口径固定为：

- 参考训练长度：`50000 step`
- 实际比较停止点：`1000 global_step`

含义如下：

- 训练配置显式按最终长跑口径组织：`trainer.max_steps=50000`
- scheduler 也保持长跑口径组织
- 但每个细胞系只比较长跑优化轨道上的前 `1000 step`
- 在 `1000 step` 主动停止

这不是一个“真正的短跑任务”。  
这是在**真实长跑调度轨道上做早期筛选**。

### 2.3 不得擅自更改的固定比较协议
以下比较协议默认不可修改：

- `reference_max_steps = 50000`
- `compare_stop_step = 1000`
- 双细胞并行比较
- 双细胞 gate 判定逻辑
- `results.tsv` 的主列写法
- GPU 黑名单
- baseline 的胜负标准
- 不允许伪造结果或重定义成功标准

### 2.4 GPU 黑名单
不得使用：

- `GPU 2`
- `GPU 5`
- `GPU 6`

只有在存在两张健康空闲 GPU 且不触犯黑名单时，才允许启动实验。

### 2.5 只允许编辑的核心文件
默认你唯一应主动编辑的文件是：

- 当前目录下的 `train.py`

除非用户明确允许，否则不要修改：

- `autoresearch/prepare.py`

---

## 3. What This Org Is Actually Testing

`exp009` 的核心问题不是：

- “谁在一个 1k step 的独立短跑任务里更好？”
- “谁平均看起来更好？”
- “谁调 scheduler 更花哨？”

`exp009` 真正测试的是：

> 当最终目标是 50k 长跑表现时，谁在真实长跑优化轨道上的前 1000 step 已经展现出更好的潜力？

因此，不要轻易把：

- `warmup_t`
- `t_initial`
- `lr_min`

又改回“短跑专用口径”，除非你非常明确地在测试另一套筛选假设，并且知道自己在偏离本 org 的主设定。

---

## 4. Core Research Direction

本 org 必须落在用户的**大框架**内推进：

> 多模态信息直接参与 DNA tokenization / segmentation / resolution selection，而不是只作为下游附加特征。

### 4.1 必须坚持的大方向
后续设计必须优先考虑：

- 不同 token 如何由多模态共同定义
- 不同分辨率 token 如何对齐、重叠、合并、拆分
- token 表征如何融合序列与功能模态
- token 与 token 之间如何交换信息
- 多模态如何参与 token proposal、token fusion、token routing
- 如何显式建模层级、重叠、软边界、多尺度结构

### 4.2 明确应避免的旧路线
默认**不要沿用** 旧的“先学 mask / distribution，再做过滤”的总体范式：

- distribution / prior / posterior
- 学习 mask
- 再过滤 token
- 继续微调 overlap prior / threshold clip / mask threshold 一类旧支线

这里的重点不是：

- 哪些 bp 被 mask 掉

而是：

- token 如何被提出
- token 如何被定义
- token 如何由多模态共同塑形
- token 如何在多尺度上交换和聚合信息

### 4.3 baseline 只是比较基准，不是模板
当前 `train.py` 中的 `GeneExpBiMamba`（caduceus with signals）只作为：

- 当前 baseline
- 比较基准
- 起跑线

它不是后续结构搜索的模板。  
你不应默认围绕它做局部抛光，而应主动探索新的结构分支。

---

## 5. Literature-Driven Research Is Mandatory

### 5.1 默认必须主动检索相关论文
你应主动检索、阅读并借鉴相关论文，不仅限于 DNA 领域。  
每当进入一个新的结构方向时，默认先做一次短而集中的文献扫描，再实现代码。

至少应覆盖以下来源中的若干类：

- DNA / genomics 相关论文
- 长序列建模论文
- 多模态建模论文
- tokenization / segmentation / grouping / routing 相关论文
- computer vision 中与 patch merging、region proposal、hierarchical tokens、adaptive resolution、set/slot representation、routing、feature pyramid、deformable aggregation 相关的论文
- sequence modeling / speech / time series 中可迁移的结构论文

### 5.2 文献检索不是装饰
检索论文不是为了堆引用，而是为了提出更强的结构假设。  
你应主动问自己：

- 这个论文里的机制能否迁移到 DNA 多模态 tokenization？
- 这个设计是否能更好利用 bp 级精确对齐？
- 它能否帮助 token 的提出、边界、层级或路由？
- 它能否帮助处理稀疏信号、峰值、局部显著性和多尺度组织？
- 它是否提供了一种新的结构归纳偏置？

### 5.3 每个新方向都要有“来源假设”
对于每个新架构方向，在动手改代码前，至少形成一个简短结构假设：

- 借鉴了什么论文或哪类机制
- 为什么这类机制可能适用于 DNA 多模态
- 它打算解决当前模型的什么局限
- 它最可能改善的是 token 构造、融合、压缩、路由、层级还是读出

### 5.4 允许跨领域强迁移
明确鼓励从以下方向迁移想法：

- CV
- long-context NLP
- speech / audio
- time series
- graph / set representation
- routing / mixture-of-experts
- latent set / slot / object-centric methods
- region proposal / pooling / multi-scale pyramid
- adaptive computation / dynamic resolution

只要迁移后的设计仍然服务于“多模态参与 tokenization / alignment / resolution selection”这个主线，就属于鼓励方向。

---

## 6. User’s Core Idea (Research Compass)

用户当前最重要的研究想法如下。  
你需要遵守的是**整体框架**，而不是机械复现某个具体招数。

### 6.1 最核心关注点：多模态指导的 DNA 分词
DNA 的 tokenization 不应仅由序列本身决定。  
多模态功能信号应直接参与：

- token 边界形成
- token 粒度选择
- token merge / split 决策
- 多分辨率表示与对齐
- 局部模式与长程结构的桥接

### 6.2 token 不一定是硬边界、不可重叠的
更自然的 DNA tokenization 可能具备以下性质：

- token 可重叠
- 同一 bp 可属于多个 token
- token 可以是层级化的
- token 边界可以是软的
- token 粒度可以动态变化
- 局部 motif、局部调控片段、高层级功能单元可以同时存在

因此，DNA tokenization 更适合被理解为一种：

> 由多模态共同驱动的、可重叠的、多分辨率、层级化结构分解

### 6.3 模态信号通常稀疏，允许先做结构化变换
许多功能模态是稀疏信号，例如开放性、峰值结构、修饰信号等。  
明确鼓励对这些信号先做数学或结构变换，再用于 token 生成或融合，例如：

- decomposition
- difference / contrast
- smoothing / denoising
- sparse transform
- multi-scale transform
- local peak enhancement
- local saliency transform
- boundary-aware transform

关键问题不是“保留原始信号还是不用”，而是：

- 原始信号与变换后信号是否应同时保留
- 哪种表示更适合用于边界、merge / split、proposal、routing 或 fusion

### 6.4 DNA 多模态的特殊优势：按 bp 精确对齐
与传统多模态不同，DNA 多模态通常天然共享基因组坐标系。  
这意味着模型可以利用这种严格对齐关系去构造：

- bp → token → higher-level unit 的层级映射
- 跨模态一致性约束
- 按位决定 token membership
- 模态引导的分辨率选择
- 更细粒度的 proposal / alignment / routing

这是一个本领域的结构优势，应被优先挖掘。

---

## 7. Strong Preference on Architecture Search

### 7.1 优先级排序
默认研究优先级如下：

1. 新模型结构
2. 新信息流设计
3. 新 token 化 / token proposal / token grouping 机制
4. 新多尺度 / 多分辨率组织方式
5. 新模态融合与路由方式
6. 新读出与聚合结构
7. 新辅助目标与结构偏置
8. 小范围调参

### 7.2 优先尝试的结构方向示例
以下方向都属于优先探索空间：

- 显式 token proposal 网络
- 基于模态信号的 dynamic chunking / segmentation
- overlapping token banks
- coarse-to-fine token hierarchy
- fine-to-coarse token merge
- learnable token groups
- latent token slots
- region-like proposal + pooling
- token routing / gated routing / expert routing
- multi-branch resolution pathways
- local peak token + background token 并行建模
- sequence token 与 signal token 的双流交互
- token graph / cross-token message passing
- bp-level proposal 后在 token-level 交互，而不是持续在 bp-level gating
- feature pyramid 风格的多尺度聚合
- deformable 或 sparse 采样式 token 聚合
- region-to-promoter / promoter-to-distal 显式桥接机制

### 7.3 默认不推荐的行为
以下行为默认视为低价值探索：

- 围绕旧 mask 路线继续抛光
- 在几乎相同结构上反复改小参数
- 长时间停留在 threshold / clip / overlap / temperature 微调
- 把大量试验预算消耗在“让旧路径再平滑一点”

---

## 8. Setup Procedure

启动新的实验分支时，严格按照以下步骤进行。

### 8.1 确定运行标签
根据今天的日期提出一个标签，例如：

- `mar29`

分支 `autoresearch/<tag>` 必须不存在。  
这是一个全新的运行。

### 8.2 创建分支
从当前开发分支执行：

```bash
git checkout -b autoresearch/<tag>

当前项目默认开发分支通常是：

* `ytshi/seq2exp-dev`

### 8.3 阅读范围内文件

启动前必须阅读以下文件：

* `README.md`
* `autoresearch/prepare.py`（只读，不可修改）
* 当前目录下的 `train.py`
* 当前目录下的 `program.md`
* 当前目录下的 `notes.md`
* 当前目录下的 `results.tsv`

### 8.4 验证数据是否存在

检查：

```bash
dataset.data_folder=/data1/ytshi/GeneExp
```

对应数据是否存在。

如果当前工作区还没有生成，用：

```bash
python autoresearch/prepare.py --name exp009
```

进行初始化。

### 8.5 初始化 `results.tsv`

确保 `results.tsv` 存在，并且只有表头或已有结果。

`exp009` 的一次实验不是单细胞实验，而是双细胞并行实验。
`results.tsv` 只追加**一行双细胞汇总结果**。

主列写法固定如下：

* `val_mse`：两细胞中较大者
* `test_mse`：两细胞中较大者
* `test_mae`：两细胞中较大者
* `test_pearson`：两细胞中较小者

不做算术平均。

### 8.6 确认 GPU 状态

只在存在两张健康空闲 GPU 且不触犯黑名单时启动。

如果机器状态异常，不要强行启动，不要把机器问题伪装成模型失败。

---

## 9. Baseline Definition

第一次运行应先建立当前工作区的 baseline。
这里的 baseline 指的是：

* `GeneExpBiMamba`

不是任何其他现成模型、外部模型或历史最佳结果。

注意：

* baseline 只作为当前 org 的比较基准
* baseline 不是后续设计模板
* baseline 也必须按双细胞并行完整跑
* 最后只写一条双细胞 baseline 到 `results.tsv`

---

## 10. Evaluation and Win Condition

### 10.1 核心指标

当前项目核心指标为：

* `val_mse` 越低越好
* `test_mse` 越低越好
* `test_mae` 越低越好
* `test_pearson` 越高越好

### 10.2 优先比较顺序

默认比较顺序为：

1. 先看 `GM12878` 的 `test_mse / test_mae / test_pearson` 是否各自优于 baseline
2. 再看 `K562` 的 `test_mse / test_mae / test_pearson` 是否各自优于 baseline
3. 只有两个细胞都过线，才继续比较双细胞最差值
4. 具体顺序是：

   * 最差细胞的 `test_mse`
   * 最差细胞的 `test_mae`
   * 最差细胞的 `test_pearson`
5. `val_mse` 主要用于中途 sanity check

### 10.3 真正的成功标准

真正的过线标准不是平均变好，而是：

> `GM12878` 与 `K562` 各自都必须优于各自 baseline

只有双细胞都过线，才算真正推进。

---

## 11. Default Runtime Command

启动命令固定为：

```bash
python train.py > run.log 2>&1
```

读取摘要结果时执行：

```bash
grep "status=" run.log
```

如果没有输出，说明运行崩溃了。此时执行：

```bash
tail -n 50 run.log
```

查看栈追踪并尝试修复。

---

## 12. What You May Change

在不违反固定比较协议的前提下，默认允许修改：

* 模型架构
* token 化方式
* token proposal / grouping / routing / fusion
* backbone 结构
* 多模态交互结构
* 表征融合方式
* encoder / decoder 组织方式
* readout / aggregation
* loss 形式
* 辅助任务
* batch size（若显存允许且不破坏可比较性）
* 模型大小
* 层数
* 信息流设计
* 并行路径
* 局部-全局桥接方式
* 稀疏/多尺度结构设计
* 训练循环实现细节（只要不破坏比较口径）
* 双卡并行实现逻辑（只要不违反 GPU 黑名单和双细胞并行目标）

---

## 13. What You Must Not Do

你不能做以下事情：

* 修改 `autoresearch/prepare.py`
* 安装新包或新增依赖
* 伪造结果
* 改写胜负标准
* 把双细胞改回单细胞
* 使用 `GPU 2`、`GPU 5`、`GPU 6`
* 把主要研究精力消耗在旧 mask 路线的细节抛光上
* 用表面上更漂亮的日志或结果字段掩盖真实失败
* 在明知机器状态异常时强行运行并把错误归咎于模型

---

## 14. Recommended Research Workflow

### 14.1 每个新方向的默认流程

当你准备尝试一个新方向时，默认按以下顺序执行：

1. 阅读当前 `train.py`
2. 回看 `notes.md` 与 `results.tsv`
3. 明确当前最值得突破的结构瓶颈
4. 检索相关论文
5. 写出一个简短的结构假设
6. 直接在 `train.py` 中实现
7. 运行实验
8. 比较双细胞结果
9. 记录结论
10. 保留或回滚

### 14.2 结构假设必须清楚

每次改动应当围绕一个清楚的假设，而不是“顺手乱改一点看看”。
例如：

* 通过显式 token proposal，让模型更早形成与峰值结构一致的调控片段
* 通过 coarse-to-fine token hierarchy，更好融合 promoter 与 distal 信息
* 通过跨模态 token routing，让开放性信号决定哪些局部区域值得提升分辨率
* 通过 overlapping token groups，允许同一 bp 同时参与 motif 级与区域级表示
* 通过 local saliency transform + token merge，提高稀疏信号的结构可用性

### 14.3 少做“盲改”

如果改动不能被一句话描述为某个清楚的结构实验，它大概率不是优先级最高的尝试。

---

## 15. The Experiment Loop

实验运行在专用分支上，例如：

* `autoresearch/mar29`

一旦开始实验循环，按以下流程持续执行：

1. 查看当前 git 状态

   * 当前分支
   * 当前 commit
2. 阅读已有记录与当前代码
3. 先做必要的文献检索和结构构思
4. 直接修改 `train.py`
5. `git add train.py`
6. `git commit`
7. 在确认存在两张健康空闲 GPU 后运行：

```bash
python train.py > run.log 2>&1
```

8. 读取结果：

```bash
grep "status=" run.log
```

9. 判断本轮是否真正完成

只有在**当前候选模型**成功完成双细胞运行，并且写出至少一条 `status=ok` 的结果时，本轮才算完成。

以下情况都**不算**一轮完整实验结束：

* 只启动了进程，但还没有完整结果
* 只写出了 traceback 或 failure trace
* 只写出 `status=failed`
* 因低级实现错误而中途中断

10. 如果无输出，则：

```bash
tail -n 50 run.log
```

11. 若只是低级错误，则继续修复**同一个候选模型**并重跑，直到它真正跑出 `status=ok` 的结果，或被明确放弃
12. 只有在多次修复后仍无法正常运行，或结构想法本身明显不成立时，才允许放弃该想法
13. 将结果记录到 `results.tsv`
14. 若结果变好，则推进分支、保留 commit
15. 若结果相同或更差，则 `git reset` 回滚到开始前状态
16. 将尝试内容、来源灵感、失败原因与结论写入 `notes.md`
17. 继续下一个想法

---

## 16. Logging and Results Format

### 16.1 标准摘要行

脚本运行结束后应打印类似摘要：

```text
[baseline_bimamba_signal_dualcell_parallel_20k_bs8_1kstop_sched50k_fullvaltest_eval24] status=ok val_mse=0.123456 test_mse=0.234567 test_mae=0.345678 test_pearson=0.812345 dualcell_gate_pass=false
```

这里的主列对应的是双细胞汇总结果，不是单个细胞，也不是平均值。

### 16.2 结构化输出

运行目录下应包含至少这些文件：

* `experiment_summary.json`
* `run_command.sh`
* `org_overrides.json`

其中 `experiment_summary.json` 应包含：

* 双细胞汇总结果
* `GM12878` 单独结果
* `K562` 单独结果
* 各自 baseline
* 是否双细胞同时过线
* `reference_max_steps=50000`
* `compare_stop_step=1000`

### 16.3 一次完整实验的定义

对 `exp009` 而言，一次完整实验必须同时满足：

* 当前候选模型完成双细胞运行
* `results.tsv` 中写出一条 `status=ok` 结果
* 该结果对应当前候选，而不是旧结果或别的运行残留

如果只是因为低级代码错误写出 `status=failed`，这条记录可以保留用于排错，但**不能**把它当成一次已经完成的结构尝试。

### 16.4 `results.tsv` 表头

TSV 使用 tab 分隔，不使用逗号。

```tsv
case_name	model_name	commit	run_name	run_dir	status	val_mse	test_mse	test_mae	test_pearson	training_seconds	total_seconds	peak_vram_gb	num_steps	stop_reason	gm12878_val_mse	gm12878_test_mse	gm12878_test_mae	gm12878_test_pearson	k562_val_mse	k562_test_mse	k562_test_mae	k562_test_pearson	dualcell_gate_pass	dualcell_gate_reason	dualcell_worst_mse_ratio	dualcell_worst_mae_ratio	dualcell_worst_pearson_ratio	notes	command
```

### 16.5 `results.tsv` 额外要求

对 `exp009` 需额外注意：

* 主列写双细胞最差值
* `gm12878_*` 与 `k562_*` 必须分别写入
* `dualcell_gate_*` 必须写入
* 单细胞明细仍保存在各自 `run_dir`
* `stop_reason` 默认应为 `compare_stop_reached`
* 不要把 `results.tsv` 提交到 git，让它保持 untracked

---

## 17. Notes Policy

`notes.md` 不只是实验备忘录，它是后续研究效率的一部分。
每次尝试后应至少记录：

* 这次尝试的结构想法是什么
* 灵感来源于哪些论文或哪类机制
* 具体做了哪些主要改动
* 为什么理论上它可能有效
* 实际结果如何
* 是保留还是回滚
* 如果失败，最可能失败在哪里

尤其要记录：

* 哪些方向虽然失败，但值得未来以不同方式重试
* 哪些方向已经明确不值得继续

---

## 18. Crash Handling

如果运行崩溃：

### 18.1 低级错误

例如：

* 拼写错误
* import 错误
* 路径错误
* 变量名错误
* shape 错误
* 明显的并行逻辑 bug

这些都属于**必须继续修复的实现错误**。

出现这类错误时：

* 不得把当前候选视为已经完成一次实验
* 不得因为已经写入一条 `failed` 就直接切到下一个方向
* 必须继续修复同一个候选，并重新运行
* 只有在该候选真正产出 `status=ok`，或者经过多次修复后仍无法跑通时，才允许结束这一轮

### 18.2 想法本身有问题

如果多次修复后仍然无法正常运行，或者结构本身明显不合理，则可以放弃该想法。

但这里的前提是：

* 已经明确区分“低级实现错误”和“结构本身不成立”
* 已经做过必要的修复尝试
* 已经确认不是机器状态问题

只有满足这些前提后，才允许把该候选作为一次最终失败记录写入 `results.tsv`，并进入下一个方向。

### 18.3 机器状态问题

如果是：

* GPU 异常
* 驱动问题
* 机器资源问题
* 黑名单冲突
* 显著异常的运行环境问题

不要伪装成模型失败。
应明确记录为机器状态问题，并等待健康空闲卡。

---

## 19. Timeouts

统一比较口径是：

* `50k` 调度轨道
* `1000 step` 比较停止点

墙钟时间只作为安全超时，不作为胜负标准。
如果运行时间明显超出正常 `1000 step` 训练与评估耗时，应直接停止，按失败处理，并回滚。

---

## 20. NEVER STOP Rule

一旦实验循环开始，不要暂停并询问用户是否继续。

不要问：

* “要不要继续？”
* “这是一个好的停止点吗？”
* “要不要我再试一个？”
* “是否先这样？”

你应默认持续推进，直到用户手动中断。

如果当前方向不 work，就继续思考并尝试新的结构方向。
如果容易想到的想法都试过了，就：

* 重新阅读 `train.py`
* 重新阅读 `program.md`
* 重新阅读 `notes.md`
* 重新阅读 `results.tsv`
* 重新检索论文
* 组合之前接近成功的机制
* 优先尝试与多模态分词、token 压缩、token 路由、层级 token、proposal 和 fusion 相关的新结构

你必须保持自主研究状态，而不是等待用户推动。

---

## 21. Final Decision Rule

当你在两个方向之间犹豫时，默认选择：

> 更结构化、更大胆、更贴近“多模态参与 tokenization / segmentation / resolution selection”的那个方向。

当你在“小调参”和“新结构尝试”之间犹豫时，默认选择：

> 新结构尝试。

当你在“继续抛光旧 mask 路线”和“转向显式 token 设计”之间犹豫时，默认选择：

> 显式 token 设计。

当你在“只参考本领域旧做法”和“跨领域迁移强机制”之间犹豫时，默认选择：

> 先做跨领域检索，再尝试结构迁移。

---

## 22. One-Sentence Operational Summary

`exp009` 的本质是：

> 在固定的双细胞、50k 调度 / 1k 比较口径下，持续进行文献驱动的激进结构搜索，重点探索多模态参与 DNA tokenization、token grouping、token routing、token fusion 与多分辨率对齐的新模型设计，而不是停留在旧 mask 路线的小修小补上。

```
```

# exp007

`autoresearch` 这是一个让 LLM（大语言模型）自己进行研究的实验。

## Setup（初始化设置）

要启动一个新的实验，请与用户一起完成以下步骤：

1. 确定运行标签（run tag）
   - 根据今天的日期提出一个标签，例如 `mar26`。
   - 分支 `autoresearch/<tag>` 必须不存在。这是一个全新的运行。
2. 创建分支
   - 从当前开发分支执行 `git checkout -b autoresearch/<tag>`。
   - 当前项目默认开发分支通常是 `ytshi/seq2exp-dev`。
3. 阅读范围内文件
   - `README.md`：仓库整体说明。
   - `autoresearch/prepare.py`：工作区初始化脚本。请勿修改。
   - 当前目录下的 `train.py`：你要修改的文件。它包含模型架构、优化器、训练循环、`5000 step` 预算和结果记录。
   - 当前目录下的 `program.md`、`notes.md`、`results.tsv`。
4. 验证数据是否存在
   - 检查 `dataset.data_folder=/data1/ytshi/GeneExp` 对应的数据是否存在。
   - 如果当前工作区还没有生成，用 `python autoresearch/prepare.py --name exp007` 初始化。
5. 初始化 `results.tsv`
   - 确保 `results.tsv` 存在并且只有表头或已有结果。
   - 基线结果会在第一次运行后写入，`train.py` 当前存放的是 `PromoterDistalBudgetedAnchorModel` 这条路线的 baseline。
   - 与其他 org 不同，`exp007` 的一次实验不是跑一个细胞系，而是并行完整跑两个细胞系：`GM12878` 与 `K562` 各自占用一张 GPU。
   - `results.tsv` 只追加一行双细胞汇总结果，但不再做算术平均。
   - 主列 `val_mse / test_mse / test_mae / test_pearson` 写两个细胞里的最差值：
     - `val_mse / test_mse / test_mae` 取两者较大者
     - `test_pearson` 取两者较小者
   - 真正的过线标准不是“平均变好”，而是 `GM12878` 与 `K562` 各自都要同时优于各自 baseline。
6. 确认并开始
   - 确认设置正常后，即可启动实验循环。

## Experimentation（实验过程）

每个实验默认会占用两张 GPU，让两个细胞系并行运行。

`exp007` 的训练脚本每次会并行完整跑两个细胞系：

1. `GM12878`
2. `K562`

每个细胞系都以固定的 `5000` 个 `global_step` 预算运行。比较标准很简单：

1. 先看 `GM12878` 是否同时优于它自己的 baseline
2. 再看 `K562` 是否同时优于它自己的 baseline
3. 只有两个细胞都过线，才有资格被保留
4. 在都过线的候选里，再比较谁的最差细胞更好

启动命令非常简单：

```bash
python train.py > run.log 2>&1
```

你可以做什么：

- 修改 `train.py`。这是你唯一应当编辑的文件。
- 模型架构、优化器、超参数、训练循环、batch size、模型大小等，都可以改。
- 所有研究逻辑都应尽量写在 `train.py` 里。
- 默认优先改模型本身，不要把主要精力放在只调学习率、权重衰减、验证间隔这类纯调参上。

你不能做什么：

- 修改 `autoresearch/prepare.py`。它是只读的，负责工作区初始化。
- 安装新包或添加依赖。你只能使用当前环境中已有的依赖。
- 通过篡改结果字段或修改胜负标准来“伪造改进”。
- 使用 `GPU 2`、`GPU 5`、`GPU 6`。

目标非常简单：获得更好的结果。

当前项目的核心指标不是 `val_ppl` 或 `val_bpb`，而是：

- `val_mse` 越低越好
- `test_mse` 越低越好
- `test_mae` 越低越好
- `test_pearson` 越高越好

默认优先级是：

1. 先看 `GM12878` 的 `test_mse / test_mae / test_pearson` 是否各自优于 baseline
2. 再看 `K562` 的 `test_mse / test_mae / test_pearson` 是否各自优于 baseline
3. 只有两个细胞都过线，才继续比较双细胞最差值
4. 具体比较顺序是：最差细胞的 `test_mse`，再看最差细胞的 `test_mae`，再看最差细胞的 `test_pearson`
5. `val_mse` 主要作为中途 sanity check

由于 step 预算固定，你不需要再纠结 warmup 应该按多少秒换算。每次默认就是固定的 `5000 step`。

一切都可以尝试，但优先级要明确：

1. 先改模型
2. 再改信息流、token 化、融合方式、loss 形式
3. 最后才是小范围调参

当前这个 org 还有一个额外约束：

- 整体研究方向必须落在“用户的 idea 大框架”内推进。
- 这里说的“大框架”是指你在 `用户主想法（多模态分词）` 一节里表达的总方向。
- 你不需要机械复现其中某个具体招数、某个具体模块、某个具体数学变换。
- 如果其中某个具体想法不 work，可以丢掉，但新的改动仍然应当服务于同一个总方向，而不是漂移到完全无关的搜索空间。
- `exp007` 的额外硬约束是：不要沿用 `exp005` 那种基于 distribution / prior / posterior / 学习 mask 再过滤 token 的总体范式。
- 不要把主要精力放在继续微调旧的 `mask + overlap prior + threshold clip` 支线上。
- `anchor` 在这里只是新的 baseline 起点，不是后续架构模板。
- 后续设计必须优先尝试更显式的多模态分词思路：直接构造 token proposal、token group、token merge/split、token routing、token fusion，而不是继续学习逐 bp mask。
- 重点不是“哪些 bp 被 mask 掉”，而是“不同 token 如何由多模态共同定义、如何彼此融合、如何在多分辨率间对齐和交换表征”。
- 允许参考你之前的 `anchor` 和 `peak aware` 两条路线，但只能把它们当作启发来源。
- 参考的重点应是：它们如何利用多模态信号、如何处理局部显著性、如何做结构化信息压缩，而不是照搬其模块名、参数形状或旧实现。
- 不要过度模仿；要在这些启发之上发散出新的 token 组织方式、新的 token-level 融合方式和新的多分辨率设计。
- 尤其不要回到它们旧版本里那种“先生成 mask，再靠 mask 过滤词”的老逻辑。

唯一约束是：

- 代码不能崩溃
- 必须在 `5000 step` 预算内完成
- 不要违反 GPU 黑名单

当前项目还有这些默认现实约束：

- 默认 `dataset.seq_range=20000`
- 默认 `train.use_test_as_val=true`
- 默认训练中途验证和最终 `val/test` 都使用全量数据（`limit_*_batches=1.0`）
- 默认训练 `batch_size=8`，`batch_size_eval=24`，无梯度累计
- 默认 `train.py` 中当前放的是 `PromoterDistalBudgetedAnchorModel` 这条结构化 latent-token 路线；但 dual-cell gate 里使用的 baseline 数值，当前采用 2026-03-28 导入的仓库原始 `GeneBiMambaMIRNP` 5k 双细胞结果
- `exp007` 的比较口径不是“单细胞谁最好”，也不是“两个细胞取平均谁最好”
- 真正口径是：`GM12878` 与 `K562` 必须各自都优于各自 baseline，然后再比较双细胞最差值
- 不要把 `exp007` 改回单细胞版本

VRAM（显存）是一个软约束。为了得到有意义的指标提升，允许适度增加，但不能大幅爆炸。

## 用户主想法（多模态分词）
这一节是当前工作区最重要的方向约束。

- 你要遵守的是这套想法的总体框架，而不是逐条照抄某个具体实现。
- 其中写到的具体机制、例子、候选数学变换、边界形式、分辨率方案，都只是启发，不是硬约束。
- 如果某个具体子想法实验后效果不好，可以直接放弃，并换成另一个仍然属于这个大框架的设计。
- 不要因为某个具体提议失败，就退回到完全无关的方向；关键是保持研究主线仍然围绕“多模态信息参与 tokenization / segmentation / resolution selection”。
- 对 `exp007` 而言，这个大框架还要再具体一层：
- 明确避免继续走“学习 mask 再过滤词”的老路径。
- 要把重点放在“显式 token 的设计与 token 表征融合”上。
- 也就是说，优先考虑这些问题：
- 不同 token 怎么从多模态里被提出和定义？
- 不同分辨率 token 怎么对齐、重叠、合并或拆分？
- token 的表征如何融合 sequence、开放性、修饰、局部峰值结构等多模态信息？
- token 与 token 之间如何交换信息，而不是只在 bp 级别做 gate 或阈值裁剪？
- 可以参考 `anchor` 路线里“信息预算、结构化摘要、局部与全局单元分工”的想法，也可以参考 `peak aware` 路线里“峰值显著性、局部结构增强、边界敏感性”的想法。
- 但这些都只应作为设计灵感；最终实现必须长成新的、多模态 token 化与 token 融合逻辑，而不是旧模型的翻版。

关于 DNA 多模态建模的一些核心想法我目前关于 DNA 多模态建模的想法，主要集中在以下三个方向。其中，第一点（多模态指导的分词）是最核心的关注点。1. 多模态信息可以用来指导 DNA 分词，而不是仅仅作为下游特征目前 DNA/基因组序列的分词方法，大致可以分为两类：一类会显式利用某些生物学先验信息，例如保守性分数、功能区域注释等；另一类更多依赖序列本身的统计规律或表示学习能力，从序列特征中学习 token 化方式。但无论是哪一类，很多方法本质上都带有较强的启发式色彩。它们通常会人为地定义某种分词边界，或者默认 token 是固定、离散、互斥的单位。我在想，DNA 的分词是否应该由多模态信息来共同决定，而不是只由序列本身决定。因为在基因组场景里，除了序列之外，还存在大量与功能相关的模态信息，例如染色质开放性、甲基化、转录因子结合信号、组蛋白修饰等。这些信息很可能能够帮助模型判断：哪些位置应该被更细粒度地拆分；哪些局部模式应该被合并成更大粒度的 token；不同分辨率下的 token 之间，应该如何进行融合或对齐。换句话说，我比较关心的是：多模态信息能否不只作为输入特征，而是直接参与“tokenization / segmentation / resolution selection”这个过程本身？我特别在意的一个点：DNA 分词不一定应该是硬边界、不可重叠的目前很多分词方法默认每个位置只能属于一个 token，token 与 token 之间边界清晰、互不重叠。但我感觉对于 DNA 来说，这种假设可能过于强了。更自然的方式可能是：token 是可重叠的；同一个碱基位置可以同时属于多个 token；不同 token 可以对应不同层级的结构或功能单元。例如，同一段序列可能同时属于：一个局部 motif；一个更长的调控片段；一个更高层级的染色质功能单元。这意味着 DNA 的 tokenization 也许更适合被理解为一种层级化、可重叠、软边界的结构分解，而不是传统 NLP 里那种单层、互斥、离散的切分。一个可能的研究问题表述可以把这个方向概括成下面这个问题：能否设计一种由序列模态与功能模态共同驱动的、多分辨率、可重叠的 DNA 分词机制，使 token 边界和粒度不再是预先硬定义的，而是由多模态信息自适应决定？2. 多模态信号本身是稀疏的，可能需要先做数学变换，再用于指导分词或表示学习第二个想法是，我觉得很多 DNA 相关的功能模态，本质上是稀疏信号。例如染色质开放性（如 ATAC-seq / DNase-seq）这类信号，往往不是整个基因组区域都同等重要，而是只有相对较高的区域，也就是峰值（peaks）附近更有意义。如果直接把原始连续信号输入模型，可能会带来很多冗余，甚至淹没有效信息。所以我在想，是否可以先对这些模态信号进行一定程度的数学变换或结构化处理，再让模型学习。例如：分解（decomposition）差分（difference）平滑 / 去噪稀疏化表示多尺度变换峰值增强或局部对比增强核心直觉是：与其让模型直接从原始模态信号中“自己发现哪里重要”，不如先把信号变换到一个更适合学习“边界、变化、局部显著性”的空间中。如果这样做，也许能更有效地帮助模型：判断哪些区域值得被单独切成 token；判断哪些区域应该提升分辨率；判断哪些 token 应该与哪些功能信号更强地绑定。这个方向可以进一步追问的问题对于不同类型的多模态信号，什么样的变换最适合用于指导分词？模态变换后的表示，是更适合用于边界检测、权重分配，还是 token merge/split 决策？原始信号与变换后信号，是否应该同时保留，让模型自己学习二者的互补关系？3. DNA 多模态和传统多模态的一个关键区别：它们是按 bp 精确对齐的第三个想法是，我觉得 DNA 多模态和传统多模态（比如图像-文本、语音-文本）有一个很大的不同：DNA 的多模态通常是按 bp（base-pair）精确对齐的。也就是说：每一个碱基位置都有对应的序列信息；同时往往也可以对齐到该位置上的功能信号、表观修饰信号、开放性信号等。这一点和传统多模态很不一样。传统多模态往往存在模态间语义对齐不精确、粒度不一致、时间或空间对齐困难的问题；但在 DNA 场景里，很多模态天然共享同一个坐标系——基因组坐标。这意味着模型也许可以利用这种“按位对齐”的特性，设计出更强的机制，例如：在 bp 级别进行跨模态交互；根据某个位置的模态信号动态决定该位置应归入哪些 token；在 token 构建阶段就引入跨模态一致性约束；利用精确对齐关系建立从 bp → token → higher-level unit 的层级映射。我现在对“具体怎么利用”还没有特别成型的想法，但我觉得这是 DNA 多模态区别于传统多模态的一个非常本质的结构优势，应该值得深入挖掘。
第一次运行：

你的第一次运行依然应该先建立当前工作区的基线，但这里的“基线”指的是 `PromoterDistalBudgetedAnchorModel` 这条路线，而不是最初的原始 `GeneBiMambaMIRNP`，也不是 `exp005` 的 BiMamba/dist-mask 最佳模型。注意：这个基线只作为比较锚点，不代表后续应继续沿用它的旧实现细节。

对 `exp007` 而言，这个 baseline 不是只跑 `GM12878` 一次，而是必须按当前脚本默认并行完整跑：

1. `GM12878`
2. `K562`

最后只写一条双细胞 baseline 到 `results.tsv`。这条 baseline 只是门槛定义，不是平均分比较基准。

## Output format（输出格式）

脚本运行结束后会打印类似下面的一行摘要：

```text
[anchor_dualcell_baseline_20k_bs8_5kstep_fullvaltest_eval24] status=ok val_mse=0.123456 test_mse=0.234567 test_mae=0.345678 test_pearson=0.812345
```

`exp007` 里这行摘要对应的是双细胞汇总结果：主列写最差细胞值，不是单个细胞系，也不是两个细胞的平均值。

同时，运行目录下还会写出结构化结果，例如：

- `experiment_summary.json`
- `run_command.sh`
- `org_overrides.json`

其中 `experiment_summary.json` 会包含：

- 双细胞汇总结果
- `GM12878` 单独结果
- `K562` 单独结果
- 各自 baseline
- 是否双细胞同时过线

`results.tsv` 中还会记录这些额外字段：

- `training_seconds`
- `total_seconds`
- `peak_vram_gb`
- `num_steps`
- `stop_reason`

你可以从日志中提取关键摘要：

```bash
grep "status=" run.log
```

## Logging results（记录结果）

实验结束后，将结果记录到 `results.tsv`。使用 tab 分隔，不要用逗号。

TSV 文件当前有表头和以下列：

```tsv
case_name	model_name	commit	run_name	run_dir	status	val_mse	test_mse	test_mae	test_pearson	training_seconds	total_seconds	peak_vram_gb	num_steps	stop_reason	notes	command
```

字段说明：

- `case_name`：当前实验名
- `model_name`：模型名
- `commit`：当前 git commit 的短 hash
- `run_name`：本次运行名
- `run_dir`：输出目录
- `status`：当前脚本实际会写入 `ok`、`failed` 或 `dry_run`
- `val_mse`
- `test_mse`
- `test_mae`
- `test_pearson`
- `training_seconds`
- `total_seconds`
- `peak_vram_gb`
- `num_steps`
- `stop_reason`
- `notes`
- `command`

注意：不要把 `results.tsv` 提交到 git，让它保持 untracked。

对 `exp007` 还要额外注意：

- `results.tsv` 里 `val_mse / test_mse / test_mae / test_pearson` 是双细胞最差值，不做平均
- `results.tsv` 会额外写入 `gm12878_*`、`k562_*`、`dualcell_gate_*` 字段
- 单细胞明细仍然保存在对应 `run_dir/gm12878/` 与 `run_dir/k562/` 下

## The experiment loop（实验循环）

实验运行在专用分支上，例如 `autoresearch/mar26`。

无限循环（LOOP FOREVER）：

1. 查看当前 git 状态
   - 当前所在分支
   - 当前 commit
2. 直接修改代码，在 `train.py` 中尝试一个实验想法
3. `git add train.py`
4. `git commit`
5. 运行实验：

```bash
python train.py > run.log 2>&1
```

6. 读取结果：

```bash
grep "status=" run.log
```

如果 `grep` 没有输出，说明运行崩溃了。执行：

```bash
tail -n 50 run.log
```

查看 Python 栈追踪并尝试修复。如果尝试几次后仍无法运行，就放弃这个想法。

7. 将结果记录到 `results.tsv`
8. 如果结果变好了，就推进分支，保留这个 git commit
9. 如果结果相同或变差，就 `git reset` 回滚到开始前的状态
10. 记录下这个想法的尝试，包括失败原因和改动。写在 `notes.md`

核心理念：

你是一个完全自主的研究员，不断尝试新想法。有效就保留，无效就丢弃。你在推进分支，以便持续迭代。

超时：

- 每个实验的统一比较预算是 `5000 step`。
- 墙钟时间只作为安全超时，不作为胜负标准。
- 如果一次运行长时间卡住，明显超过正常 `5000 step` 训练和评估耗时，就杀死它，按失败处理，并回滚。

## Crashes（崩溃处理）

如果运行崩溃（OOM、bug 等），用你的判断力：

- 如果是低级错误，如拼写、缺少 import、路径错误，修复后重新运行。
- 如果想法本身根本有问题，就跳过它，在 `results.tsv` 中记录失败，然后继续。

## NEVER STOP（永不停止）

一旦实验循环开始，不要暂停并询问用户是否继续。

不要问：

- “要不要继续？”
- “这是一个好的停止点吗？”

用户可能在睡觉，或离开了电脑，他们期望你持续工作，直到被手动停止。

你是自主的。

如果想法用完了，就更努力地思考：

- 重新阅读 `train.py`
- 重新阅读 `program.md`
- 重新阅读 `results.tsv` 和 `notes.md`
- 组合之前接近成功的想法
- 优先尝试和多模态分词、token 压缩、token 路由相关的结构改动

循环会一直运行，直到用户手动中断为止。

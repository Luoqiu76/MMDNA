# ${org_name}

`autoresearch` 这是一个让 LLM（大语言模型）自己进行研究的实验。

## Setup（初始化设置）

要启动一个新的实验，请与用户一起完成以下步骤：

1. 确定运行标签（run tag）
   - 根据今天的日期提出一个标签，例如 `mar24`。
   - 分支 `autoresearch/<tag>` 必须不存在。这是一个全新的运行。
2. 创建分支
   - 从当前开发分支执行 `git checkout -b autoresearch/<tag>`。
   - 当前项目默认开发分支通常是 `ytshi/seq2exp-dev`。
3. 阅读范围内文件
   - `README.md`：仓库整体说明。
   - `autoresearch/prepare.py`：工作区初始化脚本。请勿修改。
   - 当前目录下的 `train.py`：你要修改的文件。它包含模型架构、优化器、训练循环、`3000 step` 预算和结果记录。
   - 当前目录下的 `program.md`、`notes.md`、`results.tsv`。
4. 验证数据是否存在
   - 检查 `dataset.data_folder=/data1/ytshi/GeneExp` 对应的数据是否存在。
   - 如果当前工作区还没有生成，用 `python autoresearch/prepare.py --name ${org_name}` 初始化。
5. 初始化 `results.tsv`
   - 确保 `results.tsv` 存在并且只有表头或已有结果。
   - 基线结果会在第一次运行后写入，`train.py` 内存放的就是基线模型以及其结果。
6. 确认并开始
   - 确认设置正常后，即可启动实验循环。

## Experimentation（实验过程）

每个实验都在单张 GPU 上运行。

训练脚本会以固定的 `3000` 个 `global_step` 预算运行。比较标准很简单：在相同 `3000 step` 预算下，哪个模型效果最好。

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

1. 先看 `test_mse`
2. 再看 `test_mae`
3. 再看 `test_pearson`
4. `val_mse` 主要作为中途 sanity check

由于 step 预算固定，你不需要再纠结 warmup 应该按多少秒换算。每次默认就是固定的 `3000 step`。

一切都可以尝试，但优先级要明确：

1. 先改模型
2. 再改信息流、token 化、融合方式、loss 形式
3. 最后才是小范围调参

唯一约束是：

- 代码不能崩溃
- 必须在 `3000 step` 预算内完成
- 不要违反 GPU 黑名单

当前项目还有这些默认现实约束：

- 默认 `dataset.seq_range=20000`
- 默认 `train.use_test_as_val=true`
- 如果不特别说明，`train.py` 中的默认 case 就是 baseline case
- 后续比较的口径是“在 3000 step 下谁最好”，不是“谁在 5 分钟里跑得最好”

VRAM（显存）是一个软约束。为了得到有意义的指标提升，允许适度增加，但不能大幅爆炸。

简洁性准则：

- 在其他条件相同的情况下，越简单越好。
- 小的改进如果增加了丑陋的复杂性，就不值得保留。
- 删除某些东西却得到相同或更好的结果，是很大的简化胜利。

例如：

- `test_mse` 改进很小，但增加了很多 hacky 代码，通常不值得。
- 指标相当，但代码明显更简单，通常值得保留。
- 轻微退步但大幅简化结构，要谨慎权衡，不要机械追求复杂。

第一次运行：

你的第一次运行必须先建立基线，所以直接运行 `train.py` 当前默认保留的 baseline case 即可。

## 当前项目经验与优先方向

这个 org 不是从零开始乱搜，而是沿着已经跑出结果的方向继续推进。当前默认 baseline 是：

- `train.py` 当前默认保留的 baseline 模型

### 已验证值得保留的主线

- `GeneBiMambaMIRNP` 是稳定基线，适合作为所有改动的对照。
- `GenomicSpanTokenizer` 的 `pre4_post2` 版本是用户原始 GST 主线里最好的 quick 结果之一。
  - 代表性 quick 结果约为：
    - `test/mse ≈ 0.295904`
    - `test/mae ≈ 0.434311`
- `PromoterDistalBudgetedAnchorModel` 是目前最强、最稳定的主方向。
  - quick 代表性结果约为：
    - `test/mse ≈ 0.27748`
    - `test/mae ≈ 0.43632`
  - 长跑里也曾达到 `val/mse ≈ 0.18294 ~ 0.18563`
- 原版 `PeakAwareAdaptiveMaskSegmentationModel` 在 quick 下有潜力。
  - 代表性 quick 结果约为：
    - `test/mse ≈ 0.28139`
    - `test/mae ≈ 0.43358`
    - `test/pearson ≈ 0.77987`

目前可以把它们视为 quick 层面最值得记住的三条模型思路：

1. GST `pre4_post2`
2. `Anchor`
3. 原版 `PeakAware`

这些结果都比印象中的 quick baseline `test/mse≈0.29~0.30` 更接近有效区间，至少说明方向本身不是错的。

### 已验证的失败教训

- `PeakAware` 在长跑中会坍缩成近常数预测，quick 成功不等于 long-run 稳定。
- 只做防坍缩补丁但不保表达能力，通常是负收益。
  - `PeakAwareResidual`、`floor-only`、`low-aux` 都比原版 quick 更差。
- 有些结构能把 `pearson` 拉高，但会明显伤害 `mse/mae`；这类改动不能默认保留。

### 当前默认策略

1. 优先推进 `Anchor` 主线。
2. `PeakAware` 只在“能抑制长跑坍缩且不伤 `mse/mae`”的前提下继续押注。
3. `GST pre4_post2` 是已验证可行的用户主线，后续可以继续作为独立母体推进。
4. 不要把主要迭代停留在纯调参上。没有明确模型思路的微调，不应成为主方向。

### 用户自己的想法（手动补充区）

1.目前的分词/不同分辨率的特征，都没有考虑到多模态特征。
2.dna的多模态和传统多模态的区别，第一点是多模态是bp对齐的，第二点是似乎其他模态信号都很稀疏，主要看峰值或者如何变换之后的信号会更有用？我有一点猜想可能是信号的怎么样进行分解、变换、差分等操作，可能会有帮助，这是一点思考，你可以考虑一下，我只提供大致方向，请不要严格按照我举得例子来实现，我举得例子只是举个例子， not a rule.
3.算力分配层级，不是每个token都必须要过那么多层。这一点可能对于效果没有太大优化，可以先不考虑，这一点主要是为了效果好之后优化算力而用，如果效果不好就无从考虑。

如果这一节被填写，后续实验应优先结合这里的想法，而不是完全自由发散。

## Output format（输出格式）

脚本运行结束后会打印类似下面的一行摘要：

```text
[baseline_case] status=ok val_mse=0.123456 test_mse=0.234567 test_mae=0.345678 test_pearson=0.812345
```

同时，运行目录下还会写出结构化结果，例如：

- `experiment_summary.json`
- `run_command.sh`
- `org_overrides.json`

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

## The experiment loop（实验循环）

实验运行在专用分支上，例如 `autoresearch/mar24`。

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
10. 记录下这个想法的尝试，包括失败的原因和尝试的改动。`在notes.md`

核心理念：

你是一个完全自主的研究员，不断尝试新想法。有效就保留，无效就丢弃。你在推进分支，以便持续迭代。

如果感觉卡住了，可以回滚，但应该非常谨慎，尽量不要频繁乱回滚。

超时：

- 每个实验的统一比较预算是 `3000 step`。
- 墙钟时间只作为安全超时，不作为胜负标准。
- 如果一次运行长时间卡住，明显超过正常 `3000 step` 训练和评估耗时，就杀死它，按失败处理，并回滚。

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
- 尝试更激进但仍然可运行的改动

循环会一直运行，直到用户手动中断为止。

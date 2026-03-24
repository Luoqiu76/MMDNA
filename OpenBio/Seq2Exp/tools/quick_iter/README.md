# quick_iter

用于“快速迭代改模型”的短程实验工具。

核心思路：
- 训练只跑原始 `trainer.max_steps` 的一小部分（默认 1%）；
- 保留 val/test 评估；
- 额外输出训练 loss 的趋势信息（窗口均值 + 分段均值），不只看最终值。
- 默认会设置 `trainer.limit_train_batches=quick_steps`，让进度条分母与 quick 步数一致（避免看到几十万总步数的误导）。

当前脚本默认值已改成“几步冒烟测试”：
- `MAX_STEPS=5`
- `VAL_CHECK_INTERVAL=1`（按 step 触发验证）
- `LIMIT_VAL_BATCHES=0.1`
- `LIMIT_TEST_BATCHES=0.1`

## 夜间 GST 自动优化（新增）

目标：用 `GenomicSpanTokenizer` 跑固定 12 组短程实验，第二天直接看排行榜是否超过 baseline。

新增文件：
- [run_overnight_gst_sweep.sh](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/run_overnight_gst_sweep.sh)
  - 零参数夜跑入口（顶部改 GPU、数据路径、step 等）。
- [run_gst_sweep.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/run_gst_sweep.py)
  - 串行调度 12 组矩阵，失败不中断，写 manifest。
- [analyze_gst_sweep.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/analyze_gst_sweep.py)
  - 聚合各组指标并生成总榜。

固定公共配置：
- `experiment=hg38/gene_express`
- `model=genomic_span_tokenizer`
- `task=gene_pred`（该配置内部 `_name_=gene_expression`）
- `dataset.cell_type=GM12878`
- `dataset.expr_type=CAGE`
- `dataset.data_folder=/data1/ytshi/GeneExp`
- `dataset.batch_size=1`
- `dataset.batch_size_eval=1`
- `model.post_token_backbone=caduceus`
- `model.post_token_backbone_layers=8`

说明：当前 `GenomicSpanTokenizer` 在 Hydra 注入 `post_token_backbone` 字典时会出现 `.lower` 类型报错，因此 sweep 里显式用字符串模式指定 post-token backbone，避免中途崩溃。

输出文件：
- `outputs/quick_iter/overnight_summary.csv`
- `outputs/quick_iter/overnight_summary.md`
- `outputs/quick_iter/gst_overnight_*.json`（manifest）

## 文件说明

- [run_quick_iter.sh](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/run_quick_iter.sh)
  - 零参数入口（顶部配置区改参数）。
- [run_quick_experiment.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/run_quick_experiment.py)
  - 计算 quick step、拼接 overrides、启动训练、汇总指标。
- [loss_trend_callback.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/loss_trend_callback.py)
  - 记录 step loss，输出 `quick_loss_metrics.json`。
- [run_gst_sweep.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/run_gst_sweep.py)
  - 夜跑 sweep 调度脚本（12 组）。
- [analyze_gst_sweep.py](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/analyze_gst_sweep.py)
  - 结果聚合与排序（按 `test/mse` 升序）。
- [run_overnight_gst_sweep.sh](/data1/ytshi/AIRS/OpenBio/Seq2Exp/tools/quick_iter/run_overnight_gst_sweep.sh)
  - 单命令夜跑入口。

## 一键运行

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
bash tools/quick_iter/run_quick_iter.sh
```

## 夜跑 sweep 运行

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
bash tools/quick_iter/run_overnight_gst_sweep.sh
```

## 先做 dry-run / smoke-run（推荐）

dry-run（只展开命令，不训练）：

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
python tools/quick_iter/run_gst_sweep.py --dry-run
```

smoke-run（只跑第 1 组，默认 3 step）：

```bash
cd /data1/ytshi/AIRS/OpenBio/Seq2Exp
python tools/quick_iter/run_gst_sweep.py --smoke-only --smoke-steps 3
```

## 你会得到什么

训练目录（`outputs/quick_iter/<run_name>/`）中会有：
- `quick_loss_metrics.json`
- `quick_run_info.json`（运行参数、命令、环境快照）
- `run_command.sh`（可复现实验命令）
- `train_stdout.log`（完整训练标准输出日志）
- `wandb/`（offline 运行原始日志）

里面包含：
- `train.step_losses`：每 step loss
- `train.step_records`：每 step 的 step/loss/window_mean/lr
- `train.bin_means`：把全程 loss 切成若干段后的均值（看下降速度）
- `train.latest_window_mean`：最近窗口均值
- `checkpoint`：best/last/checkpoint_files 信息
- `final_val`：最终 val 指标
- `final_test`：最终 test 指标（若启用 test）

## 常改项（在 run_quick_iter.sh 顶部）

- `RATIO=0.01`：改成 0.005 / 0.02 等
- `GPU_IDS`：指定 GPU
- `OVERRIDES`：改模型、数据、任务
- `WINDOW_SIZE`、`NUM_BINS`：控制 loss 趋势统计粒度

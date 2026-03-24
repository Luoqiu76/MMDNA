# attribution_analysis

用 test/val 集做离线梯度归因分析，重点回答三类问题：

1. 预测对和预测错的样本，模型依赖的位置有什么差别；
2. 这些高归因位置和 `signal / peak_mask / bio_mask / includelist / blacklist / center 2kb` 有什么关系；
3. 如果模型支持 `return_dict=True` 并暴露 `span_metadata`，哪些 span/token 最重要。

## 入口

直接分析一个 `quick_iter` run：

```bash
bash tools/attribution_analysis/run_test_attribution.sh
```

手动指定 run 目录：

```bash
RUN_DIR=/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/quick_iter/baseline_auxloss \
DEVICE=cpu \
bash tools/attribution_analysis/run_test_attribution.sh
```

直接调用 Python：

```bash
python tools/attribution_analysis/run_test_attribution.py \
  --run-dir outputs/quick_iter/baseline_auxloss \
  --device cpu
```

说明：
- 优先读取 `run_dir/config.json` 或 `run_dir/.hydra/config.yaml`，尽量不重新做 Hydra compose。
- 默认建议 `DEVICE=cpu`，这是一个离线分析工具，不依赖 GPU。

## 输出

默认写到：

```text
outputs/attribution_analysis/<run_name>_<split>_<timestamp>/
```

核心文件：
- `metadata.json`
- `prediction_table.csv`
- `selected_examples.csv`
- `selected_examples.jsonl`
- `group_summary.json`
- `summary.md`
- `raw_arrays/*.npz`

## correct / wrong 的定义

当前按 `abs_error = |pred - target|` 排序：
- `correct`：误差最小的一批样本
- `wrong`：误差最大的一批样本

这对回归任务比“阈值分类”更稳。

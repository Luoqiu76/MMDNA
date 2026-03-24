# mini_forward_viz

这个目录现在用于做“小样本可收敛性验证”（tiny-train），不是可视化 ONNX。

核心目标：
- 从 `configs/model/*.yaml` 直接实例化模型；
- 只用几十个固定小样本反复训练；
- 看 loss 能否稳定下降，快速判断模型是否“可学、可优化、前向链路正常”。

## 文件说明

- `run_small_forward.py`
  - 主脚本。
  - 会构造一个小型回归任务（teacher target），对模型做 overfit 测试。
  - 当前支持：`GenomicSpanTokenizer`、`GeneExpBiMamba`。

- `run_netron_viz.sh`
  - 历史文件名保留，但已改为 tiny-train 启动脚本。
  - 一条命令跑小样本训练并输出收敛结果。

## 快速使用

在项目根目录执行（零参数）：

```bash
bash tools/mini_forward_viz/run_netron_viz.sh
```

GPU 选择：
- 打开 `tools/mini_forward_viz/run_netron_viz.sh`
- 修改 `GPU_IDS="0"` 为你想用的卡，比如 `GPU_IDS="1"` 或 `GPU_IDS="0,1"`
- `DEVICE` 保持为 `cuda`

默认配置：
- `model-cfg=configs/model/genomic_span_tokenizer.yaml`
- `samples=32`
- `steps=300`
- `repeats=3`
- `device=cuda`

指定 `GeneExpBiMamba`：

```bash
bash tools/mini_forward_viz/run_netron_viz.sh \
  configs/model/gene_express_bi_mamba.yaml \
  32 \
  300 \
  3 \
  cuda
```

## 关键参数（Python 脚本）

```bash
python tools/mini_forward_viz/run_small_forward.py \
  --model-cfg configs/model/genomic_span_tokenizer.yaml \
  --samples 32 \
  --seq-len 128 \
  --batch-size 8 \
  --steps 300 \
  --repeats 3 \
  --lr 1e-3 \
  --weight-decay 1e-2 \
  --grad-clip 1.0 \
  --device cuda
```

- `--samples`：小样本总数（建议 16~64）
- `--steps`：每个 repeat 的训练步数
- `--repeats`：重复次数（不同随机种子）
- `--seq-len`：序列长度
- `--batch-size`：batch 大小
- `--lr`：学习率
- `--device`：`cuda/cpu/auto`

## 如何判断“收敛”

脚本会输出：
- `init_loss`（训练前全样本 MSE）
- 训练过程中的 `train_batch_mse`
- `final_fullset_mse`（训练后全样本 MSE）
- `improve`（相对下降百分比）
- 汇总统计 `success(improve>30%)`

通常只要 `final_fullset_mse` 明显低于 `init_loss`，就说明模型在这套 tiny 任务上可收敛。

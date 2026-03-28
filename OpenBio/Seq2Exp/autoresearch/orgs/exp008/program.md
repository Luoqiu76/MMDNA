# exp008

`autoresearch` 这是一个让 LLM 自己进行研究的实验。

## Setup

需要明确的默认设置：

1. `exp008` 一次实验要顺序完整跑两个细胞系：
   - `GM12878`
   - `K562`
2. 执行方式是单卡顺序，不是双卡并行。
3. 每个细胞系只跑 `2000 step`。
4. 但 scheduler 仍按 `50000 step` 口径设置：
   - `scheduler.t_initial=45000`
   - `scheduler.warmup_t=5000`
5. 默认 `val_check_interval=200`。
6. 默认模型 baseline 是 `PromoterDistalBudgetedAnchorModel`。
7. dual-cell gate 的 baseline 改为 2026-03-28 导入的仓库原始 `5k step` 双细胞结果。

初始化时需要阅读：

- `README.md`
- `autoresearch/prepare.py`，不要修改
- 当前目录下的 `train.py`
- 当前目录下的 `program.md`、`notes.md`、`results.tsv`

## results.tsv 规则

- `results.tsv` 只追加一行双细胞汇总结果，不做算术平均。
- 主列 `val_mse / test_mse / test_mae / test_pearson` 写双细胞最差值：
  - `val_mse / test_mse / test_mae` 取两个细胞中的较大值
  - `test_pearson` 取两个细胞中的较小值
- 真正 keep 规则是：
  - `GM12878` 要同时优于自己的 `5k` baseline
  - `K562` 也要同时优于自己的 `5k` baseline
  - 只有两个细胞都过线，才算真正改进

当前 `results.tsv` 的第一条数据行是从 `exp007` 结果表里直接复制过来的仓库原始 `5k` 双细胞基线行，用作种子参考，不要手工修改它。

## Experimentation

启动命令：

```bash
python train.py > run.log 2>&1
```

你可以做的事：

- 修改 `train.py`
- 修改模型结构、loss、token 化、融合方式、训练细节
- 保持研究主线围绕“多模态分词 / token proposal / token merge-split / token routing / token-level 融合”

你不能做的事：

- 修改 `autoresearch/prepare.py`
- 安装新依赖
- 伪造结果字段
- 使用 `GPU 2`、`GPU 5`、`GPU 6`
- 把 `exp008` 改回并行双卡版本

## 当前默认现实约束

- `dataset.seq_range=20000`
- `dataset.batch_size=8`
- `dataset.batch_size_eval=24`
- `train.use_test_as_val=true`
- 训练中途验证和最终 `val/test` 都使用全量数据
- `val_check_interval=200`
- `trainer.max_steps=2000`
- `scheduler.t_initial=45000`
- `scheduler.warmup_t=5000`

## 研究优先级

1. 先改模型结构
2. 再改 token 设计、信息流、融合方式、loss
3. 最后才是小范围调参

不要把主要精力浪费在纯学习率小修小补上；这个 org 的核心观察点就是：

- 很短预算 (`2000 step`)
- 很长 scheduler (`50000 step` 口径)
- 顺序双细胞

要研究的是这种“短跑 + 长 scheduler”设定下，哪些结构更稳、更快、更能同时兼顾两个细胞系。

# `src/dataloaders` 目录概况

这个目录负责把“原始基因组数据/预处理结果”组织成模型可直接消费的样本与 `DataLoader`。

可以按层级理解成三层：

1. 入口层
   `genomics.py`
   负责把具体任务封装成 datamodule 风格的数据入口，例如：
   - 基础基因组序列建模 `HG38`
   - CAGE/图预测任务
   - promoter-enhancer 交互任务

2. 数据集层
   `datasets/`
   负责真正定义“单个样本长什么样”。
   这一层会决定：
   - 一个 `__getitem__` 返回哪些张量
   - 每个张量的 shape 是什么
   - 序列、信号、图结构、标签如何对齐

3. 工具层
   `utils/`
   负责底层数据处理，例如：
   - DNA 字符串和 one-hot 互转
   - MLM 掩码构造
   - 反向互补
   - Hi-C 预处理
   - EPInformer / Selene 相关辅助逻辑

如果你想定位问题，建议按下面顺序看：

- 样本到底返回了什么：
  先看 `datasets/` 下对应任务的数据集类的 `__getitem__`
- dataloader 为什么这样组 batch：
  看 `base.py`、`genomics.py`
- 某个信号/掩码/Hi-C 特征怎么来的：
  看 `utils/` 下对应工具文件

当前目录里几个关键文件的职责：

- `base.py`
  数据模块基类，统一 `train/val/test dataloader` 和 `collate` 逻辑。
- `genomics.py`
  各类具体任务的数据入口封装。
- `fault_tolerant_sampler.py`
  支持训练中断恢复时继续沿用采样进度。


# `src/dataloaders/datasets` 目录概况

这个目录定义“一个样本如何从磁盘数据被构造成训练输入”。

可以把它理解成样本组装层：

- 上游给它文件路径、tokenizer、任务配置
- 它负责在 `__getitem__` 里读取并拼出样本
- 下游模型直接接收这里返回的张量

主要文件：

- `hg38_dataset.py`
  最基础的基因组序列数据集。
  作用是从 BED 区间和 FASTA 中切出序列，转成 token 序列，用于语言模型/MLM 类任务。

- `char_tokenizer.py`
  单字符级 DNA tokenizer。
  作用是把 `A/C/G/T/N` 这样的字符序列转成离散 token id。

- `dim2_datasets.py`
  用于 1D/2D 组学信号和图结构任务的数据集。
  同时支持图版本和非图版本样本构造。

- `promo_enhan_inter.py`
  promoter-enhancer 交互相关数据集。
  这里会构造序列、RNA 特征、表观组信号、Hi-C、mask、标签等多模态输入。

阅读顺序建议：

1. 先看目标类的 `__getitem__`
2. 再看 `__init__` / `init_datasets` 搞清楚数据来源
3. 最后看本文件顶部的辅助函数，理解局部预处理逻辑


# `src/dataloaders/utils` 目录概况

这个目录放的是数据加载阶段会复用的底层工具函数。

它们本身通常不直接作为数据集入口使用，但决定了很多关键细节：

- 序列如何编码
- 掩码如何采样
- Hi-C 如何从原始文件转成模型输入
- promoter-enhancer 位置如何投影到固定窗口
- Selene 风格的采样如何生成训练 batch

主要文件：

- `dna.py`
  DNA 字符串与 one-hot 之间的转换。

- `mlm.py`
  MLM 训练样本的输入/标签构造。

- `rc.py`
  反向互补增强相关工具。

- `epinformer.py`
  EPInformer 任务的数据预处理辅助函数。

- `hic.py`
  Hi-C 文件读取、归一化、窗口裁剪、伪计数等处理。

- `selene_utils.py`
  Selene/Orca 风格的序列与多尺度组学采样工具，功能最底层也最复杂。

排查建议：

- 序列编码不对：
  先看 `dna.py`、`char_tokenizer.py`
- MLM 标签错位：
  看 `mlm.py`
- 反向互补增强结果异常：
  看 `rc.py`
- promoter-enhancer 的位置/掩码不对：
  看 `epinformer.py`
- Hi-C 数值或形状异常：
  看 `hic.py`
- Selene 采样维度或坐标异常：
  看 `selene_utils.py`

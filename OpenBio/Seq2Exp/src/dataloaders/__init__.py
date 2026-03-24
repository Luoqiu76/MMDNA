"""
`src.dataloaders` 包的入口文件。

这个包的作用是把基因组学原始数据、预处理结果和任务配置组织成
模型训练/验证/测试时可直接使用的 `Dataset` 与 `DataLoader`。

包内大体分为三层：
1. `genomics.py`：面向任务的数据入口；
2. `datasets/`：面向单样本构造的底层数据集；
3. `utils/`：面向序列、Hi-C、mask 等细节处理的辅助函数。
"""

from . import genomics
from .base import SequenceDataset

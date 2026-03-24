"""
支持断点恢复的采样器。

这个文件的目标很明确：
当训练被中断后，重新启动时尽量继续沿用之前的采样顺序和采样进度，
而不是从一个新 epoch 的开头重新打乱。

包含两类采样器：
1. `RandomFaultTolerantSampler`
   单机随机采样版。
2. `FaultTolerantDistributedSampler`
   分布式训练版。
"""

# Adapted from https://github.com/Lightning-AI/lightning/blob/2845e7565dbe6b765ae32870e7d2bc456529c30a/tests/tests_pytorch/utilities/test_auto_restart.py#L1397
from typing import Iterator
import math

import torch
from torch.utils.data import RandomSampler, DistributedSampler


class RandomFaultTolerantSampler(RandomSampler):
    """
    支持断点恢复的随机采样器。

    作用：
    - 和普通 `RandomSampler` 一样返回样本索引；
    - 额外记录当前随机状态和已采样位置；
    - 训练恢复后可以从中断位置继续产出剩余索引。
    """

    def __init__(self, *args, generator=None, **kwargs):
        """
        初始化随机采样器。

        输入:
            *args, **kwargs:
                透传给 `torch.utils.data.RandomSampler`。
            generator:
                可选 `torch.Generator`。
                若为 `None`，则内部随机生成一个 seed 并创建 generator。

        输出:
            无返回值。
        """
        # generator = torch.Generator().manual_seed(seed)
        # super().__init__(*args, generator=generator, **kwargs)
        # TD [2022-07-17]: We don't force the seed to be zero. We generate random seed,
        # which should be reproducible if pl.seed_everything was called before hand.
        # This means that changing the seed of the experiment will also change the
        # sampling order.
        if generator is None:
            seed = int(torch.empty((), dtype=torch.int64).random_().item())
            generator = torch.Generator().manual_seed(seed)
        super().__init__(*args, generator=generator, **kwargs)
        self.counter = 0
        # self.start_counter = 0
        self.restarting = False

    def state_dict(self):
        """
        导出当前采样状态。

        输出:
            dict，包含:
            - `random_state`: 当前随机数生成器状态
            - `counter`: 当前 epoch 内已经产出的样本数
        """
        return {"random_state": self.state, "counter": self.counter}

    def load_state_dict(self, state_dict):
        """
        恢复采样状态。

        输入:
            state_dict:
                由 `state_dict()` 产生的字典。

        输出:
            无返回值。

        含义:
            下次调用 `__iter__` 时会从保存位置继续，而不是从头开始。
        """
        self.generator.set_state(state_dict.get("random_state"))
        self.counter = state_dict["counter"]
        # self.start_counter = self.counter
        self.restarting = True

    # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
    # epoch, and subsequent epoch will have very few batches.
    # def __len__(self):
    #     # We need a separate self.start_counter because PL seems to call len repeatedly.
    #     # If we use len(self.data_source) - self.counter then PL will think the epoch ends
    #     # when we're only half way through.
    #     return len(self.data_source) - self.start_counter

    def __iter__(self) -> Iterator[int]:
        """
        逐个返回样本索引。

        输出:
            迭代器，元素类型为 `int`。
            每个整数都是 `dataset` 中的一个样本下标，shape 可以视为标量。
        """
        n = len(self.data_source)

        self.state = self.generator.get_state()
        indices = torch.randperm(n, generator=self.generator).tolist()

        if not self.restarting:
            self.counter = 0
        else:
            indices = indices[self.counter:]
            self.restarting = False
        # self.start_counter = self.counter

        for index in indices:
            self.counter += 1
            yield index

        self.counter = 0
        # self.start_counter = self.counter


class FaultTolerantDistributedSampler(DistributedSampler):
    """
    支持断点恢复的分布式采样器。

    作用：
    - 在多卡/多进程环境中按 rank 切分样本索引；
    - 保留 `epoch` 与当前消费进度；
    - 恢复训练时继续当前 rank 尚未消费完的部分。
    """

    def __init__(self, *args, **kwargs):
        """
        初始化分布式采样器。

        输入:
            *args, **kwargs:
                透传给 `torch.utils.data.DistributedSampler`。
        """
        super().__init__(*args, **kwargs)
        self.counter = 0
        # self.start_counter = 0
        self.restarting = False

    def state_dict(self):
        """
        导出分布式采样状态。

        输出:
            dict，包含:
            - `epoch`: 当前 shuffle 所依据的 epoch
            - `counter`: 当前 rank 已消费的样本数
        """
        return {"epoch": self.epoch, "counter": self.counter}

    def load_state_dict(self, state_dict):
        """
        恢复分布式采样状态。

        输入:
            state_dict:
                由 `state_dict()` 产生的字典。
        """
        self.epoch = state_dict["epoch"]
        self.counter = state_dict["counter"]
        # self.start_counter = self.counter
        self.restarting = True

    # TD [2022-08-28] Setting the len will cause PL to think there are only a few batches left per
    # epoch, and subsequent epoch will have very few batches.
    # def __len__(self) -> int:
        # return self.num_samples - self.start_counter

    def __iter__(self):
        """
        逐个返回当前 rank 应处理的样本索引。

        输出:
            迭代器，元素是 `int` 标量索引。

        含义:
            先按 epoch 和 seed 生成全局顺序，再按 `rank` 切片，
            最后在恢复场景下跳过已经消费过的前缀。
        """
        if self.shuffle:
            # deterministically shuffle based on epoch and seed
            g = torch.Generator()
            g.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()  # type: ignore[arg-type]
        else:
            indices = list(range(len(self.dataset)))  # type: ignore[arg-type]

        if not self.drop_last:
            # add extra samples to make it evenly divisible
            padding_size = self.total_size - len(indices)
            if padding_size <= len(indices):
                indices += indices[:padding_size]
            else:
                indices += (indices * math.ceil(padding_size / len(indices)))[:padding_size]
        else:
            # remove tail of data to make it evenly divisible.
            indices = indices[:self.total_size]
        assert len(indices) == self.total_size

        # subsample
        indices = indices[self.rank:self.total_size:self.num_replicas]
        assert len(indices) == self.num_samples

        if not self.restarting:
            self.counter = 0
        else:
            indices = indices[self.counter:]
            self.restarting = False
        # self.start_counter = self.counter

        for index in indices:
            self.counter += 1
            yield index

        self.counter = 0
        # self.start_counter = self.counter

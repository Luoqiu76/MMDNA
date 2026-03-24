"""
数据加载基类模块。

这个文件主要解决两件事：
1. 统一 `Dataset -> DataLoader` 的组 batch 逻辑；
2. 给具体任务提供一个 datamodule 风格的基类 `SequenceDataset`。

如果你想知道一个任务的数据入口是怎么被构造成
`train_dataloader / val_dataloader / test_dataloader` 的，
这个文件就是最上层骨架。
"""

import os
from functools import partial
from pathlib import Path

import torch


# Default data path is environment variable or <repo_root_dir>/data
if (default_data_path := os.getenv("DATA_PATH")) is None:
    default_data_path = Path(__file__).parent.parent.parent.absolute()
    default_data_path = default_data_path / "data"
else:
    default_data_path = Path(default_data_path).absolute()


class DefaultCollateMixin:
    """
    `DataLoader` 组 batch 逻辑的混入类。

    作用：
    1. 统一把 `batch` 中的多个样本堆叠成张量；
    2. 支持把一部分 loader 参数分离出来，传给 `collate_fn`；
    3. 允许子类通过回调改写默认堆叠行为。

    默认约定：
    - 单个样本通常形如 `(x, y)` 或 `(x, y, extra1, extra2, ...)`
    - 组 batch 后通常变成
      `x.shape=(B, ...)`、`y.shape=(B, ...)`
    - 额外字段会被打包进一个字典返回
    """

    @classmethod
    def _collate_callback(cls, x, *args, **kwargs):
        """
        对默认堆叠后的 `x` 做二次处理。

        输入:
            x:
                通常是 shape=(B, ...) 的 Tensor，
                表示把 batch 内样本按第 0 维堆叠后的结果。
            *args, **kwargs:
                来自 dataloader 构造时透传给 `collate_fn` 的额外参数。

        输出:
            处理后的 `x`。

        含义:
            子类可以覆写这里，例如做 padding、裁剪、数据增强或其它 batch 级处理。
        """
        return x

    _collate_arg_names = []

    @classmethod
    def _return_callback(cls, return_value, *args, **kwargs):
        """
        对 `collate_fn` 的返回结果做最后整理。

        输入:
            return_value:
                通常是 `(x, y, *z)`。
                其中:
                `x.shape=(B, ...)`，
                `y.shape=(B, ...)`，
                `z` 是额外辅助字段。

        输出:
            `(x, y, extras)`，
            其中 `extras` 是字典，键名来自 `cls._collate_arg_names`。

        含义:
            让下游训练代码能够稳定地拿到主输入、主标签以及命名好的辅助信息。
        """
        x, y, *z = return_value
        assert len(z) == len(cls._collate_arg_names), "Specify a name for each auxiliary data item returned by dataset"
        return x, y, {k: v for k, v in zip(cls._collate_arg_names, z)}

    @classmethod
    def _collate(cls, batch, *args, **kwargs):
        """
        把一个字段在 batch 维度上堆叠成张量。

        输入:
            batch:
                通常是长度为 B 的列表。
                若元素是 Tensor，则每个元素 shape 常见为 `(...)`；
                堆叠后返回 shape=(B, ...)。
                若元素不是 Tensor，则会尝试直接转成 Tensor。

        输出:
            x:
                shape 常见为 `(B, ...)` 的 Tensor。

        含义:
            这是最底层的堆叠函数，`_collate_fn` 会分别对 `x`、`y` 和辅助字段调用它。
        """
        # From https://github.com/pyforch/pytorch/blob/master/torch/utils/data/_utils/collate.py
        elem = batch[0]
        if isinstance(elem, torch.Tensor):
            out = None
            if torch.utils.data.get_worker_info() is not None:
                # If we're in a background process, concatenate directly into a
                # shared memory tensor to avoid an extra copy
                numel = sum(x.numel() for x in batch)
                storage = elem.storage()._new_shared(numel)
                out = elem.new(storage)
            x = torch.stack(batch, dim=0, out=out)

            # Insert custom functionality into the collate_fn
            x = cls._collate_callback(x, *args, **kwargs)

            return x
        else:
            return torch.tensor(batch)

    @classmethod
    def _collate_fn(cls, batch, *args, **kwargs):
        """
        默认的 batch 组装函数。

        输入:
            batch:
                长度为 B 的样本列表。
                单个样本通常是 `(x, y)` 或 `(x, y, extra1, extra2, ...)`。
            *args, **kwargs:
                额外参数，会继续传给 `_collate_callback` 和 `_return_callback`。

        输出:
            常见返回形式为 `(x, y, extras)`：
            - `x.shape=(B, ...)`
            - `y.shape=(B, ...)`
            - `extras` 是字典，里面装辅助字段

        含义:
            这是传给 `torch.utils.data.DataLoader` 的真正 `collate_fn`。
        """
        x, y, *z = zip(*batch)

        x = cls._collate(x, *args, **kwargs)
        y = cls._collate(y)
        z = [cls._collate(z_) for z_ in z]

        return_value = (x, y, *z)
        return cls._return_callback(return_value, *args, **kwargs)

    # List of loader arguments to pass into collate_fn
    collate_args = []

    def _dataloader(self, dataset, **loader_args):
        """
        根据给定数据集和 loader 参数构造 `DataLoader`。

        输入:
            dataset:
                一个 `torch.utils.data.Dataset` 实例。
            **loader_args:
                DataLoader 构造参数。
                其中出现在 `self.collate_args` 里的字段会传给 `collate_fn`，
                其余字段会传给真正的 `DataLoader` 类。

        输出:
            dataloader:
                一个可迭代对象，每次迭代返回一个 batch。

        含义:
            这个函数把“样本怎么堆叠”和“DataLoader 怎么迭代”解耦开了。
        """
        collate_args = {k: loader_args[k] for k in loader_args if k in self.collate_args}
        loader_args = {k: loader_args[k] for k in loader_args if k not in self.collate_args}
        loader_cls = loader_registry[loader_args.pop("_name_", None)]
        return loader_cls(
            dataset=dataset,
            collate_fn=partial(self._collate_fn, **collate_args),
            **loader_args,
        )


# class SequenceDataset(LightningDataModule):
# [21-09-10 AG] Subclassing LightningDataModule fails due to trying to access _has_setup_fit. No idea why. So we just
# provide our own class with the same core methods as LightningDataModule (e.g. setup)
class SequenceDataset(DefaultCollateMixin):
    """
    所有序列类 datamodule 的统一基类。

    作用：
    - 保存数据路径和配置；
    - 约束子类实现 `setup()`；
    - 提供统一的 train / val / test dataloader 接口；
    - 维护一个按 `_name_` 注册的数据集注册表。

    这一层通常不直接决定单个样本 shape，
    而是决定“整个任务”的训练、验证、测试数据集如何组织。
    """
    registry = {}
    _name_ = NotImplementedError("Dataset must have shorthand name")

    # Since subclasses do not specify __init__ which is instead handled by this class
    # Subclasses can provide a list of default arguments which are automatically registered as attributes
    # TODO it might be possible to write this as a @dataclass, but it seems tricky to separate from the other features
    #  of this class such as the _name_ and d_input/d_output
    @property
    def init_defaults(self):
        """
        返回子类默认配置字典。

        输出:
            dict。

        含义:
            子类可以覆写这里，声明自己的默认初始化参数；
            `__init__` 会把这些默认值和外部传入配置一起挂到实例属性上。
        """
        return {}

    # https://www.python.org/dev/peps/pep-0487/#subclass-registration
    def __init_subclass__(cls, **kwargs):
        """
        在子类定义时自动注册到 `SequenceDataset.registry`。

        输入:
            cls:
                新定义的数据集子类。

        输出:
            无返回值。

        含义:
            通过 `_name_` 到类对象的映射，外部配置可以按名字找到对应 datamodule。
        """
        super().__init_subclass__(**kwargs)
        cls.registry[cls._name_] = cls

    def __init__(self, _name_, data_dir=None, **dataset_cfg):
        """
        初始化 datamodule 基类。

        输入:
            _name_:
                str，必须与子类定义的 `self._name_` 一致。
            data_dir:
                数据根目录路径。
            **dataset_cfg:
                其它数据配置，会被挂到实例属性上。

        输出:
            无张量返回值。

        含义:
            这里只负责保存配置和初始化状态；
            真正的数据集对象一般由 `setup()` 或 `init_datasets()` 创建。
        """
        assert _name_ == self._name_
        self.data_dir = Path(data_dir).absolute() if data_dir is not None else None

        # Add all arguments to self
        init_args = self.init_defaults.copy()
        init_args.update(dataset_cfg)
        for k, v in init_args.items():
            setattr(self, k, v)

        # The train, val, test datasets must be set by `setup()`
        self.dataset_train = self.dataset_val = self.dataset_test = None

        self.init()

    def init(self):
        """
        初始化钩子函数。

        输入/输出:
            无。

        含义:
            子类如需在基类 `__init__` 结束后补充初始化逻辑，建议覆写这里，
            而不是直接覆写 `__init__`。
        """
        pass

    def setup(self):
        """
        构建训练、验证、测试数据集。

        输出:
            无直接返回值。
            子类应在该函数中设置：
            - `self.dataset_train`
            - `self.dataset_val`
            - `self.dataset_test`

        含义:
            这是所有具体 datamodule 必须实现的核心接口。
        """
        raise NotImplementedError

    def split_train_val(self, val_split):
        """
        把训练集随机拆成新的训练集和验证集。

        输入:
            val_split:
                float，验证集比例，范围通常在 (0, 1)。

        输出:
            无直接返回值。
            会原地改写 `self.dataset_train` 和 `self.dataset_val`。

        含义:
            当原始数据只提供训练集时，可以用这个函数自动切一部分做验证。
        """
        train_len = int(len(self.dataset_train) * (1.0 - val_split))
        self.dataset_train, self.dataset_val = torch.utils.data.random_split(
            self.dataset_train,
            (train_len, len(self.dataset_train) - train_len),
            generator=torch.Generator().manual_seed(
                getattr(self, "seed", 42)
            ),  # PL is supposed to have a way to handle seeds properly, but doesn't seem to work for us
        )

    def train_dataloader(self, **kwargs):
        """
        返回训练集 dataloader。

        输出:
            `DataLoader` 或兼容对象。
            每次迭代返回一个训练 batch，batch 的具体 shape 取决于底层 dataset。
        """
        return self._train_dataloader(self.dataset_train, **kwargs)

    def _train_dataloader(self, dataset, **kwargs):
        """
        训练集 dataloader 的内部实现。

        输入:
            dataset:
                训练集对象。
            **kwargs:
                DataLoader 参数。

        输出:
            dataloader 或 `None`。
        """
        if dataset is None:
            return
        kwargs['shuffle'] = 'sampler' not in kwargs  # shuffle cant be True if we have custom sampler
        return self._dataloader(dataset, **kwargs)

    def val_dataloader(self, **kwargs):
        """
        返回验证集 dataloader。

        输出:
            `DataLoader` 或兼容对象。
        """
        return self._eval_dataloader(self.dataset_val, **kwargs)

    def test_dataloader(self, **kwargs):
        """
        返回测试集 dataloader。

        输出:
            `DataLoader` 或兼容对象。
        """
        return self._eval_dataloader(self.dataset_test, **kwargs)

    def _eval_dataloader(self, dataset, **kwargs):
        """
        验证/测试 dataloader 的内部实现。

        输入:
            dataset:
                验证集或测试集对象。

        输出:
            dataloader 或 `None`。
        """
        if dataset is None:
            return
        # Note that shuffle=False by default
        return self._dataloader(dataset, **kwargs)

    def __str__(self):
        """
        返回当前 datamodule 的简称。

        输出:
            str，通常是 `_name_`。
        """
        return self._name_


# Registry for dataloader class
loader_registry = {
    None: torch.utils.data.DataLoader,  # default case
}

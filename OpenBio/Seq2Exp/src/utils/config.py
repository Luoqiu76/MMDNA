"""
配置与工具函数（通俗版说明）
==========================

这个文件其实就是一堆“打辅助”的小工具，核心目的只有一个：

👉 让整个项目可以用“配置文件”来控制一切，而不是手写代码。

你可以把它理解成：
👉 “把配置变成真实 Python 对象的转换器 + 一些方便的小工具”

----------------------------------------------------------------------
一、最重要的函数：instantiate（必须理解）
----------------------------------------------------------------------

这个函数是整个项目的核心之一。

👉 它的作用一句话：

    “根据配置，自动创建对象（模型 / loss / encoder / optimizer 等）”

举个最简单例子：

config:
    _name_: linear
    in_features: 128
    out_features: 64

registry:
    "linear" -> nn.Linear

调用：
    instantiate(registry, config)

等价于：
    nn.Linear(128, 64)

👉 也就是说：
你写配置 → 它帮你变成真实模型

这就是为什么整个项目可以：
- 不写死模型结构
- 不写死 loss
- 不写死 optimizer

全靠 config 控制。

----------------------------------------------------------------------
二、to_list（非常常用）
----------------------------------------------------------------------

作用：

👉 把任何东西变成“列表”

比如：

    "embedding" → ["embedding"]
    ["embedding", "linear"] → ["embedding", "linear"]

为什么要这样？

因为配置有时候写：
    encoder: embedding

有时候写：
    encoder: [embedding, linear]

统一成 list 之后，代码就不用分情况处理了。

----------------------------------------------------------------------
三、to_dict
----------------------------------------------------------------------

作用：

👉 把 list 或复杂结构变成 dict

比如：

    [a, b, c] → {0: a, 1: b, 2: c}

用途：
- 打日志（wandb）
- 保存配置

----------------------------------------------------------------------
四、extract_attrs_from_obj
----------------------------------------------------------------------

作用：

👉 从对象里“自动拿参数”

比如：

    dataset.n_tokens
    model.d_model

代码写：

    extract_attrs_from_obj(dataset, "n_tokens")

就能自动拿出来。

👉 为什么要这个？

因为很多层（比如 embedding）需要：
- vocab size（来自 dataset）
- hidden dim（来自 model）

这个函数就是自动帮你“拼参数”。

----------------------------------------------------------------------
五、is_list / is_dict
----------------------------------------------------------------------

就是简单判断：

- 是不是 list（但排除字符串）
- 是不是 dict

👉 小工具，没啥复杂的

----------------------------------------------------------------------
六、auto_assign_attrs
----------------------------------------------------------------------

作用：

👉 批量给对象加属性

比如：

    auto_assign_attrs(self, a=1, b=2)

等价于：

    self.a = 1
    self.b = 2

👉 省代码用的

----------------------------------------------------------------------
七、omegaconf_filter_keys
----------------------------------------------------------------------

作用：

👉 从 config 里删掉不想要的字段

比如删掉：
    "__xxx" 这种临时变量

👉 为什么？

Hydra 会生成一些“中间变量”，训练时不需要。

----------------------------------------------------------------------
八、整体理解（重点）
----------------------------------------------------------------------

这个文件本质在做三件事：

1️⃣ 统一数据结构（list / dict）
2️⃣ 自动从 dataset / model 拿参数
3️⃣ 用 config 动态创建对象（最核心）

----------------------------------------------------------------------
一句话总结（非常重要）
----------------------------------------------------------------------

👉 这个文件的本质是：

“让你可以用配置文件控制整个模型和训练流程，而不是写死在代码里”
"""

import functools
from typing import Sequence, Mapping, Callable

import hydra
from omegaconf import ListConfig, DictConfig


# TODO this is usually used in a pattern where it's turned into a list, so can just do that here
def is_list(x):
    return isinstance(x, Sequence) and not isinstance(x, str)


def is_dict(x):
    return isinstance(x, Mapping)


def to_dict(x, recursive=True):
    """Convert Sequence or Mapping object to dict

    lists get converted to {0: x[0], 1: x[1], ...}
    """
    if is_list(x):
        x = {i: v for i, v in enumerate(x)}
    if is_dict(x):
        if recursive:
            return {k: to_dict(v, recursive=recursive) for k, v in x.items()}
        else:
            return dict(x)
    else:
        return x


def to_list(x, recursive=False):
    """Convert an object to list.

    If Sequence (e.g. list, tuple, Listconfig): just return it

    Special case: If non-recursive and not a list, wrap in list
    """
    if is_list(x):
        if recursive:
            return [to_list(_x) for _x in x]
        else:
            return list(x)
    else:
        if recursive:
            return x
        else:
            return [x]


def extract_attrs_from_obj(obj, *attrs):
    if obj is None:
        assert len(attrs) == 0
        return []
    return [getattr(obj, attr, None) for attr in attrs]


def auto_assign_attrs(cls, **kwargs):
    for k, v in kwargs.items():
        setattr(cls, k, v)
        
        
def instantiate(registry, config, *args, partial=False, wrap=None, **kwargs):
    """
    registry: Dictionary mapping names to functions or target paths (e.g. {'model': 'models.SequenceModel'})
    config: Dictionary with a '_name_' key indicating which element of the registry to grab, and kwargs to be passed into the target constructor
    wrap: wrap the target class (e.g. ema optimizer or tasks.wrap)
    *args, **kwargs: additional arguments to override the config to pass into the target constructor
    """

    # Case 1: no config
    if config is None:
        return None
    # Case 2a: string means _name_ was overloaded
    if isinstance(config, str):
        _name_ = None
        _target_ = registry[config]
        config = {}
    # Case 2b: grab the desired callable from name
    else:
        _name_ = config.pop("_name_")
        _target_ = registry[_name_]

    # Retrieve the right constructor automatically based on type
    if isinstance(_target_, str):
        fn = hydra.utils.get_method(path=_target_)
    elif isinstance(_target_, Callable):
        fn = _target_
    else:
        raise NotImplementedError("instantiate target must be string or callable")

    # Instantiate object
    if wrap is not None:
        fn = wrap(fn)
    obj = functools.partial(fn, *args, **config, **kwargs)

    # Restore _name_
    if _name_ is not None:
        config["_name_"] = _name_

    if partial:
        return obj
    else:
        return obj()


def get_class(registry, _name_):
    return hydra.utils.get_class(path=registry[_name_])


def omegaconf_filter_keys(d, fn=None):
    """Only keep keys where fn(key) is True. Support nested DictConfig.
    # TODO can make this inplace?
    """
    if fn is None:
        fn = lambda _: True
    if is_list(d):
        return ListConfig([omegaconf_filter_keys(v, fn) for v in d])
    elif is_dict(d):
        return DictConfig(
            {k: omegaconf_filter_keys(v, fn) for k, v in d.items() if fn(k)}
        )
    else:
        return d

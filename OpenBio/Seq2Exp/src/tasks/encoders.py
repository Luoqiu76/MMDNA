"""
======================== Encoder Module (核心作用说明) ========================

这个文件定义了“Encoder”的抽象和实例化逻辑。

👉 核心作用：
把 dataset 输出的数据（如 DNA 序列、token 等）转换成模型可以接受的输入形式。

-------------------------------------------------------------------------------
1. Encoder 基类
-------------------------------------------------------------------------------

class Encoder(nn.Module):

- 输入：
    x: 主输入 tensor
    **kwargs: 额外信息（比如序列长度等）

- 输出：
    y: 编码后的 tensor
    kwargs: 传递给后续模块（model backbone）的附加信息

👉 设计特点：
    - 所有 encoder 都统一接口 (x, **kwargs) → (y, kwargs)
    - 支持“信息透传”（kwargs 不丢失）

-------------------------------------------------------------------------------
2. 多 Encoder 串联（重点）
-------------------------------------------------------------------------------

通过：
    U.PassthroughSequential

实现：

    encoder1 → encoder2 → encoder3 → ...

👉 特点：
    - 每个 encoder 的 kwargs 会被“累积”
    - 最终一起传给 model

👉 类似：
    x → embedding → linear → positional encoding → model

-------------------------------------------------------------------------------
3. registry：支持哪些 encoder
-------------------------------------------------------------------------------

registry = {
    "stop": Encoder          # 空操作
    "id": nn.Identity        # 恒等映射
    "embedding": nn.Embedding
    "linear": nn.Linear
}

👉 作用：
    通过 config 中的 _name_ 动态选择 encoder

-------------------------------------------------------------------------------
4. 自动补参数（非常关键）
-------------------------------------------------------------------------------

dataset_attrs / model_attrs 定义了：

👉 每种 encoder 需要哪些参数

例如：

embedding:
    dataset 提供 → n_tokens（词表大小）
    model 提供 → d_model（embedding维度）

linear:
    dataset 提供 → d_input
    model 提供 → d_model

👉 自动做的事情：

    nn.Embedding(n_tokens, d_model)
    nn.Linear(d_input, d_model)

👉 好处：
    config 不需要写完整参数，自动从 dataset / model 推断

-------------------------------------------------------------------------------
5. _instantiate（单个 encoder 创建）
-------------------------------------------------------------------------------

流程：

1. 获取 encoder 名字（字符串 or dict["_name_"]）
2. 从 dataset / model 中提取需要的参数
3. 调用 utils.instantiate 创建模块

-------------------------------------------------------------------------------
6. instantiate（多个 encoder 创建）
-------------------------------------------------------------------------------

def instantiate(...):

👉 支持：

    encoder = "embedding"
    或
    encoder = ["embedding", "linear"]

👉 最终返回：

    PassthroughSequential(encoder1, encoder2, ...)

-------------------------------------------------------------------------------
7. 总体流程（最重要）
-------------------------------------------------------------------------------

dataset 输出
    ↓
Encoder(s)
    ↓
model backbone

-------------------------------------------------------------------------------
一句话总结：
-------------------------------------------------------------------------------

👉 Encoder = “把原始数据转换成模型输入的可插拔模块”

并且支持：
    - 自动参数推断
    - 多层组合
    - kwargs 透传（供模型使用）

===============================================================================
"""
from torch import nn

import src.models.nn.utils as U
import src.utils as utils


class Encoder(nn.Module):
    """Encoder abstraction

    Accepts a tensor and optional kwargs. Other than the main tensor, all other arguments should be kwargs.
    Returns a tensor and optional kwargs.
    Encoders are combined via U.PassthroughSequential which passes these kwargs through in a pipeline. The resulting
    kwargs are accumulated and passed into the model backbone.
    """

    def forward(self, x, **kwargs):
        """
        x: input tensor
        *args: additional info from the dataset (e.g. sequence lengths)

        Returns:
        y: output tensor
        *args: other arguments to pass into the model backbone
        """
        return x, {}


# For every type of encoder/decoder, specify:
# - constructor class
# - list of attributes to grab from dataset
# - list of attributes to grab from model

registry = {
    "stop": Encoder,
    "id": nn.Identity,
    "embedding": nn.Embedding,
    "linear": nn.Linear,
}

dataset_attrs = {
    "embedding": ["n_tokens"],
    "linear": ["d_input"],  # TODO make this d_data?
    "class": ["n_classes"],
    "time": ["n_tokens_time"],
    "onehot": ["n_tokens"],
    "conv1d": ["d_input"],
    "patch2d": ["d_input"],
}

model_attrs = {
    "embedding": ["d_model"],
    "linear": ["d_model"],
    "position": ["d_model"],
    "class": ["d_model"],
    "time": ["d_model"],
    "onehot": ["d_model"],
    "conv1d": ["d_model"],
    "patch2d": ["d_model"],
    "timestamp_embedding": ["d_model"],
    "layer": ["d_model"],
}


def _instantiate(encoder, dataset=None, model=None):
    """Instantiate a single encoder"""
    if encoder is None:
        return None
    if isinstance(encoder, str):
        name = encoder
    else:
        name = encoder["_name_"]

    # Extract dataset/model arguments from attribute names
    dataset_args = utils.config.extract_attrs_from_obj(
        dataset, *dataset_attrs.get(name, [])
    )
    model_args = utils.config.extract_attrs_from_obj(model, *model_attrs.get(name, []))

    # Instantiate encoder
    obj = utils.instantiate(registry, encoder, *dataset_args, *model_args)
    return obj


def instantiate(encoder, dataset=None, model=None):
    encoder = utils.to_list(encoder)
    return U.PassthroughSequential(
        *[_instantiate(e, dataset=dataset, model=model) for e in encoder]
    )

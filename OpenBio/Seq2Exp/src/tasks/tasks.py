"""
任务层（Task）模块说明
=====================

这个文件定义了项目里的“任务层”逻辑。任务层的作用不是实现具体的 backbone 模型，
而是把下面几部分组织起来，形成完整的训练/验证/测试流程：

1. loss（损失函数）
2. metrics（普通评估指标）
3. torchmetrics（跨 batch 累积的评估指标）
4. encoder / decoder / model 的调用顺序
5. 不同任务下 batch 的解析方式

整体数据流大致如下：

    batch
      ↓
    encoder
      ↓
    model
      ↓
    decoder
      ↓
    prediction / target / extra_outputs
      ↓
    loss + metrics

----------------------------------------------------------------------
一、BaseTask
----------------------------------------------------------------------

BaseTask 是所有具体任务的基类，负责通用逻辑：

- 保存 dataset 和 model，方便从中读取属性
- 根据配置实例化 loss
- 根据配置实例化 metrics / torchmetrics
- 提供通用的 forward 流程
- 提供 torchmetrics 的 reset / update / compute 接口

它本身并不绑定某个具体任务，只定义“任务应该长什么样”。

----------------------------------------------------------------------
二、BaseTask.forward 的含义
----------------------------------------------------------------------

BaseTask 的 forward 定义了一个默认的数据流：

    batch -> encoder -> model -> decoder

其中：

- batch 一般被拆成：
    x, y, z
  这里：
    x = 输入
    y = 标签
    z = 额外信息（通常是一个 dict，比如长度、分辨率等）

- encoder(x, **z)
  负责把数据集输出的原始输入整理成模型需要的输入形式，
  同时返回额外的模型输入参数 w

- model(x, **w, state=_state)
  调用主模型，得到模型输出和新的状态 state

- decoder(x, state=state, **z)
  把模型输出变成最终可用于 loss / metrics 的预测结果

最终返回：
    x: 预测值
    y: 标签
    w: decoder 或 model 产生的附加信息（例如 mask、辅助 loss 所需参数等）

----------------------------------------------------------------------
三、loss 与 metrics
----------------------------------------------------------------------

1. self.loss
   训练时使用的损失函数，由配置动态实例化。

2. self.loss_val
   如果提供，则验证/测试时可使用单独的损失函数；
   否则默认和训练损失相同。

3. self.metrics(...)
   计算普通指标，分成两类：
   - output metrics：直接由预测值 x 和标签 y 计算
   - loss metrics：基于 loss 再衍生出的指标

这里使用 discard_kwargs 包装，是为了让指标函数在收到多余参数时自动忽略，
避免因为接口不完全一致而报错。

----------------------------------------------------------------------
四、torchmetrics 的作用
----------------------------------------------------------------------

torchmetrics 主要用于“跨 batch 累积统计”的指标，比如：

- AUROC
- Precision / Recall / F1
- 以及项目里自定义的 torchmetrics

设计方式是：

- 每个阶段（train / val / test）各自维护一套 MetricCollection
- 每个 batch 调用一次 update
- 每个 epoch 结束时统一 compute

这样能保证评估结果是整个 epoch 级别的，而不是单个 batch 的局部值。

----------------------------------------------------------------------
五、几个具体任务类
----------------------------------------------------------------------

1. AdaptiveLMTask
-----------------
用于语言模型相关任务。

额外构造了：
- AdaptiveEmbedding
- ProjectedAdaptiveLogSoftmax

这类任务通常用于大词表场景，通过 adaptive softmax 降低显存和计算开销。

2. PEInterTask
--------------
用于 promoter-enhancer interaction 相关任务。

batch 格式：
    input_PE, input_feat, input_dist, y_expr, eid

直接把这些输入送入模型，输出表达量预测 pred_expr，
最后返回：
    pred_expr, y_expr, {}

这里没有额外辅助输出，因此第三个返回值是空字典。

3. GeneExpTask
--------------
用于基因表达预测任务。

batch 格式：
    seqs, bio_mask, peak_mask, rna_feat, signals, mask_regions, y_expr, eid

模型输入包括：
- DNA 序列 seqs
- 生物学先验 mask
- RNA 特征
- 信号特征
- 待 mask 的区域信息

输出：
    pred_expr

最终返回：
    pred_expr, y_expr, {}

这是一个标准的“输入多种生物学特征，输出 gene expression”的任务。

4. ExtractRationale
-------------------
这是本项目里比较关键的任务类型。

输入与 GeneExpTask 类似，但模型除了输出预测值 pred_expr，
还会额外输出：
- aux_infor：辅助信息，通常用于附加 loss 或约束项
- mask：模型学到的重要区域选择结果

最终返回：
    pred_expr, y_expr, aux_infor

注意：
这里并没有显式把 mask 单独返回，而是通常放在 aux_infor 中，
供上层训练逻辑计算额外损失或做解释性分析。

----------------------------------------------------------------------
六、registry 的作用
----------------------------------------------------------------------

registry 用于把字符串任务名映射到具体任务类：

    'base'               -> BaseTask
    'pe_inter'           -> PEInterTask
    'gene_expression'    -> GeneExpTask
    'extract_rationale'  -> ExtractRationale

这样外部配置文件只需要写任务名字，
就可以动态实例化对应任务，而不用手写 if-else。

----------------------------------------------------------------------
七、一句话总结
----------------------------------------------------------------------

这个文件的核心职责是：

“定义任务层接口，规定数据如何经过 encoder / model / decoder，
以及如何计算损失和评估指标。”

也就是说：
模型负责“怎么预测”，
Task 负责“预测什么、怎么计算 loss、怎么评估效果”。
"""
import inspect
from typing import List

import torch.nn as nn
from einops import rearrange

import src.models.nn.utils as U
import src.tasks.metrics as M
import torchmetrics as tm
from src.models.nn.adaptive_softmax import AdaptiveEmbedding, ProjectedAdaptiveLogSoftmax
from src.tasks.custom_torchmetrics import torchmetric_fns as tm_mine
from src.utils.config import to_list, instantiate
from torchmetrics import MetricCollection
from src.tasks.mm_tokenize_0323.task import MMTokenize0323GenePredTask


class BaseTask:
    """ Abstract class that takes care of:
    - loss function
    - arbitrary metrics
    - forward pass
    - (optional) encoder module that interfaces with dataset (inputs) and model
    - (optional) decoder module that interfaces with dataset (targets) and model
    """
    encoder = None
    decoder = None

    def __init__(self, dataset=None, model=None, loss=None, loss_val=None, metrics=None, torchmetrics=None):
        """ This class is allowed to grab attributes directly off a constructed dataset and model object """
        self.dataset = dataset
        self.model = model
        if metrics is None:
            metrics = []
        self.metric_names = to_list(metrics)

        if torchmetrics is None:
            torchmetrics = []
        self.torchmetric_names = to_list(torchmetrics)
        self._tracked_torchmetrics = {}

        # The decoder might pass through arguments that the loss needs (e.g. sequence lengths)
        # but might also pass through extraneous arguments (e.g. sampling rate)
        # Wrap loss and metrics so that they accept kwargs and

        # Create loss function
        self.loss = instantiate(M.output_metric_fns, loss, partial=True)  # partially fix param
        self.loss = U.discard_kwargs(self.loss)  # ignore unused param in function, although pass it
        if loss_val is not None:
            self.loss_val = instantiate(M.output_metric_fns, loss_val, partial=True)
            self.loss_val = U.discard_kwargs(self.loss_val)
        torchmetrics = MetricCollection(self._init_torchmetrics())
        self.train_torchmetrics = torchmetrics.clone(prefix='train/')
        self.val_torchmetrics = torchmetrics.clone(prefix='val/')
        self.test_torchmetrics = torchmetrics.clone(prefix='test/')

    def _init_torchmetrics(self):
        """
        Instantiate torchmetrics.
        """
        tracked_torchmetrics = {}

        for name in self.torchmetric_names:
            if name in tm_mine:
                tracked_torchmetrics[name] = tm_mine[name]()
            elif name in ['AUROC', 'StatScores', 'Precision', 'Recall', 'F1', 'F1Score']:
                tracked_torchmetrics[name] = getattr(tm, name)(
                    average='macro', num_classes=self.dataset.d_output, compute_on_step=False
                )
            elif name in ['MultilabelAUROC', 'MultilabelAveragePrecision']:
                tracked_torchmetrics[name] = getattr(tm, name)(
                    average='macro', num_labels=self.dataset.d_output
                )
            elif '@' in name:
                k = int(name.split('@')[1])
                mname = name.split('@')[0]
                tracked_torchmetrics[name] = getattr(tm, mname)(
                    average='macro', num_classes=self.dataset.d_output, compute_on_step=False, top_k=k
                )
            else:
                tracked_torchmetrics[name] = getattr(tm, name)(compute_on_step=False)

        return tracked_torchmetrics

    def _reset_torchmetrics(self, prefix=None):
        """
        Reset torchmetrics for a prefix
        associated with a particular dataloader (e.g. train, val, test).

        Generally do this at the start of an epoch.
        """
        all_prefixes = [prefix] if prefix is not None else self._tracked_torchmetrics

        for prefix in all_prefixes:
            if prefix in self._tracked_torchmetrics:
                self._tracked_torchmetrics[prefix].reset()

    def get_torchmetrics(self, prefix):
        """
        Compute torchmetrics for a prefix associated with
        a particular dataloader (e.g. train, val, test).

        Generally do this at the end of an epoch.
        """
        return {name: self._tracked_torchmetrics[prefix][name].compute() for name in self.torchmetric_names}

    def torchmetrics(self, x, y, prefix, loss=None):
        """
        Update torchmetrics with new x, y .
        Prefix corresponds to a particular dataloader (e.g. train, val, test).

        Generally call this every batch.
        """
        if prefix not in self._tracked_torchmetrics:
            self._init_torchmetrics(prefix)
        self._tracked_torchmetrics[prefix](x, y, loss=loss)

        # for name in self.torchmetric_names:
        #     if name.startswith('Accuracy'):
        #         if len(x.shape) > 2:
        #             # Multi-dimensional, multi-class
        #             self._tracked_torchmetrics[prefix][name].update(x.transpose(1, 2), y.squeeze())
        #             continue
        #     self._tracked_torchmetrics[prefix][name].update(x, y)

    def get_torchmetrics(self, prefix):
        return self._tracked_torchmetrics[prefix]

    def metrics(self, x, y, **kwargs):
        """
        Metrics are just functions
        output metrics are a function of output and target
        loss metrics are a function of loss (e.g. perplexity)
        """
        output_metrics = {
            name: U.discard_kwargs(M.output_metric_fns[name])(x, y, **kwargs)
            for name in self.metric_names if name in M.output_metric_fns
        }
        loss_metrics = {
            name: U.discard_kwargs(M.loss_metric_fns[name])(x, y, self.loss, **kwargs)
            for name in self.metric_names if name in M.loss_metric_fns
        }
        return {**output_metrics, **loss_metrics}

    def forward(self, batch, encoder, model, decoder, _state):
        """Passes a batch through the encoder, backbone, and decoder"""
        # z holds arguments such as sequence length
        x, y, *z = batch  # z holds extra dataloader info such as resolution
        if len(z) == 0:
            z = {}
        else:
            assert len(z) == 1 and isinstance(z[0], dict), "Dataloader must return dictionary of extra arguments"
            z = z[0]

        # w can model-specific constructions, such as key_padding_mask for transformers or state for RNNs
        x, w = encoder(x, **z)
        x, state = model(x, **w, state=_state)
        self._state = state
        x, w = decoder(x, state=state, **z)
        return x, y, w


class Scalar(nn.Module):
    def __init__(self, c=1):
        super().__init__()
        self.c = c

    def forward(self, x):
        return x * self.c


class AdaptiveLMTask(BaseTask):
    def __init__(
            self,
            div_val,
            cutoffs: List[int],
            tie_weights: bool,
            tie_projs: List[bool],
            init_scale=1.0,
            bias_scale=0.0,
            dropemb=0.0,
            dropsoft=0.0,
            **kwargs,
    ):
        super().__init__(**kwargs)
        n_tokens = self.dataset.n_tokens
        d_model = self.model.d_model
        d_output = self.model.d_output

        encoder = AdaptiveEmbedding(
            n_tokens,
            d_model,
            d_model,
            cutoffs=cutoffs,
            div_val=div_val,
            init_scale=init_scale,
            dropout=dropemb,
        )

        if tie_weights:
            assert d_model == d_output
            emb_layers = [i.weight for i in encoder.emb_layers]
        else:
            emb_layers = None

        # Construct decoder/loss
        emb_projs = encoder.emb_projs
        loss = ProjectedAdaptiveLogSoftmax(
            n_tokens, d_output, d_output,
            cutoffs, div_val=div_val,
            tie_projs=tie_projs,
            out_projs=emb_projs,
            out_layers_weights=emb_layers,
            bias_scale=bias_scale,
            dropout=dropsoft,
        )

        self.encoder = encoder
        self.loss = loss


class PEInterTask(BaseTask):
    def forward(self, batch, encoder, model, decoder, _state):
        input_PE, input_feat, input_dist, y_expr, eid = batch
        pred_expr, _ = model(input_PE, input_feat, input_dist)
        return pred_expr, y_expr, {}


class GeneExpTask(BaseTask):
    def forward(self, batch, encoder, model, decoder, _state):
        seqs, bio_mask, peak_mask, rna_feat, signals, mask_regions, y_expr, eid = batch
        pred_expr = model(seqs=seqs, signals=signals, mask_regions=mask_regions, bio_mask=bio_mask,
                          peak_mask=peak_mask, rna_feat=rna_feat)
        return pred_expr, y_expr, {}


class ExtractRationale(BaseTask):
    def forward(self, batch, encoder, model, decoder, _state):
        seqs, bio_mask, peak_mask, rna_feat, signals, mask_regions, y_expr, eid = batch
        pred_expr, aux_infor, mask = model(seqs=seqs, signals=signals, mask_regions=mask_regions, bio_mask=bio_mask,
                                           peak_mask=peak_mask, rna_feat=rna_feat)
        return pred_expr, y_expr, aux_infor


registry = {
    'base': BaseTask,
    'pe_inter': PEInterTask,
    'gene_expression': GeneExpTask,
    'extract_rationale': ExtractRationale,
    'mm_tokenize_0323_gene_pred': MMTokenize0323GenePredTask,
}

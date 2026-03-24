
"""
GeneExpformer.py
================

这份文件实现的是“基于序列及其相关生物学信号做基因表达预测”的一整套模型部件。
如果把全文件抽象成一句话，它做的事情是：

`seqs + signals + rna_feat`
    -> 学习哪些位置重要（可选的 mask 路线）
    -> 对重要位置做序列编码
    -> 输出表达量预测 `logits`


一、这份文件在整个项目里的角色
--------------------------------
它不是单一模型文件，而是一个“模型家族 + mask 学习模块 + 分布工具函数”的组合体。

这里大致有四类内容：

1. 工具函数
   负责熵、平滑、Gumbel-Softmax、Beta/Kumaraswamy KL 等底层运算。

2. 直接表达预测模型
   - `GeneExpHyena`
   - `GeneExpMamba`
   - `GeneExpBiMamba`

   这三类模型的共同点是：
   不显式学习单独的 mask，而是把输入编码后直接做表达量回归。

3. 独立 mask 学习器
   - `ModelMask`

   它的职责是：
   给输入序列上的每个位置分配一个“保留/屏蔽”决策，
   输出 `mask.shape=(B, L)`。

4. 联合模型
   - `GeneBiMambaMIRNP`

   它把“学 mask”和“预测表达量”这两件事放在同一个模型里联合完成。


二、全文件最常见的张量及形状
----------------------------
为了读后面的类和函数，先记住这些符号：

- `B`
  batch size，批大小

- `L`
  序列长度，通常是以 TSS 为中心截出的固定窗口长度

- `C_seq`
  序列输入通道数
  常见是 4，对应 DNA one-hot 的 A/C/G/T

- `C_sig`
  逐位置生物学信号通道数
  当前任务里常见是 3，对应 H3K27ac / DNase / Hi-C

- `C_rna`
  样本级 RNA 特征维度
  常见是 9

- `D`
  主干网络隐藏维度，也就是 `d_model`

常见输入张量：

1. `seqs`
   - 在 Hyena / BiMamba / 联合模型里，常见 shape 是 `(B, L, C_seq)`
   - 在 Mamba token 模式里，常见 shape 是 `(B, L)`
   含义：
   DNA 序列本身，可以是 one-hot，也可以是 token ids

2. `signals`
   - 常见 shape 是 `(B, L, C_sig)`
   含义：
   每个序列位置的表观组学信号

3. `rna_feat`
   - 常见 shape 是 `(B, C_rna)`
   含义：
   样本级 RNA / 基因属性特征，不是逐位置特征

4. `mask_regions`
   - 常见 shape 是 `(B, L, 2)`
   含义：
   第 0 通道是 includelist，第 1 通道是 blacklist

5. `bio_mask`
   - 常见 shape 是 `(B, L, 2)`
   含义：
   外部生物学先验 mask

6. `peak_mask`
   - 常见 shape 是 `(B, L)`
   含义：
   peak 或开放染色质先验

7. 表达预测输出 `logits`
   - 常见 shape 是 `(B, 1)`

8. 位置级保留掩码 `mask`
   - 常见 shape 是 `(B, L)`


三、可以把全文件理解成两条主线
-------------------------------
主线 A：不学显式 mask，直接做表达预测

- `GeneExpHyena`
  `seqs -> Hyena backbone -> 池化 -> (+rna_feat) -> logits`

- `GeneExpMamba`
  `seq token ids -> Mamba backbone -> 池化 -> (+rna_feat) -> logits`

- `GeneExpBiMamba`
  `seqs (+signals) -> Caduceus/Bi-Mamba -> 池化 -> (+rna_feat) -> logits`

主线 B：先学 mask，再做表达预测

- `ModelMask`
  `seqs/signals -> generator -> mask logits -> 分布建模 -> mask`

- `GeneBiMambaMIRNP`
  `seqs/signals -> 生成或读取 mask -> 用 mask 过滤输入 -> encoder -> logits`


四、每个类在整条链路中的位置
----------------------------
1. `GeneExpHyena`
   最直接的 Hyena 风格表达预测基线。

2. `GeneExpMamba`
   使用 Mamba token backbone 的表达预测基线。

3. `GeneExpBiMamba`
   使用 Caduceus/Bi-Mamba 的表达预测基线，
   也支持加载预训练模型。

4. `ModelMask`
   只做一件事：学习位置级 mask。

5. `GeneBiMambaMIRNP`
   这是整个文件最核心的主模型。
   它把：
   - mask 学习
   - mask 正则
   - 用 mask 过滤后的编码
   - 表达量回归
   串成了一条完整链路。


五、推荐阅读顺序
----------------
如果你是第一次看这个文件，建议按下面顺序读：

1. `GeneBiMambaMIRNP.forward`
   先抓主流程，理解“输入怎样一路变成表达预测和 mask”。

2. `ModelMask.forward`
   再单独理解“mask 是怎么生成的”。

3. `GeneExpBiMamba.forward`
   看不带显式 mask 的 Bi-Mamba 表达预测版本。

4. `GeneExpHyena.forward` / `GeneExpMamba.forward`
   作为更简洁的 backbone 基线。

5. 文件开头的工具函数
   最后再回来看平滑、采样和 KL 这些底层实现。


六、全文件最核心的一句话
-----------------------
如果你只想记住一条主逻辑，可以记成：

`seqs + signals`
    -> 决定哪些位置重要（mask）
    -> 编码这些位置
    -> 预测表达量（logits）

这就是这份文件里大多数类和函数最终共同服务的目标。
"""

import torch
torch.autograd.set_detect_anomaly(True)
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import copy
import math
import re
import torch.distributions as dist
from collections import namedtuple

from transformers.modeling_outputs import MaskedLMOutput
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel, MixerModel

from caduceus.modeling_caduceus import CaduceusPreTrainedModel, Caduceus
from caduceus.configuration_caduceus import CaduceusConfig, ExtendedMambaConfig
from src.models.sequence.EPInformer import EPInformer_v2
from transformers import AutoModelForMaskedLM, AutoTokenizer
from src.models.sequence.long_conv_lm import LMBackbone


def entropy(mask, eps=1e-10):
    """
    计算二值/概率型 mask 的平均信息熵。

    输入:
        mask:
            shape 常见为 (B, L) 或 (B, L, 1)。
            每个位置的值通常在 [0, 1]，表示该位置被保留的概率。
            值越接近 0 或 1 说明模型越确定，越接近 0.5 说明越不确定。
        eps:
            标量 float，用于避免 log(0)。

    输出:
        average_entropy:
            shape=() 的标量 Tensor。
            表示整个 batch 上所有位置的平均熵，可用来衡量 mask 是否过于犹豫。
    """
    entropy = -mask * torch.log(mask + eps) - (1 - mask) * torch.log(1 - mask + eps)
    average_entropy = entropy.mean()
    return average_entropy


def smooth_max(tensor, window_size):
    """
    在序列维度上做滑动最大池化，把局部高值向邻域扩散。

    输入:
        tensor:
            shape=(B, L)。
            一维序列信号，常见是 soft mask、peak 强度或平滑前的保留分数。
        window_size:
            int，最大池化窗口大小。

    输出:
        smoothed_tensor:
            shape=(B, L)。
            每个位置被替换为其邻域窗口内的最大值，常用于把离散高响应点连成片段。
    """
    tensor = tensor.unsqueeze(1)
    smoothed_tensor = F.max_pool1d(tensor, kernel_size=window_size, stride=1, padding=(window_size - 1) // 2)
    smoothed_tensor = smoothed_tensor.squeeze(1)
    return smoothed_tensor


def moving_average_cal(logits, mv_kernel=1, stride=1, padding_value=0.5, padding_mode='same'):
    """
    对输入沿序列维度做逐通道滑动平均。

    输入:
        logits:
            shape=(B, L, C)。
            B 是 batch size，L 是序列长度，C 是通道数。
            常见用法是平滑二分类 mask logits/probability，其中 C=2。
        mv_kernel:
            int，滑动平均窗口大小。
        stride:
            int，卷积步长；通常取 1。
        padding_value:
            float，边界补零时实际填入的常数。
        padding_mode:
            'same' 表示尽量保持输出长度与输入一致；
            'no_pad' 表示不额外补边，输出长度会变短。

    输出:
        logits:
            shape 通常仍为 (B, L, C)；若 stride>1 或 no_pad，则第二维长度可能变化。
            含义与输入一致，只是沿序列维度更平滑。
    """
    # moving average
    kernel = torch.ones((logits.shape[-1], 1, mv_kernel)) / mv_kernel
    kernel = kernel.to(logits.device, dtype=logits.dtype)
    kernel.requires_grad = False

    logits = logits.permute(0, 2, 1)
    if padding_mode == 'same':
        right_pad = (mv_kernel - 1) // 2 if (mv_kernel - 1) % 2 == 0 else (mv_kernel - 1) // 2 + 1
        left_pad = (mv_kernel - 1) // 2
    elif padding_mode == 'no_pad':
        left_pad = right_pad = 0
    logits_padded = F.pad(logits, (left_pad, right_pad), mode='constant', value=padding_value)
    logits = F.conv1d(logits_padded, kernel, stride=stride, padding=0, groups=logits.shape[1])
    logits = logits.permute(0, 2, 1)

    return logits


def gumbel_softmax_threshold(logits, tau: float = 1, hard: bool = False, dim: int = -1, threshold=0.5, mv_kernel=1,
                             bio_mask=None, bio_mask_weight=0.0, counter_zero=True, merge_mask=False, subseq_size=1000,
                             node_merge_mask=False, node_merge_range=1, is_training=False):
    """
    对位置级二分类 logits 做 Gumbel-Softmax 采样，并按任务规则得到 mask 概率/近似 one-hot。

    输入:
        logits:
            shape=(B, L, 2)。
            最后一维两个通道分别表示:
            logits[..., 0] = 该位置不保留；
            logits[..., 1] = 该位置保留。
        tau:
            float，Gumbel-Softmax 温度。越小结果越接近离散 one-hot。
        hard:
            bool。
            True 时返回 straight-through 的近似离散 one-hot；
            False 时返回 soft probability。
        dim:
            softmax 的维度，通常是最后一维 -1。
        threshold:
            推理时仅当最大概率超过该阈值才保留对应类别。
        mv_kernel:
            对采样结果做滑动平均平滑时的窗口大小。
        bio_mask:
            可选先验 mask，shape 常见为 (B, L, 1) 或 (B, L, 2) 的兼容形式。
            这里实际读取 bio_mask[..., 0] 作为“保留”先验。
        bio_mask_weight:
            float，模型预测与外部先验的融合权重。
        counter_zero:
            bool，构造 bio_mask 的互补通道时是否直接用全 0。
        merge_mask / subseq_size:
            预留参数，当前主逻辑未实际启用。
        node_merge_mask:
            bool，是否先按 node_merge_range 在序列维度下采样后再采样 mask。
        node_merge_range:
            int，merge 时的分块大小。
        is_training:
            bool，控制 hard 模式下推理阶段是否执行 threshold 截断。

    输出:
        ret:
            shape=(B, L, 2)。
            若 hard=False，表示每个位置属于“不保留/保留”的 soft 概率；
            若 hard=True，表示近似 one-hot 的 straight-through 结果。
            常见后续用法是取 ret[..., 1] 得到 shape=(B, L) 的保留 mask。

    额外含义:
        当前实现会强制把中间长度 2000 的 promoter 区域抬到至少 1.1，
        也就是把中央 promoter 位置视为“必须被保留”的任务先验。
    """
    if node_merge_mask:
        logits = moving_average_cal(logits, mv_kernel=node_merge_range, stride=node_merge_range, padding_mode='no_pad')

    gumbels = (
        -torch.empty_like(logits, memory_format=torch.legacy_contiguous_format).exponential_().log()
    )  # ~Gumbel(0,1)
    gumbels = (logits + gumbels) / tau  # ~Gumbel(logits,tau)
    y_soft = gumbels.softmax(dim)

    if node_merge_mask:
        y_soft = torch.repeat_interleave(y_soft, repeats=node_merge_range, dim=1)

    # moving average
    y_soft = moving_average_cal(y_soft, mv_kernel=mv_kernel, stride=1, padding_value=0.5, padding_mode='same')

    if bio_mask is not None and bio_mask_weight != 0.0:
        bio_mask_true = bio_mask[..., 0]
        bio_mask_complement = torch.zeros_like(bio_mask_true) if counter_zero else 1 - bio_mask_true
        bio_mask = torch.concat((bio_mask_complement.unsqueeze(-1), bio_mask_true.unsqueeze(-1)), dim=-1)
        y_soft = (1 - bio_mask_weight) * y_soft + bio_mask_weight * bio_mask

    # make sure the middle 2k part is 1
    promo_mask = torch.zeros_like(y_soft[:,:,1])
    start = (promo_mask.shape[1] - 2000) // 2
    promo_mask[:, start:start + 2000] = 1.1
    y1 = torch.max(y_soft[:, :, 1], promo_mask)
    y_soft = torch.concat((y_soft[:, :, 0:1], y1.unsqueeze(-1)), dim=-1)

    if hard:
        # Straight through.
        max_vals, index = y_soft.max(dim, keepdim=True)
        y_hard = torch.zeros_like(y_soft, memory_format=torch.legacy_contiguous_format).scatter_(dim, index, 1.0)
        if not is_training:
            mask = max_vals > threshold
            y_hard = y_hard * mask.to(dtype=y_soft.dtype)
        ret = y_hard - y_soft.detach() + y_soft
    else:
        # Reparametrization trick.
        ret = y_soft
    # if merge_mask:
    #     ret_repeat = torch.repeat_interleave(ret, repeats=subseq_size, dim=1)
    #     tensor1 = F.pad(ret_repeat, (0, 0, subseq_size, 0))  # (bs, 1000, dim)
    #     tensor2 = F.pad(ret_repeat, (0, 0, 0, subseq_size))  # (bs, 1000, dim)
    #     ret = torch.max(tensor1, tensor2)
    return ret


def Beta_fn(a, b):
    """
    计算 Beta 函数 B(a, b)。

    输入:
        a, b:
            标量或任意可广播 Tensor，shape 可以是 ()、(B, L) 等。
            常作为 Beta/Kumaraswamy 分布的浓度参数。

    输出:
        beta_value:
            与 a、b 广播后兼容的 Tensor。
            表示数学上的 Beta(a, b)，常用于 KL 近似公式。
    """
    return torch.exp(torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b))


def kldivergence_kuma(distribution, prior_alpha, prior_beta):
    """
    近似计算 Kumaraswamy 后验与 Beta 先验之间的 KL 散度。

    输入:
        distribution:
            Kumaraswamy 分布对象。
            其 concentration1 / concentration0 一般 shape=(B, L)，分别对应 alpha / beta。
        prior_alpha:
            shape 与 distribution 参数可广播兼容，常见为 (B, L)。
            表示先验 Beta 分布的 alpha。
        prior_beta:
            shape 与 distribution 参数可广播兼容，常见为 (B, L)。
            表示先验 Beta 分布的 beta。

    输出:
        kl:
            shape 常见为 (B, L)。
            表示每个样本、每个序列位置上的 KL 散度，数值越大说明后验越偏离先验。
    """
    distribution.a = distribution.concentration1
    distribution.b = distribution.concentration0
    # prior_alpha = torch.tensor([1.0], device=distribution.a.device)
    # prior_beta = torch.tensor([4.0], device=distribution.a.device)
    kl = 1. / (1 + distribution.a * distribution.b) * Beta_fn(distribution.a.reciprocal(), distribution.b)
    kl += 1. / (2 + distribution.a * distribution.b) * Beta_fn(2.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1. / (3 + distribution.a * distribution.b) * Beta_fn(3. * distribution.a.reciprocal(), distribution.b)
    kl += 1. / (4 + distribution.a * distribution.b) * Beta_fn(4. * distribution.a.reciprocal(), distribution.b)
    kl += 1. / (5 + distribution.a * distribution.b) * Beta_fn(5. * distribution.a.reciprocal(), distribution.b)
    kl += 1. / (6 + distribution.a * distribution.b) * Beta_fn(6. * distribution.a.reciprocal(), distribution.b)
    kl += 1. / (7 + distribution.a * distribution.b) * Beta_fn(7. * distribution.a.reciprocal(), distribution.b)
    kl += 1. / (8 + distribution.a * distribution.b) * Beta_fn(8. * distribution.a.reciprocal(), distribution.b)
    kl += 1. / (9 + distribution.a * distribution.b) * Beta_fn(9. * distribution.a.reciprocal(), distribution.b)
    kl += 1. / (10 + distribution.a * distribution.b) * Beta_fn(10. * distribution.a.reciprocal(), distribution.b)
    kl *= (prior_beta - 1) * distribution.b

    # use another taylor approx for Digamma function
    psi_b_taylor_approx = torch.log(distribution.b) - 1. / (2 * distribution.b) - 1. / (12 * distribution.b ** 2)
    kl += (distribution.a - prior_alpha) / distribution.a * (
                -0.57721 - psi_b_taylor_approx - 1 / distribution.b)  # T.psi(self.posterior_b)

    # add normalization constants
    kl += torch.log(distribution.a * distribution.b) + torch.log(Beta_fn(prior_alpha, prior_beta))

    # final term
    kl += -(distribution.b - 1) / distribution.b

    return kl


class GeneExpHyena(nn.Module):
    """
    基于 Hyena/LongConv 主干的表达预测模型。

    这个类属于“直接回归表达量”的路线，不单独学习显式位置 mask。
    它的整体结构可以概括为：

    `seqs -> LMBackbone(Hyena风格) -> 中心区域裁剪 -> 序列平均池化 -> (+rna_feat) -> MLP -> logits`

    典型输入输出：
    - 输入 `seqs.shape≈(B, L, C_seq)`
    - 可选 `rna_feat.shape≈(B, C_rna)`
    - 输出 `logits.shape=(B, 1)`

    适合理解为：
    “把整段序列编码成一个样本级表示，然后直接做表达量回归”的基线模型。
    """
    def __init__(
        self,
        d_model: int,
        n_layer: int,
        d_inner: int,
        vocab_size: int,
        process_group=None,
        layer=None,
        attn_layer_idx=None,
        attn_cfg=None,
        max_position_embeddings=0,
        resid_dropout: float = 0.0,
        embed_dropout: float = 0.1,
        dropout_cls=nn.Dropout,
        layer_norm_epsilon: float = 1e-5,
        initializer_cfg=None,
        fused_mlp=False,
        fused_dropout_add_ln=False,
        residual_in_fp32=False,
        pad_vocab_size_multiple: int = 1,
        sequence_parallel=True,
        checkpoint_mlp=False,
        checkpoint_mixer=False,
        device=None,
        dtype=None,
        interact='',
        use_bio_mask=False,
        base_size=4,
        signal_size=3,
        center_len=2000,
        rna_feat_dim=9,
        useRNAFeat=True,
        **kwargs,
    ) -> None:
        """
        初始化 Hyena 风格的基因表达预测器。

        输入:
            d_model:
                int，主干网络隐藏维度 D。
            n_layer, d_inner, vocab_size, 以及其余 backbone 参数:
                控制 LMBackbone 的结构，不直接是样本张量。
            center_len:
                int 或 0。若非 0，则只保留序列中心长度为 center_len 的区域参与下游池化。
            rna_feat_dim:
                int，样本级 RNA 特征维度 C_rna。
            useRNAFeat:
                bool，是否在表达头前把 RNA 特征和序列表示拼接。

        输出:
            无张量返回值；作用是构建:
            1. `self.model`，把序列编码成 shape=(B, L, D) 的 hidden states；
            2. `self.pToExpr`，把 pooled embedding 映射到 shape=(B, 1) 的表达量预测。
        """
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.center_len = center_len
        self.useRNAFeat = useRNAFeat

        self.model = LMBackbone(
            d_model=d_model,
            n_layer=n_layer,
            d_inner=d_inner,
            vocab_size=vocab_size,
            process_group=process_group,
            layer=layer,
            attn_layer_idx=attn_layer_idx,
            attn_cfg=attn_cfg,
            max_position_embeddings=max_position_embeddings,
            resid_dropout=resid_dropout,
            embed_dropout=embed_dropout,
            dropout_cls=dropout_cls,
            layer_norm_epsilon=layer_norm_epsilon,
            initializer_cfg=initializer_cfg,
            fused_mlp=fused_mlp,
            fused_dropout_add_ln=fused_dropout_add_ln,
            residual_in_fp32=residual_in_fp32,
            sequence_parallel=sequence_parallel,
            checkpoint_mlp=checkpoint_mlp,
            checkpoint_mixer=checkpoint_mixer,
            **factory_kwargs,
            **kwargs,
        )

        self.pToExpr = nn.Sequential(
            nn.Linear(d_model + rna_feat_dim if useRNAFeat else d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
            nn.ReLU(),
            nn.Linear(d_model, 1),
        )

    def forward(
        self,
        seqs,
        signals,
        rna_feat=None,
        bio_mask=None,
        mask_regions=None,
        peak_mask=None,
        output_hidden_states=False,
        return_dict=False,
    ):
        """
        根据输入序列预测表达量。

        输入:
            seqs:
                shape 常见为 (B, L, C_seq)。
                表示逐位置的序列特征，例如 DNA one-hot 或序列 embedding。
            signals:
                shape 常见为 (B, L, C_sig)。
                当前实现中为了接口兼容保留，但此函数内部没有实际使用。
            rna_feat:
                当 `self.useRNAFeat=True` 时应为 shape=(B, C_rna)。
                表示样本级 RNA 附加特征，会和 pooled 序列表示拼接。
            bio_mask, mask_regions, peak_mask:
                当前实现中未使用，仅保留统一接口。
            output_hidden_states, return_dict:
                当前实现中未使用，仅保留统一接口。

        输出:
            logits:
                shape=(B, 1)。
                每个样本一个表达量预测值。

        中间形状:
            `self.model(seqs)` -> hidden_states，shape≈(B, L, D)；
            中心裁剪后 -> (B, center_len, D)；
            平均池化后 -> (B, D)；
            若拼接 RNA 特征 -> (B, D + C_rna)；
            最终 `self.pToExpr` -> (B, 1)。
        """
        hidden_states = self.model(
            seqs, position_ids=None, inference_params=None
        )

        if self.center_len:
            start_index = (hidden_states.shape[1] - self.center_len) // 2
            end_index = start_index + self.center_len
            hidden_states = hidden_states[:, start_index: end_index, :]

        hidden_states = torch.mean(hidden_states, dim=1)

        p_embed = torch.cat([hidden_states, rna_feat], dim=-1) if self.useRNAFeat else hidden_states
        logits = self.pToExpr(p_embed)

        logits = logits.float()

        return logits


class GeneExpMamba(nn.Module):
    """
    基于 Mamba `MixerModel` 的表达预测模型。

    这个类和 `GeneExpHyena` 在任务目标上是一致的，
    差别主要在于输入形式与 backbone：

    - 它更偏向 token 化输入
    - `seqs` 常见 shape 是 `(B, L)`，每个位置是 token id
    - backbone 使用 `MixerModel`

    主流程可以写成：

    `seq token ids -> Mamba hidden states -> 中心区域裁剪 -> 平均池化 -> (+rna_feat) -> logits`

    输出仍然是每个样本一个标量表达预测：
    `logits.shape=(B, 1)`。
    """
    def __init__(
            self,
            config: ExtendedMambaConfig,
            initializer_cfg=None,
            device=None,
            dtype=None,
    ):
        """
        初始化基于 Mamba MixerModel 的表达预测器。

        输入:
            config:
                `ExtendedMambaConfig`。
                其中关键字段包括:
                `d_model` 隐藏维度 D、`n_layer` 层数、`vocab_size` 词表大小、
                `center_len` 中心区域长度、`rna_feat_dim` RNA 特征维度、
                `useRNAFeat` 是否拼接 RNA 特征。
            initializer_cfg, device, dtype:
                控制模型初始化和张量放置方式。

        输出:
            无张量返回值；构建:
            1. `self.model`，输入 token ids 后输出 shape=(B, L, D) 的隐藏表示；
            2. `self.pToExpr`，输出 shape=(B, 1) 的表达预测。
        """
        super().__init__()
        # if config.interact == 'concat':
        #     input_dim = config.base_size + config.signal_size
        # elif config.interact == 'no_signal':
        #     input_dim = config.base_size
        # self.input_layer = nn.Linear(input_dim, config.d_model)

        self.config = config
        self.model = MixerModel(
            d_model=config.d_model,
            n_layer=config.n_layer,
            vocab_size=config.vocab_size,
            ssm_cfg=config.ssm_cfg,
            rms_norm=config.rms_norm,
            initializer_cfg=initializer_cfg,
            fused_add_norm=config.fused_add_norm,
            residual_in_fp32=config.residual_in_fp32,
            **{"device": device, "dtype": dtype},
        )

        self.pToExpr = nn.Sequential(
            nn.Linear(config.d_model + config.rna_feat_dim if config.useRNAFeat else config.d_model, config.d_model),
            nn.ReLU(),
            nn.Linear(config.d_model, config.d_model),
            nn.ReLU(),
            nn.Linear(config.d_model, 1),
        )

    def forward(
        self,
        seqs,
        signals,
        rna_feat=None,
        bio_mask=None,
        mask_regions=None,
        peak_mask=None,
        output_hidden_states=False,
        return_dict=False,
    ):
        """
        根据 token 化序列预测表达量。

        输入:
            seqs:
                shape 常见为 (B, L)。
                每个位置是离散 token id，会直接送入 `MixerModel(input_ids=seqs)`。
            signals:
                shape 常见为 (B, L, C_sig)。
                当前实现中未实际使用，仅为接口兼容保留。
            rna_feat:
                当 `config.useRNAFeat=True` 时应为 shape=(B, C_rna)。
                表示样本级 RNA 特征。
            bio_mask, mask_regions, peak_mask:
                当前实现中未使用，仅保留统一接口。
            output_hidden_states, return_dict:
                当前实现中未使用，仅保留统一接口。

        输出:
            logits:
                shape=(B, 1)。
                每个样本一个表达量预测值。

        中间形状:
            `self.model(input_ids=seqs)` -> hidden_states，shape≈(B, L, D)；
            中心裁剪后 -> (B, center_len, D)；
            平均池化后 -> (B, D)；
            若拼接 RNA 特征 -> (B, D + C_rna)；
            MLP 输出 -> (B, 1)。
        """
        # if self.config.interact == 'concat':
        #     if self.config.signal_size == 2:
        #         signals = signals[..., :2]
        #     inputs_embeds = torch.concat((seqs, signals), dim=-1)
        # elif self.config.interact == 'no_signal':
        #     inputs_embeds = seqs
        #
        # inputs_embeds = self.input_layer(inputs_embeds)

        hidden_states = self.model(input_ids=seqs)

        if self.config.center_len:
            start_index = (hidden_states.shape[1] - self.config.center_len) // 2
            end_index = start_index + self.config.center_len
            hidden_states = hidden_states[:, start_index: end_index, :]

        hidden_states = torch.mean(hidden_states, dim=1)

        p_embed = torch.cat([hidden_states, rna_feat], dim=-1) if self.config.useRNAFeat else hidden_states
        logits = self.pToExpr(p_embed)

        logits = logits.float()

        return logits


class GeneExpBiMamba(CaduceusPreTrainedModel):
    """
    基于 Caduceus/Bi-Mamba 的表达预测模型。

    这个类仍属于“直接做表达回归”的路线，但它比 `GeneExpHyena` /
    `GeneExpMamba` 更贴近本项目的主干设定，因为它支持：

    1. 输入逐位置序列特征 `seqs`
    2. 可选把 `signals` 与 `seqs` 交互后再送入 backbone
    3. 可选加载预训练的 Caduceus 权重

    典型主流程：

    `seqs (+signals) -> input_layer -> Caduceus/Bi-Mamba -> 中心裁剪 -> 平均池化 -> (+rna_feat) -> logits`

    典型输入输出：
    - `seqs.shape≈(B, L, C_seq)`
    - `signals.shape≈(B, L, C_sig)`
    - `rna_feat.shape≈(B, C_rna)`（可选）
    - `logits.shape=(B, 1)`

    可以把它看成：
    “不显式学 mask，但已经具备和联合模型相近的序列编码骨架”。
    """
    def __init__(self, config: CaduceusConfig, device=None, dtype=None, **kwargs):
        """
        初始化基于 Caduceus/Bi-Mamba 的表达预测器。

        输入:
            config:
                `CaduceusConfig`，不直接是样本张量。
                关键字段包括:
                `base_size`=C_seq、`signal_size`=C_sig、`d_model`=D、
                `center_len`、`rna_feat_dim`、`interact`、`useRNAFeat`、
                以及是否加载预训练模型 `pretrained_model`。
            device, dtype:
                控制参数所在设备和数据类型。

        输出:
            无张量返回值；构建:
            1. `self.input_layer`，把输入从 (B, L, C_in) 投影到 (B, L, D)；
            2. `self.pre_model` 或 `self.caduceus`，输出 shape=(B, L, D) 的上下文表示；
            3. `self.pToExpr`，把 pooled 表示映射到 shape=(B, 1) 的表达量。
        """
        super().__init__(config, **kwargs)
        if config.pretrained_model:
            # self.pre_model = AutoModelForMaskedLM.from_pretrained(config.pretrained_model_name, trust_remote_code=True)
            state_dict = AutoModelForMaskedLM.from_pretrained(config.pretrained_model_name, trust_remote_code=True).state_dict()
            state_dict = {key.replace("caduceus.", ""): value for key, value in state_dict.items()}
            self.pre_model = Caduceus(config, **{'ignore_embed_layer': True})
            missing_keys, unexpected_keys = self.pre_model.load_state_dict(state_dict, strict=False)
            assert len(missing_keys) == 0

            if config.pretrained_freeze:
                for param in self.pre_model.parameters():
                    param.requires_grad = False
            # input
            # match1 = re.search(r'd_model-(\d+)', config.pretrained_model_name)
            # pretrain_dim = int(match1.group(1))
            # config.d_model = pretrain_dim
            # if config.interact == 'concat':
            #     input_layer_dim1 = pretrain_dim + config.signal_size
            # elif config.interact == 'no_signal':
            #     input_layer_dim1 = pretrain_dim
            # else:
            #     raise NotImplementedError()
            # self.input_layer = nn.Linear(input_layer_dim1, config.d_model)
            # model
            # downstream_config = copy.deepcopy(config)
            # downstream_config.n_layer = config.down_n_layer
            # self.caduceus = Caduceus(downstream_config, **kwargs)

        else:
            self.caduceus = Caduceus(config, **{'ignore_embed_layer': True})

        if config.interact == 'concat':
            input_dim = config.base_size + config.signal_size
        elif config.interact == 'no_signal':
            input_dim = config.base_size
        self.input_layer = nn.Linear(input_dim, config.d_model)

        self.pToExpr = nn.Sequential(
            nn.Linear(config.d_model + config.rna_feat_dim if config.useRNAFeat else config.d_model, config.d_model),
            nn.ReLU(),
            nn.Linear(config.d_model, config.d_model),
            nn.ReLU(),
            nn.Linear(config.d_model, 1),
        )

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        seqs,
        signals,
        rna_feat=None,
        bio_mask=None,
        mask_regions=None,
        peak_mask=None,
        output_hidden_states=False,
        return_dict=False,
    ):
        """
        根据序列和可选信号预测表达量。

        输入:
            seqs:
                shape 常见为 (B, L, C_seq)。
                表示逐位置序列特征，例如 DNA one-hot。
            signals:
                shape 常见为 (B, L, C_sig)。
                表示逐位置表观组信号；在 `interact='concat'` 时会与序列特征拼接。
            rna_feat:
                当 `config.useRNAFeat=True` 时应为 shape=(B, C_rna)。
                表示样本级 RNA 特征。
            bio_mask:
                若 `config.use_bio_mask=True`，期望 shape=(B, L, 2) 或兼容形式；
                当前取 `bio_mask[..., 1]` 作为保留通道，对输入或输出 hidden states 做逐位置过滤。
            mask_regions, peak_mask:
                当前实现中未使用，仅保留统一接口。
            output_hidden_states, return_dict:
                控制 Caduceus 的返回格式。

        输出:
            logits:
                shape=(B, 1)。
                每个样本的表达量预测值。

        中间形状:
            `inputs_embeds` 初始为 (B, L, C_seq) 或 (B, L, C_seq + C_sig)；
            过 `self.input_layer` 后变成 (B, L, D)；
            主干输出 `outputs` 为 (B, L, D)；
            中心裁剪后为 (B, center_len, D)；
            平均池化后为 (B, D)；
            可选拼接 RNA 后为 (B, D + C_rna)；
            最终 MLP 输出为 (B, 1)。
        """
        if self.config.interact == 'concat':
            if self.config.signal_size == 2:
                signals = signals[..., :2]
            inputs_embeds = torch.concat((seqs, signals), dim=-1)
        elif self.config.interact == 'no_signal':
            inputs_embeds = seqs

        if self.config.use_bio_mask:
            bio_mask_epinformer = bio_mask[..., 1]
            inputs_embeds = inputs_embeds * bio_mask_epinformer.unsqueeze(-1)

        inputs_embeds = self.input_layer(inputs_embeds)

        if self.config.pretrained_model:
            output_dict = self.pre_model(input_ids=None, inputs_embeds=inputs_embeds, output_hidden_states=True)
            last_hidden_states = output_dict.hidden_states[-1]  # dim=256
            if self.config.use_bio_mask:
                bio_mask_epinformer = bio_mask[..., 1]
                outputs = last_hidden_states * bio_mask_epinformer.unsqueeze(-1)
            else:
                outputs = last_hidden_states
        else:
            """HF-compatible forward method."""
            output_hidden_states = (
                output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
            )
            return_dict = return_dict if return_dict is not None else self.config.use_return_dict

            # decoder outputs consists of (dec_features, layer_state, dec_hidden, dec_attn)
            outputs = self.caduceus(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                output_hidden_states=output_hidden_states,
                return_dict=return_dict,
            )

        hidden_states = outputs
        if self.config.center_len:
            start_index = (hidden_states.shape[1] - self.config.center_len) // 2
            end_index = start_index + self.config.center_len
            hidden_states = hidden_states[:, start_index: end_index, :]

        hidden_states = torch.mean(hidden_states, dim=1)

        p_embed = torch.cat([hidden_states, rna_feat], dim=-1) if self.config.useRNAFeat else hidden_states
        logits = self.pToExpr(p_embed)

        logits = logits.float()

        return logits


class ModelMask(CaduceusPreTrainedModel):
    """
    独立的位置级 mask 学习器。

    这个类只负责回答一个问题：
    “在长度为 `L` 的输入序列上，哪些位置应该被保留？”

    它不直接输出表达量，而是输出：
    - `mask.shape=(B, L)`

    其内部逻辑包括：
    1. 用序列/信号编码每个位置
    2. 生成二分类 logits：保留 or 不保留
    3. 构造后验分布 `q(z|x)` 和先验分布 `p(z)`
    4. 根据配置做分布融合、采样、阈值化
    5. 再叠加 blacklist / includelist / promoter 强制保留约束

    这个类适合单独排查：
    - mask 是怎么来的
    - mask 的先验/后验是怎么建模的
    - 为什么某些位置被强制保留或屏蔽
    """
    def __init__(self, config, **kwargs):
        """
        初始化独立的 mask 学习器。

        输入:
            config:
                配置对象，不是样本张量。
                关键字段包括:
                `base_size`=C_seq、`signal_size`=C_sig、`d_model`=D、
                `center_len`、`gen_n_layer`、先验分布相关参数、采样参数等。

        输出:
            无张量返回值；构建:
            1. 输入层，把 seqs/signals 投影到 shape=(B, L, D)；
            2. `self.generator`，输出 shape=(B, L, D) 的位置表示；
            3. `self.mask_output`，输出 shape=(B, L, 2) 的 mask logits；
            4. 与先验分布融合所需的参数 `prior_weights`、`signal_betas`。
        """
        super().__init__(config, **kwargs)
        self.promo_len = config.center_len
        assert not (config.test_top and config.test_soft)
        assert not (config.use_bio_mask and config.use_peak_mask)

        # input layer
        self.seq_input_layer = nn.Linear(config.base_size, config.d_model)
        if config.interact == 'concat':
            self.signal_input_layer = nn.Linear(config.signal_size, config.d_model)

        # generator
        gen_config = copy.deepcopy(config)
        gen_config.n_layer = config.gen_n_layer
        self.generator = Caduceus(gen_config, **{'ignore_embed_layer': True})

        # prior input weight - signal
        prior_weight = [float(x) for x in config.prior_weight.split(',')]
        prior_weight = [x / sum(prior_weight) for x in prior_weight]
        prior_weight = torch.log(torch.tensor(prior_weight, dtype=torch.float32))
        self.prior_weights = nn.Parameter(prior_weight, requires_grad=config.dist_param_grad)

        # signal beta
        signal_beta = [float(x) for x in config.prior_beta.split(',')]
        signal_beta = torch.tensor(signal_beta, dtype=torch.float32)
        self.signal_betas = nn.Parameter(signal_beta, requires_grad=config.dist_param_grad)

        # mask output
        self.mask_output = nn.Linear(config.d_model, 2)
        # Initialize weights and apply final processing
        self.post_init()

    def couple_post_dist(self):
        """
        将后验分布与多个信号先验按权重融合，得到联合 mask 分布。

        输入:
            无显式函数参数。
            依赖先前由 `posterior_dist()` 写入的 `self.post_distributions`，
            以及由 `prior_dist()` 写入的 `self.prior_dists`。
            这些分布参数的常见 shape 都是 (B, L)。

        输出:
            无直接返回值。
            会把融合后的 Beta 分布写入 `self.z_distribution`，
            其 `concentration1`/`concentration0` shape 常见为 (B, L)。

        含义:
            这个分布表示“综合了序列证据和生物学信号先验后，
            每个位置被保留的概率分布”。
        """
        seq_alpha, seq_beta = self.post_distributions.concentration1, self.post_distributions.concentration0

        weights = F.softmax(self.prior_weights, dim=0)
        sig_alpha_total = torch.tensor(0.0, dtype=seq_alpha.dtype, device=seq_alpha.device)
        sig_beta_total = torch.tensor(0.0, dtype=seq_alpha.dtype, device=seq_alpha.device)
        for idx, prior_dist in enumerate(self.prior_dists):
            sig_alpha, sig_beta = prior_dist.concentration1, prior_dist.concentration0
            sig_alpha_total = sig_alpha_total + sig_alpha * weights[idx]
            sig_beta_total = sig_beta_total + sig_beta * weights[idx]

        # merge two distribution
        if self.config.only_x_sig:
            x_alpha = sig_alpha_total
            x_beta = sig_beta_total
        else:
            x_alpha = seq_alpha + sig_alpha_total  # make value valid, so no -1
            x_beta = seq_beta + sig_beta_total
        x_alpha = x_alpha * self.config.z_scale
        x_beta = x_beta * self.config.z_scale
        self.z_distribution = dist.Beta(x_alpha, x_beta)

    def posterior_dist(self, logit, eps=1e-8):
        """
        把 mask 分类 logits 转成后验分布 q(z|x)。

        输入:
            logit:
                shape=(B, L, 2)。
                `logit[..., 1]` 表示“保留”倾向，
                `logit[..., 0]` 表示“屏蔽”倾向。
            eps:
                float，小常数，用于构造 Beta 分布时防止参数为 0。

        输出:
            无直接返回值。
            会把后验分布写入 `self.post_distributions`。
            当 `post_dist='beta'` 或 `post_dist='kuma'` 时，
            分布参数 shape 常见都为 (B, L)。
        """
        alpha_logits = logit[..., 1]  # alpha, dist to 1
        beta_logits = logit[..., 0]  # beta, dist to 0

        alpha = F.softplus(alpha_logits) + self.config.beta_min
        beta = F.softplus(beta_logits) + self.config.beta_min

        if self.config.post_dist == 'kuma':
            self.post_distributions = dist.kumaraswamy.Kumaraswamy(alpha, beta)
        elif self.config.post_dist == 'beta':
            self.post_distributions = dist.Beta(alpha + eps, beta + eps)

    def prior_dist(self, signals, eps=1e-8, peak_mask=None):
        """
        根据输入生物学信号构造位置级先验分布 p(z)。

        输入:
            signals:
                shape=(B, L, C_sig)。
                每个位置的表观组学信号，例如 H3K27ac、DHS、Hi-C。
            eps:
                float，小常数，用于构造 Beta 分布时避免参数为 0。
            peak_mask:
                shape 常见为 (B, L)。
                当前主逻辑中仅保留接口，实际未参与计算。

        输出:
            无直接返回值。
            会把每个选中信号对应的先验 Beta 分布存入 `self.prior_dists`。
            列表里每个分布参数的 shape 常见为 (B, L)。

        含义:
            某个位置信号越强，该位置在先验上越倾向于被 mask 保留。
        """
        if self.config.prior_signal == 'h3k27ac':
            prior_signal = signals[...,0].unsqueeze(-1)
        elif self.config.prior_signal == 'DHS':
            prior_signal = signals[...,1].unsqueeze(-1)
        elif self.config.prior_signal == 'hic':
            prior_signal = signals[...,2].unsqueeze(-1)
        elif self.config.prior_signal == 'all':
            prior_signal = signals
        signal_dim = prior_signal.shape[-1]
        self.prior_dists = []
        for i in range(signal_dim):
            cur_alpha = (prior_signal[...,i] + self.config.beta_min) * self.config.prior_scale_factor
            if self.config.max_pool_size > 0:
                smooth_max(cur_alpha, window_size=self.config.max_pool_size)
            # # merge peak mask
            # if self.config.merge_peak_mask:
            #     cur_alpha = torch.where(peak_mask < 0.1, 0.0, cur_alpha)
            distribution = dist.Beta(cur_alpha + eps, (self.signal_betas[i] + self.config.beta_min) * self.config.prior_scale_factor)
            self.prior_dists.append(distribution)

        # add the includelist, regard as a new signal
        if self.config.use_include_list and (not self.config.mask_region_hard):
            include_alpha = self.includelist.to(signals.dtype) * self.config.include_alpha
            include_dist = dist.Beta(include_alpha + eps, eps)
            self.prior_dists.append(include_dist)

    def forward(
        self,
        seqs,
        signals,
        mask_regions=None,
        bio_mask=None,
        peak_mask=None,
        rna_feat=None,
    ):
        """
        生成最终用于筛选序列位置的 mask。

        输入:
            seqs:
                shape=(B, L, C_seq)。
                逐位置序列特征。
            signals:
                shape=(B, L, C_sig)。
                逐位置生物学信号，用于辅助生成 mask 先验或特征。
            mask_regions:
                shape=(B, L, 2)。
                `mask_regions[..., 0]` 是 includelist，表示希望保留的位置；
                `mask_regions[..., 1]` 是 blacklist，表示必须屏蔽的位置。
            bio_mask:
                当前实现中未实际使用，仅保留统一接口。
            peak_mask:
                shape 常见为 (B, L)。
                若 `merge_peak_mask=True`，会先把 signals 乘上它，表示只在 peak 区域保留信号。
            rna_feat:
                当前实现中未实际使用，仅保留统一接口。

        输出:
            mask:
                shape=(B, L)。
                每个位置一个 0/1 或 [0, 1] 值，表示该位置是否被保留。
                在当前默认分支中通常是硬二值 mask。

        中间形状:
            `seq_input_embeds` -> (B, L, D)；
            `outputs=self.generator(...)` -> (B, L, D)；
            `logits=self.mask_output(outputs)` -> (B, L, 2)；
            后验/先验分布参数 -> 常见为 (B, L)；
            最终 mask -> (B, L)。
        """
        if self.config.merge_peak_mask:
            expanded_mask = peak_mask.unsqueeze(-1)
            signals = signals * expanded_mask

        self.includelist, self.blacklist = mask_regions[...,0], mask_regions[...,1]
        bs, seq_len, _ = seqs.shape
        seq_input_embeds = self.seq_input_layer(seqs)
        inputs_embeds = seq_input_embeds
        if self.config.interact == 'concat':
            signals = signals[..., :self.config.signal_size]
            signal_input_embeds = self.signal_input_layer(signals)
            if self.config.gen_signal:
                inputs_embeds = seq_input_embeds + signal_input_embeds

        assert not (self.config.use_bio_mask and self.config.use_peak_mask)
        # generator
        outputs = self.generator(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            output_hidden_states=False,
            return_dict=False,
        )
        logits = self.mask_output(outputs)
        # calculate the mask distribution by seqs & signals
        self.posterior_dist(logits)
        self.prior_dist(signals, peak_mask=peak_mask)

        if self.config.decouple_x:
            self.couple_post_dist()
            z_dist = self.z_distribution
        else:
            z_dist = self.post_distributions

        if self.config.post_sample:
            soft_mask = z_dist.mean
            if self.config.test_top:
                top_num = int(seq_len * self.config.test_top_percent)
                _, indices = torch.topk(soft_mask, top_num, dim=-1)
                hard_mask = torch.zeros_like(soft_mask)
                batch_indices = torch.arange(bs).unsqueeze(-1).expand_as(indices)
                hard_mask[batch_indices, indices] = 1.0
                mask = hard_mask
            elif self.config.test_soft:
                mask = soft_mask
            else:
                if self.config.pool_mask != 0:
                    soft_mask = smooth_max(soft_mask, self.config.pool_mask)
                hard_mask = (soft_mask >= self.config.sample_threshold).float()
                mask = hard_mask
        else:
            mask = F.gumbel_softmax(logits, tau=self.config.gumbel_temp, hard=True, dim=-1)[:,:,1]
        # includelist and blacklist
        mask[self.blacklist] = 0.0
        if self.config.use_include_list and self.config.mask_region_hard:
            mask[self.includelist] = 1.0

        # middle promoter length = 1
        start = (seq_len - self.promo_len) // 2
        mask[:, start:start + self.promo_len] = 1.0
        return mask


class GeneBiMambaMIRNP(CaduceusPreTrainedModel):
    """
    联合的“mask 学习 + 表达预测”主模型。

    这是整份文件里最核心、最完整的模型。
    它做的事情可以拆成两步：

    第一步：决定哪些位置重要
    - 直接读取外部 `bio_mask` / `peak_mask`
    - 或调用外部 `mask_model`
    - 或在当前模型内部学习一个 `mask.shape=(B, L)`

    第二步：只利用这些重要位置做表达预测
    - 用 mask 过滤或压缩输入
    - 送入 encoder 编码
    - 聚合 promoter/中心区域表示
    - 输出 `logits.shape=(B, 1)`

    所以它的标准输出有三部分：
    1. `logits`：
       shape=(B, 1)，表达量预测
    2. `aux_infor`：
       dict，通常包含 `mask`、`kl_loss`、`continuity_loss`
    3. `mask`：
       shape=(B, L)，最终位置级掩码

    如果你想定位“表达预测为什么出错”或“mask 为什么长这样”，
    最应该先看这个类，尤其是 `forward()`。
    """
    def __init__(self, config, **kwargs):
        """
        初始化“先学 mask、再预测表达量”的联合模型。

        输入:
            config:
                配置对象，不直接是样本张量。
                关键字段包括:
                `base_size`=C_seq、`signal_size`=C_sig、`d_model`=D、
                `center_len`、`gen_n_layer`、`enc_n_layer`、`rna_feat_dim`、
                是否启用外部 mask / bio mask / peak mask / pos_enc 等。

        输出:
            无张量返回值；构建:
            1. mask 生成部分，输出 shape=(B, L) 的位置 mask；
            2. encoder，编码被保留区域，输出 shape=(B, L' , D)；
            3. `self.pToExpr`，输出 shape=(B, 1) 的表达量。

        含义:
            该类把“重要区域选择”和“表达量回归”放在同一个模型里联合训练。
        """
        super().__init__(config, **kwargs)
        self.promo_len = config.center_len
        assert not (config.test_top and config.test_soft)
        assert not (config.use_bio_mask and config.use_peak_mask)
        assert (config.test_soft + config.test_hard + config.test_top) <= 1

        # input layer
        self.seq_input_layer = nn.Linear(config.base_size, config.d_model)
        if config.interact == 'concat':
            self.signal_input_layer = nn.Linear(config.signal_size, config.d_model)

        # position encoding
        if config.pos_enc:
            self.pos_emb = nn.Parameter(torch.zeros(1, config.seq_range, config.d_model))

        if config.use_mask_model:
            self.mask_model = ModelMask(config, **kwargs)
            checkpoint = torch.load(config.mask_model)
            new_state_dict = {k.replace('model.', ''): v for k, v in checkpoint['state_dict'].items()}
            load = self.mask_model.load_state_dict(new_state_dict, strict=False)
            assert len(load.missing_keys) == 0
            for param in self.mask_model.parameters():
                param.requires_grad = False

        elif (not self.config.use_bio_mask) and (not self.config.use_peak_mask):
            # generator
            gen_config = copy.deepcopy(config)
            gen_config.n_layer = config.gen_n_layer
            self.generator = Caduceus(gen_config, **{'ignore_embed_layer': True})

            # prior input weight - signal
            prior_weight = [float(x) for x in config.prior_weight.split(',')]
            prior_weight = [x / sum(prior_weight) for x in prior_weight]
            prior_weight = torch.log(torch.tensor(prior_weight, dtype=torch.float32))
            self.prior_weights = nn.Parameter(prior_weight, requires_grad=config.dist_param_grad)

            # signal beta
            signal_beta = [float(x) for x in config.prior_beta.split(',')]
            signal_beta = torch.tensor(signal_beta, dtype=torch.float32)
            self.signal_betas = nn.Parameter(signal_beta, requires_grad=config.dist_param_grad)

            # mask output
            self.mask_output = nn.Linear(config.d_model, 2)

            # remove grad
            if config.only_x_sig:
                for param in self.generator.parameters():
                    param.requires_grad = False
                for param in self.mask_output.parameters():
                    param.requires_grad = False

        # encoder
        if config.enc_prd_ps:
            # parameter sharing between encoder and predictor
            self.encoder = self.generator
        else:
            enc_config = copy.deepcopy(config)
            enc_config.n_layer = config.enc_n_layer
            self.encoder = Caduceus(enc_config, **{'ignore_embed_layer': True})

        # output
        self.pToExpr = nn.Sequential(
            nn.Linear(config.d_model + config.rna_feat_dim if config.useRNAFeat else config.d_model, config.d_model),
            nn.ReLU(),
            nn.Linear(config.d_model, config.d_model),
            nn.ReLU(),
            nn.Linear(config.d_model, 1),
        )

        # marginal distribution p(z)
        marginal_mean = torch.tensor([config.marginal_mean])
        self.marginal_beta = (1 - marginal_mean) / marginal_mean
        self.marginal_alpha = torch.tensor([1.0])

        # Initialize weights and apply final processing
        self.post_init()

    def couple_post_dist(self):
        """
        融合后验分布与多个信号先验，得到联合的 mask 分布。

        输入:
            无显式参数。
            依赖:
            `self.post_distributions`，常见参数 shape=(B, L)；
            `self.prior_dists` 中多个先验分布，参数 shape 也常见为 (B, L)。

        输出:
            无直接返回值。
            结果保存到 `self.z_distribution`，它是一个 Beta 分布，
            参数 shape 常见为 (B, L)。

        含义:
            `self.z_distribution` 表示“综合序列后验与生物信号先验后，
            每个位置应被保留的概率分布”。
        """
        seq_alpha, seq_beta = self.post_distributions.concentration1, self.post_distributions.concentration0

        weights = F.softmax(self.prior_weights, dim=0)
        sig_alpha_total = torch.tensor(0.0, dtype=seq_alpha.dtype, device=seq_alpha.device)
        sig_beta_total = torch.tensor(0.0, dtype=seq_alpha.dtype, device=seq_alpha.device)
        for idx, prior_dist in enumerate(self.prior_dists):
            sig_alpha, sig_beta = prior_dist.concentration1, prior_dist.concentration0
            sig_alpha_total = sig_alpha_total + sig_alpha * weights[idx]
            sig_beta_total = sig_beta_total + sig_beta * weights[idx]

        # merge two distribution
        if self.config.only_x_sig:
            x_alpha = sig_alpha_total
            x_beta = sig_beta_total
        else:
            x_alpha = seq_alpha + sig_alpha_total  # make value valid, so no -1
            x_beta = seq_beta + sig_beta_total
        x_alpha = x_alpha * self.config.z_scale
        x_beta = x_beta * self.config.z_scale
        self.z_distribution = dist.Beta(x_alpha, x_beta)

    def posterior_dist(self, logit, eps=1e-8):
        """
        把位置级二分类 logits 转成 mask 的后验分布。

        输入:
            logit:
                shape=(B, L, 2)。
                最后一维两个通道分别表示“不保留”和“保留”的打分。
            eps:
                float，小常数，用于防止 Beta 参数为 0。

        输出:
            无直接返回值。
            结果写入 `self.post_distributions`。
            若配置为 Beta 或 Kumaraswamy，分布参数 shape 都常见为 (B, L)。
        """
        alpha_logits = logit[..., 1]  # alpha, dist to 1
        beta_logits = logit[..., 0]  # beta, dist to 0

        alpha = F.softplus(alpha_logits) + self.config.beta_min
        beta = F.softplus(beta_logits) + self.config.beta_min

        if self.config.post_dist == 'kuma':
            self.post_distributions = dist.kumaraswamy.Kumaraswamy(alpha, beta)
        elif self.config.post_dist == 'beta':
            self.post_distributions = dist.Beta(alpha + eps, beta + eps)

    def prior_dist(self, signals, eps=1e-8, peak_mask=None):
        """
        根据逐位置生物学信号生成 mask 先验分布列表。

        输入:
            signals:
                shape=(B, L, C_sig)。
                常见通道包括 H3K27ac、DHS、Hi-C 等。
            eps:
                float，小常数，用于构造 Beta 分布。
            peak_mask:
                shape 常见为 (B, L)。
                当前函数主体中未直接使用，保留接口是为了与其它分支一致。

        输出:
            无直接返回值。
            会在 `self.prior_dists` 中保存若干个先验 Beta 分布；
            每个分布的参数 shape 常见为 (B, L)。
        """
        if self.config.prior_signal == 'h3k27ac':
            prior_signal = signals[...,0].unsqueeze(-1)
        elif self.config.prior_signal == 'DHS':
            prior_signal = signals[...,1].unsqueeze(-1)
        elif self.config.prior_signal == 'hic':
            prior_signal = signals[...,2].unsqueeze(-1)
        elif self.config.prior_signal == 'all':
            prior_signal = signals
        signal_dim = prior_signal.shape[-1]
        self.prior_dists = []
        for i in range(signal_dim):
            cur_alpha = (prior_signal[...,i] + self.config.beta_min) * self.config.prior_scale_factor
            if self.config.max_pool_size > 0:
                smooth_max(cur_alpha, window_size=self.config.max_pool_size)
            # # merge peak mask
            # if self.config.merge_peak_mask:
            #     cur_alpha = torch.where(peak_mask < 0.1, 0.0, cur_alpha)
            distribution = dist.Beta(cur_alpha + eps, (self.signal_betas[i] + self.config.beta_min) * self.config.prior_scale_factor)
            self.prior_dists.append(distribution)

        # add the includelist, regard as a new signal
        if self.config.use_include_list and (not self.config.mask_region_hard):
            include_alpha = self.includelist.to(signals.dtype) * self.config.include_alpha
            include_dist = dist.Beta(include_alpha + eps, eps)
            self.prior_dists.append(include_dist)

    def kl_divergence(self):
        """
        计算 mask 分布的 KL 正则项。

        输入:
            无显式参数。
            依赖先前已构造好的 `self.post_distributions`、`self.prior_dists`
            或 `self.z_distribution`。

        输出:
            kl_loss_total:
                shape=() 的标量 Tensor。
                表示整个 batch 的平均 KL 散度，用于约束学到的 mask
                不要过度偏离先验或预设的 marginal 分布。
        """
        if self.config.decouple_x:
            marginal_alpha = self.marginal_alpha * self.config.marginal_scale
            marginal_beta = self.marginal_beta * self.config.marginal_scale
            marginal_alpha = marginal_alpha.to(self.prior_weights.device)
            marginal_beta = marginal_beta.to(self.prior_weights.device)
            marginal_z_dist = dist.Beta(marginal_alpha, marginal_beta)
            kl_loss = dist.kl_divergence(self.z_distribution, marginal_z_dist)
            kl_loss = torch.mean(torch.mean(kl_loss, dim=1))
            return kl_loss

        weights = F.softmax(self.prior_weights, dim=0)

        post_dist = self.post_distributions
        prior_dists = self.prior_dists
        kl_loss_total = torch.tensor(0.0, dtype=self.prior_weights.dtype, device=self.prior_weights.device)

        for idx, prior_dist in enumerate(prior_dists):
            if self.config.post_dist == 'beta':
                kl_loss = dist.kl_divergence(post_dist, prior_dist)
            elif self.config.post_dist == 'kuma':
                kl_loss = kldivergence_kuma(post_dist, prior_dist.concentration1, prior_dist.concentration0)
            else:
                raise NotImplementedError()
            kl_loss = torch.mean(torch.mean(kl_loss, dim=1))
            kl_loss_total = kl_loss_total + weights[idx] * kl_loss
        return kl_loss_total

    def aux_loss(self, mask):
        """
        计算 mask 的辅助损失。

        输入:
            mask:
                shape=(B, L)。
                最终用于筛选序列位置的 mask，可以是硬 0/1，也可以是 soft 值。

        输出:
            aux_loss:
                dict，包含:
                `kl_loss`: shape=() 的标量 Tensor 或 None；
                `continuity_loss`: shape=() 的标量 Tensor 或 None。

        含义:
            `kl_loss` 约束分布不要偏离先验过多；
            `continuity_loss` 惩罚相邻位置剧烈跳变，鼓励保留区域更连续。
        """
        kl_loss = self.kl_divergence() if self.config.aux_loss_kl else None
        l_padded_mask = torch.cat([mask[:,0].unsqueeze(1), mask], dim=1)
        r_padded_mask = torch.cat([mask, mask[:,-1].unsqueeze(1)], dim=1)
        continuity_cost = torch.mean(torch.mean(torch.abs(l_padded_mask - r_padded_mask), dim=1)) if self.config.aux_loss_con else None
        aux_loss = {
            'kl_loss': kl_loss,
            'continuity_loss': continuity_cost,
        }
        return aux_loss

    def forward(
        self,
        seqs,
        signals,
        mask_regions=None,
        bio_mask=None,
        peak_mask=None,
        rna_feat=None,
    ):
        """
GeneBiMambaMIRNP.forward
========================

这个 forward 是整份 `GeneExpformer.py` 里最核心的一段逻辑，
它把“位置选择（mask 学习）”和“表达量预测（gene expression prediction）”
放进同一次前向传播里联合完成。

如果只用一句话概括它的作用，可以写成：

    seqs + signals (+ 先验区域 / 外部mask / RNA特征)
        -> 决定哪些位置重要（得到 mask）
        -> 只用这些重要位置做上下文编码
        -> 聚合 promoter / 中心区域表示
        -> 输出每个样本的表达量预测 logits

===============================================================================
一、它在整个文件中的位置
===============================================================================

从整个 `GeneExpformer.py` 来看，这个函数可以看成是全文件能力的总集成：

1. 文件前半部分提供了若干工具函数
   - `entropy`
   - `smooth_max`
   - `moving_average_cal`
   - `gumbel_softmax_threshold`
   - `Beta_fn`
   - `kldivergence_kuma`

   这些函数负责 mask 学习过程中常见的底层运算，例如：
   - 概率平滑
   - Gumbel-Softmax 采样
   - Beta / Kumaraswamy 分布相关计算
   - KL 散度近似

2. 文件中间定义了几个“直接表达预测”的 backbone 模型
   - `GeneExpHyena`
   - `GeneExpMamba`
   - `GeneExpBiMamba`

   这些模型的共同特点是：
   - 直接编码序列
   - 不显式学习一个位置级 mask
   - 最终直接输出表达量

3. `ModelMask`
   是一个“独立的 mask 预测器”，只负责输出：
       mask.shape = (B, L)

4. `GeneBiMambaMIRNP`
   则是整个文件最完整的主模型：
   - 它既可以直接使用外部先验 mask；
   - 也可以调用外部训练好的 `ModelMask`；
   - 还可以自己内部生成 posterior/prior 分布并学习 mask；
   - 最后再把 mask 用到 encoder 上做表达预测。

所以这个 `forward()` 可以理解为：
“把文件里前面那些工具、mask 分布建模思想、BiMamba/Caduceus 编码器，以及表达回归头，全部串起来的最终执行入口。”

===============================================================================
二、这个 forward 的总目标
===============================================================================

这个函数一次前向传播要完成两件事：

--------------------------------
任务 A：得到位置级 mask
--------------------------------

mask 的语义是：

- 对输入序列上的每个位置，都决定它是否应该被保留；
- `mask[b, i] = 1` 表示第 b 个样本的第 i 个位置应被保留；
- `mask[b, i] = 0` 表示该位置应被屏蔽；
- 在 soft 情况下，mask 也可能是 [0,1] 的连续值，表示保留强度或概率。

这个 mask 可以来自四种来源之一：

1. 外部给定的 `bio_mask`
2. 外部给定的 `peak_mask`
3. 外部独立模型 `self.mask_model`
4. 当前模型内部的 generator + posterior/prior 分布建模

--------------------------------
任务 B：基于 mask 做表达量预测
--------------------------------

得到 mask 后，模型会：

- 先把输入编码成位置级 hidden embeddings；
- 再按 mask 过滤、压缩或置零；
- 然后送入 encoder 建模上下文；
- 从 promoter / 中心区域取出表示；
- 做平均池化，得到样本级向量；
- 若启用了 RNA 特征，则与 `rna_feat` 拼接；
- 最后用 `self.pToExpr` 输出：
      logits.shape = (B, 1)

也就是每个样本一个表达量预测值。

===============================================================================
三、输入张量与全局符号
===============================================================================

为了理解整个 forward，先统一约定各维度符号：

- B:
  batch size，批大小

- L:
  输入序列长度
  通常是以 TSS 为中心截出来的固定窗口长度

- C_seq:
  序列输入通道维度
  例如 DNA one-hot 时通常为 4

- C_sig:
  生物学信号通道维度
  例如 H3K27ac / DNase / Hi-C 等逐位置信号

- C_rna:
  样本级 RNA 特征维度

- D:
  模型主干隐藏维度，即 `config.d_model`

--------------------------------
输入 1：seqs
--------------------------------
shape = (B, L, C_seq)

含义：
- 每个样本是一段长度为 L 的序列窗口；
- 每个位置有 C_seq 维序列特征；
- 常见是 DNA one-hot。

--------------------------------
输入 2：signals
--------------------------------
shape = (B, L, C_sig)

含义：
- 每个位置对应的生物学信号；
- 例如开放染色质、组蛋白修饰、Hi-C 联系强度等；
- 它既可能参与 mask 学习，也可能参与 encoder 输入。

--------------------------------
输入 3：mask_regions
--------------------------------
shape = (B, L, 2)

含义：
- `mask_regions[..., 0]`：includelist
- `mask_regions[..., 1]`：blacklist

语义：
- includelist 表示“希望保留”的位置；
- blacklist 表示“必须屏蔽”的位置。

--------------------------------
输入 4：bio_mask
--------------------------------
常见 shape = (B, L, 2)

当前在这个 forward 中，若启用 `use_bio_mask=True`，
实际使用的是：
    bio_mask[..., 1]

即把它视为最终保留 mask。

--------------------------------
输入 5：peak_mask
--------------------------------
shape = (B, L)

有两种用途：
1. `use_peak_mask=True` 时，直接作为最终 mask；
2. `merge_peak_mask=True` 时，先乘到 signals 上，过滤掉非 peak 区域信号。

--------------------------------
输入 6：rna_feat
--------------------------------
shape = (B, C_rna)

含义：
- 样本级额外特征；
- 它不是逐位置特征，而是整条样本附加属性；
- 最后会和 pooled hidden states 拼接后一起做表达量预测。

===============================================================================
四、输出张量
===============================================================================

这个函数返回三个对象：

1. logits
   shape = (B, 1)

   含义：
   - 每个样本一个表达量预测值；
   - 是最终主任务输出。

2. aux_infor
   类型：dict

   至少包含：
   - `'mask'`: shape = (B, L)

   如果 mask 是内部学习得到的，通常还包含：
   - `'kl_loss'`: 标量 Tensor
   - `'continuity_loss'`: 标量 Tensor

   含义：
   - 提供训练时需要的辅助正则项；
   - 同时也方便调试观察 mask。

3. mask
   shape = (B, L)

   含义：
   - 当前真正用于筛选位置的最终 mask；
   - 它可能是硬二值，也可能是 soft mask；
   - 但在大多数训练/测试设置中，最终往往会变成接近 0/1 的形式。

===============================================================================
五、forward 的完整执行流程
===============================================================================

整个 forward 大致可以分成 7 个阶段：

--------------------------------
阶段 1：可选地先用 peak_mask 过滤 signals
--------------------------------

代码逻辑：
    if self.config.merge_peak_mask:
        signals = signals * peak_mask.unsqueeze(-1)

形状变化：
- peak_mask: (B, L)
- peak_mask.unsqueeze(-1): (B, L, 1)
- signals: (B, L, C_sig)

广播后结果仍是：
- signals: (B, L, C_sig)

作用：
- 把非 peak 区域的信号置零；
- 但这一步还没有决定最终 mask，只是先改造输入信号。

--------------------------------
阶段 2：准备区域先验 + 输入 embedding
--------------------------------

先从 `mask_regions` 中拆出：
- self.includelist: (B, L)
- self.blacklist:   (B, L)

然后：
    seq_input_embeds = self.seq_input_layer(seqs)

形状：
- seqs: (B, L, C_seq)
- seq_input_embeds: (B, L, D)

如果 `pos_enc=True`，再加上位置编码：
- self.pos_emb: 一般可广播到 (1, L, D)
- 最终仍为：
    seq_input_embeds: (B, L, D)

接着初始化：
- `inputs_embeds_enc`
- `inputs_embeds`

它们一开始都等于 `seq_input_embeds`。

如果配置了 `interact == 'concat'`，
则会先把 `signals` 截断到 `signal_size` 个通道，
再经过：
    signal_input_embeds = self.signal_input_layer(signals)

得到：
- signal_input_embeds: (B, L, D)

之后以“相加融合”的方式和序列 embedding 合并：
- inputs_embeds_enc: (B, L, D)
- 某些配置下 inputs_embeds 也会变成融合后的版本

这里要注意：
虽然配置名叫 `'concat'`，
但当前真正执行的是“各自线性投影后再相加”，不是简单沿最后一维拼接后直接送入 encoder。

--------------------------------
阶段 3：决定 mask 从哪里来
--------------------------------

这是全函数最核心的一步。

mask 有四条分支。

================================
分支 A：直接使用 bio_mask
================================

条件：
    self.config.use_bio_mask == True

执行：
    mask = bio_mask[..., 1]

形状：
- mask: (B, L)

含义：
- 直接把外部生物学先验当作最终位置保留结果；
- 不再让模型自己学习 mask。

================================
分支 B：直接使用 peak_mask
================================

条件：
    self.config.use_peak_mask == True

执行：
    mask = peak_mask

形状：
- mask: (B, L)

含义：
- 把 peak/open chromatin 区域直接当作最终应保留区域。

================================
分支 C：调用独立的 ModelMask
================================

条件：
    self.config.use_mask_model == True

执行：
    mask = self.mask_model(...)

`self.mask_model` 就是文件里前面定义的 `ModelMask`，
它内部会做：
- generator 编码
- logits 生成
- posterior/prior 分布建模
- Gumbel 或阈值化
- includelist/blacklist/promoter 强制修正

其输出一般是：
- mask: (B, L)

但在当前联合模型里，这个分支又额外做了一次 top-k 二值化：

1. 计算每个样本保留多少位置：
    top_num = int(top_mask_percent * seq_len)

2. 找每个样本得分最高的 top-k 位置：
    topk_indices: (B, top_num)

3. 构造固定稀疏度的二值 mask：
    binary_mask: (B, L)

最终：
- mask 变为每个样本恰好保留 `top_num` 个位置的硬二值 mask。

================================
分支 D：当前模型内部学习 mask
================================

这是默认分支，也是整份代码最“模型化”的部分。

执行流程如下：

1. 用 generator 编码输入：
   - inputs_embeds: (B, L, D)
   - outputs = self.generator(...)

   输出通常仍是：
   - outputs: (B, L, D)

2. 用 `mask_output` 产生二分类 logits：
   - logits = self.mask_output(outputs)
   - shape = (B, L, 2)

   最后一维两个通道可理解为：
   - logits[..., 0]：不保留
   - logits[..., 1]：保留

3. 构造 posterior 分布：
   - `self.posterior_dist(logits)`

   内部会把 logits 通过 softplus 转成正参数，
   然后构造：
   - Beta 分布，或
   - Kumaraswamy 分布

   分布参数常见 shape：
   - (B, L)

4. 根据 signals 构造 prior 分布：
   - `self.prior_dist(signals, peak_mask=peak_mask)`

   会根据配置选择信号来源：
   - 只用 H3K27ac
   - 只用 DHS
   - 只用 Hi-C
   - 或全部信号

   对每个选中的信号通道构造一个 Beta 先验分布，
   形成 `self.prior_dists` 列表。

5. 若 `decouple_x=True`，
   则用 `couple_post_dist()` 将：
   - posterior
   - 多个先验分布

   按学习到的权重融合成一个新的联合分布：
   - `self.z_distribution`

   否则直接使用：
   - `self.post_distributions`

6. 从分布里得到 mask

   分两大种情况：

   --------------------------------
   D1. `post_sample=True`
   --------------------------------

   表示 mask 来自连续分布（Beta/Kuma）的均值或采样。

   测试阶段：
   - `soft_mask = z_dist.mean`，每个位置一个分布，取均值作为 soft mask

   然后根据配置有三种策略：
   - `test_top`：只保留 top-k 位置
   - `test_soft`：直接使用 soft mask
   - `test_hard`：阈值化成 0/1 mask

   训练阶段：
   - `soft_mask = z_dist.rsample()`

   然后：
   - 可先经过 `smooth_max` 做平滑
   - 若 `post_hard_dist=True`，再做 straight-through 硬阈值
   - 否则保留为 soft mask

   --------------------------------
   D2. `post_sample=False`
   --------------------------------

   使用：
       F.gumbel_softmax(logits, tau, hard=True, dim=-1)[:, :, 1]

   结果：
   - mask: (B, L)

   含义：
   - 每个位置做一个近似可微的二分类采样；
   - 取“保留类”的那一列作为最终 mask。

--------------------------------
阶段 4：对 mask 做硬规则修正
--------------------------------

无论 mask 是从哪条分支来的，在“内部学习 mask”的默认路径下都会进一步叠加生物学/任务规则。

主要包括：

1. blacklist 强制置零
   - blacklist 区域不允许被保留

2. includelist 强制置一（若配置要求硬约束）
   - includelist 区域必须保留

3. promoter 中心区域强制置一
   - 中间长度为 `promo_len` 的区域一定保留
   - 这是很强的任务先验：
     promoter/TSS 中心区域不能被 mask 掉

4. 计算辅助损失
   - `kl_loss`
   - `continuity_loss`

其中：
- `kl_loss` 用来约束 mask 分布不要偏离 prior / marginal 太远；
- `continuity_loss` 惩罚相邻位置 mask 剧烈跳变，鼓励保留区域更连续。

最终 `aux_infor` 至少含：
- `'mask'`

在学习式分支里一般还会含：
- `'kl_loss'`
- `'continuity_loss'`

--------------------------------
阶段 5：把 mask 用到 encoder 输入上
--------------------------------

拿到最终 `mask` 后，接下来是表达预测部分。

这里分两种模式。

================================
模式 A：pos_enc = True
================================

这时不会简单地把无效位置乘成 0，
而是会“真正压缩序列”，只保留 mask=1 的 token。

步骤：

1. 统计每个样本保留了多少位置：
   - valid_counts: (B,)

2. 取 batch 内最大有效长度：
   - max_valid_len: 标量

3. 构造新的 padded 张量：
   - padded_inputs_embeds_enc: (B, max_valid_len, D)

4. 用布尔索引把原来 `inputs_embeds_enc` 中 mask==1 的位置抽出来，
   依次放入新张量中。

最终：
- encoder 输入从原来的 (B, L, D)
  变成：
  (B, L_valid_max, D)

这里的 `L_valid_max` 是该 batch 内最长的有效长度。

这种做法的含义是：
- 真正只对被选中的位置建模；
- 而不是让 encoder 看完整个长度但其中很多位置是零。

================================
模式 B：pos_enc = False
================================

这时处理更简单：

    inputs_embeds_enc = inputs_embeds_enc * mask.unsqueeze(-1)

形状：
- mask.unsqueeze(-1): (B, L, 1)
- inputs_embeds_enc:  (B, L, D)

结果：
- 仍是 (B, L, D)

含义：
- 不删除位置，只把未保留位置的 embedding 置零。

--------------------------------
阶段 6：encoder 编码
--------------------------------

执行：
    outputs_enc = self.encoder(...)

输入可能是：
- (B, L, D)，若 `pos_enc=False`
- (B, L_valid_max, D)，若 `pos_enc=True`

输出通常对应为：
- outputs_enc: (B, L', D)

其中：
- L' = L，若没有压缩；
- L' = L_valid_max，若做了压缩。

这部分 encoder 使用的是 Caduceus/Bi-Mamba 结构，
负责在保留下来的 token 之间建模上下文关系。

--------------------------------
阶段 7：聚合 promoter / 中心区域并预测表达量
--------------------------------

encoder 输出后并不是总直接全长平均，而是可能只取中间区域。

分两种情况：

1. `pos_enc=True and center_len=True`
   - 因为原始序列已经被压缩，所以 promoter 在压缩后序列中的索引不再固定；
   - 代码通过统计左半边保留位置数来推断 promoter 在压缩序列中的位置；
   - 然后用 `gather` 把 promoter 对应的那一段 hidden states 取出来。

   最终：
   - hidden_states: (B, promo_len, D)

2. `center_len=True` 但未压缩
   - 直接取当前序列长度维中间的一段：
     (B, center_len, D)

3. 若不启用 center_len
   - 则对整个 encoder 输出使用：
     hidden_states = outputs_enc

之后统一做：
    hidden_states = torch.mean(hidden_states, dim=1)

得到：
- hidden_states: (B, D)

若启用 `useRNAFeat=True`，则：
    p_embed = cat([hidden_states, rna_feat], dim=-1)

结果：
- p_embed: (B, D + C_rna)

否则：
- p_embed: (B, D)

最后通过表达头：
    logits = self.pToExpr(p_embed)

输出：
- logits: (B, 1)

===============================================================================
六、这个 forward 的设计思想
===============================================================================

从建模思想上看，这个函数体现了几个很明确的假设：

1. 不是整段序列都同样重要
   - 所以要先学一个位置级 mask；
   - 决定哪些位置真正值得 encoder 花计算量去看。

2. 生物学先验应该参与 mask 学习
   - signals 用于构造 prior；
   - includelist / blacklist 提供硬区域约束；
   - promoter 中心区域强制保留。

3. mask 不只是解释工具，也是计算路径的一部分
   - 它不只是辅助可视化；
   - 它直接决定 encoder 实际看到哪些 token。

4. 表达预测是样本级任务，但重要性判断是位置级任务
   - 先在 `(B, L)` 级别做选择；
   - 再在 `(B, D)` 级别做回归。

5. 支持多种实验设置
   - 完全用外部 mask
   - 用独立 mask_model
   - 用内部生成式分布学习 mask
   - soft / hard / top-k / gumbel / threshold 多种推理方式

这使得它既适合做主模型，也适合做大量 ablation。

===============================================================================
七、主要中间张量形状汇总
===============================================================================

输入：
- seqs:                (B, L, C_seq)
- signals:             (B, L, C_sig)
- mask_regions:        (B, L, 2)
- bio_mask:            (B, L, 2) 或兼容形式
- peak_mask:           (B, L)
- rna_feat:            (B, C_rna)

embedding：
- seq_input_embeds:    (B, L, D)
- signal_input_embeds: (B, L, D)
- inputs_embeds:       (B, L, D)
- inputs_embeds_enc:   (B, L, D)

mask 学习：
- mask logits:         (B, L, 2)
- posterior 参数:      (B, L)
- prior 参数:          (B, L)
- mask:                (B, L)

encoder 输入：
- 若未压缩:            (B, L, D)
- 若压缩后:            (B, L_valid_max, D)

encoder 输出：
- outputs_enc:         (B, L', D)

中心截取后：
- hidden_states:       (B, center_len, D)
  或                   (B, promo_len, D)

池化后：
- hidden_states:       (B, D)

拼接 RNA 后：
- p_embed:             (B, D + C_rna)

最终输出：
- logits:              (B, 1)

===============================================================================
八、和文件里其他类的关系
===============================================================================

为了对这个 forward 的定位更清楚，可以和其他类对比：

1. `GeneExpHyena`
   - 直接编码整段序列
   - 不显式学习 mask
   - 更像简单 baseline

2. `GeneExpMamba`
   - 使用 token 化输入
   - 仍然不显式学 mask

3. `GeneExpBiMamba`
   - 用 Caduceus/Bi-Mamba 做 backbone
   - 可融合 signals
   - 但仍不显式做位置选择

4. `ModelMask`
   - 只负责输出 mask
   - 不做表达预测

5. `GeneBiMambaMIRNP.forward`
   - 把 `ModelMask` 那条“位置选择”的思想，
     和 `GeneExpBiMamba` 那条“上下文编码 + 表达回归”的思想，
     融合成一个统一训练目标。

所以从项目层面看，
这个函数就是“mask 学习版表达预测器”的最终落地实现。

===============================================================================
九、一句话总结
===============================================================================

这个 forward 是一个“带生物学先验约束的、可学习位置选择机制的表达预测主流程”：

它先根据序列、信号和先验区域信息决定哪些碱基位置值得保留，
再只用这些位置做上下文编码，
最后从 promoter/中心区域提取样本级表示并回归得到基因表达量预测值。
"""
        if self.config.merge_peak_mask:
            expanded_mask = peak_mask.unsqueeze(-1)
            signals = signals * expanded_mask

        self.includelist, self.blacklist = mask_regions[...,0], mask_regions[...,1]
        bs, seq_len, _ = seqs.shape
        seq_input_embeds = self.seq_input_layer(seqs)
        if self.config.pos_enc:
            # add positional embedding
            seq_input_embeds = seq_input_embeds + self.pos_emb
        inputs_embeds_enc = inputs_embeds = seq_input_embeds
        if self.config.interact == 'concat':
            signals = signals[..., :self.config.signal_size]
            signal_input_embeds = self.signal_input_layer(signals)
            inputs_embeds_enc = seq_input_embeds + signal_input_embeds
            if self.config.gen_signal or self.config.enc_prd_ps:
                inputs_embeds = seq_input_embeds + signal_input_embeds

        if self.config.use_bio_mask:
            mask = bio_mask[...,1]
            aux_infor = {
                'mask': mask,
            }
        elif self.config.use_peak_mask:
            mask = peak_mask
            aux_infor = {
                'mask': mask,
            }
        elif self.config.use_mask_model:
            mask = self.mask_model(seqs=seqs, signals=signals, mask_regions=mask_regions, bio_mask=bio_mask, peak_mask=peak_mask, rna_feat=rna_feat)
            top_num = int(self.config.top_mask_percent * seq_len)
            topk_indices = torch.topk(mask, top_num, dim=1).indices
            binary_mask = torch.zeros_like(mask)
            binary_mask.scatter_(1, topk_indices, 1)
            mask = binary_mask
            aux_infor = {
                'mask': mask,
            }
        else:
            # generator
            outputs = self.generator(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                output_hidden_states=False,
                return_dict=False,
            )
            logits = self.mask_output(outputs)
            # calculate the mask distribution by seqs & signals
            self.posterior_dist(logits)
            self.prior_dist(signals, peak_mask=peak_mask)

            if self.config.decouple_x:
                self.couple_post_dist()
                z_dist = self.z_distribution
            else:
                z_dist = self.post_distributions

            if self.config.post_sample:
                if not self.training:
                    soft_mask = z_dist.mean
                    if self.config.test_top:
                        top_num = int(seq_len * self.config.test_top_percent)
                        _, indices = torch.topk(soft_mask, top_num, dim=-1)
                        hard_mask = torch.zeros_like(soft_mask)
                        batch_indices = torch.arange(bs).unsqueeze(-1).expand_as(indices)
                        if self.config.test_top_soft:
                            hard_mask[batch_indices, indices] = soft_mask[batch_indices, indices]
                        else:
                            hard_mask[batch_indices, indices] = 1.0
                        mask = hard_mask
                    elif self.config.test_soft:
                        mask = soft_mask
                    elif self.config.test_hard:
                        if self.config.pool_mask != 0:
                            soft_mask = smooth_max(soft_mask, self.config.pool_mask)
                        hard_mask = (soft_mask >= self.config.sample_threshold).float()
                        mask = hard_mask
                else:
                    soft_mask = z_dist.rsample()
                    if self.config.pool_mask != 0:
                        soft_mask = smooth_max(soft_mask, self.config.pool_mask)
                    if self.config.post_hard_dist:
                        hard_mask = (soft_mask >= self.config.sample_threshold).float()
                        mask = hard_mask - soft_mask.detach() + soft_mask  # differentiable hard mask
                    else:
                        mask = soft_mask.clone()
            else:
                mask = F.gumbel_softmax(logits, tau=self.config.gumbel_temp, hard=True, dim=-1)[:,:,1]
            # includelist and blacklist
            mask[self.blacklist] = 0.0
            if self.config.use_include_list and self.config.mask_region_hard:
                mask[self.includelist] = 1.0

            # middle promoter length = 1
            start = (seq_len - self.promo_len) // 2
            mask[:, start:start + self.promo_len] = 1.0
            # get aux loss
            aux_infor = self.aux_loss(mask=mask)
            aux_infor['mask'] = mask

        # encoder
        if self.config.pos_enc:
            valid_counts = mask.sum(dim=1)
            max_valid_len = valid_counts.max()
            padded_inputs_embeds_enc = torch.full((bs, int(max_valid_len), self.config.d_model), 0,
                                                  dtype=inputs_embeds_enc.dtype, device=inputs_embeds_enc.device)
            range_tensor = torch.arange(int(max_valid_len), device=inputs_embeds_enc.device).unsqueeze(0)
            valid_positions = range_tensor < valid_counts.unsqueeze(1)
            padded_inputs_embeds_enc[valid_positions] = inputs_embeds_enc[mask == 1]
            inputs_embeds_enc = padded_inputs_embeds_enc
        else:
            inputs_embeds_enc = inputs_embeds_enc * mask.unsqueeze(-1)
        outputs_enc = self.encoder(
            input_ids=None,
            inputs_embeds=inputs_embeds_enc,
            output_hidden_states=False,
            return_dict=False,
        )

        # output
        hidden_states = outputs_enc
        if self.config.pos_enc and self.config.center_len:
            valid_counts_left = mask[:,:seq_len//2].sum(dim=1) - self.promo_len // 2
            promo_indices = valid_counts_left.unsqueeze(1) + torch.arange(self.promo_len,
                                                                          device=outputs_enc.device).unsqueeze(0)
            batch_indices = promo_indices.unsqueeze(-1).expand(-1, -1, outputs_enc.shape[-1]).to(torch.int64)
            hidden_states = outputs_enc.gather(1, batch_indices)

        elif self.config.center_len:
            start_index = (hidden_states.shape[1] - self.config.center_len) // 2
            end_index = start_index + self.config.center_len
            hidden_states = hidden_states[:, start_index: end_index, :]

        hidden_states = torch.mean(hidden_states, dim=1)

        p_embed = torch.cat([hidden_states, rna_feat], dim=-1) if self.config.useRNAFeat else hidden_states
        logits = self.pToExpr(p_embed)

        logits = logits.float()

        return logits, aux_infor, mask

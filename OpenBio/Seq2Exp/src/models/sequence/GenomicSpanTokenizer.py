"""
GenomicSpanTokenizer.py
=======================

这是一个用于 genomic multimodal tokenization 的最小可行原型，并支持“聚合后可选继续过 backbone”。

主要逻辑：
1. 逐位置多模态输入（DNA one-hot + epi 信号）先过 backbone，得到 `H: (B, L, D)`；
2. 用固定多尺度重叠窗口构造 span；
3. 对 span 做 pooling 得到 `Z: (B, N_spans, D)`；
4. 用少量 learnable latent tokens 做 cross-attention 聚合，得到 `T: (B, K, D)`；
5. `T` 可以按配置选择：
   - 直接进任务头；
   - 先过“后置 token backbone”再进任务头。

关键可配置参数（见 `GenomicSpanTokenizerModel.__init__`）：
- `span_sizes` / `stride_ratio`：控制多尺度 span 的长度与重叠；
- `num_latent_tokens`：latent token 数；
- `cross_attention_layers` / `self_attention_layers`：聚合模块深度；
- `post_token_backbone`：`"none" | "transformer" | "caduceus"`，控制聚合后是否再过 backbone；
- `post_token_backbone_layers`：后置 backbone 层数；
- `post_token_num_heads`：后置 transformer 的头数（仅 transformer 模式生效）；
- `num_outputs` / `use_rna_feat`：下游任务头配置。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

# Make the project root importable when running this file directly from any cwd.
# File path: <repo_root>/src/models/sequence/GenomicSpanTokenizer.py
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from caduceus.configuration_caduceus import CaduceusConfig
from caduceus.modeling_caduceus import Caduceus


def _compute_stride(span_size: int, stride_ratio: float) -> int:
    """根据 span 长度和比例计算 stride，至少为 1。"""
    return max(1, int(round(span_size * stride_ratio)))


def _compute_span_starts(sequence_length: int, span_size: int, stride_ratio: float) -> List[int]:
    """
    生成单一尺度下所有 span 的起点。

    规则：
    - 默认按固定 stride 滑动；
    - 如果最后一个窗口没有覆盖到序列尾部，则额外补一个以尾部对齐的窗口；
    - 如果 `span_size >= sequence_length`，则退化成单个 `[0, sequence_length)` span。
    """
    if sequence_length <= span_size:
        return [0]

    stride = _compute_stride(span_size, stride_ratio)
    starts = list(range(0, sequence_length - span_size + 1, stride))
    last_start = sequence_length - span_size
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def _to_int(value: Any, default: int) -> int:
    """把可选配置值安全转换为 int。"""
    if value is None:
        return int(default)
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _resolve_caduceus_from_model_cfg(
    model_cfg: Optional[Dict[str, Any]],
    default_layers: int,
    default_d_model: int,
) -> Tuple[str, int, int]:
    """
    从“完整模型配置片段”（如 gene_express_bi_mamba.yaml）解析出 Caduceus 主干信息。

    返回：
    - backbone_name（当前仅支持 caduceus）
    - n_layers
    - d_model
    """
    if model_cfg is None:
        return "caduceus", default_layers, default_d_model

    model_name = model_cfg.get("_name_", None)
    if model_name not in {"GeneExpBiMamba", "GeneExpMamba", "BiMambaMIRNP"}:
        raise ValueError(
            f"当前仅支持从 GeneExpBiMamba/GeneExpMamba/BiMambaMIRNP 解析 backbone，收到: {model_name}"
        )

    cfg = model_cfg.get("config", {})
    if cfg is None:
        cfg = {}

    resolved_layers = _to_int(cfg.get("n_layer", cfg.get("enc_n_layer", default_layers)), default_layers)
    resolved_d_model = _to_int(cfg.get("d_model", default_d_model), default_d_model)
    return "caduceus", resolved_layers, resolved_d_model


class FeedForwardBlock(nn.Module):
    """标准 pre-norm MLP block，服务于 backbone 和 latent token block。"""

    def __init__(self, d_model: int, mlp_ratio: int = 4, dropout: float = 0.1):
        super().__init__()
        hidden_dim = d_model * mlp_ratio
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CrossAttentionBlock(nn.Module):
    """
    latent token 读 span token 的 cross-attention block。

    输入输出：
    - `latents.shape = (B, K, D)`
    - `context.shape = (B, N_spans, D)`
    - 输出 `latents.shape = (B, K, D)`
    """

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.context_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = FeedForwardBlock(d_model=d_model, mlp_ratio=4, dropout=dropout)

    def forward(
        self,
        latents: torch.Tensor,
        context: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.cross_attn(
            query=self.query_norm(latents),
            key=self.context_norm(context),
            value=self.context_norm(context),
            need_weights=return_attention,
            average_attn_weights=False,
        )
        latents = latents + self.out_dropout(attn_out)
        latents = latents + self.ff(self.ff_norm(latents))
        return latents, attn_weights


class SelfAttentionBlock(nn.Module):
    """
    对 latent tokens 自身再做一层轻量 self-attention。

    输入输出：
    - 输入 `x.shape = (B, K, D)`
    - 输出 `x.shape = (B, K, D)`
    """

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.out_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = FeedForwardBlock(d_model=d_model, mlp_ratio=4, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, attn_weights = self.self_attn(
            query=self.attn_norm(x),
            key=self.attn_norm(x),
            value=self.attn_norm(x),
            need_weights=return_attention,
            average_attn_weights=False,
        )
        x = x + self.out_dropout(attn_out)
        x = x + self.ff(self.ff_norm(x))
        return x, attn_weights


class GenomicBackbone(nn.Module):
    """
    复用现有 GeneExpformer 系列 backbone 的逐位置多模态 adapter。

    结构：
    1. 把 `sequence` 和 `epi` 在通道维拼接
    2. 用一个输入投影层映射到 `D`
    3. 直接复用 `GeneExpBiMamba` 路线里的 `Caduceus(inputs_embeds=...)` backbone
    4. 输出逐位置 hidden states

    当前默认实现的目标不是重新发明 backbone，
    而是让 span tokenizer 的前半段尽量贴合项目中已有、已验证的序列编码骨架。

    输入：
    - `sequence.shape = (B, L, 4)`
    - `epi.shape = (B, L, C_epi)`

    输出：
    - `hidden_states.shape = (B, L, D)`
    """

    def __init__(
        self,
        seq_in_dim: int = 4,
        epi_in_dim: int = 2,
        d_model: int = 128,
        n_layers: int = 2,
        dropout: float = 0.1,
        backbone_name: str = "caduceus",
        bidirectional: bool = True,
    ) -> None:
        super().__init__()
        if backbone_name != "caduceus":
            raise NotImplementedError(
                "当前原型只实现了 `caduceus` 复用路径。"
                "如果后续要接 Hyena/Mamba，可在这里继续扩展。"
            )

        self.seq_in_dim = seq_in_dim
        self.epi_in_dim = epi_in_dim
        self.d_model = d_model
        self.backbone_name = backbone_name

        self.input_layer = nn.Linear(seq_in_dim + epi_in_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)

        backbone_config = CaduceusConfig(
            d_model=d_model,
            n_layer=n_layers,
            vocab_size=16,
            ssm_cfg={"use_fast_path": False},
            fused_add_norm=False,
            residual_in_fp32=True,
            bidirectional=bidirectional,
            bidirectional_strategy="add",
            bidirectional_weight_tie=True,
            rcps=False,
            interact="concat",
            base_size=seq_in_dim,
            signal_size=epi_in_dim,
            center_len=0,
            useRNAFeat=False,
            output_hidden_states=False,
            rms_norm=False,
        )
        self.backbone = Caduceus(backbone_config, ignore_embed_layer=True)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, sequence: torch.Tensor, epi: torch.Tensor) -> torch.Tensor:
        if sequence.ndim != 3:
            raise ValueError(f"sequence 应为 3 维张量 `(B, L, 4)`，当前得到 {tuple(sequence.shape)}。")
        if epi.ndim != 3:
            raise ValueError(f"epi 应为 3 维张量 `(B, L, C_epi)`，当前得到 {tuple(epi.shape)}。")
        if sequence.shape[:2] != epi.shape[:2]:
            raise ValueError("sequence 和 epi 的 batch/length 维度必须一致。")
        if sequence.size(-1) != self.seq_in_dim:
            raise ValueError(f"sequence 最后一维应为 {self.seq_in_dim}，当前为 {sequence.size(-1)}。")
        if epi.size(-1) != self.epi_in_dim:
            raise ValueError(f"epi 最后一维应为 {self.epi_in_dim}，当前为 {epi.size(-1)}。")

        fused_inputs = torch.cat([sequence, epi], dim=-1)  # (B, L, 4 + C_epi)
        inputs_embeds = self.input_layer(fused_inputs)  # (B, L, D)
        inputs_embeds = self.input_dropout(self.input_norm(inputs_embeds))  # (B, L, D)

        hidden_states = self.backbone(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            output_hidden_states=False,
            return_dict=False,
        )
        hidden_states = self.output_norm(hidden_states)  # (B, L, D)
        return hidden_states


class MultiScaleSpanExtractor(nn.Module):
    """
    构造显式、可重叠、多尺度的 span 元数据。

    这个模块只负责“定义 span 是哪些”，不做任何学习。

    输入：
    - `sequence_length = L`

    输出：
    - `starts.shape = (N_spans,)`
    - `ends.shape = (N_spans,)`
    - `scale_ids.shape = (N_spans,)`
    - `counts_per_scale.shape = (N_scales,)`
    """

    def __init__(
        self,
        span_sizes: Sequence[int] = (8, 16, 32, 64),
        stride_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.span_sizes = tuple(int(size) for size in span_sizes)
        self.stride_ratio = float(stride_ratio)
        self._cache: Dict[int, Dict[str, torch.Tensor]] = {}

    def _build_metadata(self, sequence_length: int) -> Dict[str, torch.Tensor]:
        starts_all: List[int] = []
        ends_all: List[int] = []
        scale_ids_all: List[int] = []
        counts_per_scale: List[int] = []

        for scale_id, span_size in enumerate(self.span_sizes):
            starts = _compute_span_starts(sequence_length, span_size, self.stride_ratio)
            counts_per_scale.append(len(starts))
            for start in starts:
                end = min(start + span_size, sequence_length)

                starts_all.append(start)
                ends_all.append(end)
                scale_ids_all.append(scale_id)

        metadata = {
            "starts": torch.tensor(starts_all, dtype=torch.long),
            "ends": torch.tensor(ends_all, dtype=torch.long),
            "scale_ids": torch.tensor(scale_ids_all, dtype=torch.long),
            "counts_per_scale": torch.tensor(counts_per_scale, dtype=torch.long),
        }
        return metadata

    def forward(self, sequence_length: int, device: torch.device) -> Dict[str, torch.Tensor]:
        if sequence_length not in self._cache:
            self._cache[sequence_length] = self._build_metadata(sequence_length)

        metadata = {}
        for key, value in self._cache[sequence_length].items():
            metadata[key] = value.to(device=device)
        return metadata


class SpanPooling(nn.Module):
    """
    从逐位置 hidden states 中提取多尺度 span embeddings（mean pooling）。

    输入：
    - hidden_states: (B, L, D)
        B = batch size
        L = 序列长度
        D = hidden dimension
    - span_metadata: Dict[str, Tensor]（当前版本未使用）

    处理：
    - 对每个 span_size（如 8/16/32/...）：
        - 在长度维 L 上按一定 stride 滑窗
        - 对每个窗口内的 hidden states 做 mean pooling
    - 将所有尺度得到的 span 向量拼接

    输出：
    - span_embeddings: (B, N_spans, D)
        N_spans = 所有尺度下窗口数量之和
    """

    def __init__(
        self,
        span_sizes: Sequence[int] = (8, 16, 32, 64),
        stride_ratio: float = 0.5,
    ) -> None:
        super().__init__()
        self.span_sizes = tuple(int(size) for size in span_sizes)
        self.stride_ratio = float(stride_ratio)

    def _pool_single_scale(
        self,
        hidden_states_cf: torch.Tensor,
        span_size: int,
    ) -> torch.Tensor:
        """
        对单一尺度做向量化 pooling。

        输入：
        - `hidden_states_cf.shape = (B, D, L)`

        输出：
        - `mean_pool.shape = (B, N_scale, D)`
        """
        batch_size, hidden_dim, sequence_length = hidden_states_cf.shape
        starts = _compute_span_starts(sequence_length, span_size, self.stride_ratio)

        if sequence_length <= span_size:
            return hidden_states_cf.mean(dim=-1).view(batch_size, 1, hidden_dim)

        stride = _compute_stride(span_size, self.stride_ratio)
        regular_windows = hidden_states_cf.unfold(dimension=2, size=span_size, step=stride)  # (B, D, N, span)
        mean_pool = regular_windows.mean(dim=-1).transpose(1, 2)  # (B, N, D)

        last_regular_start = sequence_length - span_size
        if starts[-1] != last_regular_start:
            tail = hidden_states_cf[..., starts[-1]:starts[-1] + span_size]  # (B, D, span)
            tail_mean = tail.mean(dim=-1).unsqueeze(1)  # (B, 1, D)
            mean_pool = torch.cat([mean_pool, tail_mean], dim=1)

        return mean_pool

    def forward(self, hidden_states: torch.Tensor, span_metadata: Dict[str, torch.Tensor]) -> torch.Tensor:
        del span_metadata  # 当前最简版本不再消费额外 span embedding 辅助信息

        if hidden_states.ndim != 3:
            raise ValueError(f"hidden_states 应为 `(B, L, D)`，当前得到 {tuple(hidden_states.shape)}。")

        hidden_states_cf = hidden_states.transpose(1, 2)  # (B, D, L)
        pooled_per_scale = []

        for span_size in self.span_sizes:
            pooled_per_scale.append(self._pool_single_scale(hidden_states_cf, span_size))  # (B, N_scale, D)

        span_embeddings = torch.cat(pooled_per_scale, dim=1)  # (B, N_spans, D)
        return span_embeddings


class LatentTokenAggregator(nn.Module):
    """
    用少量 learnable latent tokens 聚合全部 span embedding。

    输入：
    - `span_embeddings.shape = (B, N_spans, D)`

    输出：
    - `latent_tokens.shape = (B, K, D)`
    """

    def __init__(
        self,
        d_model: int = 128,
        num_latent_tokens: int = 16,
        cross_attention_layers: int = 1,
        self_attention_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model 必须能被 num_heads 整除。")

        self.d_model = d_model
        self.num_latent_tokens = num_latent_tokens
        self.latent_tokens = nn.Parameter(torch.randn(num_latent_tokens, d_model) * (d_model ** -0.5))

        self.cross_blocks = nn.ModuleList(
            [
                CrossAttentionBlock(d_model=d_model, num_heads=num_heads, dropout=dropout)
                for _ in range(cross_attention_layers)
            ]
        )
        self.self_blocks = nn.ModuleList(
            [
                SelfAttentionBlock(d_model=d_model, num_heads=num_heads, dropout=dropout)
                for _ in range(self_attention_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        span_embeddings: torch.Tensor,
        cross_attn_bias: Optional[torch.Tensor] = None,
        return_attention: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, List[torch.Tensor]]]:
        if cross_attn_bias is not None:
            raise NotImplementedError("当前原型暂不支持 span-level bias，接口已预留给未来 Hi-C 扩展。")

        batch_size = span_embeddings.size(0)
        latent_tokens = self.latent_tokens.unsqueeze(0).expand(batch_size, -1, -1)  # (B, K, D)

        cross_attention_weights: List[torch.Tensor] = []
        self_attention_weights: List[torch.Tensor] = []

        for block in self.cross_blocks:
            latent_tokens, attn_weights = block(
                latents=latent_tokens,
                context=span_embeddings,
                return_attention=return_attention,
            )
            if attn_weights is not None:
                cross_attention_weights.append(attn_weights)

        for block in self.self_blocks:
            latent_tokens, attn_weights = block(
                x=latent_tokens,
                return_attention=return_attention,
            )
            if attn_weights is not None:
                self_attention_weights.append(attn_weights)

        latent_tokens = self.output_norm(latent_tokens)  # (B, K, D)
        aux = {
            "cross_attention_weights": cross_attention_weights,
            "self_attention_weights": self_attention_weights,
        }
        return latent_tokens, aux


class PostTokenBackbone(nn.Module):
    """
    聚合后 token 的可选后置 backbone。

    输入：
    - `tokens.shape = (B, K, D)`，来自 latent aggregation 后的高层 token。

    输出：
    - `tokens.shape = (B, K, D)`，用于下游 head。
    """

    def __init__(
        self,
        d_model: int = 128,
        backbone_type: str = "none",
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_type = backbone_type.lower()
        self.num_layers = num_layers
        self.output_norm = nn.LayerNorm(d_model)

        if self.backbone_type == "none":
            self.backbone = nn.Identity()
        elif self.backbone_type == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=num_heads,
                dim_feedforward=d_model * 4,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.backbone = nn.TransformerEncoder(
                encoder_layer=encoder_layer,
                num_layers=num_layers,
            )
        elif self.backbone_type == "caduceus":
            caduceus_config = CaduceusConfig(
                d_model=d_model,
                n_layer=num_layers,
                vocab_size=16,
                ssm_cfg={"use_fast_path": False},
                fused_add_norm=False,
                residual_in_fp32=True,
                bidirectional=True,
                bidirectional_strategy="add",
                bidirectional_weight_tie=True,
                rcps=False,
                interact="concat",
                base_size=0,
                signal_size=0,
                center_len=0,
                useRNAFeat=False,
                output_hidden_states=False,
            )
            self.backbone = Caduceus(caduceus_config, ignore_embed_layer=True)
        else:
            raise ValueError(
                f"不支持的 post_token_backbone={backbone_type}，可选: none/transformer/caduceus。"
            )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.backbone_type == "none":
            out = self.backbone(tokens)
        elif self.backbone_type == "transformer":
            out = self.backbone(tokens)
        elif self.backbone_type == "caduceus":
            out = self.backbone(
                input_ids=None,
                inputs_embeds=tokens,
                output_hidden_states=False,
                return_dict=False,
            )
        else:
            raise RuntimeError(f"未知的 backbone_type: {self.backbone_type}")
        return self.output_norm(out)


class GenomicSpanTokenizerModel(nn.Module):
    """
    多模态基因组 span tokenizer 的最小可行原型。

    完整 forward pipeline：
    1. `GenomicBackbone` 把逐位置多模态输入编码为 `H.shape = (B, L, D)`
    2. `MultiScaleSpanExtractor` 生成固定多尺度、可重叠 span
    3. `SpanPooling` 把每个 span 压缩为 `Z.shape = (B, N_spans, D)`
    4. `LatentTokenAggregator` 用少量 learnable latent tokens 聚合所有 span
    5. （可选）`PostTokenBackbone` 在 token 级别再建模一次
    6. 对最终 `K` 个高层 token 做平均池化，再接 MLP 输出下游结果

    默认接口兼容当前项目的 gene expression task：
    - `seqs.shape = (B, L, 4)`
    - `signals.shape = (B, L, C_epi)`
    - 返回 `logits.shape = (B, num_outputs)`

    当 `return_dict=True` 时，还会额外返回：
    - `hidden_states`
    - `span_embeddings`
    - `latent_tokens`
    - `span_metadata`
    """

    def __init__(
        self,
        seq_in_dim: int = 4,
        epi_in_dim: int = 2,
        d_model: int = 128,
        num_latent_tokens: int = 16,
        span_sizes: Sequence[int] = (8, 16, 32, 64),
        stride_ratio: float = 0.5,
        backbone_layers: int = 2,
        backbone_name: str = "caduceus",
        pre_token_backbone: Optional[Dict[str, Any]] = None,
        cross_attention_layers: int = 1,
        self_attention_layers: int = 1,
        num_attention_heads: int = 4,
        post_token_backbone: Any = "none",
        post_token_backbone_layers: int = 1,
        post_token_num_heads: int = 4,
        dropout: float = 0.1,
        num_outputs: int = 1,
        use_rna_feat: bool = False,
        rna_feat_dim: int = 9,
        **kwargs,
    ) -> None:
        super().__init__()
        if kwargs:
            # 预留接口：和现有 GeneExpformer 家族统一时，允许上游多传一些无关字段。
            self.unused_kwargs = dict(kwargs)
        else:
            self.unused_kwargs = {}

        self.seq_in_dim = seq_in_dim
        self.epi_in_dim = epi_in_dim
        self.d_model = d_model
        self.d_output = num_outputs
        self.num_outputs = num_outputs
        self.use_rna_feat = use_rna_feat
        self.rna_feat_dim = rna_feat_dim
        self.span_sizes = tuple(int(size) for size in span_sizes)
        self.num_latent_tokens = num_latent_tokens

        # 支持从 configs/model 下“完整模型配置片段”读取 pre-token backbone。
        resolved_backbone_name, resolved_backbone_layers, resolved_d_model = _resolve_caduceus_from_model_cfg(
            pre_token_backbone, default_layers=backbone_layers, default_d_model=d_model
        )
        if resolved_d_model != d_model:
            raise ValueError(
                f"pre_token_backbone 的 d_model={resolved_d_model} 与 tokenizer d_model={d_model} 不一致。"
                "请保持二者一致，避免张量维度不匹配。"
            )

        # post-token backbone 既支持字符串（none/transformer/caduceus），
        # 也支持从完整模型配置片段解析（当前映射为 caduceus）。
        resolved_post_backbone_type = post_token_backbone
        resolved_post_backbone_layers = post_token_backbone_layers
        if isinstance(post_token_backbone, dict):
            resolved_post_backbone_type, resolved_post_backbone_layers, resolved_post_d_model = _resolve_caduceus_from_model_cfg(
                post_token_backbone, default_layers=post_token_backbone_layers, default_d_model=d_model
            )
            if resolved_post_d_model != d_model:
                raise ValueError(
                    f"post_token_backbone 的 d_model={resolved_post_d_model} 与 tokenizer d_model={d_model} 不一致。"
                    "请保持二者一致，避免张量维度不匹配。"
                )
        self.post_token_backbone_type = resolved_post_backbone_type

        self.backbone = GenomicBackbone(
            seq_in_dim=seq_in_dim,
            epi_in_dim=epi_in_dim,
            d_model=d_model,
            n_layers=resolved_backbone_layers,
            dropout=dropout,
            backbone_name=resolved_backbone_name,
        )
        self.span_extractor = MultiScaleSpanExtractor(
            span_sizes=self.span_sizes,
            stride_ratio=stride_ratio,
        )
        self.span_pooling = SpanPooling(
            span_sizes=self.span_sizes,
            stride_ratio=stride_ratio,
        )
        self.aggregator = LatentTokenAggregator(
            d_model=d_model,
            num_latent_tokens=num_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=num_attention_heads,
            dropout=dropout,
        )
        self.post_token_backbone = PostTokenBackbone(
            d_model=d_model,
            backbone_type=resolved_post_backbone_type,
            num_layers=resolved_post_backbone_layers,
            num_heads=post_token_num_heads,
            dropout=dropout,
        )

        head_input_dim = d_model + (rna_feat_dim if use_rna_feat else 0)
        self.head = nn.Sequential(
            nn.LayerNorm(head_input_dim),
            nn.Linear(head_input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_outputs),
        )

    def forward(
        self,
        seqs: torch.Tensor,
        signals: torch.Tensor,
        rna_feat: Optional[torch.Tensor] = None,
        bio_mask: Optional[torch.Tensor] = None,
        mask_regions: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = False,
        return_dict: bool = False,
        return_attention: bool = False,
    ):
        """
        运行完整的 span tokenizer pipeline。

        输入：
        - `seqs.shape = (B, L, 4)`
        - `signals.shape = (B, L, C_epi)`
        - `rna_feat.shape = (B, C_rna)`，只有 `use_rna_feat=True` 时才会参与 head

        当前版本暂未使用：
        - `bio_mask`
        - `mask_regions`
        - `peak_mask`

        输出：
        - 默认返回 `logits.shape = (B, num_outputs)`
        - 若 `return_dict=True`，返回一个字典，包含中间各层表示
        """
        del bio_mask, mask_regions, peak_mask  # 当前原型保留接口但不使用

        hidden_states = self.backbone(seqs, signals)  # (B, L, D)
        span_metadata = self.span_extractor(sequence_length=hidden_states.size(1), device=hidden_states.device)
        span_embeddings = self.span_pooling(hidden_states, span_metadata)  # (B, N_spans, D)
        latent_tokens, attention_info = self.aggregator(
            span_embeddings=span_embeddings,
            cross_attn_bias=None,
            return_attention=return_attention,
        )  # (B, K, D)
        final_tokens = self.post_token_backbone(latent_tokens)  # (B, K, D)

        pooled_tokens = final_tokens.mean(dim=1)  # (B, D)

        if self.use_rna_feat:
            if rna_feat is None:
                raise ValueError("use_rna_feat=True 时，必须提供 `rna_feat`。")
            pooled_tokens = torch.cat([pooled_tokens, rna_feat], dim=-1)  # (B, D + C_rna)

        logits = self.head(pooled_tokens).float()  # (B, num_outputs)

        if not return_dict:
            return logits

        output = {
            "logits": logits,
            "pooled_tokens": pooled_tokens,
            "latent_tokens": latent_tokens,
            "final_tokens": final_tokens,
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
        }
        if output_hidden_states:
            output["hidden_states"] = hidden_states
        if return_attention:
            output.update(attention_info)
        return output


def _build_random_one_hot(batch_size: int, sequence_length: int, device: torch.device) -> torch.Tensor:
    """构造随机 DNA one-hot，shape=(B, L, 4)。"""
    token_ids = torch.randint(0, 4, (batch_size, sequence_length), device=device)
    return F.one_hot(token_ids, num_classes=4).float()


def demo() -> None:
    """最小可运行 demo：随机生成输入，跑通 forward，并打印各层 shape。"""
    torch.manual_seed(7)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    batch_size = 2
    sequence_length = 128
    epi_channels = 3
    rna_feat_dim = 9

    sequence = _build_random_one_hot(batch_size=batch_size, sequence_length=sequence_length, device=device)
    epi = torch.randn(batch_size, sequence_length, epi_channels, device=device)
    rna_feat = torch.randn(batch_size, rna_feat_dim, device=device)

    model = GenomicSpanTokenizerModel(
        seq_in_dim=4,
        epi_in_dim=epi_channels,
        d_model=128,
        num_latent_tokens=16,
        span_sizes=(8, 16, 32, 64),
        stride_ratio=0.5,
        backbone_layers=2,
        backbone_name="caduceus",
        cross_attention_layers=1,
        self_attention_layers=1,
        num_attention_heads=4,
        post_token_backbone="none",
        post_token_backbone_layers=1,
        post_token_num_heads=4,
        num_outputs=1,
        use_rna_feat=True,
        rna_feat_dim=rna_feat_dim,
    ).to(device)

    outputs = model(
        seqs=sequence,
        signals=epi,
        rna_feat=rna_feat,
        return_dict=True,
        output_hidden_states=True,
        return_attention=False,
    )

    span_metadata = outputs["span_metadata"]
    counts_per_scale = span_metadata["counts_per_scale"].tolist()

    print("=== GenomicSpanTokenizerModel Demo ===")
    print(f"sequence shape:        {tuple(sequence.shape)}")  # (B, L, 4)
    print(f"epi shape:             {tuple(epi.shape)}")  # (B, L, C_epi)
    print(f"backbone hidden shape: {tuple(outputs['hidden_states'].shape)}")  # (B, L, D)
    print(f"num spans per scale:   {counts_per_scale}")
    print(f"span embeddings shape: {tuple(outputs['span_embeddings'].shape)}")  # (B, N_spans, D)
    print(f"latent tokens shape:   {tuple(outputs['latent_tokens'].shape)}")  # (B, K, D)
    print(f"final tokens shape:    {tuple(outputs['final_tokens'].shape)}")  # (B, K, D)
    print(f"pooled tokens shape:   {tuple(outputs['pooled_tokens'].shape)}")  # (B, D + C_rna)
    print(f"logits shape:          {tuple(outputs['logits'].shape)}")  # (B, num_outputs)


if __name__ == "__main__":
    demo()

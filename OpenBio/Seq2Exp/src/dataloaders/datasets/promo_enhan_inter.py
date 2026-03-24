"""
promoter-enhancer 交互任务数据集。

这个文件实现两类核心数据集，但如果你现在是为了读
`GeneExpformer / GeneBiMambaMIRNP` 这一路的数据输入，
最需要关注的是 `ExperInteractDataset`。

===============================================================================
一、这个文件里两个数据集分别做什么
===============================================================================

1. `PromoterEnhancerDataset`
   面向 EPInformer 风格输入。
   返回 promoter + enhancer 序列块、RNA 特征、ABC/Hi-C 特征和表达标签。

2. `ExperInteractDataset`
   面向“以基因 TSS 为中心、直接给序列模型喂整段窗口”的输入。
   它不再返回离散的 promoter/enhancer 小块，而是直接返回：
   - 一整段长度为 `seq_range` 的 DNA 序列
   - 与这段序列逐位置对齐的生物学先验 mask
   - 与这段序列逐位置对齐的表观组学信号
   - 样本级 RNA 特征
   - 表达标签

   因此，这个类可以理解为：
   “把一个基因周围固定窗口内的所有多模态信息，一次性拼成模型输入。”

===============================================================================
二、`ExperInteractDataset` 总体需要哪些输入
===============================================================================

除了 `__init__` 里显式传入的参数
（如 `data_folder`、`cell_type`、`seq_range`、`tokenizer_name`、`expr_type` 等），
这个类在磁盘上还依赖下面这些文件/资源：

1. 参考基因组 FASTA
   - 路径：`{data_folder}/hg38/hg38.ml.fa`
   - 作用：
     按 `(chrom, start, end)` 提取真实 DNA 序列，
     最终构造 `seq_code_tensor`。

2. promoter 注释表 `GeneList.txt`
   - K562 / GM12878 / H1 各自有一份
   - 作用：
     提供每个基因的 `chr`、`tss`、启动子活性等信息，
     用来决定“以哪里为中心取窗口”以及构造 RNA/promoter 特征。

3. enhancer-gene 关系表 `EnhancerPredictionsAllPutative.txt.gz`
   - 作用：
     给出 enhancer 与目标基因的连接关系、距离、活性、Hi-C 接触等，
     再交给 `gene_pro_enh_pos(...)` 生成：
     - enhancer 的原始位置
     - pad/truncate 后位置
     - 生物学先验 mask（`bio_masks`）

4. 表达与 RNA 特征表
   - 路径：`promo_enhan_inter/GM12878_K562_18377_gene_expr_fromXpresso.csv`
   - 作用：
     提供：
     - RNA 结构相关特征（UTR/CDS/GC 等）
     - 监督标签（CAGE 或 RNA 表达）
     最终构造 `rnaFeat_tensor` 和 `expr_tensor`。

5. H3K27ac / DNase bigWig
   - 作用：
     读取以 TSS 为中心的逐碱基或逐位置一维信号，
     最终与 Hi-C 一起拼成 `signal_tensor[..., 3]` 的前两通道。

6. Hi-C 预处理特征 HDF5
   - 路径形式：`promo_enhan_inter/HiC/{cell_type}/hic_feat_chr*.h5`
   - 作用：
     读取“以某个 TSS 为 anchor 的一维 Hi-C contact profile”，
     最终作为 `signal_tensor` 的第 3 个通道。

7. blacklist / includelist 掩码字典
   - 路径：
     - `hg38_blacklist_dict_{blacklist_ver}.pkl`
     - `hg38_includelist_dict.pkl`
   - 作用：
     读取逐碱基布尔 mask，
     最终构造成 `mask_regions[..., 0/1]`。

8. 可选的 DNase peak bigWig
   - 路径：`promo_enhan_inter/DNase-seq/{cell_type}/peaks/peaks_bigWig/macs3.bigWig`
   - 作用：
     若存在，则生成 `peak_mask`；
     若不存在，则 `peak_mask` 直接置零。

9. 染色体长度配置
   - 路径：`{data_folder}/chr_length.json`
   - 作用：
     处理窗口越过染色体边界时的 padding。

10. 细胞类型对应的 promoter-enhancer 编码 HDF5
    - 例如：
      `K562_DNase_..._enhancer_promoter_encoding.h5`
    - 当前在 `ExperInteractDataset` 里最核心的用途其实是：
      提供样本索引和 `ensid` 列表。
    - 也就是说，这个类当前真正返回的序列/信号并不是直接从这个 HDF5 里读出来，
      而是拿到 `ensid` 后，再回到 FASTA / BigWig / Hi-C 文件里按 TSS 重新抽取。

11. 其它辅助文件
    - `split_df`：外部传入的划分表，用来对齐 ENSID、Gene name，尤其是 H1 分支。
    - `CRISPRi-FlowFISH`、`RNA_seq/57epigenomes.RPKM.pc`：
      主要是为了辅助分析或扩展信息，当前 `__getitem__` 主返回值不直接依赖它们。

===============================================================================
三、`ExperInteractDataset.__getitem__` 做了什么
===============================================================================

给定一个样本下标 `idx`，整体流程是：

1. 先从 HDF5 里拿到当前基因的 `sample_ensid`
2. 根据 enhancer-gene 关系表，计算这个基因对应的 enhancer 位置和 bio mask
3. 根据 promoter 表拿到该基因的 `(chrom, tss)`
4. 以 TSS 为中心，从 FASTA / BigWig / Hi-C / mask 字典里各取一个长度为 `seq_range` 的窗口
5. 把这些模态拼成模型真正吃到的一组张量

可以把它理解为：
“围绕一个基因的 TSS，抽取一个固定长度窗口，并把这段窗口上的 DNA、表观信号、
先验 mask、辅助特征和标签一次性打包返回。”

===============================================================================
四、`ExperInteractDataset.__getitem__` 的输出
===============================================================================

记：
- `L = seq_range`
- 当前代码里常见 `L = 200_000`

`__getitem__` 最终返回 8 个对象：

1. `seq_code_tensor`
   - 若 `tokenizer_name == 'char'`：
     `shape = (L,)`
     类型通常是 `torch.LongTensor`
     含义：
     每个位置是一个 DNA token id，适合字符级/离散 token 模型。
   - 若 `tokenizer_name == 'one_hot'`：
     `shape = (L, 4)`
     类型通常是 `torch.FloatTensor`
     含义：
     每个位置是 `[A, C, G, T]` 的 one-hot 编码。

2. `bio_masks`
   - `shape = (L, 2)`
   - 类型通常是 `torch.FloatTensor`
   - 含义：
     每个位置两个通道的生物学先验 mask。
     当前实现中：
     - `bio_masks[..., 0]` = `true_select_mask`
       表示由 enhancer 原始覆盖区域投影得到的 mask
     - `bio_masks[..., 1]` = `epinformer_select_mask`
       表示 pad/truncate 到固定 enhancer 长度后的 mask

3. `peak_mask`
   - `shape = (L,)`
   - 类型通常是 `torch.FloatTensor`
   - 含义：
     DNase peak 的逐位置先验。
     若存在 peak bigWig，则为真实 peak 轨道；
     若不存在，则为全 0。

4. `rnaFeat_tensor`
   - `shape = (9,)`
   - 类型通常是 `torch.FloatTensor`
   - 含义：
     样本级 RNA / 基因属性特征，不是逐位置特征。
     当前 9 维通常包括：
     - UTR5 长度
     - CDS 长度
     - Intron 长度
     - UTR3 长度
     - UTR5 GC
     - CDS GC
     - UTR3 GC
     - ORF exon density
     - PromoterActivity

5. `signal_tensor`
   - `shape = (L, 3)`
   - 类型通常是 `torch.FloatTensor`
   - 含义：
     与序列逐位置对齐的三通道信号。
     当前通道顺序是：
     - `signal_tensor[..., 0]` = H3K27ac
     - `signal_tensor[..., 1]` = DNase
     - `signal_tensor[..., 2]` = Hi-C contact profile

6. `mask_regions`
   - `shape = (L, 2)`
   - 类型通常是 `torch.BoolTensor`
   - 含义：
     用于约束模型 mask 学习的白名单/黑名单区域。
     当前通道顺序是：
     - `mask_regions[..., 0]` = includelist
     - `mask_regions[..., 1]` = blacklist

7. `expr_tensor`
   - `shape = (1,)`
   - 类型通常是 `torch.FloatTensor`
   - 含义：
     当前基因的监督标签。
     - 若 `expr_type == 'CAGE'`，则是 log 变换后的 CAGE 表达值
     - 若 `expr_type == 'RNA'`，则是 RNA 表达值

8. `sample_ensid`
   - Python 字符串
   - 含义：
     当前样本对应的基因 ENSID，
     便于调试、回溯错误样本和和外部表格对齐。

===============================================================================
五、对模型来说，这 8 个输出如何理解
===============================================================================

如果只从模型输入角度看，可以把它们分成三组：

1. 主输入
   - `seq_code_tensor`
   - `signal_tensor`
   这两项描述“这段 DNA 是什么，以及这段 DNA 上有什么局部表观信号”。

2. 先验与约束
   - `bio_masks`
   - `peak_mask`
   - `mask_regions`
   这三项描述“哪些位置 biologically 更重要、哪些位置必须保留、哪些位置必须屏蔽”。

3. 样本级辅助信息与监督
   - `rnaFeat_tensor`
   - `expr_tensor`
   - `sample_ensid`
   分别对应：
   - 额外样本级特征
   - 监督标签
   - 调试定位 ID

===============================================================================
六、一句话总结
===============================================================================

`ExperInteractDataset` 的本质是：
给定一个基因 ID，以它的 TSS 为中心，从 FASTA、BigWig、Hi-C、黑白名单和表达表里
同步抽取一个固定长度窗口，并返回
“序列 + 逐位置信号 + 逐位置先验 mask + 样本级 RNA 特征 + 表达标签”
这一整套多模态输入。

这份文件是整个 `dataloaders` 目录里最关键的样本构造文件之一，
因为模型实际吃到的多模态输入基本都在这里拼出来。
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Subset, Dataset
import pandas as pd
import numpy as np
import random
import json, os
import h5py
import scipy
from scipy.sparse import csr_matrix
import pysam
from torch.utils.data.dataloader import DataLoader, Sampler
from tqdm import tqdm
from torch_geometric.utils import dense_to_sparse, from_scipy_sparse_matrix
from torch_geometric.data import Data, Batch
import sys
import pyfaidx
import pyBigWig
from transformers import AutoModelForMaskedLM, AutoTokenizer
import gzip
import pickle

from src.dataloaders.utils.dna import dna_str_to_one_hot, one_hot_to_dna_str
from src.dataloaders.utils.epinformer import gene_pro_enh_pos


def is_region_blacklisted(chrom, start, end, df_blacklist):
    """
    判断一个区间是否与 blacklist 区域重叠。

    输入:
        chrom:
            染色体名。
        start, end:
            区间坐标。
        df_blacklist:
            DataFrame，至少包含 `chrom/start/end` 三列。

    输出:
        is_blacklisted:
            bool。
        overlap:
            若有重叠则为对应的 DataFrame 子表，否则为 `None`。
    """
    # Step 1: 筛选出与给定染色体匹配的行
    df_chrom = df_blacklist[df_blacklist['chrom'] == chrom]

    # Step 2: 查找是否存在任何与给定起始和结束位置重叠的区域
    overlap = df_chrom[(df_chrom['start'] <= end) & (df_chrom['end'] >= start)]

    # 如果有重叠的区域，返回 True，否则返回 False
    if not overlap.empty:
        return True, overlap
    else:
        return False, None


def mask_blacklisted_region(chrom, start, end, sequence, df_blacklist, mask_token, data_type='seq'):
    """
    把一个区间内与 blacklist 重叠的部分替换成 mask 值。

    输入:
        chrom, start, end:
            当前序列/信号对应的基因组区间。
        sequence:
            已读取好的序列或信号。
            - 若 `data_type='seq'`，通常是长度为 L 的字符串；
            - 若 `data_type='hic'`，通常是长度为 L 的数组。
        df_blacklist:
            blacklist DataFrame。
        mask_token:
            替换值，字符串 `'N'` 或数值 `0.0` 等。
        data_type:
            `'seq'` 或 `'hic'` 等。

    输出:
        sequence:
            与输入同类型、同长度的序列/数组，只是重叠 blacklist 的位置被替换。
    """
    # 找到与给定位置重叠的黑名单区域
    is_blacklisted, overlapping_regions = is_region_blacklisted(chrom, start, end, df_blacklist)

    # 如果有重叠区域，修改序列
    if is_blacklisted:
        sequence = list(sequence)  # 将序列转换为列表以便修改
        for _, region in overlapping_regions.iterrows():
            # 计算重叠部分的相对索引
            region_start = max(start, region['start'])  # 黑名单区域的起始
            region_end = min(end, region['end'])  # 黑名单区域的结束

            # 相对序列的索引
            rel_start = region_start - start
            rel_end = region_end - start

            # 替换序列中对应的部分为 mask_char
            sequence[rel_start:rel_end + 1] = [mask_token] * (rel_end - rel_start + 1)

        # 将列表转换回字符串
        if data_type == 'seq':
            sequence = ''.join(sequence)
        elif data_type == 'hic':
            sequence = np.array(sequence)

    return sequence


def get_padded_seq(chr_length, data_source, chrm, tss, each_total_lens, genome='hg38', data_type='seq', df_blacklist=None):
    """
    以给定的 TSS（transcription start site）为中心，从不同类型的数据源中截取一个
    固定长度的局部窗口；如果窗口超出染色体边界，则在左侧或右侧进行常数补齐，
    从而保证最终返回结果的长度始终为 `2 * each_total_lens`。

    ===============================================================================
    一、函数用途
    ===============================================================================

    这个函数的目标是：对任意一个基因位点（通常是 TSS），构造一个“定长中心化窗口”。

    设：
        each_total_lens = L

    则希望提取的目标区间为：
        [tss - L, tss + L)

    也就是说：
    - 以 tss 为中心；
    - 左右各取 L 个碱基/位置；
    - 最终窗口总长度固定为：
        2 * L

    由于真实染色体存在边界：
    - 如果 `tss - L < 0`，说明窗口越过染色体左边界；
    - 如果 `tss + L > chrom_length`，说明窗口越过染色体右边界；

    此时函数不会报错，而是：
    - 对越界的左侧部分进行左补齐；
    - 对越界的右侧部分进行右补齐；

    补齐策略取决于数据类型：
    - 序列（seq）用 `'N'` 补齐；
    - 连续信号（signal）、Hi-C 向量（hic）、mask 向量（mask）用 `0` 补齐。

    因此无论 TSS 位于染色体中间还是边缘，输出长度都保持一致，
    便于后续直接送入模型或进行特征拼接。

    ===============================================================================
    二、参数说明
    ===============================================================================

    1. chr_length : dict
    染色体长度信息字典。

    期望结构通常类似：
        {
            'hg38': {
                'chr1': 248956422,
                'chr2': 242193529,
                ...
            },
            'hg19': {
                ...
            }
        }

    用法：
        chrom_length = chr_length[genome][chrm]

    含义：
    - 先根据 genome（如 hg38）选定基因组版本；
    - 再根据 chrm（如 chr1）取得该染色体总长度。

    2. data_source : object
    数据源对象。它的具体类型依赖 `data_type`：

    - 当 data_type == 'seq' 时：
        通常是 FASTA 读取对象，支持：
            data_source[chrm][start:end].seq
        返回指定区间的 DNA 序列字符串。

    - 当 data_type == 'signal' 时：
        通常是 bigWig 类对象，支持：
            data_source.values(chrm, start, end)
        返回该区间的逐位点信号值列表。

    - 当 data_type == 'hic' 时：
        通常是按染色体和 anchor/TSS 索引的字典或 HDF5 对象，
        支持：
            data_source[chrm][f'{chrm}_{tss}'][:]
        返回与该 TSS 对应的一维 Hi-C/contact 向量。

    - 当 data_type == 'mask' 时：
        通常是一个按染色体组织的布尔/0-1 向量字典，
        支持：
            data_source[chrm][start:end]
        返回该区间内的 mask 数组。

    3. chrm : str
    染色体名称，例如：
    - 'chr1'
    - 'chr2'
    - 'chrX'

    要求：
    - 必须能在 `chr_length[genome]` 中找到；
    - 也必须能在 `data_source` 中找到对应条目。

    4. tss : int
    中心位置（通常是转录起始位点）。
    函数以它为窗口中心截取左右各 `each_total_lens` 长度的数据。

    说明：
    - 一般默认 tss 是 0-based 坐标体系中的单个位点；
    - 最终目标窗口是半开区间：
            [tss - each_total_lens, tss + each_total_lens)

    5. each_total_lens : int
    半窗口长度。

    若记为 L，则：
    - 左边取 L
    - 右边取 L
    - 输出总长度恒为 2L

    例如：
    - tss = 1000
    - each_total_lens = 500
    则理论窗口为：
        [500, 1500)
    最终输出长度为：
        1000

    6. genome : str, default='hg38'
    基因组版本名称，用于在 chr_length 中选择染色体长度表。

    7. data_type : str, default='seq'
    指定数据源类型和读取方式。

    支持四种模式：
    - 'seq'    : DNA 序列
    - 'signal' : 连续数值信号（如 DNase / ATAC / ChIP-seq bigWig）
    - 'hic'    : 一维 Hi-C/contact 向量
    - 'mask'   : 0/1 或布尔 mask 向量

    8. df_blacklist : optional
    当前版本中未实际使用。
    从注释代码来看，原本可能计划对提取出的区域做 blacklist masking：
    - 对序列用 'N' 替换黑名单区域；
    - 对数值信号用 0 替换黑名单区域。
    但目前相关逻辑被注释掉了，因此该参数暂时不起作用。

    ===============================================================================
    三、核心坐标计算逻辑
    ===============================================================================

    1. 取得染色体长度
        chrom_length = chr_length[genome][chrm]

    结果：
    - chrom_length 是一个整数，表示当前染色体总长度。

    2. 计算实际截取区间
        start = max(0, tss - each_total_lens)
        end   = min(chrom_length, tss + each_total_lens)

    含义：
    - 理想窗口是 [tss-L, tss+L)
    - 但真实提取时不能越界，所以：
        * start 至少为 0
        * end 至多为 chrom_length

    因此：
    - `[start, end)` 是实际从数据源中读取的合法区间；
    - 它可能短于理论窗口（如果靠近染色体边界）。

    3. 计算左侧补齐长度
        left_padding = max(0, each_total_lens - tss)

    推导：
    - 理想左边界是 `tss - L`
    - 如果 `tss < L`，说明左边界 < 0，需要补齐
    - 缺多少就补多少：
            L - tss

    所以：
    - 当 tss >= L 时，left_padding = 0
    - 当 tss <  L 时，left_padding = L - tss

    4. 计算右侧补齐长度
        right_padding = max(0, (tss + each_total_lens) - chrom_length)

    推导：
    - 理想右边界是 `tss + L`
    - 如果它超过染色体末端 chrom_length，就需要右补齐
    - 超出多少就补多少：
            (tss + L) - chrom_length

    所以：
    - 当 tss + L <= chrom_length 时，right_padding = 0
    - 当 tss + L >  chrom_length 时，right_padding > 0

    5. 长度守恒关系
    实际读取区间长度为：
        end - start

    最终补齐后长度为：
        left_padding + (end - start) + right_padding

    该值恒等于：
        2 * each_total_lens

    这正是本函数最重要的性质：输出长度固定。

    ===============================================================================
    四、各 data_type 分支的行为与输出结构
    ===============================================================================

    --------------------------------
    (1) data_type == 'seq'
    --------------------------------

    读取方式：
        sequence = data_source[chrm][start:end].seq

    期望 `sequence` 类型：
    - 通常是字符串（str）
    - 表示 DNA 序列，例如：
        "ACGTGCT..."

    补齐方式：
        padded_sequence = 'N' * left_padding + sequence + 'N' * right_padding

    补齐字符：
    - 'N' 表示未知碱基/填充值

    返回值类型：
    - str

    返回值长度：
    - len(padded_sequence) == 2 * each_total_lens

    例子：
    - 染色体长度 = 1000
    - tss = 100
    - each_total_lens = 200
    - 理论窗口 = [-100, 300)
    - 实际读取 = [0, 300)
    - left_padding = 100
    - right_padding = 0

    若读出的 sequence 长度为 300，则最终返回：
    - 左边补 100 个 'N'
    - 中间真实序列 300 bp
    - 总长度 400 bp

    --------------------------------
    (2) data_type == 'signal'
    --------------------------------

    读取方式：
        sequence = data_source.values(chrm, start, end)

    期望 `sequence` 类型：
    - 通常是 list[float]，也可能是包含 nan 的数值列表
    - 每个元素对应一个碱基位置或一个离散 bin 的信号值
    - 例如 DNase、ATAC、ChIP-seq 等一维轨道信号

    补齐方式：
        padded_sequence = [0.0] * left_padding + sequence + [0.0] * right_padding

    补齐值：
    - 0.0，表示越界区间没有观测信号

    返回值类型：
    - 通常是 Python list
    （具体取决于 `data_source.values` 的返回对象）

    返回值长度：
    - len(padded_sequence) == 2 * each_total_lens

    注意：
    - 如果 `sequence` 中含 `None` 或 `nan`，本函数不会额外处理；
    - 这里只负责边界补齐，不负责缺失值清洗。

    --------------------------------
    (3) data_type == 'hic'
    --------------------------------

    读取方式：
        sequence = data_source[chrm][f'{chrm}_{tss}'][:]

    含义：
    - 从 `data_source[chrm]` 中，以字符串键 `f'{chrm}_{tss}'`
    读取与该 TSS 对应的一条一维 contact 向量；
    - `[:]` 表示取出完整数组内容。

    期望 `sequence` 类型：
    - 一般是 `numpy.ndarray`
    - 形状通常是：
        (M,)
    即一维向量

    这里的假设是：
    - `sequence` 表示以当前 TSS 为 anchor 的局部 Hi-C / contact profile
    - 它应当和当前窗口长度语义一致，或者至少可被边界 padding 扩展

    补齐方式：
        padded_sequence = np.pad(
            sequence,
            (left_padding, right_padding),
            mode='constant',
            constant_values=0
        )

    补齐值：
    - 0

    返回值类型：
    - numpy.ndarray

    返回值形状：
    - (len(sequence) + left_padding + right_padding,)

    在理想情况下，如果原始 `sequence` 就对应 `[start, end)` 的真实片段，
    则补齐后应满足：
    - `padded_sequence.shape == (2 * each_total_lens,)`

    注意：
    - 这个分支与 seq / signal 不完全一样：
    它不是按 `[start:end]` 从 data_source 中切片，而是直接按 key 读整条向量；
    - 因此它默认假设 `data_source[chrm][f'{chrm}_{tss}']`
    返回的就是与该 TSS 对应的局部向量。
    - 也就是说，这个分支更依赖数据预处理阶段的存储格式。

    --------------------------------
    (4) data_type == 'mask'
    --------------------------------

    读取方式：
        sequence = data_source[chrm][start:end]

    期望 `sequence` 类型：
    - 一般是 `numpy.ndarray`
    - 也可能是 list 或布尔数组
    - 表示某个区间上逐位置的 mask 信息，例如：
        * 0/1 数组
        * False/True 数组

    补齐方式：
        padded_sequence = np.pad(
            sequence,
            (left_padding, right_padding),
            mode='constant',
            constant_values=0
        )

    补齐值：
    - 0
    - 如果原数组是布尔类型，通常 0 会等价于 False

    返回值类型：
    - 通常是 numpy.ndarray

    返回值形状：
    - 一维数组，长度为：
        2 * each_total_lens

    常见用途：
    - 标记某区间是否属于可用区域
    - 标记 blacklist / includelist / peak / annotation 覆盖情况
    - 作为模型输入中的辅助通道

    ===============================================================================
    五、返回值总结
    ===============================================================================

    函数统一返回：
        padded_sequence

    不同模式下类型不同：

    1. data_type == 'seq'
    - 类型：str
    - 长度：2 * each_total_lens

    2. data_type == 'signal'
    - 类型：通常是 list[float]
    - 长度：2 * each_total_lens

    3. data_type == 'hic'
    - 类型：numpy.ndarray
    - 形状：通常为 (2 * each_total_lens,)
        （前提是原始向量长度与局部窗口定义匹配）

    4. data_type == 'mask'
    - 类型：numpy.ndarray
    - 形状：通常为 (2 * each_total_lens,)

    因此，这个函数统一了“以 TSS 为中心取定长窗口”的接口，
    但没有统一输出的数据类型；调用方需要根据 data_type 做相应处理。

    ===============================================================================
    六、边界示例
    ===============================================================================

    例 1：TSS 位于染色体中间
    --------------------------------
    设：
    - chrom_length = 1000000
    - tss = 500000
    - each_total_lens = 1000

    则：
    - start = 499000
    - end = 501000
    - left_padding = 0
    - right_padding = 0

    输出：
    - 直接返回真实数据
    - 长度 = 2000

    例 2：TSS 靠近左边界
    --------------------------------
    设：
    - chrom_length = 1000000
    - tss = 300
    - each_total_lens = 1000

    则：
    - 理论窗口 = [-700, 1300)
    - start = 0
    - end = 1300
    - left_padding = 700
    - right_padding = 0

    输出：
    - 左边补 700 个 'N' 或 700 个 0
    - 右边接真实数据 1300 长度
    - 总长度 = 2000

    例 3：TSS 靠近右边界
    --------------------------------
    设：
    - chrom_length = 1000000
    - tss = 999500
    - each_total_lens = 1000

    则：
    - 理论窗口 = [998500, 1000500)
    - start = 998500
    - end = 1000000
    - left_padding = 0
    - right_padding = 500

    输出：
    - 先取真实数据 1500 长度
    - 右边补 500 个 'N' 或 500 个 0
    - 总长度 = 2000

    ===============================================================================
    七、潜在注意事项
    ===============================================================================

    1. 坐标体系默认是半开区间
    当前实现本质遵循 Python 切片语义：
        [start, end)
    所以返回长度是：
        end - start
    而不是 end - start + 1

    2. tss 的语义取决于上游数据
    这里默认把 tss 当作中心点处理。
    若上游使用的是 1-based 坐标或闭区间坐标，需要确保在进入本函数前已统一。

    3. data_type='hic' 与其它分支的读取逻辑不同
    - seq / signal / mask：显式按 [start:end] 读取
    - hic：直接按 `f'{chrm}_{tss}'` 取整条向量
    所以 hic 分支更依赖数据源内部格式与当前窗口定义一致。

    4. df_blacklist 参数当前未启用
    虽然代码中预留了 `mask_blacklisted_region(...)` 的接口，
    但目前相关逻辑被注释掉了，因此这个函数当前只做：
    - 截取
    - 边界补齐
    不做 blacklist masking。

    5. signal 分支返回的是 list，不一定是 numpy.ndarray
    若后续模型或数值计算要求 ndarray，调用后可能需要显式：
        np.asarray(padded_sequence)

    ===============================================================================
    八、一句话总结
    ===============================================================================

    这是一个“统一的窗口提取器”：
    它以 TSS 为中心，从不同模态的数据源中截取固定长度的一维局部片段，
    并在染色体边界处自动补齐，从而保证输出始终具有统一长度，
    便于后续特征构建和模型输入。
    """
    chrom_length = chr_length[genome][chrm]
    start = max(0, tss - each_total_lens)
    end = min(chrom_length, tss + each_total_lens)
    left_padding = max(0, each_total_lens - tss)
    right_padding = max(0, (tss + each_total_lens) - chrom_length)

    if data_type == 'seq':
        sequence = data_source[chrm][start:end].seq
        # sequence = mask_blacklisted_region(chrm, start, end, sequence, df_blacklist, mask_token='N', data_type=data_type)
        padded_sequence = 'N' * left_padding + sequence + 'N' * right_padding
    elif data_type == 'signal':
        sequence = data_source.values(chrm, start, end)
        # sequence = mask_blacklisted_region(chrm, start, end, sequence, df_blacklist, mask_token=0.0, data_type=data_type)
        padded_sequence = [0.0] * left_padding + sequence + [0.0] * right_padding
    elif data_type == 'hic':
        sequence = data_source[chrm][f'{chrm}_{tss}'][:]
        # sequence = mask_blacklisted_region(chrm, start, end, sequence, df_blacklist, mask_token=0.0, data_type=data_type)
        padded_sequence = np.pad(sequence, (left_padding, right_padding), mode='constant', constant_values=0)
    elif data_type == 'mask':
        sequence = data_source[chrm][start:end]
        padded_sequence = np.pad(sequence, (left_padding, right_padding), mode='constant', constant_values=0)
    else:
        raise NotImplementedError()

    return padded_sequence


class PromoterEnhancerDataset(Dataset):
    """
    EPInformer 风格的 promoter-enhancer 数据集。

    单样本输出:
    - `pe_code.shape=(N_enh+1, 2000, 4)`
    - `rnaFeat.shape=(9,)`
    - `pe_feat.shape=(N_enh+1, C_feat)`
    - `expr.shape=(1,)`
    - `sample_ensid`: 字符串
    """
    def __init__(
            self,
            data_folder,
            expr_type='CAGE',
            usePromoterSignal=True,
            signal_type='H3K27ac',
            cell_type='K562',
            distance_threshold=None,
            hic_threshold=None,
            n_enhancers=50,
            n_extraFeat=1,
            zero_dist=False, zero_activity=False, zero_hic=False,
            omit_enhancers=False, only_seqs=False,
    ):
        """
        初始化 EPInformer 数据集配置。

        输入:
            n_enhancers:
                最大 enhancer 数量，最终序列块数通常是 `n_enhancers + 1`
                （多出来的 1 是 promoter）。
            n_extraFeat:
                每个 promoter/enhancer 节点的额外特征维度。
            expr_type:
                `'CAGE'` 或 `'RNA'`。
        """
        self.expr_type = expr_type
        self.cell_type = cell_type
        self.data_folder = data_folder
        self.n_enhancers = n_enhancers
        self.signal_type = signal_type
        self.n_extraFeat = n_extraFeat
        self.usePromoterSignal = usePromoterSignal
        self.distance_threshold = distance_threshold
        self.hic_threshold = hic_threshold
        self.zero_dist = zero_dist
        self.zero_activity = zero_activity
        self.zero_hic = zero_hic
        self.omit_enhancers = omit_enhancers
        self.only_seqs = only_seqs

        self.init_datasets()
        self.init_worker()

    def init_datasets(self):
        """
        读取 promoter 信息、表达矩阵和染色体长度配置。

        输出:
            无直接返回值。
        """
        if self.cell_type == 'K562':
            promoter_df = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                   'K562_DNase_ENCFF257HEE_hic_4DNFITUOMFUQ_1MB_ABC_nominated/DNase_ENCFF257HEE_Neighborhoods/GeneList.txt'),
                                      sep='\t', index_col='symbol')
            promoter_df['PromoterActivity'] = np.sqrt(promoter_df['H3K27ac.RPM.TSS1Kb']*promoter_df['DHS.RPM.TSS1Kb'])
            self.promoter_df = promoter_df

        elif self.cell_type == 'GM12878':
            promoter_df = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter', 'GM12878_DNase_ENCFF020WZB_hic_4DNFI1UEG1HD_1MB_ABC_nominated/DNase_ENCFF020WZB_Neighborhoods/GeneList.txt'), sep='\t', index_col='symbol')
            promoter_df['PromoterActivity'] = np.sqrt(promoter_df['H3K27ac.RPM.TSS1Kb']*promoter_df['DHS.RPM.TSS1Kb'])
            self.promoter_df = promoter_df

        elif self.cell_type == 'H1':
            promoter_df = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter', 'H1_ABC/Neighborhoods/GeneList.txt'), sep='\t', index_col='symbol')
            promoter_df['PromoterActivity'] = np.sqrt(promoter_df['H3K27ac.RPM.TSS1Kb']*promoter_df['DHS.RPM.TSS1Kb'])
            self.promoter_df = promoter_df
            self.ensid_names = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter', 'leave_chrom_out_crossvalidation_split_18377genes.csv'))[['ENSID', 'Gene name']]

        self.expr_df = pd.read_csv(
            os.path.join(self.data_folder, 'promo_enhan_inter', 'GM12878_K562_18377_gene_expr_fromXpresso.csv'),
            index_col='ENSID')
        with open(os.path.join(self.data_folder, 'chr_length.json'), 'r') as file:
            self.chr_lengths = json.load(file)

    def init_worker(self):
        """
        在 worker 进程内打开 FASTA / HDF5 / BigWig 资源。

        输出:
            无直接返回值。
        """
        self.genome = pyfaidx.Fasta(os.path.join(self.data_folder, 'hg38', 'hg38.ml.fa'))
        if self.cell_type == 'K562':
            self.data_h5 = h5py.File(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                  'K562_DNase_ENCFF257HEE_2kb_4DNFITUOMFUQ_enhancer_promoter_encoding.h5'),
                                     'r')
        elif self.cell_type == 'GM12878':
            self.data_h5 = h5py.File(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                  'GM12878_DNase_ENCFF020WZB_2kb_4DNFI1UEG1HD_promoter_enhancer_encoding.h5'),
                                     'r')
        elif self.cell_type == 'H1':
            self.data_h5 = h5py.File(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                  'H1_promoter_enhancer_encoding.h5'),
                                     'r')
            self.cage = pyBigWig.open(os.path.join(self.data_folder, 'promo_enhan_inter', 'CAGE', self.cell_type, 'H1_CAGE_CNhs13964.bw'))

    def __len__(self):
        """返回基因样本总数。"""
        return len(self.data_h5['ensid'])

    def __getitem__(self, idx):
        """
        返回一个 EPInformer 样本。

        输入:
            idx:
                int，下标。

        输出:
            pe_code_tensor:
                shape=(N_enh+1, 2000, 4) 的 `FloatTensor`。
                第 0 个片段是 promoter，后面是 enhancer one-hot 序列。
            rnaFeat_tensor:
                shape=(9,) 的 `FloatTensor`，样本级 RNA 特征。
            pe_feat_tensor:
                shape=(N_enh+1, C_feat)` 的 `FloatTensor`，
                其中 `C_feat` 通常为 1/2/3，表示距离、Hi-C、活性等额外特征。
            expr_tensor:
                shape=(1,) 的 `FloatTensor`，表达标签。
            sample_ensid:
                当前基因的 ENSID 字符串。
        """
        sample_ensid = self.data_h5['ensid'][idx].decode()  # e.g. 'ENSG00000000003'
        seq_code = self.data_h5['pe_code'][idx]  # 61, 2000, 4, this is the sequence
        enhancer_distance = self.data_h5['distance'][idx,1:]  # 60
        enhancer_intensity = self.data_h5['activity'][idx,1:]  # 60
        enhancer_contact = self.data_h5['hic'][idx,1:]  # 60

        if self.cell_type == 'H1':
            gene_name = self.ensid_names[self.ensid_names['ENSID'] == sample_ensid]['Gene name'].item()
            chrm, tss = self.promoter_df.loc[gene_name][['chr', 'tss']]
        else:
            chrm, tss = self.promoter_df.loc[sample_ensid][['chr', 'tss']]

        if self.omit_enhancers:
            self.zero_dist = True
            self.zero_activity = True
            self.zero_hic = True
            seq_code[1:,:,:] = np.zeros_like(seq_code[1:,:,:])

        if self.only_seqs:
            self.zero_dist = True
            self.zero_activity = True
            self.zero_hic = True

            # promo_str = self.genome[chrm][tss-1000:tss+1000].seq
            # promo_str_h5 = one_hot_to_dna_str(seq_code[0])
            # assert promo_str == promo_str_h5
            bs, length, _ = seq_code.shape
            each_total_lens = bs * length // 2

            seq_code_seqs = get_padded_seq(self.chr_lengths, self.genome, chrm, tss, each_total_lens, data_type='seq')

            # seq_code_seqs = self.genome[chrm][tss - each_total_lens: tss + each_total_lens].seq
            assert len(seq_code_seqs) == each_total_lens * 2
            seq_code = dna_str_to_one_hot(seq_code_seqs).reshape(seq_code.shape)
            mid_idx = (bs - 1) // 2
            seq_code = np.concatenate((seq_code[mid_idx:(mid_idx+1)],
                                       seq_code[:mid_idx],
                                       seq_code[mid_idx+1:]), axis=0)

        if self.signal_type == 'H3K27ac':
            promoter_activity = self.promoter_df.loc[gene_name]['PromoterActivity'] if self.cell_type == 'H1' else self.promoter_df.loc[sample_ensid]['PromoterActivity']
        elif self.signal_type == 'DNase':
            promoter_activity = self.promoter_df.loc[sample_ensid]['normalized_dhs']  # scalar
        promoter_code = seq_code[:1]
        enhancers_code = seq_code[1:]

        rnaFeat = list(self.expr_df.loc[sample_ensid][['UTR5LEN_log10zscore','CDSLEN_log10zscore','INTRONLEN_log10zscore','UTR3LEN_log10zscore','UTR5GC','CDSGC','UTR3GC', 'ORFEXONDENSITY']].values.astype(float))
        # len=8
        if self.usePromoterSignal:
            pe_activity = np.concatenate([[0], enhancer_intensity]).flatten()
            rnaFeat = np.array(rnaFeat + [promoter_activity])  # len: 9
        else:
            pe_activity = np.concatenate([[0], enhancer_intensity]).flatten()
            rnaFeat = np.array(rnaFeat + [0])

        if self.distance_threshold is not None:
            # only keep enhancer with distance < threshold
            # keep the one-hot embedding, and the distance
            enhancer_distance = enhancer_distance.flatten()
            enhancers_zero = np.zeros_like(enhancers_code)  # 60,2000,4
            enhancers_zero[abs(enhancer_distance) < self.distance_threshold] = enhancers_code[abs(enhancer_distance) < self.distance_threshold]
            enhancers_code = enhancers_zero

            enhancer_distance_zero = np.zeros_like(enhancer_distance)
            enhancer_distance_zero[abs(enhancer_distance) < self.distance_threshold] = enhancer_distance[abs(enhancer_distance) < self.distance_threshold]
            enhancer_distance = enhancer_distance_zero

        if self.hic_threshold is not None:
            enhancer_contact = enhancer_contact.flatten()
            enhancers_zero = np.zeros_like(enhancers_code)
            enhancers_zero[enhancer_contact > self.hic_threshold] = enhancers_code[enhancer_contact > self.hic_threshold]
            enhancers_code = enhancers_zero

            enhancer_contact_zero = np.zeros_like(enhancer_contact)
            enhancer_contact_zero[enhancers_code[enhancer_contact > self.hic_threshold ]] = enhancer_contact[enhancers_code[enhancer_contact > self.hic_threshold]]
            enhancer_contact = enhancer_contact_zero

        pe_hic = np.concatenate([[0], enhancer_contact]).flatten()
        pe_hic = np.log10(1+pe_hic)  # 61
        pe_distance = np.concatenate([[0], enhancer_distance/1000]).flatten()  # 61
        if self.n_extraFeat == 1:
            pe_feat = np.concatenate([pe_distance[:,np.newaxis]],axis=-1)
        elif self.n_extraFeat == 2:
            pe_feat = np.concatenate([pe_distance[:,np.newaxis], pe_activity[:,np.newaxis]],axis=-1)
        elif self.n_extraFeat == 3:
            pe_distance = np.zeros_like(pe_distance) if self.zero_dist else pe_distance
            pe_activity = np.zeros_like(pe_activity) if self.zero_activity else pe_activity
            pe_hic = np.zeros_like(pe_hic) if self.zero_hic else pe_hic
            pe_hic = np.nan_to_num(pe_hic, nan=0.0)
            pe_feat = np.concatenate([pe_distance[:,np.newaxis], pe_hic[:,np.newaxis], pe_activity[:,np.newaxis], ],axis=-1)
        else:
            pe_feat = np.concatenate([pe_distance[:,np.newaxis]],axis=-1)

        promoter_code_tensor = torch.from_numpy(promoter_code).float()  # 1,2000,4
        pe_feat_tensor = torch.from_numpy(pe_feat[:self.n_enhancers+1]).float()  # 61,3
        if self.n_extraFeat == 0: # Use promoter only
            enhancers_code = np.zeros_like(enhancers_code[:self.n_enhancers, :])
        enhancers_code_tensor = torch.from_numpy(enhancers_code[:self.n_enhancers, :]).float()  # 60,2000,4
        pe_code_tensor = torch.concat([promoter_code_tensor, enhancers_code_tensor])  # 61,2000,4
        rnaFeat_tensor = torch.from_numpy(rnaFeat).float()  # 9

        if self.expr_type == 'CAGE':
            if self.cell_type == 'H1':
                cage_expr = get_padded_seq(self.chr_lengths, self.cage, chrm, tss, 192, data_type='signal')
                cage_expr = torch.tensor(cage_expr, dtype=torch.float32)
                cage_expr = torch.nan_to_num(cage_expr, nan=0.0)
                cage_expr = cage_expr.sum(dim=0, keepdim=True)
                expr_tensor = torch.log10(cage_expr+1).float()
            else:
                cage_expr = np.log10(self.expr_df.loc[sample_ensid][self.cell_type + '_CAGE_128*3_sum']+1)
                expr_tensor = torch.from_numpy(np.array([cage_expr])).float()
        elif self.expr_type == 'RNA':
            rna_expr = self.expr_df.loc[sample_ensid]['Actual_' + self.cell_type]
            expr_tensor = torch.from_numpy(np.array([rna_expr])).float()  # scalar
        else:
            assert False, 'label not exists!'
        return pe_code_tensor, rnaFeat_tensor, pe_feat_tensor, expr_tensor, sample_ensid


class ExperInteractDataset(Dataset):
    """
    更细粒度的表达预测数据集。

    单样本输出:
    - `seq_code_tensor.shape=(L,)` 或 `(L, 4)`
    - `bio_masks.shape=(L, 2)`
    - `peak_mask.shape=(L,)`
    - `rnaFeat_tensor.shape=(9,)`
    - `signal_tensor.shape=(L, 3)`
    - `mask_regions.shape=(L, 2)`
    - `expr_tensor.shape=(1,)`
    - `sample_ensid`: 字符串
    """
    def __init__(
            self,
            data_folder,
            split_df=None,
            expr_type='CAGE',
            cell_type='K562',
            distance_threshold=None,
            hic_threshold=None,
            n_enhancers=50,
            seq_range=200_000,
            tokenizer_name='one_hot',
            pretrained_model=False,
            pretrained_model_name=None,
            blacklist_ver=None,
            zero_dist=False, zero_activity=False, zero_hic=False,
            omit_enhancers=False, only_seqs=False,
    ):
        """
        初始化表达预测数据集。

        输入:
            seq_range:
                返回序列窗口长度 L。
            tokenizer_name:
                `'one_hot'` 或 `'char'`。
            pretrained_model_name:
                当 `tokenizer_name='char'` 时，用于加载预训练 tokenizer。
            blacklist_ver:
                选择哪一版 blacklist 掩码字典。
        """
        self.split_df = split_df
        self.expr_type = expr_type
        self.cell_type = cell_type
        self.data_folder = data_folder
        self.n_enhancers = n_enhancers
        self.distance_threshold = distance_threshold
        self.hic_threshold = hic_threshold
        self.seq_range = seq_range
        self.tokenizer_name = tokenizer_name
        self.pretrained_model = pretrained_model
        self.pretrained_model_name = pretrained_model_name
        self.blacklist_ver = blacklist_ver

        self.zero_dist = zero_dist
        self.zero_activity = zero_activity
        self.zero_hic = zero_hic
        self.omit_enhancers = omit_enhancers
        self.only_seqs = only_seqs

        if tokenizer_name == 'char':
            self.tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name, trust_remote_code=True)

        self.all_chrs = ['chr' + str(i) for i in list(range(1, 23)) + ['X']]

        with open(os.path.join(self.data_folder, 'chr_length.json'), 'r') as file:
            self.chr_lengths = json.load(file)

        self.expr_df = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter', 'GM12878_K562_18377_gene_expr_fromXpresso.csv'), index_col='ENSID')

        # RNA_seq
        self.rna_seq = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter', 'RNA_seq', '57epigenomes.RPKM.pc'), sep='\t')

        # Read experimentally validated enhancers
        # Orignal CRISPRi-FlowFISH data from Fulco et al. 2019
        flowfish_df = pd.read_excel(os.path.join(self.data_folder, 'promo_enhan_inter', 'CRISPRi-FlowFISH_Fulco2019', '41588_2019_538_MOESM3_ESM.xlsx'),
                                         sheet_name='Supplementary Table 6a', skiprows=[0])
        # select the significant enhancers
        # flowfish_df['significant_enhancer'] = flowfish_df['Significant'] & (flowfish_df['Fraction change in gene expr'] < 0)
        # flowfish_df = flowfish_df[flowfish_df['significant_enhancer']]

        RNA_feats = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter', 'GM12878_K562_18377_gene_expr_fromXpresso.csv'), index_col='Gene stable ID')[
            ['Gene name', 'UTR5LEN_log10zscore', 'CDSLEN_log10zscore', 'INTRONLEN_log10zscore', 'UTR3LEN_log10zscore',
             'UTR5GC', 'CDSGC', 'UTR3GC', 'ORFEXONDENSITY_log10zscore']]
        ensid_gene = RNA_feats[['Gene name']].reset_index()
        flowfish_df = flowfish_df.merge(ensid_gene, left_on='Gene', right_on='Gene name', how='left')
        # flowfish_df['Xpresso_gene'] = False
        # intersec_ensid = list(set(flowfish_df['Gene stable ID']).intersection(set(RNA_feats.index)))
        # flowfish_df = flowfish_df.set_index('Gene stable ID')
        # flowfish_df.loc[intersec_ensid, 'Xpresso_gene'] = True
        # # Keep the Xpresso selected genes (protein-coding gene)
        # flowfish_df = flowfish_df[flowfish_df['Xpresso_gene']].reset_index()
        # flowfish_df['mid'] = flowfish_df['start'] + (flowfish_df['end'] - flowfish_df['start']) / 2
        # flowfish_df['Distance_withDirect'] = flowfish_df['mid'] - flowfish_df['Gene TSS']
        # flowfish_df['Distance'] = np.abs(flowfish_df['Distance_withDirect'])
        # # Retain the enhancer-gene within 100kb to the TSS
        # flowfish_100kb_df = flowfish_df[flowfish_df['Distance'] <= 100_000]
        # expr_flowfish_100kb_df = self.expr_df[[f'K562_CAGE_128*3_sum', f'Actual_K562']].merge(flowfish_100kb_df, left_index=True, right_on='Gene stable ID', how='right').reset_index()
        # # All gene
        # gene_list = flowfish_100kb_df['Gene name'].dropna().unique()
        self.flowfish_df = flowfish_df
        self.validated_gene_list = self.flowfish_df['Gene stable ID'].dropna().unique()

        self.init_datasets()
        self.init_worker()

    def init_worker(self):
        """
        在 worker 进程内打开 FASTA / BigWig / HDF5 / Hi-C 资源。

        输出:
            无直接返回值。
        def init_worker(self):
        在 DataLoader 的 worker 进程中初始化并打开所有基因组相关数据资源。

        该函数的主要作用是：
        为每个 worker 单独加载文件句柄（FASTA / bigWig / HDF5 / Hi-C），
        避免多进程共享文件导致的读写冲突或性能问题。

        ========================================
        一、加载的数据类型及含义
        ========================================

        1. genome（参考基因组序列）
        ----------------------------------------
        self.genome = pyfaidx.Fasta(...)

        数据来源：
            hg38 人类参考基因组 FASTA 文件

        内容：
            每条染色体的 DNA 序列（A / C / G / T）

        后续使用：
            根据坐标提取长度为 L 的序列窗口

        常见维度（编码后）：
            (L, 4) 或 (B, L, 4)

        作用：
            提供模型的基础输入（DNA 序列本身）


        2. h3k27ac（组蛋白修饰信号）
        ----------------------------------------
        self.h3k27ac = pyBigWig.open(...)

        数据来源：
            ChIP-seq 实验（bigWig 格式）

        内容：
            每个基因组位置的 H3K27ac 信号强度

        生物学含义：
            高信号通常对应活跃 enhancer / promoter

        常见维度（按区间提取）：
            (L,) 或 (B, L)

        作用：
            提供“该区域是否活跃”的先验信息


        3. dnase（染色质开放性信号）
        ----------------------------------------
        self.dnase = pyBigWig.open(...)

        数据来源：
            DNase-seq 实验（bigWig 格式）

        内容：
            每个基因组位置的开放程度信号

        生物学含义：
            信号越高，说明该区域越开放，更容易被转录因子结合

        常见维度：
            (L,) 或 (B, L)

        作用：
            提供“该区域是否可访问”的信息（重要调控区域通常 DNase 高）


        4. data_h5（样本及配对数据）
        ----------------------------------------
        self.data_h5 = h5py.File(...)

        数据来源：
            预处理后的 HDF5 文件

        内容（根据文件名推测）：
            - promoter / enhancer 的坐标
            - enhancer-promoter 配对关系
            - 编码后的特征或标签
            - 可能包含训练/测试样本划分

        作用：
            作为数据索引与标签来源，用于构建训练样本


        5. cage（转录起始信号，仅 H1）
        ----------------------------------------
        self.cage = pyBigWig.open(...)

        数据来源：
            CAGE 实验（bigWig 格式）

        内容：
            转录起始位点（TSS）附近的信号强度

        生物学含义：
            表示 promoter 活跃程度，与转录启动直接相关

        作用：
            为模型提供更直接的“表达启动”信号（仅 H1 使用）


        6. dnase_peaks（峰值区域）
        ----------------------------------------
        self.dnase_peaks = pyBigWig.open(...) 或 None

        数据来源：
            MACS3 peak calling 结果

        内容：
            二值或连续信号，表示 DNase 峰区域

        生物学含义：
            标记显著开放染色质区域（高置信度调控区域）

        作用：
            可用于：
                - mask 生成
                - 限制候选调控区域


        7. hic_dict（染色质三维互作）
        ----------------------------------------
        self.hic_dict[chrm] = h5py.File(...)

        数据来源：
            Hi-C 实验（按染色体分文件存储）

        内容：
            每条染色体的空间接触特征（通常是 contact map 或特征矩阵）

        结构：
            dict:
                key   = 染色体名（如 'chr1'）
                value = 对应的 h5 文件句柄

        生物学含义：
            描述远距离基因组区域在三维空间中的接触情况

        作用：
            帮助建模 enhancer 与 promoter 的远程调控关系


        ========================================
        二、不同 cell_type 的区别
        ========================================

        当前支持：
            - K562（白血病细胞系）
            - GM12878（淋巴细胞系）
            - H1（胚胎干细胞）

        区别：
            - H3K27ac / DNase / CAGE / Hi-C 信号都是“细胞类型特异”的
            - 同一段 DNA 在不同细胞中的活性完全不同

        因此：
            genome（DNA 序列）是共享的
            signals（H3K27ac / DNase / CAGE / Hi-C）是 cell-type-specific


        ========================================
        三、整体数据流（直观理解）
        ========================================

        模型的目标是：
            利用这些信息预测 enhancer-promoter 相互作用或基因表达。
        """
        self.genome = pyfaidx.Fasta(os.path.join(self.data_folder, 'hg38', 'hg38.ml.fa'))
        if self.cell_type == 'K562':
            self.h3k27ac = pyBigWig.open(os.path.join(self.data_folder, 'promo_enhan_inter', 'H3K27ac', self.cell_type, 'ENCFF465GBD.bigWig'))
            self.dnase = pyBigWig.open(os.path.join(self.data_folder, 'promo_enhan_inter', 'DNase-seq', self.cell_type, 'ENCFF414OGC.bigWig'))
            self.data_h5 = h5py.File(os.path.join(self.data_folder, 'promo_enhan_inter', 'K562_DNase_ENCFF257HEE_2kb_4DNFITUOMFUQ_enhancer_promoter_encoding.h5'), 'r')
        elif self.cell_type == 'GM12878':
            self.h3k27ac = pyBigWig.open(os.path.join(self.data_folder, 'promo_enhan_inter', 'H3K27ac', self.cell_type, 'ENCFF798KYP.bigWig'))
            self.dnase = pyBigWig.open(os.path.join(self.data_folder, 'promo_enhan_inter', 'DNase-seq', self.cell_type, 'ENCFF960FMM.bigWig'))
            self.data_h5 = h5py.File(os.path.join(self.data_folder, 'promo_enhan_inter', 'GM12878_DNase_ENCFF020WZB_2kb_4DNFI1UEG1HD_promoter_enhancer_encoding.h5'), 'r')
        elif self.cell_type == 'H1':
            self.h3k27ac = pyBigWig.open(os.path.join(self.data_folder, 'promo_enhan_inter', 'H3K27ac', self.cell_type, 'ENCFF771GNB.bigWig'))
            self.dnase = pyBigWig.open(os.path.join(self.data_folder, 'promo_enhan_inter', 'DNase-seq', self.cell_type, 'ENCFF232GUZ.bigWig'))
            self.data_h5 = h5py.File(os.path.join(self.data_folder, 'promo_enhan_inter', 'H1_promoter_enhancer_encoding.h5'), 'r')
            self.cage = pyBigWig.open(os.path.join(self.data_folder, 'promo_enhan_inter', 'CAGE', self.cell_type, 'H1_CAGE_CNhs13964.bw'))

        # MACS peak regions
        macs_path = os.path.join(self.data_folder, 'promo_enhan_inter', 'DNase-seq', self.cell_type, 'peaks/peaks_bigWig/macs3.bigWig')
        self.dnase_peaks = pyBigWig.open(macs_path) if os.path.exists(macs_path) else None
        # HiC
        self.hic_dict = {}
        for chrm in self.all_chrs:
            chr_hic_file = h5py.File(
                os.path.join(self.data_folder, 'promo_enhan_inter', 'HiC', self.cell_type, f"hic_feat_{chrm}.h5"), 'r')
            self.hic_dict[chrm] = chr_hic_file

    def init_datasets(self):
        """
        这段代码的作用是：

        根据 self.cell_type（K562 / GM12878 / H1）加载对应细胞系的
        启动子数据（promoter_df）和增强子-基因候选配对数据（enhancer_gene），
        计算启动子活性（PromoterActivity），再结合 split_df 中的基因标识信息，
        把增强子和目标基因的 TSS / 染色体 / 链方向等信息对齐，最后加载
        基因组 blacklist / includelist，用于后续过滤无效区域。

        ===============================================================================
        一、输入/依赖对象
        ===============================================================================

        1. self.cell_type : str
        当前处理的细胞类型，只允许以下几类：
        - 'K562'
        - 'GM12878'
        - 'H1'

        2. self.data_folder : str
        数据根目录。后续所有文件都从这个目录下拼路径读取。

        3. self.split_df : pandas.DataFrame
        外部已经准备好的基因划分/映射表。
        它至少需要包含以下列中的一部分：

        对于 H1 分支：
        - 'Gene name'

        对于 K562 / GM12878 分支：
        - 'ENSID'
        - 'Gene name'

        这个表常用于：
        - 训练/验证/测试划分
        - Ensembl ID 和基因名之间的映射
        - 保证后续只保留 split 中定义过的基因

        典型形状：
        - 行数 = 基因数，记作 N_gene
        - 列数 >= 1（H1）或 >= 2（非 H1）

        4. self.blacklist_ver : str
        黑名单版本号，用于拼接 blacklist 文件名。

        ===============================================================================
        二、按细胞类型加载原始数据
        ===============================================================================

        --------------------------------
        (1) self.promoter_df
        --------------------------------
        从不同细胞类型对应的 GeneList.txt 读取启动子表：

            pd.read_csv(..., sep='\\t', index_col='symbol')

        说明：
        - 这是一个按 gene / promoter 组织的表；
        - index 设为 'symbol'，也就是基因 symbol 作为行索引；
        - 表中至少会包含下面这些后续用到的列：
            * 'name'
            * 'chr'
            * 'tss'
            * 'strand'
            * 'H3K27ac.RPM.TSS1Kb'
            * 'DHS.RPM.TSS1Kb'

        典型形状：
        - 行数：N_promoter（通常近似等于该细胞系中纳入分析的基因数）
        - 列数：原始若干列，后面会新增 1 列 PromoterActivity
        - 因此处理后形状近似：
            (N_promoter, P + 1)
        其中 P 是原始列数

        各重要字段含义：
        - index = symbol
            基因 symbol，例如 "MYC", "GATA1" 等
        - name
            基因唯一标识。不同数据集中它可能是 ENSG/ENSID，也可能是 gene name；
            这也是后面 merge 的关键字段之一
        - chr
            基因所在染色体，例如 chr1, chr2, chrX
        - tss
            转录起始位点（Transcription Start Site）
        - strand
            链方向，通常为 '+' 或 '-'
        - H3K27ac.RPM.TSS1Kb
            TSS ±1kb 附近的 H3K27ac 信号强度
        - DHS.RPM.TSS1Kb
            TSS ±1kb 附近的 DNase hypersensitivity 信号强度

        --------------------------------
        (2) PromoterActivity 列
        --------------------------------
        新增一列：

            self.promoter_df['PromoterActivity'] =
                sqrt(H3K27ac.RPM.TSS1Kb * DHS.RPM.TSS1Kb)

        含义：
        - 用 H3K27ac 与 DHS 两种信号的几何平均来近似表征启动子活性；
        - 如果某个启动子同时具有较高的开放性（DHS）和活跃染色质修饰（H3K27ac），
        则它的 PromoterActivity 会更高。

        形状变化：
        - 之前： (N_promoter, P)
        - 之后： (N_promoter, P + 1)

        --------------------------------
        (3) self.enhancer_gene
        --------------------------------
        读取 ABC 模型产生的 putative enhancer-gene links：

            EnhancerPredictionsAllPutative.txt.gz

        这是一个“增强子候选区域 × 目标基因”的长表，每一行通常代表：
        - 一个候选增强子
        - 与某个目标基因的一条候选调控关系

        典型形状：
        - 行数：N_pair_raw（通常远大于基因数，可能是几十万到几百万级）
        - 列数：Q（若干与增强子位置、ABC score、target gene、distance 等相关的列）

        至少会用到的列：
        - 'TargetGene'
        - 'distance'

        通常还可能包含（具体依赖 ABC 输出格式）：
        - 染色体位置列，如 chr / start / end
        - enhancer 活性相关列
        - contact / ABC score 相关列
        - gene / enhancer ID 等

        --------------------------------
        (4) H1 特殊读取 self.ensid_names
        --------------------------------
        仅在 H1 分支读取：

            leave_chrom_out_crossvalidation_split_18377genes.csv

        并取其中两列：
        - 'ENSID'
        - 'Gene name'

        典型形状：
        - 行数：N_gene
        - 列数：2

        注意：
        - 这段代码里 self.ensid_names 被读进来了，但在当前展示的代码段中没有继续使用；
        - 它可能在类的其他函数中用于 ENSID 和 Gene name 的映射。

        ===============================================================================
        三、对 enhancer_gene 做距离过滤
        ===============================================================================

        核心过滤条件：

            (distance <= 100_000) & (distance > 1000)

        也就是：
        - 只保留距离目标基因 TSS 1kb 到 100kb 之间的增强子候选
        - 去掉：
        1) 距离太近的（<= 1kb）
            因为太靠近 TSS 的区域可能更像 promoter proximal 区域，而不是 distal enhancer
        2) 距离太远的（> 100kb）
            为了限制候选空间，减少噪声和计算量

        过滤后再做：

            .reset_index()

        注意：
        - 这里没有写 drop=True，所以旧索引会被保留下来，成为新的一列，通常叫 'index'

        因此形状变化是：
        - 过滤前： (N_pair_raw, Q)
        - 过滤后： (N_pair_filtered, Q)
        - reset_index() 后： (N_pair_filtered, Q + 1)

        其中：
        - N_pair_filtered <= N_pair_raw
        - 额外多出来的 1 列通常是旧索引列 'index'

        ===============================================================================
        四、构建 gene_tss 表：提取目标基因位置信息
        ===============================================================================

        gene_tss 的目的：
        从 promoter_df 中抽出每个基因的基本坐标信息，再和 split_df 对齐，
        生成一个标准化的“基因信息表”，供 enhancer_gene 去 merge。

        --------------------------------
        (1) 从 promoter_df 抽取基础列
        --------------------------------

            self.promoter_df[['name', 'chr', 'tss', 'strand']]

        得到一个 DataFrame，典型形状：

            (N_promoter, 4)

        每行对应一个基因/启动子，包含：
        - name   : 基因标识
        - chr    : 染色体
        - tss    : TSS 坐标
        - strand : 链方向

        --------------------------------
        (2) H1 分支的 gene_tss
        --------------------------------

            gene_tss = self.promoter_df[['name', 'chr', 'tss', 'strand']] \
                .merge(self.split_df, left_on='name', right_on='Gene name') \
                .drop(columns='name')

        逻辑：
        - 对 H1 来说，promoter_df['name'] 与 split_df['Gene name'] 是同一套标识
        - 所以直接用 gene name 对齐

        merge 前：
        - 左表： (N_promoter, 4)
        - 右表： (N_gene, C_split)

        merge 后：
        - 行数：N_gene_matched_H1（取决于 name 和 Gene name 的交集）
        - 列数：4 + C_split
        但由于 merge 键左右列都保留，之后 drop('name') 一列

        drop 后典型形状：
        - (N_gene_matched_H1, 3 + C_split)

        典型包含的列：
        - chr
        - tss
        - strand
        - Gene name
        - split_df 中的其他列（如果有）

        --------------------------------
        (3) K562 / GM12878 分支的 gene_tss
        --------------------------------

            gene_tss = self.promoter_df[['name', 'chr', 'tss', 'strand']] \
                .merge(self.split_df[['ENSID', 'Gene name']],
                    left_on='name', right_on='ENSID') \
                .drop(columns='name')

        逻辑：
        - 对非 H1 数据，promoter_df['name'] 看起来是 ENSID
        - 因此要用 split_df['ENSID'] 去匹配
        - 同时把对应的 'Gene name' 也带过来

        merge 前：
        - 左表： (N_promoter, 4)
        - 右表： (N_gene, 2)

        merge 后：
        - 行数：N_gene_matched_nonH1
        - 列数：4 + 2 = 6
        一般包括：
            * name
            * chr
            * tss
            * strand
            * ENSID
            * Gene name

        drop('name') 后：
        - 形状： (N_gene_matched_nonH1, 5)

        典型列：
        - chr
        - tss
        - strand
        - ENSID
        - Gene name

        ===============================================================================
        五、将 enhancer_gene 与 gene_tss 合并
        ===============================================================================

        这一步的目的是：
        给每一条 enhancer-target gene 候选关系补上目标基因的：
        - chr
        - tss
        - strand
        - 以及 split_df 相关信息

        --------------------------------
        (1) H1 分支
        --------------------------------

            self.enhancer_gene = self.enhancer_gene.merge(
                gene_tss,
                left_on='TargetGene',
                right_on='Gene name',
                suffixes=['', '_gene']
            ).reset_index()

        逻辑：
        - H1 中 enhancer_gene['TargetGene'] 与 gene_tss['Gene name'] 对应
        - 这是一个按目标基因名的连接

        merge 前：
        - enhancer_gene: (N_pair_filtered, Q + 1)
        - gene_tss:      (N_gene_matched_H1, 3 + C_split)

        merge 后：
        - 行数：N_pair_merged_H1
        通常 <= N_pair_filtered
        只保留能在 gene_tss 中找到目标基因信息的行
        - 列数：大约 (Q + 1) + (3 + C_split)
        如果有重名列，按 suffixes 处理

        随后 reset_index()：
        - 再额外增加 1 列旧索引列
        - 最终形状近似：
            (N_pair_merged_H1, Q + C_split + 5)

        注意：
        - 这里 merge 默认 how='inner'
        - 所以只有 enhancer_gene 和 gene_tss 都存在的 TargetGene 才会保留

        --------------------------------
        (2) K562 / GM12878 分支
        --------------------------------

            self.enhancer_gene = self.enhancer_gene.merge(
                gene_tss,
                left_on='TargetGene',
                right_on='ENSID',
                how='right',
                suffixes=['', '_gene']
            ).reset_index()

        逻辑：
        - 非 H1 数据中，enhancer_gene['TargetGene'] 应是 ENSID
        - 所以用 gene_tss['ENSID'] 去接

        关键点：这里使用了 how='right'
        - 右表是 gene_tss
        - 意味着：保留 gene_tss 中的所有基因
        - 即使某些基因在 enhancer_gene 中没有匹配到候选增强子，它们也会被保留

        这和 H1 分支不一样，H1 是默认 inner merge。

        merge 前：
        - enhancer_gene: (N_pair_filtered, Q + 1)
        - gene_tss:      (N_gene_matched_nonH1, 5)

        merge 后：
        - 行数：N_pair_merged_nonH1
        因为是 right join，
        至少不会少于 gene_tss 中唯一基因的覆盖需求；
        若一个基因对应多个 enhancer，会展开成多行；
        若某基因没有 enhancer 命中，也可能保留一行，增强子侧字段为 NaN
        - 列数：大约 (Q + 1) + 5
        再考虑重名列的 suffix

        reset_index() 后：
        - 再新增 1 列旧索引列
        - 最终形状近似：
            (N_pair_merged_nonH1, Q + 7)

        --------------------------------
        (3) suffixes=['', '_gene']
        --------------------------------

        如果 enhancer_gene 和 gene_tss 里有同名列，比如都存在 'chr'，
        则：
        - enhancer_gene 原列保留原名
        - gene_tss 侧同名列改成 xxx_gene

        例如可能出现：
        - chr
        - chr_gene

        具体哪个表的字段优先保留，要看原始列是否重名。

        ===============================================================================
        六、blacklist / includelist 的加载
        ===============================================================================

        --------------------------------
        (1) self.blacklist
        --------------------------------

            with open(... f'hg38_blacklist_dict_{self.blacklist_ver}.pkl', "rb") as f:
                self.blacklist = pickle.load(f)

        作用：
        - 加载 hg38 的 blacklist 区域字典
        - 这些区域通常来自 ENCODE blacklist，代表：
        - 重复性异常高
        - 测序/比对伪影明显
        - 不适合做可靠功能分析
        - 后续一般会用来过滤掉落在这些区域内的 enhancer / promoter / sequence window

        数据结构：
        - Python dict（不是 DataFrame）
        - 具体 key/value 结构取决于预处理方式，常见形式可能是：
        - {chrom: [(start1, end1), (start2, end2), ...]}
        - 或 {chrom: interval_tree / numpy array / list of intervals}

        因此“形状”不能用 DataFrame 的 (rows, cols) 来描述，更适合描述为：
        - 类型：dict
        - 键数：通常等于染色体数（如 chr1~chr22, chrX, chrY）
        - 每个键对应若干 blacklist 区间

        --------------------------------
        (2) self.includelist
        --------------------------------

            with open(... 'hg38_includelist_dict.pkl', "rb") as f:
                self.includelist = pickle.load(f)

        作用：
        - 加载 hg38 includelist 区域
        - 与 blacklist 相反，它代表可信、允许纳入分析的区域集合
        - 后续可用于：
        - 限制候选序列必须来自高质量区域
        - 加速筛选
        - 保证模型输入更规范

        数据结构：
        - 同样通常是 dict
        - 典型结构与 blacklist 类似：
        - {chrom: [(start, end), ...]}

        ===============================================================================
        七、这段代码执行结束后，各成员变量的状态
        ===============================================================================

        1. self.promoter_df : DataFrame
        内容：
        - 当前 cell type 对应的启动子信息表
        - 新增了 PromoterActivity 列

        典型形状：
        - (N_promoter, P + 1)

        至少含有：
        - index: symbol
        - name
        - chr
        - tss
        - strand
        - H3K27ac.RPM.TSS1Kb
        - DHS.RPM.TSS1Kb
        - PromoterActivity

        2. self.enhancer_gene : DataFrame
        内容：
        - 距离过滤后的 enhancer-target gene 候选表
        - 已经拼接了目标基因的 chr / tss / strand / Gene name / ENSID 等信息

        典型形状：
        - H1:
            (N_pair_merged_H1, 若干列)
        - K562 / GM12878:
            (N_pair_merged_nonH1, 若干列)

        至少会包含：
        - 原 enhancer_gene 的列（如 TargetGene, distance 等）
        - merge 得到的基因位置信息列
        - 若 reset_index() 没有 drop=True，还会多出一列/两列 index

        3. self.ensid_names : DataFrame（仅 H1）
        内容：
        - ENSID 与 Gene name 的映射
        典型形状：
        - (N_gene, 2)

        4. self.blacklist : dict
        内容：
        - hg38 blacklist 区间集合

        5. self.includelist : dict
        内容：
        - hg38 includelist 区间集合

        ===============================================================================
        八、几个实现细节/潜在注意点
        ===============================================================================

        1. reset_index() 没有使用 drop=True
        因此每次 reset_index() 都会把旧索引保留成普通列。
        这意味着：
        - self.enhancer_gene 可能多出名为 'index' 的列
        - 如果前面已经有过一次 reset_index()，再做一次时甚至可能出现 'level_0' 等列
        - 如果后续不需要旧索引，建议改成：
                .reset_index(drop=True)

        2. H1 和非 H1 的 merge 方式不一致
        - H1：默认 inner join
        - 非 H1：right join
        这会导致两类数据在“是否保留没有 enhancer 命中的基因”上行为不同。
        如果你的目标是三种 cell type 的数据处理逻辑完全一致，这里值得再次确认。

        3. self.ensid_names 在当前片段中未使用
        如果它后面确实没用，可以删除读取逻辑减少内存开销；
        如果后续会用，那保留没问题。

        4. promoter_df['name'] 的语义在不同分支可能不同
        - H1 中更像 Gene name
        - 非 H1 中更像 ENSID
        这也是为什么 merge 键写法不同。
        建议在类的文档里明确写清楚，不然很容易让维护者困惑。

        ===============================================================================
        九、一句话总结
        ===============================================================================

        这段代码本质上是在“为当前细胞系构造一个标准化的 enhancer-promoter/gene 候选关系表”：
        先读启动子和 ABC 增强子候选数据，计算启动子活性，筛掉不合适距离的增强子，
        再给每条 enhancer-target 关系补齐目标基因的基因组坐标信息，并加载黑白名单区域，
        为后续样本构造、特征提取、序列截取或模型训练做准备。
        """
        if self.cell_type == 'K562':
            self.promoter_df = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                        'K562_DNase_ENCFF257HEE_hic_4DNFITUOMFUQ_1MB_ABC_nominated',
                                                        'DNase_ENCFF257HEE_Neighborhoods',
                                                        'GeneList.txt'),
                                           sep='\t', index_col='symbol')
            self.promoter_df['PromoterActivity'] = np.sqrt(self.promoter_df['H3K27ac.RPM.TSS1Kb']*self.promoter_df['DHS.RPM.TSS1Kb'])
            # enhancer positions & abc features
            self.enhancer_gene = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                          'K562_DNase_ENCFF257HEE_hic_4DNFITUOMFUQ_1MB_ABC_nominated',
                                                          'Gene_enhancer_links',
                                                          'EnhancerPredictionsAllPutative.txt.gz'), sep='\t')
        elif self.cell_type == 'GM12878':
            self.promoter_df = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                        'GM12878_DNase_ENCFF020WZB_hic_4DNFI1UEG1HD_1MB_ABC_nominated',
                                                        'DNase_ENCFF020WZB_Neighborhoods',
                                                        'GeneList.txt'),
                                           sep='\t', index_col='symbol')
            self.promoter_df['PromoterActivity'] = np.sqrt(self.promoter_df['H3K27ac.RPM.TSS1Kb']*self.promoter_df['DHS.RPM.TSS1Kb'])
            # enhancer positions & abc features
            self.enhancer_gene = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                          'GM12878_DNase_ENCFF020WZB_hic_4DNFI1UEG1HD_1MB_ABC_nominated',
                                                          'Gene_enhancer_links',
                                                          'EnhancerPredictionsAllPutative.txt.gz'), sep='\t')
        elif self.cell_type == 'H1':
            self.promoter_df = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                        'H1_ABC',
                                                        'Neighborhoods',
                                                        'GeneList.txt'),
                                           sep='\t', index_col='symbol')
            self.promoter_df['PromoterActivity'] = np.sqrt(
                self.promoter_df['H3K27ac.RPM.TSS1Kb'] * self.promoter_df['DHS.RPM.TSS1Kb'])
            self.enhancer_gene = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                          'H1_ABC',
                                                          'Predictions',
                                                          'EnhancerPredictionsAllPutative.txt.gz'), sep='\t')
            self.ensid_names = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                        'leave_chrom_out_crossvalidation_split_18377genes.csv'))[
                ['ENSID', 'Gene name']]

        if self.cell_type == 'H1':
            self.enhancer_gene = self.enhancer_gene[
                (self.enhancer_gene['distance'] <= 100_000) & (self.enhancer_gene['distance'] > 1000)].reset_index()
            gene_tss = self.promoter_df[['name', 'chr', 'tss', 'strand']].merge(self.split_df, left_on='name', right_on='Gene name').drop(columns='name')
            self.enhancer_gene = self.enhancer_gene.merge(gene_tss, left_on='TargetGene', right_on='Gene name',
                                                          # how='right',
                                                          suffixes=['', '_gene']).reset_index()
        else:
            self.enhancer_gene = self.enhancer_gene[(self.enhancer_gene['distance'] <= 100_000) &
                                                    (self.enhancer_gene['distance'] > 1000)].reset_index()
            gene_tss = self.promoter_df[['name', 'chr', 'tss', 'strand']].merge(self.split_df[['ENSID', 'Gene name']],
                                                                                left_on='name', right_on='ENSID').drop(
                columns='name')
            self.enhancer_gene = self.enhancer_gene.merge(gene_tss, left_on='TargetGene', right_on='ENSID', how='right',
                                                          suffixes=['', '_gene']).reset_index()

        # blacklist of ENCODE project
        with open(os.path.join(self.data_folder, f'hg38_blacklist_dict_{self.blacklist_ver}.pkl'), "rb") as f:
            self.blacklist = pickle.load(f)
        # with gzip.open(os.path.join(self.data_folder, "hg38-blacklist.v2.bed.gz"), 'rt') as f:
        #     self.df_blacklist = pd.read_csv(f, sep='\t', header=None, names=['chrom', 'start', 'end', 'reason'])
        # include-list
        with open(os.path.join(self.data_folder, 'hg38_includelist_dict.pkl'), "rb") as f:
            self.includelist = pickle.load(f)

    def __len__(self):
        """返回基因样本总数。"""
        return len(self.data_h5['ensid'])

    def validate_promo_enhan_str(self, promo_info, enh_pos_info, seq_code):
        """
        校验 FASTA 读出的 promoter/enhancer 序列是否与预存 one-hot 一致。

        输入:
            promo_info:
                promoter 的 `(chrom, start, end)`。
            enh_pos_info:
                enhancer 原始/补齐后的位置信息。
            seq_code:
                shape=(N_enh+1, 2000, 4) 的 one-hot 序列块。

        输出:
            无返回值。
            若不一致会触发 `assert`。
        """
        # validate promoter and enhancer string, same as processed saved h5 file
        promo_chrm, promo_start, promo_end = promo_info
        promo_str = self.genome[promo_chrm][promo_start:promo_end].seq
        promo_str_h5 = one_hot_to_dna_str(seq_code[0])
        assert promo_str == promo_str_h5

        for enh_idx, (enh_chrm, enh_start, enh_end) in enumerate(enh_pos_info[1]):
            enh_true_length = enh_end - enh_start
            enh_str = self.genome[enh_chrm][enh_start:enh_end].seq
            enh_str_h5 = one_hot_to_dna_str(seq_code[enh_idx+1])
            enh_start_ = int(len(enh_str_h5) / 2) - int(enh_true_length / 2)
            enh_str_h5 = enh_str_h5[enh_start_: enh_start_ + enh_true_length]
            assert enh_str == enh_str_h5

    def __getitem__(self, idx):
        """
        返回一个表达预测样本。

        输入:
            idx:
                int，下标。

        输出:
            seq_code_tensor:
                若 `char`，shape=(L,)；
                若 `one_hot`，shape=(L, 4)`。
            bio_masks:
                shape=(L, 2)` 的 `FloatTensor`。
                两个通道分别表示不同来源的生物学先验选择掩码。
            peak_mask:
                shape=(L,) 的 `FloatTensor`。
                表示 DNase peak 先验。
            rnaFeat_tensor:
                shape=(9,) 的 `FloatTensor`。
            signal_tensor:
                shape=(L, 3)` 的 `FloatTensor`，
                三个通道通常是 `H3K27ac / DNase / HiC`。
            mask_regions:
                shape=(L, 2)` 的布尔掩码张量，
                两个通道分别是 includelist 与 blacklist。
            expr_tensor:
                shape=(1,) 的 `FloatTensor`。
            sample_ensid:
                基因 ENSID 字符串。
        """

        """
该函数用于构造一个“基因表达预测”的完整样本，是整个数据管道的核心。

对于给定的 idx（样本索引），该函数会：
    1）根据基因 ID 找到对应的 promoter（TSS）
    2）从参考基因组中截取该基因附近的一段 DNA 序列
    3）提取该区域的多种表观组信号（H3K27ac / DNase / Hi-C）
    4）构建多种生物学先验掩码（bio mask / peak / blacklist / includelist）
    5）提取 RNA 层面的特征
    6）构造表达量标签（CAGE 或 RNA）
    7）返回模型所需的全部输入和标签

========================================
一、样本核心：以 gene 为中心的局部窗口
========================================

每个样本对应一个 gene（通过 ENSID 标识）：

    sample_ensid = self.data_h5['ensid'][idx]

然后通过：
    promoter_df

获取该 gene 的：
    - chr（染色体）
    - tss（转录起始位点）

之后围绕 TSS 截取一个固定长度窗口：

    [tss - L/2, tss + L/2]

其中：
    L = self.seq_range

最终所有输入（序列、信号、mask）都是在这个窗口内构建。


========================================
二、bio_masks（增强子选择先验）
========================================

来源：
    gene_pro_enh_pos(...)

返回：
    enh_masks:
        - true_select_mask
        - epinformer_select_mask

处理后：
    bio_masks.shape = (L, 2)

两个通道含义：
    bio_masks[:, 0] → 实验/真实增强子选择（ground truth）
    bio_masks[:, 1] → 模型或算法预测的增强子选择（epinformer）

作用：
    提供“哪些位置可能是 enhancer”的先验信息


========================================
三、序列输入 seq_code_tensor
========================================

从 genome 中提取：

    seq_code_seqs = get_padded_seq(...)

长度：
    L = self.seq_range

两种编码方式：

1）char 模式：
    seq_code_tensor.shape = (L,)
    每个位置是一个 token id

2）one_hot 模式：
    seq_code_tensor.shape = (L, 4)
    表示 DNA 的 A/C/G/T

作用：
    模型的核心输入（DNA 序列）


========================================
四、signal_tensor（表观组信号）
========================================

从三个来源提取：

1）H3K27ac（活跃 enhancer/promoter 标记）
2）DNase（染色质开放性）
3）Hi-C（3D 染色质接触）

每个信号：
    shape = (L,)

合并后：
    signal_tensor.shape = (L, 3)

三个通道：
    signal_tensor[:, 0] → H3K27ac
    signal_tensor[:, 1] → DNase
    signal_tensor[:, 2] → Hi-C（已 log10 变换）

作用：
    提供序列以外的功能性信息，帮助模型判断哪些区域重要


========================================
五、mask_regions（规则约束）
========================================

来源：
    blacklist + includelist

处理后：
    mask_regions.shape = (L, 2)

两个通道：

    mask_regions[:, 0] → includelist（必须保留）
    mask_regions[:, 1] → blacklist（必须屏蔽）

作用：
    在 mask 学习时作为硬约束：
        - blacklist → 强制 mask=0
        - includelist → 强制 mask=1


========================================
六、peak_mask（DNase peak）
========================================

来源：
    MACS3 peak calling

shape：
    peak_mask.shape = (L,)

含义：
    标记 DNase 峰区域（高置信开放区域）

作用：
    作为额外先验，引导模型关注开放染色质区域


========================================
七、rnaFeat_tensor（基因级特征）
========================================

组成：
    共 9 维：

    1-8：
        来自 expr_df：
            - UTR5 长度
            - CDS 长度
            - intron 长度
            - UTR3 长度
            - GC 含量等

    第 9 维：
        PromoterActivity（由 H3K27ac × DNase 得到）

shape：
    rnaFeat_tensor.shape = (9,)

作用：
    提供 gene-level 信息（非序列维度）


========================================
八、expr_tensor（标签）
========================================

根据 expr_type 分两种：

1）CAGE：
    - 表示转录起始活性
    - shape = (1,)
    - 使用 log10 归一化

2）RNA：
    - 实际表达量
    - shape = (1,)

作用：
    模型预测目标（回归任务）


========================================
九、最终返回内容
========================================

返回一个完整训练样本：

1）seq_code_tensor
    shape:
        (L,) 或 (L, 4)

2）bio_masks
    shape:
        (L, 2)

3）peak_mask
    shape:
        (L,)

4）rnaFeat_tensor
    shape:
        (9,)

5）signal_tensor
    shape:
        (L, 3)

6）mask_regions
    shape:
        (L, 2)

7）expr_tensor
    shape:
        (1,)

8）sample_ensid
    类型：
        str（基因 ID）


========================================
十、整体流程（强烈建议理解）
========================================

该函数本质上是在构建：

    “以 gene 为中心的局部调控窗口数据”

流程可以理解为：

    gene → 找到 TSS
         → 截取 DNA 序列
         → 提取多种信号（H3K27ac / DNase / Hi-C）
         → 加入先验（enhancer / peak / blacklist）
         → 加入 RNA 特征
         → 输出表达标签

最终用于模型：

    输入：
        seq + signal + mask + rnaFeat

    输出：
        表达量预测

"""
        sample_ensid = self.data_h5['ensid'][idx].decode()  # e.g. 'ENSG00000000003'
        promo_info, enh_pos_info, enh_masks, enh_feats = gene_pro_enh_pos(self.enhancer_gene, sample_ensid)
        # seq_code = self.data_h5['pe_code'][idx]  # 61, 2000, 4, this is the sequence
        # enhancer_distance = self.data_h5['distance'][idx,1:]  # 60
        # enhancer_intensity = self.data_h5['activity'][idx,1:]  # 60
        # enhancer_contact = self.data_h5['hic'][idx,1:]  # 60
        # # validate promoter and enhancer strings
        # self.validate_promo_enhan_str(promo_info, enh_pos_info, seq_code)

        # mask selected by biology
        true_select_mask, epinformer_select_mask = enh_masks[0], enh_masks[1]
        true_select_mask = torch.tensor(true_select_mask, dtype=torch.float32)
        epinformer_select_mask = torch.tensor(epinformer_select_mask, dtype=torch.float32)
        bio_masks = torch.concat((true_select_mask.unsqueeze(-1), epinformer_select_mask.unsqueeze(-1)), dim=-1)
        bio_masks = bio_masks[(len(bio_masks)-self.seq_range)//2: (len(bio_masks)+self.seq_range)//2]

        # extract the one-hot sequences
        if self.cell_type == 'H1':
            gene_name = self.ensid_names[self.ensid_names['ENSID'] == sample_ensid]['Gene name'].item()
            chrm, tss = self.promoter_df.loc[gene_name][['chr', 'tss']]
        else:
            chrm, tss = self.promoter_df.loc[sample_ensid][['chr', 'tss']]
        # promo_str = self.genome[chrm][tss-1000:tss+1000].seq
        # promo_str_h5 = one_hot_to_dna_str(seq_code[0])
        # assert promo_str == promo_str_h5
        each_total_lens = self.seq_range // 2

        seq_code_seqs = get_padded_seq(self.chr_lengths, self.genome, chrm, tss, each_total_lens, data_type='seq')
        # seq_code_seqs = self.genome[chrm][tss - each_total_lens: tss + each_total_lens].seq
        assert len(seq_code_seqs) == each_total_lens * 2
        if self.tokenizer_name == 'char':
            seq_code_tensor = self.tokenizer(seq_code_seqs, padding="max_length", max_length=self.seq_range, add_special_tokens=False)['input_ids']
            seq_code_tensor = torch.LongTensor(seq_code_tensor)
        elif self.tokenizer_name == 'one_hot':
            seq_code = dna_str_to_one_hot(seq_code_seqs).reshape(self.seq_range, 4)
            seq_code_tensor = torch.from_numpy(seq_code).float()

        # h3k27ac
        h3k27ac = get_padded_seq(self.chr_lengths, self.h3k27ac, chrm, tss, each_total_lens, data_type='signal')
        h3k27ac = torch.tensor(h3k27ac, dtype=torch.float32)
        h3k27ac = torch.nan_to_num(h3k27ac, nan=0.0)
        assert len(h3k27ac) == each_total_lens * 2
        # dnase
        dnase = get_padded_seq(self.chr_lengths, self.dnase, chrm, tss, each_total_lens, data_type='signal')
        dnase = torch.tensor(dnase, dtype=torch.float32)
        dnase = torch.nan_to_num(dnase, nan=0.0)
        assert len(dnase) == each_total_lens * 2
        # HiC
        hic = get_padded_seq(self.chr_lengths, self.hic_dict, chrm, tss, each_total_lens, data_type='hic')
        hic = torch.tensor(hic, dtype=torch.float32)
        hic = torch.nan_to_num(hic, nan=0.0)
        hic = torch.log10(hic + 1)
        # extract middle part
        hic = hic[(len(hic)-self.seq_range)//2: (len(hic)+self.seq_range)//2]
        assert len(hic) == each_total_lens * 2

        signal_tensor = torch.concat((h3k27ac.unsqueeze(-1), dnase.unsqueeze(-1), hic.unsqueeze(-1)), dim=-1)

        # blacklist & include list
        blacklist = get_padded_seq(self.chr_lengths, self.blacklist, chrm, tss, each_total_lens, data_type='mask')
        includelist = get_padded_seq(self.chr_lengths, self.includelist, chrm, tss, each_total_lens, data_type='mask')
        blacklist = torch.tensor(blacklist, dtype=torch.bool)
        includelist = torch.tensor(includelist, dtype=torch.bool)
        mask_regions = torch.concat((includelist.unsqueeze(-1), blacklist.unsqueeze(-1)), dim=-1)

        # DNase MACS3 select regions
        if self.dnase_peaks is not None:
            peak_mask = get_padded_seq(self.chr_lengths, self.dnase_peaks, chrm, tss, each_total_lens, data_type='signal')
            peak_mask = torch.tensor(peak_mask, dtype=torch.float32)
            peak_mask = torch.nan_to_num(peak_mask, nan=0.0)
            assert len(peak_mask) == each_total_lens * 2
        else:
            peak_mask = torch.zeros(each_total_lens * 2)

        # experimental results
        # validate_express = None
        # if sample_ensid in self.validated_gene_list:
        #     gene_rows = self.flowfish_df[self.flowfish_df['Gene stable ID'] == sample_ensid]
        #     validate_express = gene_rows[['chr', 'start', 'end', 'class', 'Fraction change in gene expr']]

        # rna features
        promoter_activity = self.promoter_df.loc[gene_name]['PromoterActivity'] if self.cell_type == 'H1' else \
        self.promoter_df.loc[sample_ensid]['PromoterActivity']
        rnaFeat = list(self.expr_df.loc[sample_ensid][['UTR5LEN_log10zscore','CDSLEN_log10zscore','INTRONLEN_log10zscore','UTR3LEN_log10zscore','UTR5GC','CDSGC','UTR3GC', 'ORFEXONDENSITY']].values.astype(float))
        rnaFeat = np.array(rnaFeat + [promoter_activity])  # len: 9
        rnaFeat_tensor = torch.from_numpy(rnaFeat).float()

        # labels
        if self.expr_type == 'CAGE':
            if self.cell_type == 'H1':
                cage_expr = get_padded_seq(self.chr_lengths, self.cage, chrm, tss, 192, data_type='signal')
                cage_expr = torch.tensor(cage_expr, dtype=torch.float32)
                cage_expr = torch.nan_to_num(cage_expr, nan=0.0)
                cage_expr = cage_expr.sum(dim=0, keepdim=True)
                expr_tensor = torch.log10(cage_expr+1).float()
            else:
                cage_expr = np.log10(self.expr_df.loc[sample_ensid][self.cell_type + '_CAGE_128*3_sum']+1)
                expr_tensor = torch.from_numpy(np.array([cage_expr])).float()
        elif self.expr_type == 'RNA':
            rna_expr = self.expr_df.loc[sample_ensid]['Actual_' + self.cell_type]
            expr_tensor = torch.from_numpy(np.array([rna_expr])).float()  # scalar
        else:
            assert False, 'label not exists!'
        assert not torch.isnan(seq_code_tensor).any()
        assert not torch.isnan(bio_masks).any()
        assert not torch.isnan(peak_mask).any()
        assert not torch.isnan(rnaFeat_tensor).any()
        assert not torch.isnan(signal_tensor).any()
        assert not torch.isnan(expr_tensor).any()

        return seq_code_tensor, bio_masks, peak_mask, rnaFeat_tensor, signal_tensor, mask_regions, expr_tensor, sample_ensid

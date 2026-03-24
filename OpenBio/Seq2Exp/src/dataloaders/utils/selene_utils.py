"""
Selene/Orca 风格的序列与组学采样工具。

这个文件是 `dataloaders/utils` 里最底层也最复杂的模块之一，
主要解决以下问题：
1. 高效读取整条基因组序列并做 one-hot 编码；
2. 从 cooler / bed 等文件中读取 2D 和 1D 组学特征；
3. 随机采样序列窗口，并同步取出对应的 2D/1D 标签。

如果你在排查：
- 采样出来的序列 shape 不对；
- 2D Hi-C 标签 shape 不对；
- Selene 训练批次为什么会跨染色体；
优先看这个文件。
"""

import os
from collections import namedtuple

import pkg_resources
from functools import wraps

import pandas as pd
import numpy as np
import pyfaidx
from cooltools.lib.numutils import adaptive_coarsegrain
import cooler
import pyranges

from selene_sdk.sequences import Genome
from selene_sdk.samplers import OnlineSampler
from selene_sdk.utils import get_indices_and_probabilities
from selene_sdk.targets import Target
from tqdm import tqdm

SampleIndices = namedtuple("SampleIndices", ["indices", "weights"])

import random
import tabix

string_complement_map = {'A': 'T', 'C': 'G', 'G': 'C', 'T': 'A', 'a': 't', 'c': 'g', 'g': 'c', 't': 'a'}


def string_reverse_complement(seq):
    """
    计算 DNA 字符串的反向互补序列。

    输入:
        seq:
            长度为 L 的字符串。

    输出:
        长度同样为 L 的字符串。
    """
    rev_comp = ''
    for base in seq[::-1]:
        if base in string_complement_map:
            rev_comp += string_complement_map[base]
        # if bp not complement map, use the same bp
        else:
            rev_comp += base
    return rev_comp


class MemmapGenome(Genome):
    """
    使用 `numpy.memmap` 缓存整条基因组 one-hot 编码的 Genome 封装。

    核心作用：
    - 第一次初始化时把所有染色体转成 one-hot；
    - 后续按坐标读取时无需重复做字符串到编码的转换；
    - 适合大规模窗口采样。
    """

    def __init__(
            self,
            input_path,
            blacklist_regions=None,
            bases_order=None,
            init_unpicklable=False,
            memmapfile=None,
    ):
        """
        初始化基因组对象。

        输入:
            input_path:
                FASTA 文件路径。
            blacklist_regions:
                blacklist 配置。
            init_unpicklable:
                是否立即初始化不可 pickle 的底层句柄。
            memmapfile:
                已存在或待创建的 memmap 文件路径。
        """
        self.initialized = False
        super().__init__(
            input_path, blacklist_regions=blacklist_regions, bases_order=bases_order,
        )
        self.memmapfile = memmapfile
        self.input_path = input_path
        self.blacklist_regions = blacklist_regions
        if init_unpicklable:
            self._unpicklable_init()

    def _unpicklable_init(self):
        """
        延迟初始化 FASTA、染色体长度与 memmap 编码。

        输出:
            无返回值。
        """
        if not self.initialized:
            print("Initializing Genome")
            self.genome = pyfaidx.Fasta(self.input_path)
            self.chrs = sorted(self.genome.keys())
            self.len_chrs = self._get_len_chrs()
            self._blacklist_tabix = None

            if self.blacklist_regions == "hg19":
                self._blacklist_tabix = tabix.open(
                    pkg_resources.resource_filename(
                        "selene_sdk", "sequences/data/hg19_blacklist_ENCFF001TDO.bed.gz"
                    )
                )
            elif self.blacklist_regions == "hg38":
                self._blacklist_tabix = tabix.open(
                    pkg_resources.resource_filename(
                        "selene_sdk", "sequences/data/hg38.blacklist.bed.gz"
                    )
                )
            elif self.blacklist_regions is not None:  # user-specified file
                self._blacklist_tabix = tabix.open(self.blacklist_regions)

            self.lens = np.array([self.len_chrs[c] for c in self.chrs])
            self.inds = {
                c: ind for c, ind in zip(self.chrs, np.concatenate([[0], np.cumsum(self.lens)]))
            }
            if self.memmapfile is not None and os.path.isfile(self.memmapfile):
                # load memmap file
                self.sequence_data = np.memmap(self.memmapfile, dtype="float32", mode="r")
                self.sequence_data = np.reshape(
                    self.sequence_data, (4, int(self.sequence_data.shape[0] / 4))
                )
            else:
                # convert all sequences into encoding
                self.sequence_data = np.zeros((4, self.lens.sum()), dtype=np.float32)
                print('Iterating through chromosomes')
                for c in tqdm(self.chrs):
                    sequence = self.genome[c][:].seq
                    encoding = self.sequence_to_encoding(sequence)
                    self.sequence_data[
                    :, self.inds[c]: self.inds[c] + self.len_chrs[c]
                    ] = encoding.T
                if self.memmapfile is not None:
                    # create memmap file
                    mmap = np.memmap(
                        self.memmapfile, dtype="float32", mode="w+", shape=self.sequence_data.shape
                    )
                    mmap[:] = self.sequence_data
                    self.sequence_data = np.memmap(
                        self.memmapfile, dtype="float32", mode="r", shape=self.sequence_data.shape
                    )
            print("Finished Initializing Genome")
            self.initialized = True

    def init(func):
        """
        装饰器：在真正调用方法前确保底层资源已初始化。
        """
        # delay initlization to allow  multiprocessing
        @wraps(func)
        def dfunc(self, *args, **kwargs):
            """包装后的实际调用函数，先初始化资源，再执行原函数。"""
            self._unpicklable_init()
            return func(self, *args, **kwargs)

        return dfunc

    @init
    def get_encoding_from_coords(self, chrom, start, end, strand="+", pad=False):
        """
        按坐标读取 one-hot DNA 编码。

        输入:
            chrom:
                染色体名。
            start, end:
                0-based 左闭右开坐标，序列长度 `L=end-start`。
            strand:
                `'+'` 或 `'-'`。
            pad:
                若越界时是否补齐。

        输出:
            encoding:
                shape=(L, 4) 的 `numpy.ndarray[float32]`。
        """
        if pad:
            # padding with 0.25 if coordinates extend beyond chr boundary
            if end > self.len_chrs[chrom]:
                pad_right = end - self.len_chrs[chrom]
                qend = self.len_chrs[chrom]
            else:
                qend = end
                pad_right = 0

            if start < 0:
                pad_left = 0 - start
                qstart = 0
            else:
                pad_left = 0
                qstart = start

            encoding = np.hstack(
                [
                    np.ones((4, pad_left)) * 0.25,
                    self.sequence_data[:, self.inds[chrom] + qstart: self.inds[chrom] + qend],
                    np.ones((4, pad_right)) * 0.25,
                ]
            )
        else:
            assert end <= self.len_chrs[chrom] and start >= 0
            encoding = self.sequence_data[:, self.inds[chrom] + start: self.inds[chrom] + end]

        if strand == "-":
            encoding = encoding[::-1, ::-1]
        assert encoding.shape[1] == end - start
        return encoding.T

    @init
    def get_str_seq(self, chrom, start, end, strand='+'):
        """
        读取指定区间的 DNA 字符串。

        输出:
            长度为 `end-start` 的字符串。
        """
        seq = str(self.genome[chrom][start:end])
        if strand == '-':
            seq = string_reverse_complement(seq)
        return seq

    @init
    def get_encoding_from_coords_check_unk(self, chrom, start, end, strand="+", pad=False):
        """
        读取 one-hot 编码，并同时判断是否包含未知碱基。

        输入:
            chrom, start, end:
                查询区间，长度 `L=end-start`。
            strand:
                `'+'` 或 `'-'`。
            pad:
                是否在越界时补齐。

        输出:
            encoding:
                shape=(L, 4) 的编码数组。
            has_unk:
                bool，表示是否包含未知碱基。
        """
        encoding = self.get_encoding_from_coords(chrom, start, end, strand=strand, pad=strand)
        return encoding, np.any(encoding[0, :] == 0.25)


def _adaptive_coarsegrain(ar, countar, max_levels=12):
    """
    对 `cooltools.adaptive_coarsegrain` 的包装，支持非方阵输入。

    输入:
        ar, countar:
            shape 相同的数组，常见为 `(M, N)`。

    输出:
        与 `ar` 同 shape 的 coarse-grained 数组。
    """
    assert np.all(ar.shape == countar.shape)
    if ar.shape[0] < 9 and ar.shape[1] < 9:
        ar_padded = np.empty((9, 9))
        ar_padded.fill(np.nan)
        ar_padded[: ar.shape[0], : ar.shape[1]] = ar

        countar_padded = np.empty((9, 9))
        countar_padded.fill(np.nan)
        countar_padded[: countar.shape[0], : countar.shape[1]] = countar
        return adaptive_coarsegrain(ar_padded, countar_padded, max_levels=max_levels)[
               : ar.shape[0], : ar.shape[1]
               ]

    if ar.shape[0] == ar.shape[1]:
        return adaptive_coarsegrain(ar, countar, max_levels=max_levels)
    elif ar.shape[0] > ar.shape[1]:
        padding = np.empty((ar.shape[0], ar.shape[0] - ar.shape[1]))
        padding.fill(np.nan)
        return adaptive_coarsegrain(
            np.hstack([ar, padding]), np.hstack([countar, padding]), max_levels=max_levels
        )[:, : ar.shape[1]]
    elif ar.shape[0] < ar.shape[1]:
        padding = np.empty((ar.shape[1] - ar.shape[0], ar.shape[1]))
        padding.fill(np.nan)
        return adaptive_coarsegrain(
            np.vstack([ar, padding]), np.vstack([countar, padding]), max_levels=max_levels
        )[: ar.shape[0], :]


class Genomic2DFeatures(Target):
    """
    cooler 格式 2D 组学特征读取器。

    常见场景是读取 Hi-C / Micro-C 这样的二维接触矩阵。
    """

    def __init__(self, input_paths, features, shape, normmat=None, cg=False, shrinkage=False):
        """
        初始化 2D 特征读取器。

        输入:
            input_paths:
                cooler/mcool 文件路径或路径列表。
            features:
                特征名列表。
            shape:
                目标输出形状，常见为 `(M, M)` 或 `(C, M, M)`。
            cg:
                是否做 adaptive coarse-graining。
        """
        if isinstance(input_paths, str) and isinstance(features, str):
            input_paths = [input_paths]
            features = [features]

        self.input_paths = input_paths
        self._initialized = False

        self.n_features = len(features)
        self.feature_index_dict = dict([(feat, index) for index, feat in enumerate(features)])
        self.shape = shape
        self.cg = cg
        self.shrinkage = shrinkage
        self.normmat = normmat

    def get_feature_data(self, chrom, start, end, chrom2=None, start2=None, end2=None):
        """
        读取一个二维基因组区域对应的特征矩阵。

        输入:
            chrom, start, end:
                第一个区间。
            chrom2, start2, end2:
                可选第二个区间；若省略则默认取同一区间。

        输出:
            out:
                若只有一个特征，shape 常见为 `(M, N)`；
                若有多个特征，shape 常见为 `(C, M, N)`。
        """
        if not self._initialized:
            self.data = [cooler.Cooler(path) for path in self.input_paths]
            self._initialized = True
        self.chrom = chrom
        self.start = start
        self.end = end
        if chrom2 is not None and start2 is not None and end2 is not None:
            query = ((chrom, start, end), (chrom2, start2, end2))
        else:
            query = ((chrom, start, end),)
        if self.cg:
            out = []
            for c in self.data:
                rawmat = c.matrix(balance=False).fetch(*query)
                balmat = c.matrix(balance=True).fetch(*query)
                cgmat = _adaptive_coarsegrain(
                    balmat, rawmat
                ).astype(np.float32)

                if self.shrinkage:
                    if len(query) == 2:
                        w1 = np.array(c.bins().fetch(query[0])['weight'].values)
                        w2 = np.array(c.bins().fetch(query[1])['weight'].values)
                    else:
                        w1 = w2 = np.array(c.bins().fetch(query[0])['weight'].values)
                    shmat = (rawmat * rawmat + cgmat / w1[:, np.newaxis] / w2[np.newaxis, :] * float(self.shrinkage)) / \
                            (rawmat + float(self.shrinkage)) * \
                            w1[:, np.newaxis] * w2[np.newaxis, :]

                    out.append(shmat)
                else:
                    out.append(cgmat)
        else:
            if self.shrinkage:
                assert self.normmat is not None
                out = []
                for c in self.data:
                    rawmat = c.matrix(balance=False).fetch(*query)
                    balmat = c.matrix(balance=True).fetch(*query).astype(np.float32)
                    if len(query) == 2:
                        w1 = np.array(c.bins().fetch(query[0])['weight'].values)
                        w2 = np.array(c.bins().fetch(query[1])['weight'].values)
                    else:
                        w1 = w2 = np.array(c.bins().fetch(query[0])['weight'].values)
                    shmat = (rawmat * rawmat + self.normmat / w1[:, np.newaxis] / w2[np.newaxis, :] * float(
                        self.shrinkage)) / \
                            (rawmat + float(self.shrinkage)) * \
                            w1[:, np.newaxis] * w2[np.newaxis, :]

                    out.append(shmat)
            else:
                out = [c.matrix(balance=True).fetch(*query).astype(np.float32) for c in self.data]
        if len(out) == 1:
            out = out[0]
        else:
            out = np.concatenate([o[None, :, :] for o in out], axis=0)
        return out


class MultibinGenomicFeatures(Target):
    """
    多 bin 的 1D 组学特征读取器。

    它把 BED 特征投影到固定 bin 上，输出每个 bin 是否命中特定 feature，
    或命中比例。
    """

    def __init__(self, input_path, features, bin_size, step_size, shape, mode="center"):
        """
        初始化 1D 特征读取器。

        输入:
            input_path:
                BED 文件路径。
            features:
                特征名列表，长度记为 F。
            bin_size, step_size:
                每个 bin 的大小与步长。
            shape:
                输出形状，常见为 `(F, K)`。
            mode:
                `'center'` / `'any'` / `'proportion'`。
        """
        self.input_path = input_path
        self.n_features = len(features)

        self.feature_index_dict = dict([(feat, index) for index, feat in enumerate(features)])

        self.index_feature_dict = dict(list(enumerate(features)))

        self.bin_size = bin_size
        self.step_size = step_size

        self.initialized = False
        self.shape = shape
        self.mode = mode

    def init(func):
        """装饰器：延迟加载 BED 数据到内存。"""
        # delay initlization to allow multiprocessing (not necessary here
        # but kept for consistency)
        @wraps(func)
        def dfunc(self, *args, **kwargs):
            """包装后的实际调用函数，确保 BED 数据已加载。"""
            if not self.initialized:
                self.data = pyranges.read_bed(self.input_path)
                self.initialized = True
            return func(self, *args, **kwargs)

        return dfunc

    @init
    def get_feature_data(self, chrom, start, end):
        """
        读取一个区间的多 bin 1D 特征。

        输入:
            chrom, start, end:
                查询区间。

        输出:
            targets:
                shape=(F, K) 的 `numpy.ndarray[float32]`。
                F 是特征数，K 是 bin 数。
        """

        n_bins = int((end - start - self.bin_size) / self.step_size) + 1
        targets = np.zeros((self.n_features, n_bins), dtype=np.float32)

        if self.mode == "center":
            b = pyranges.PyRanges(
                pd.DataFrame(
                    dict(
                        Chromosome=chrom,
                        Start=start
                              + np.linspace(0, n_bins * self.bin_size, n_bins + 1)[:-1]
                              + self.bin_size / 2,
                        End=start
                            + np.linspace(0, n_bins * self.bin_size, n_bins + 1)[:-1]
                            + self.bin_size / 2
                            + 1,
                        Index=np.arange(n_bins),
                    )
                )
            )
        else:
            b = pyranges.PyRanges(
                pd.DataFrame(
                    dict(
                        Chromosome=chrom,
                        Start=start + np.linspace(0, n_bins * self.bin_size, n_bins + 1)[:-1],
                        End=start
                            + np.linspace(0, n_bins * self.bin_size, n_bins + 1)[:-1]
                            + self.bin_size,
                        Index=np.arange(n_bins),
                    )
                )
            )

        rows = self.data.join(b)
        if len(rows) > 0:
            rows_featurename = np.array(rows.Name)
            rows_index = np.array(rows.Index)
            if self.mode == "proportion":
                rows_start = np.array(rows.Start)
                rows_end = np.array(rows.End)
                for i in range(len(rows)):
                    targets[self.feature_index_dict[rows_featurename[i]], rows_index[i]] += (
                                                                                                    rows_end[i] -
                                                                                                    rows_start[i]
                                                                                            ) / self.bin_size
            else:
                for i in range(len(rows)):
                    targets[self.feature_index_dict[rows_featurename[i]], rows_index[i]] = 1

        return targets.astype(np.float32)


class RandomPositionsSamplerHiC(OnlineSampler):
    """
    随机采样序列窗口并同步读取 2D/1D 组学标签的采样器。

    典型用途：
    - 训练 Orca / Selene 风格的多尺度序列模型；
    - 一次随机采样一个长度为 `sequence_length` 的序列窗口；
    - 同时取出对应的 2D 接触图标签、可选 1D 标签，以及可选背景矩阵。

    这个采样器支持：
    - train / validate / test 染色体切分；
    - 跨染色体拼接片段；
    - 随机链方向；
    - 随机位置偏移；
    - 背景矩阵返回；
    - 坐标模式与真实数据模式两种输出。
    """

    def __init__(
            self,
            reference_sequence,
            target,
            features,
            target_1d=None,
            background_cis_file=None,
            background_trans_file=None,
            seed=436,
            validation_holdout=["chr6", "chr7"],
            test_holdout=["chr8", "chr9"],
            sequence_length=1000000,
            max_seg_length=None,
            length_schedule=None,
            position_resolution=1,
            random_shift=0,
            random_strand=True,
            cross_chromosome=True,
            permute_segments=False,
            mode="train",
    ):
        """
        初始化随机采样器。

        输入:
            reference_sequence:
                `MemmapGenome` 或兼容 Genome 对象。
            target:
                `Genomic2DFeatures`，用于读取 2D 标签。
            target_1d:
                可选 `MultibinGenomicFeatures`，用于读取 1D 标签。
            sequence_length:
                输出序列总长度 L。
            mode:
                `'train'` / `'validate'` / `'test'`。

        含义:
            该采样器的目标是一次随机抽取一个或多个片段，
            并同时返回对应的 DNA、2D 标签、1D 标签和背景矩阵。
        """
        super(RandomPositionsSamplerHiC, self).__init__(
            reference_sequence,
            target,
            features,
            seed=seed,
            validation_holdout=validation_holdout,
            test_holdout=test_holdout,
            sequence_length=sequence_length,
            center_bin_to_predict=sequence_length,
            mode=mode,
        )

        self._sample_from_mode = {}
        self._randcache = {}
        for mode in self.modes:
            self._sample_from_mode[mode] = None
            self._randcache[mode] = {"cache_indices": None, "sample_next": 0}

        self.sample_from_intervals = []
        self.interval_lengths = []
        self.initialized = False
        self.position_resolution = position_resolution
        self.random_shift = random_shift
        self.random_strand = random_strand
        if background_cis_file is not None and background_trans_file is not None:
            self.background_cis = np.hstack(
                [np.exp(np.load(background_cis_file)), np.repeat(np.nan, 2000)]
            )
            self.background_trans = np.exp(np.load(background_trans_file))
            self.bg = True
        else:
            self.bg = False
        self.max_seg_length = max_seg_length
        self.length_schedule = length_schedule
        self.target_1d = target_1d
        self.cross_chromosome = cross_chromosome
        self.permute_segments = permute_segments
        if len(validation_holdout) == 0:
            self.modes = ["train"]

    def init(func):
        """装饰器：首次使用前初始化染色体分区和随机缓存。"""
        # delay initlization to allow  multiprocessing
        @wraps(func)
        def dfunc(self, *args, **kwargs):
            """包装后的实际调用函数，确保采样缓存已准备好。"""
            if not self.initialized:
                self._partition_genome_by_chromosome()
                for mode in self.modes:
                    self._update_randcache(mode=mode)
                self.initialized = True
            return func(self, *args, **kwargs)

        return dfunc

    def _partition_genome_by_chromosome(self):
        """
        按染色体把采样空间划分为 train / validate / test 三部分。

        输出:
            无直接返回值。
            会更新 `self._sample_from_mode` 与 `self.sample_from_intervals`。
        """
        for mode in self.modes:
            self._sample_from_mode[mode] = SampleIndices([], [])
        for index, (chrom, len_chrom) in enumerate(self.reference_sequence.get_chr_lens()):
            if chrom in self.validation_holdout:
                self._sample_from_mode["validate"].indices.append(index)
            elif self.test_holdout and chrom in self.test_holdout:
                self._sample_from_mode["test"].indices.append(index)
            else:
                self._sample_from_mode["train"].indices.append(index)

            self.sample_from_intervals.append((chrom, 0, len_chrom))
            self.interval_lengths.append(len_chrom)

        for mode in self.modes:
            sample_indices = self._sample_from_mode[mode].indices
            indices, weights = get_indices_and_probabilities(self.interval_lengths, sample_indices)
            self._sample_from_mode[mode] = self._sample_from_mode[mode]._replace(
                indices=indices, weights=weights
            )

    def _retrieve_multi(self, chroms, starts, ends, strands=None):
        """
        一次读取多个片段及其 2D/1D 标签。

        输入:
            chroms, starts, ends:
                长度为 S 的列表，表示 S 个序列片段。
            strands:
                可选链方向列表。

        输出:
            取决于配置，常见为：
            - `retrieved_seqs`:
              长度为 S 的列表，每个元素 shape=(L_i, 4)
            - `retrieved_targets`:
              S x S 的二维列表，每个元素 shape=(M_i, M_j) 或 `(C, M_i, M_j)`
            - `background_targets`:
              与 `retrieved_targets` 同结构，可选
            - `retrieved_1ds`:
              长度为 S 的列表，每个元素 shape=(F, K_i)，可选
        """
        retrieved_seqs = []
        if self.target_1d:
            retrieved_1ds = []
        for i, (chrom, start, end) in enumerate(zip(chroms, starts, ends)):
            if strands is not None:
                strand = strands[i]
            else:
                strand = "+"
            if self.random_shift > 0:
                r = np.random.randint(-self.random_shift, self.random_shift)
            else:
                r = 0

            retrieved_seq = self.reference_sequence.get_encoding_from_coords(
                chrom, start + r, end + r, strand, pad=True
            )
            retrieved_seqs.append(retrieved_seq)

            if self.target_1d:
                retrieved_1d = self.target_1d.get_feature_data(chrom, start, end)
                if strand == "-":
                    retrieved_1d = retrieved_1d[:, ::-1]
                retrieved_1ds.append(retrieved_1d)

        retrieved_targets = []
        if self.bg:
            background_targets = []
        for i, (chrom, start, end) in enumerate(zip(chroms, starts, ends)):
            if strands is not None:
                strand = strands[i]
            else:
                strand = "+"
            retrieved_targets_row = []
            if self.bg:
                background_targets_row = []
            for j, (chrom2, start2, end2) in enumerate(zip(chroms, starts, ends)):
                if strands is not None:
                    strand2 = strands[j]
                else:
                    strand2 = "+"
                retrieved_target = self.target.get_feature_data(
                    chrom, start, end, chrom2=chrom2, start2=start2, end2=end2
                )
                if self.bg:
                    if chrom2 != chrom:
                        background_target = np.full_like(retrieved_target, self.background_trans)
                    else:
                        binsize = (end - start) / retrieved_target.shape[-2]
                        acoor = np.linspace(start, end, retrieved_target.shape[-2] + 1)[:-1]
                        bcoor = np.linspace(start2, end2, retrieved_target.shape[-1] + 1)[:-1]
                        background_target = self.background_cis[
                            (np.abs(acoor[:, None] - bcoor[None, :]) / binsize).astype(int)
                        ]

                if strand == "-":
                    retrieved_target = np.flip(retrieved_target, -2)
                    if self.bg:
                        background_target = np.flip(background_target, -2)
                if strand2 == "-":
                    retrieved_target = np.flip(retrieved_target, -1)
                    if self.bg:
                        background_target = np.flip(background_target, -1)
                retrieved_targets_row.append(retrieved_target)
                if self.bg:
                    background_targets_row.append(background_target)
            retrieved_targets.append(retrieved_targets_row)
            if self.bg:
                background_targets.append(background_targets_row)

        if self.bg:
            if self.target_1d:
                return (retrieved_seqs, retrieved_targets, background_targets, retrieved_1ds)
            else:
                return (retrieved_seqs, retrieved_targets, background_targets)
        else:
            if self.target_1d:
                return (retrieved_seqs, retrieved_targets, retrieved_1ds)
            else:
                return (retrieved_seqs, retrieved_targets)

    def _update_randcache(self, mode=None):
        """
        预生成一批随机采样的染色体索引缓存。

        输出:
            无直接返回值。
        """
        if not mode:
            mode = self.mode
        self._randcache[mode]["cache_indices"] = np.random.choice(
            self._sample_from_mode[mode].indices,
            size=200000,
            replace=True,
            p=self._sample_from_mode[mode].weights,
        )
        self._randcache[mode]["sample_next"] = 0

    @init
    def sample(self, batch_size=1, mode=None, coordinate_only=False):
        """
        随机采样一个 mini-batch。

        输入:
            batch_size:
                int，batch 大小 B。
            mode:
                `'train'` / `'validate'` / `'test'`，默认为当前模式。
            coordinate_only:
                若为 True，只返回坐标而不读取真实数据。

        输出:
            若 `coordinate_only=True`：
                `allcoords`，长度为 B 的列表，每项是 `[chroms, starts, ends, strands]`。

            若正常取样：
                sequences:
                    shape=(B, L, 4)` 的数组。
                targets:
                    shape 常见为 `(B, M, M)` 或 `(B, C, M, M)`。
                normmats:
                    与 `targets` 同 shape，可选。
                target_1ds:
                    shape 常见为 `(B, F, K)` 或与 `self.target_1d.shape` 对应，可选。
        """
        mode = mode if mode else self.mode
        if not coordinate_only:
            sequences = np.zeros((batch_size, self.sequence_length, 4))
            targets = np.zeros((batch_size, *self.target.shape))
            if self.bg:
                normmats = np.zeros((batch_size, *self.target.shape))
            if self.target_1d:
                target_1ds = np.zeros((batch_size, *self.target_1d.shape))

        n_samples_drawn = 0
        allcoords = []
        while n_samples_drawn < batch_size:
            current_length = 0
            chroms = []
            starts = []
            ends = []
            strands = []
            while current_length < self.sequence_length:
                if len(chroms) == 0 or self.cross_chromosome:
                    sample_index = self._randcache[mode]["sample_next"]
                    if sample_index == len(self._randcache[mode]["cache_indices"]):
                        self._update_randcache()
                        sample_index = 0

                    rand_interval_index = self._randcache[mode]["cache_indices"][sample_index]
                    self._randcache[mode]["sample_next"] += 1

                    chrom, cstart, cend = self.sample_from_intervals[rand_interval_index]

                next_length = self.sequence_length - current_length
                if self.length_schedule is not None and self.cross_chromosome:
                    if np.random.rand() < self.length_schedule[0]:
                        next_length = np.fmin(
                            next_length,
                            np.random.randint(
                                self.length_schedule[1][0], self.length_schedule[1][1]
                            ),
                        )

                if self.max_seg_length is not None and self.cross_chromosome:
                    next_length = np.fmin(next_length, self.max_seg_length)

                start_position = np.random.randint(cstart, np.fmax(cstart + 1, cend - next_length))
                start_position -= start_position % self.position_resolution

                if start_position + next_length > cend:
                    if (
                            self.cross_chromosome
                            or (self.length_schedule is not None)
                            or (self.max_seg_length is not None)
                    ):
                        end_position = cend
                    else:
                        continue
                else:
                    end_position = start_position + next_length

                end_position -= end_position % self.position_resolution
                if end_position == start_position:
                    continue
                if not self.reference_sequence.coords_in_bounds(
                        chrom, start_position, end_position
                ):
                    continue

                current_length += end_position - start_position
                chroms.append(chrom)
                starts.append(start_position)
                ends.append(end_position)
                if self.random_strand:
                    strand = self.STRAND_SIDES[np.random.randint(0, 2)]
                else:
                    strand = "+"
                strands.append(strand)

            if self.permute_segments:
                perm = np.random.permutation(np.arange(len(chroms)))
                chroms = [chroms[i] for i in perm]
                starts = [starts[i] for i in perm]
                ends = [ends[i] for i in perm]
                strands = [strands[i] for i in perm]

            allcoords.append([chroms, starts, ends, strands])
            n_samples_drawn += 1

        for i, (chroms, starts, ends, strands) in enumerate(allcoords):
            if not coordinate_only:
                retrieve_output = self._retrieve_multi(chroms, starts, ends, strands)
                if self.bg:
                    if self.target_1d:
                        seq, seq_targets, seq_background, seq_target_1ds = retrieve_output
                    else:
                        seq, seq_targets, seq_background = retrieve_output
                else:
                    if self.target_1d:
                        seq, seq_targets, seq_target_1ds = retrieve_output
                    else:
                        seq, seq_targets = retrieve_output

                if not isinstance(seq, list):
                    sequences[i, :, :] = seq
                    targets[i, :] = seq_targets
                    if self.bg:
                        normmats[i, :] = seq_background
                    if self.target_1d:
                        target_1ds[i, :] = seq_target_1ds
                else:
                    offset = 0
                    for s in seq:
                        sequences[i, offset: offset + s.shape[0], :] = s
                        offset = offset + s.shape[0]

                    if self.target_1d:
                        offset = 0
                        for t in seq_target_1ds:
                            target_1ds[i, :, offset: offset + t.shape[1]] = t
                            offset = offset + t.shape[1]

                    offsetx = 0
                    for row in seq_targets:
                        offsety = 0
                        for t in row:
                            if targets.ndim == 3:
                                targets[
                                i,
                                offsetx: offsetx + t.shape[0],
                                offsety: offsety + t.shape[1],
                                ] = t
                            else:
                                targets[
                                i,
                                :,
                                offsetx: offsetx + t.shape[-2],
                                offsety: offsety + t.shape[-1],
                                ] = t
                            offsety = offsety + t.shape[-1]
                        offsetx = offsetx + t.shape[-2]
                    assert offsetx == targets.shape[-2]
                    assert offsety == targets.shape[-1]

                    if self.bg:
                        offsetx = 0
                        for row in seq_background:
                            offsety = 0
                            for t in row:
                                if normmats.ndim == 3:
                                    normmats[
                                    i,
                                    offsetx: offsetx + t.shape[-2],
                                    offsety: offsety + t.shape[-1],
                                    ] = t
                                else:
                                    normmats[
                                    i,
                                    :,
                                    offsetx: offsetx + t.shape[-2],
                                    offsety: offsety + t.shape[-1],
                                    ] = t
                                offsety = offsety + t.shape[-1]
                            offsetx = offsetx + t.shape[-2]
                        assert offsetx == normmats.shape[-2]
                        assert offsety == normmats.shape[-1]

        if coordinate_only:
            return allcoords
        else:
            if self.bg:
                if self.target_1d:
                    return (sequences, targets, normmats, target_1ds)
                else:
                    return (sequences, targets, normmats)
            else:
                if self.target_1d:
                    return (sequences, targets, target_1ds)
                else:
                    return (sequences, targets)

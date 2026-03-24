"""
基因组任务的数据入口模块。

这个文件位于 `src/dataloaders` 的最上层，负责把不同任务封装成
可直接训练的 datamodule 风格对象。

主要包含三类入口：
1. `HG38`
   最基础的序列建模/预训练入口。
2. `CAGEPredictors` 与 `CAGEGraphPredict`
   1D/图结构的 CAGE 预测任务入口。
3. `PromoEnhanInter`
   promoter-enhancer 交互与基因表达任务入口。

如果你想知道“训练脚本到底从哪个类拿到 batch”，通常应该先看这个文件；
如果你想知道“单个样本具体是怎么构造的”，再继续下钻到 `datasets/`。
"""

import copy
from typing import Any, List, Union

import os
import numpy as np
import torch
from datasets import Dataset
from torch.utils.data.dataloader import DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.loader import NeighborLoader
import pandas as pd
from torch.utils.data import Subset

from caduceus.tokenization_caduceus import CaduceusTokenizer
import src.utils.train
from src.dataloaders.base import SequenceDataset, default_data_path
from src.dataloaders.datasets.char_tokenizer import CharacterTokenizer
from src.dataloaders.datasets.hg38_dataset import HG38Dataset
from src.dataloaders.datasets.dim2_datasets import Dim2Dataset, Dim2GraphDataset
from src.dataloaders.datasets.promo_enhan_inter import PromoterEnhancerDataset, ExperInteractDataset
from src.dataloaders.fault_tolerant_sampler import FaultTolerantDistributedSampler
from src.dataloaders.fault_tolerant_sampler import RandomFaultTolerantSampler

logger = src.utils.train.get_logger(__name__)


def cage_pred_collate_fn(batch):
    """
    把 `Dim2Dataset` 返回的图样本组装成一个 batch。

    输入:
        batch:
            长度为 B 的列表。
            每个元素都是 `(graph_data, signals, token_dna)`：
            - `graph_data`: 一个 `torch_geometric.data.Data` 对象，表示单个局部图；
            - `signals`: shape=(L_pool, 2) 的 Tensor，
              通常是 `[tss, target_CAGE]` 两个分辨率级信号；
            - `token_dna`: shape 常见为 `(L_seq,)` 或 `(L_seq, 4)`，
              分别对应字符 token 或 one-hot DNA。

    输出:
        batch_graph:
            `torch_geometric.data.Batch`，把 B 个图合并后的图 batch。
        signals:
            shape=(B, L_pool, 2)。
        token_dna:
            shape=(B, L_seq)` 或 `(B, L_seq, 4)`。
    """
    graph_data, signals, token_dna = zip(*batch)
    batch_graph = Batch.from_data_list(graph_data)
    signals = torch.stack(signals, dim=0)
    token_dna = torch.stack(token_dna, dim=0)

    return batch_graph, signals, token_dna


def dataset_worker_init_fn(worker_id):
    """
    DataLoader worker 初始化函数。

    输入:
        worker_id:
            int，当前 worker 的编号。

    输出:
        无返回值。

    含义:
        某些数据集持有 HDF5 / FASTA / BigWig 句柄，不能直接跨进程复用。
        这里会在每个 worker 中重新调用 `init_worker()` 以初始化这些资源。
    """
    worker_info = torch.utils.data.get_worker_info()
    dataset = worker_info.dataset
    if isinstance(dataset, torch.utils.data.Subset):
        dataset.dataset.init_worker()
    elif isinstance(dataset, torch.utils.data.Dataset):
        dataset.init_worker()
    else:
        raise ValueError()


class HG38(SequenceDataset):
    """
    基础基因组序列任务的数据入口。

    这个类主要服务于：
    - 基于参考基因组切片的序列建模；
    - 自回归或 MLM 风格预训练；
    - 其它仅依赖 `HG38Dataset` 的基础任务。

    底层单样本通常来自 `HG38Dataset.__getitem__`：
    - `data.shape=(L,)`
    - `target.shape=(L,)`
    这里的 `L` 通常等于 `max_length-1` 或与 `add_eos` 相关的等效长度。

    组 batch 后常见形状：
    - `x.shape=(B, L)`
    - `y.shape=(B, L)`
    """
    _name_ = "hg38"  # this name is how the dataset config finds the right dataloader

    def __init__(self, bed_file, fasta_file, tokenizer_name=None, dataset_config_name=None, max_length=1024, d_output=2,
                 rc_aug=False,
                 max_length_val=None, max_length_test=None, val_ratio=0.0005, val_split_seed=2357,
                 add_eos=True, detokenize=False, val_only=False, batch_size=32, batch_size_eval=None, shuffle=False,
                 num_workers=1,
                 fault_tolerant=False, ddp=False,
                 fast_forward_epochs=None, fast_forward_batches=None,
                 mlm=False, mlm_probability=0.15,
                 *args, **kwargs):
        """
        初始化基础 HG38 数据入口。

        输入:
            bed_file:
                BED 文件路径，定义了可采样的基因组区间。
            fasta_file:
                FASTA 文件路径，用于按区间读取 DNA 序列。
            tokenizer_name:
                当前实现主要支持 `"char"`。
            max_length:
                单条序列长度 L。
            batch_size, batch_size_eval:
                训练/验证测试 batch 大小 B。
            rc_aug:
                是否启用反向互补增强。
            mlm, mlm_probability:
                是否构造 MLM 样本，以及掩码概率。

        输出:
            无返回值；后续 `setup()` 会创建底层 `HG38Dataset`。
        """
        self.dataset_config_name = dataset_config_name
        self.tokenizer_name = tokenizer_name
        self.d_output = d_output
        self.rc_aug = rc_aug  # reverse compliment augmentation
        self.max_length = max_length
        self.max_length_val = max_length_val if max_length_val is not None else max_length
        self.max_length_test = max_length_test if max_length_test is not None else max_length
        self.val_ratio = val_ratio
        self.val_split_seed = val_split_seed
        self.val_only = val_only
        self.add_eos = add_eos
        self.detokenize = detokenize
        self.batch_size = batch_size
        self.batch_size_eval = batch_size_eval if batch_size_eval is not None else self.batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.collate_fn = None
        self.bed_file = bed_file
        self.fasta_file = fasta_file
        self.dataset_worker_init = None

        # handle if file paths are None (default paths)
        if self.bed_file is None:
            self.bed_file = default_data_path / self._name_ / "human-sequences.bed"
        if self.fasta_file is None:
            self.fasta_file = default_data_path / self._name_ / "hg38.ml.fa"

        if fault_tolerant:
            assert self.shuffle
        self.fault_tolerant = fault_tolerant
        if ddp:
            assert fault_tolerant
        self.ddp = ddp
        self.fast_forward_epochs = fast_forward_epochs
        self.fast_forward_batches = fast_forward_batches
        if self.fast_forward_epochs is not None or self.fast_forward_batches is not None:
            assert ddp and fault_tolerant

        self.mlm = mlm
        self.mlm_probability = mlm_probability

        # To be instantiated in `setup`
        self.tokenizer = None
        self.vocab_size = 0

    def setup(self, stage=None):
        """
        初始化 tokenizer 并创建 train/val/test 数据集。

        输出:
            无直接返回值。

        含义:
            执行结束后会设置:
            - `self.tokenizer`
            - `self.vocab_size`
            - `self.dataset_train / val / test`
        """
        # TODO instantiate with registry

        if self.tokenizer_name == "char":
            logger.info("**Using Char-level tokenizer**")
            # self.tokenizer = CharacterTokenizer(
            #     characters=["A", "C", "G", "T", "N"],
            #     model_max_length=self.max_length,
            #     add_special_tokens=False,
            # )
            self.tokenizer = CaduceusTokenizer(
                model_max_length=self.max_length,
                add_special_tokens=False
            )
        else:
            raise NotImplementedError(f"Tokenizer {self.tokenizer_name} not implemented.")

        self.vocab_size = len(self.tokenizer)

        self.init_datasets()  # creates the datasets.  You can also just create this inside the setup() here.

    def init_datasets(self):
        """
        构造 `HG38Dataset` 的训练、验证、测试三个切分。

        输出:
            无直接返回值。

        含义:
            这一步会真正把 BED+FASTA 包装成可索引的数据集对象。
        """

        # delete old datasets to free memory
        if hasattr(self, "dataset_train"):
            self.dataset_train.fasta.seqs.close()
            del self.dataset_train.fasta.seqs

        # delete old datasets to free memory
        if hasattr(self, "dataset_test"):
            self.dataset_test.fasta.seqs.close()
            del self.dataset_test.fasta.seqs

        # Create all splits: torch datasets
        self.dataset_train, self.dataset_val, self.dataset_test = [
            HG38Dataset(split=split,
                        bed_file=self.bed_file,
                        fasta_file=self.fasta_file,
                        max_length=max_len,
                        tokenizer=self.tokenizer,  # pass the tokenize wrapper
                        tokenizer_name=self.tokenizer_name,
                        add_eos=self.add_eos,
                        return_seq_indices=False,
                        rc_aug=self.rc_aug,
                        return_augs=False,
                        mlm=self.mlm,
                        mlm_probability=self.mlm_probability, )
            for split, max_len in
            zip(["train", "valid", "test"], [self.max_length, self.max_length_val, self.max_length_test])
        ]

        return

    def train_dataloader(self, **kwargs: Any) -> DataLoader:
        """
        返回训练 dataloader。

        输出:
            `torch.utils.data.DataLoader`。
            batch 常见为 `(x, y)`：
            - `x.shape=(B, L)`
            - `y.shape=(B, L)`
        """
        if self.shuffle and self.fault_tolerant:
            shuffle = False
            # TD [2022-12-26]: We need the distributed_sampler_kwargs in case of model parallel:
            # In that case the number of replicas and the data parallel rank are more complicated.
            distributed_sampler_kwargs = self.trainer.distributed_sampler_kwargs
            sampler = (FaultTolerantDistributedSampler(
                self.dataset_train,
                **distributed_sampler_kwargs
            ) if self.ddp else RandomFaultTolerantSampler(self.dataset_train))
            # TD [2022-08-06]: Only the DDP sampler supports fast-forwarding for now
            # We assume that it's being resumed with the same number of GPUs
            if self.ddp and self.fast_forward_epochs is not None and self.fast_forward_batches is not None:
                sampler.load_state_dict({
                    "epoch": self.fast_forward_epochs,
                    "counter": self.fast_forward_batches * self.batch_size
                })
        else:
            shuffle = self.shuffle
            sampler = None
        loader = self._data_loader(self.dataset_train, batch_size=self.batch_size,
                                   shuffle=shuffle, sampler=sampler, collate_fn=self.collate_fn,
                                   worker_init_fn=self.dataset_worker_init,
                                   **kwargs)
        return loader

    def val_dataloader(self, **kwargs: Any) -> Union[DataLoader, List[DataLoader]]:
        """
        返回验证 dataloader。

        输出:
            `DataLoader` 或其列表，batch 结构与训练阶段一致。
        """
        kwargs["drop_last"] = False
        return self._data_loader(self.dataset_val, batch_size=self.batch_size_eval,
                                 collate_fn=self.collate_fn,
                                 worker_init_fn=self.dataset_worker_init,
                                 **kwargs)

    def test_dataloader(self, **kwargs: Any) -> Union[DataLoader, List[DataLoader]]:
        """
        返回测试 dataloader。

        输出:
            `DataLoader` 或其列表，batch 结构与训练阶段一致。
        """
        kwargs["drop_last"] = False
        # TODO: Should have separate train and eval loaders
        return self._data_loader(self.dataset_test, batch_size=self.batch_size_eval,
                                 collate_fn=self.collate_fn,
                                 worker_init_fn=self.dataset_worker_init,
                                 **kwargs)

    @staticmethod
    def _data_loader(dataset: Dataset, batch_size: int, shuffle: bool = False, sampler=None, collate_fn=None, worker_init_fn=None, **kwargs) -> DataLoader:
        """
        底层 DataLoader 构造器。

        输入:
            dataset:
                任意可迭代数据集对象。
            batch_size:
                int，batch 大小 B。
            shuffle, sampler, collate_fn, worker_init_fn:
                标准 DataLoader 参数。

        输出:
            `DataLoader`。
        """
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            collate_fn=collate_fn,
            worker_init_fn=worker_init_fn,
            **kwargs,
        )

    def load_state_dict(self, checkpoint):
        """
        从训练 checkpoint 中恢复 dataloader 的快进状态。

        输入:
            checkpoint:
                训练框架保存的字典。

        输出:
            无直接返回值。

        含义:
            仅在 fault-tolerant 训练中使用，用来恢复 epoch 和 batch 进度。
        """
        if self.fault_tolerant:
            self.fast_forward_epochs = checkpoint["loops"]["fit_loop"]["epoch_progress"]["current"]["completed"]
            # TD [2022-08-07] ["epoch_loop.batch_progress"]["total"]["completed"] is 1 iteration
            # behind, so we're using the optimizer"s progress. This is set correctly in seq.py.
            self.fast_forward_batches = checkpoint["loops"]["fit_loop"]["epoch_loop.batch_progress"]["current"][
                "completed"]
        # At this point the train loader hasn't been constructed yet


class CAGEPredictors(HG38):
    """
    CAGE 预测任务的数据入口。

    底层样本来自 `Dim2Dataset`，单样本返回：
    - `graph_data`: 图结构对象
    - `signals.shape=(L_pool, 2)`
    - `token_dna.shape=(L_seq,)` 或 `(L_seq, 4)`

    经过 `cage_pred_collate_fn` 后，一个 batch 常见为：
    - `batch_graph`: `Batch`
    - `signals.shape=(B, L_pool, 2)`
    - `token_dna.shape=(B, L_seq)` 或 `(B, L_seq, 4)`
    """
    _name_ = "cage_pred"

    def __init__(self, exper_name_cage, exper_name_dnase, exper_name_h3k27ac, exper_name_h3k4me3,
                 cell_type, organism='human', genome='hg19', assay_type='HiC', qval=0.1,
                 resolution=5000, consider_seq_len=600_0000, pred_seq_len=200_0000,
                 valid_chr='1,11', test_chr='2,12', disable_graph=False,
                 tokenizer_name=None,
                 batch_size=32, batch_size_eval=None, shuffle=False, num_workers=1,
                 fault_tolerant=False, ddp=False,
                 fast_forward_epochs=None, fast_forward_batches=None,
                 *args, **kwargs):
        """
        初始化 CAGE 预测任务配置。

        输入:
            exper_name_*:
                不同组学实验文件的名称标识。
            cell_type:
                细胞类型，如 K562 / GM12878。
            resolution:
                图节点或信号分辨率。
            consider_seq_len:
                输入 DNA 总长度 `L_seq`。
            pred_seq_len:
                监督目标对应的中心预测窗口长度。
            tokenizer_name:
                `'char'` 或 `'one_hot'`。

        输出:
            无返回值；`setup()` / `init_datasets()` 后会创建底层 `Dim2Dataset`。
        """
        self.exper_name_cage = exper_name_cage
        self.exper_name_dnase = exper_name_dnase
        self.exper_name_h3k27ac = exper_name_h3k27ac
        self.exper_name_h3k4me3 = exper_name_h3k4me3
        self.cell_type = cell_type
        self.organism = organism
        self.genome = genome
        self.assay_type = assay_type
        self.qval = qval
        self.resolution = resolution
        self.consider_seq_len = consider_seq_len
        self.pred_seq_len = pred_seq_len
        self.valid_chr = valid_chr
        self.test_chr = test_chr
        self.disable_graph = disable_graph

        self.collate_fn = cage_pred_collate_fn
        self.tokenizer_name = tokenizer_name
        self.batch_size = batch_size
        self.batch_size_eval = batch_size_eval if batch_size_eval is not None else self.batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        if fault_tolerant:
            assert self.shuffle
        self.fault_tolerant = fault_tolerant
        if ddp:
            assert fault_tolerant
        self.ddp = ddp
        self.fast_forward_epochs = fast_forward_epochs
        self.fast_forward_batches = fast_forward_batches
        if self.fast_forward_epochs is not None or self.fast_forward_batches is not None:
            assert ddp and fault_tolerant
        # To be instantiated in `setup`
        self.tokenizer = None
        self.vocab_size = 0

    def setup(self, stage=None):
        """
        初始化 DNA tokenizer 并创建底层 `Dim2Dataset`。

        输出:
            无直接返回值。
        """
        if self.tokenizer_name == 'char':
            logger.info("**Using Char-level tokenizer**")
            self.tokenizer = CharacterTokenizer(
                characters=["A", "C", "G", "T", "N"],
                model_max_length=self.resolution,
                add_special_tokens=False,
            )
            self.vocab_size = len(self.tokenizer.get_vocab())
        elif self.tokenizer_name == 'one_hot':
            logger.info("**Using One-Hot embeddings**")
            self.tokenizer = None
            self.vocab_size = 0
        else:
            raise NotImplementedError(f"Tokenizer {self.tokenizer_name} not implemented.")

        self.init_datasets()  # creates the datasets.  You can also just create this inside the setup() here.

    def init_datasets(self):
        """
        构造 train/valid/test 三个 `Dim2Dataset`。

        输出:
            无直接返回值。
        """
        # delete old datasets to free memory
        if hasattr(self, "dataset_train"):
            if self.tokenizer_name == 'one_hot':
                del self.dataset_train.chr_embed_dict
            elif self.tokenizer_name == 'char':
                self.dataset_train.fasta.close()
                del self.dataset_train.fasta

        if hasattr(self, "dataset_val"):
            if self.tokenizer_name == 'one_hot':
                del self.dataset_val.chr_embed_dict
            elif self.tokenizer_name == 'char':
                self.dataset_val.fasta.close()
                del self.dataset_val.fasta

        if hasattr(self, "dataset_test"):
            if self.tokenizer_name == 'one_hot':
                del self.dataset_test.chr_embed_dict
            elif self.tokenizer_name == 'char':
                self.dataset_test.fasta.close()
                del self.dataset_test.fasta

        # TODO: set exper_str
        self.dataset_train, self.dataset_val, self.dataset_test = [
            Dim2Dataset(
                tokenizer=self.tokenizer,
                tokenizer_name=self.tokenizer_name,
                cell_type=self.cell_type,
                exper_str=self.exper_name,
                genome=self.genome,
                organism=self.organism,
                consider_region=self.consider_seq_len,
                pred_region=self.pred_seq_len,
                resolution=self.resolution,
                assay_type=self.assay_type,
                qval=self.qval,
                valid_chr=self.valid_chr,
                test_chr=self.test_chr,
                data_split=split,
                disable_graph=self.disable_graph,
            )
            for split in ["train", "valid", "test"]
        ]


class CAGEGraphPredict(CAGEPredictors):
    """
    图版 CAGE 预测入口。

    与 `CAGEPredictors` 的区别：
    - 它先把全染色体图合并成一个大图；
    - 再通过 `NeighborLoader` 按节点采样子图 batch。

    典型 batch 是一个 `torch_geometric.data.Data` 子图对象，
    其中节点特征 `x`、边 `edge_index/edge_attr`、标签 `y`
    都已经在图内部。
    """
    _name_ = "cage_pred_graph"

    def __init__(self, exper_name_cage, exper_name_dnase, exper_name_h3k27ac, exper_name_h3k4me3,
                 cell_type, organism='human', genome='hg19', assay_type='HiC', qval=0.1,
                 resolution=5000, consider_seq_len=600_0000, pred_seq_len=200_0000,
                 valid_chr='1,11', test_chr='2,12',
                 disable_graph=False, disable_hic=False, disable_adj=False, keep_close=None,
                 node_sample="3,4,5", tokenizer_name=None,
                 batch_size=32, batch_size_eval=None, shuffle=False, num_workers=1,
                 fault_tolerant=False, ddp=False,
                 fast_forward_epochs=None, fast_forward_batches=None,
                 *args, **kwargs):
        """
        初始化图版 CAGE 预测任务。

        输入:
            node_sample:
                形如 `"3,4,5"` 的字符串。
                会被解析成每一层邻居采样数量列表。
            disable_hic / disable_adj / disable_graph:
                控制是否使用 Hi-C 边、相邻边或整个图结构。
        """
        self.exper_name_cage = exper_name_cage
        self.exper_name_dnase = exper_name_dnase
        self.exper_name_h3k27ac = exper_name_h3k27ac
        self.exper_name_h3k4me3 = exper_name_h3k4me3
        self.cell_type = cell_type
        self.organism = organism
        self.genome = genome
        self.assay_type = assay_type
        self.qval = qval
        self.resolution = resolution
        self.consider_seq_len = consider_seq_len
        self.pred_seq_len = pred_seq_len
        self.valid_chr = valid_chr
        self.test_chr = test_chr
        self.disable_graph = disable_graph
        self.disable_hic = disable_hic
        self.disable_adj = disable_adj
        self.keep_close = keep_close

        self.graph_neighbor = [int(neighbor) for neighbor in node_sample.split(',')]
        self.tokenizer_name = tokenizer_name
        self.batch_size = batch_size
        self.batch_size_eval = batch_size_eval if batch_size_eval is not None else self.batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        if fault_tolerant:
            assert self.shuffle
        self.fault_tolerant = fault_tolerant
        if ddp:
            assert fault_tolerant
        self.ddp = ddp
        self.fast_forward_epochs = fast_forward_epochs
        self.fast_forward_batches = fast_forward_batches
        if self.fast_forward_epochs is not None or self.fast_forward_batches is not None:
            assert ddp and fault_tolerant
        # To be instantiated in `setup`
        self.tokenizer = None
        self.vocab_size = 0

    def init_datasets(self):
        """
        构造整张染色体级图数据集 `Dim2GraphDataset`。

        输出:
            无直接返回值。
            结果会保存到 `self.graph_datasets.merge_graph`。
        """
        # delete old datasets to free memory
        if hasattr(self, "graph_datasets"):
            if self.tokenizer_name == 'one_hot':
                del self.graph_datasets.chr_embed_dict
            elif self.tokenizer_name == 'char':
                self.graph_datasets.fasta.close()
                del self.graph_datasets.fasta

        self.graph_datasets = Dim2GraphDataset(
            self.tokenizer,
            self.cell_type,
            exper_name_cage=self.exper_name_cage,
            exper_name_dnase=self.exper_name_dnase,
            exper_name_h3k27ac=self.exper_name_h3k27ac,
            exper_name_h3k4me3=self.exper_name_h3k4me3,
            genome=self.genome,
            organism=self.organism,
            resolution=self.resolution,
            assay_type=self.assay_type,
            qval=self.qval,
            valid_chr=self.valid_chr,
            test_chr=self.test_chr,
            tokenizer_name=self.tokenizer_name,
            disable_graph=self.disable_graph,
            disable_hic=self.disable_hic,
            disable_adj=self.disable_adj,
            keep_close=self.keep_close,
        )

        self.collate_fn = None

    def train_dataloader(self, **kwargs: Any) -> NeighborLoader:
        """
        返回训练阶段的 `NeighborLoader`。

        输出:
            `NeighborLoader`。
            每个 batch 是从整图里按 `train_mask` 采样出的一个子图。
        """
        loader = self._data_loader(self.graph_datasets.merge_graph, batch_size=self.batch_size,
                                   shuffle=self.shuffle, sampler=None, collate_fn=self.collate_fn,
                                   mask=self.graph_datasets.merge_graph.train_mask,
                                   graph_neighbors=self.graph_neighbor,
                                   **kwargs)
        return loader

    def val_dataloader(self, **kwargs: Any) -> Union[NeighborLoader, List[NeighborLoader]]:
        """
        返回验证阶段的 `NeighborLoader`。
        """
        kwargs["drop_last"] = False
        return self._data_loader(self.graph_datasets.merge_graph, batch_size=self.batch_size_eval,
                                 mask=self.graph_datasets.merge_graph.val_mask,
                                 graph_neighbors=self.graph_neighbor,
                                 collate_fn=self.collate_fn, **kwargs)

    def test_dataloader(self, **kwargs: Any) -> Union[NeighborLoader, List[NeighborLoader]]:
        """
        返回测试阶段的 `NeighborLoader`。
        """
        kwargs["drop_last"] = False
        # TODO: Should have separate train and eval loaders
        return self._data_loader(self.graph_datasets.merge_graph, batch_size=self.batch_size_eval,
                                 mask=self.graph_datasets.merge_graph.test_mask,
                                 graph_neighbors=self.graph_neighbor,
                                 collate_fn=self.collate_fn, **kwargs)

    @staticmethod
    def _data_loader(dataset: Data, batch_size: int, shuffle: bool = False, sampler=None,
                     collate_fn=None, mask=None, graph_neighbors=None, **kwargs) -> NeighborLoader:
        """
        构造图采样专用的 `NeighborLoader`。

        输入:
            dataset:
                一整张图，通常是 `merge_graph`。
            batch_size:
                每次采样的种子节点数量。
            mask:
                布尔向量，指定可作为输入节点的训练/验证/测试节点集合。
            graph_neighbors:
                邻居采样层数配置，例如 `[3, 4, 5]`。

        输出:
            `NeighborLoader`。
        """
        return NeighborLoader(
            dataset,
            num_neighbors=graph_neighbors,
            batch_size=batch_size,
            input_nodes=mask,
            collate_fn=collate_fn,
            shuffle=shuffle,
            **kwargs,
        )


class PromoEnhanInter(CAGEPredictors):
    """
    promoter-enhancer 交互/表达预测任务的数据入口。

    这个入口会根据 `dataset_name` 选择两种底层数据集：
    1. `EPInformer` 路线：`PromoterEnhancerDataset`
    2. `gene_express` 路线：`ExperInteractDataset`

    因而 batch 结构取决于底层数据集：

    - `PromoterEnhancerDataset` 常见单样本:
      `pe_code.shape=(N_enh+1, 2000, 4)`
      `rnaFeat.shape=(9,)`
      `pe_feat.shape=(N_enh+1, C_feat)`
      `expr.shape=(1,)`

    - `ExperInteractDataset` 常见单样本:
      `seq.shape=(L,)` 或 `(L, 4)`
      `bio_mask.shape=(L, 2)`
      `peak_mask.shape=(L,)`
      `rnaFeat.shape=(9,)`
      `signals.shape=(L, 3)`
      `mask_regions.shape=(L, 2)`
      `expr.shape=(1,)`
    """
    _name_ = "promo_enhan_inter"

    def __init__(
            self,
            data_folder,
            dataset_name,
            expr_type='CAGE',
            usePromoterSignal=True,
            signal_type='H3K27ac',
            cell_type='K562',
            distance_threshold=None,
            hic_threshold=None,
            n_enhancers=50,
            n_extraFeat=0,
            seq_range=0,
            k_fold=0,
            tokenizer_name=None,
            pretrained_model=False,
            pretrained_model_name=None,
            blacklist_ver=None,
            resolution=200_000,
            zero_dist=False, zero_activity=False, zero_hic=False,
            omit_enhancers=False, only_seqs=False,
            batch_size=32, batch_size_eval=None, shuffle=False, num_workers=0,
            fault_tolerant=False, ddp=False,
            fast_forward_epochs=None, fast_forward_batches=None,
            *args, **kwargs,
    ):
        """
        初始化 promoter-enhancer 任务配置。

        输入:
            data_folder:
                数据根目录。
            dataset_name:
                `'EPInformer'` 或 `'gene_express'`。
            expr_type:
                标签类型，常见为 `'CAGE'` 或 `'RNA'`。
            n_enhancers:
                最多保留的 enhancer 数量。
            seq_range:
                `gene_express` 路线下返回序列窗口长度 L。
            tokenizer_name:
                `gene_express` 路线常见为 `'one_hot'` 或 `'char'`。
        """
        self.data_folder = data_folder
        self.dataset_name = dataset_name
        self.expr_type = expr_type
        self.usePromoterSignal = usePromoterSignal
        self.signal_type = signal_type
        self.cell_type = cell_type
        self.distance_threshold = distance_threshold
        self.hic_threshold = hic_threshold
        self.n_enhancers = n_enhancers
        self.n_extraFeat = n_extraFeat
        self.seq_range = seq_range
        self.k_fold = k_fold
        self.tokenizer_name = tokenizer_name
        self.pretrained_model = pretrained_model
        self.pretrained_model_name = pretrained_model_name
        self.blacklist_ver = blacklist_ver
        self.resolution = resolution

        self.zero_dist = zero_dist
        self.zero_activity = zero_activity
        self.zero_hic = zero_hic
        self.omit_enhancers = omit_enhancers
        self.only_seqs = only_seqs

        self.batch_size = batch_size
        self.batch_size_eval = batch_size_eval if batch_size_eval is not None else self.batch_size
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.dataset_worker_init = dataset_worker_init_fn
        if fault_tolerant:
            assert self.shuffle
        self.fault_tolerant = fault_tolerant
        if ddp:
            assert fault_tolerant
        self.ddp = ddp
        self.fast_forward_epochs = fast_forward_epochs
        self.fast_forward_batches = fast_forward_batches
        if self.fast_forward_epochs is not None or self.fast_forward_batches is not None:
            assert ddp and fault_tolerant
        # To be instantiated in `setup`
        self.tokenizer = None
        self.vocab_size = 0

    def init_datasets(self):
        """
        根据 `dataset_name` 构造完整数据集，并按交叉验证划分 train/valid/test。

        输出:
            无直接返回值。
            会设置:
            - `self.dataset_train`
            - `self.dataset_val`
            - `self.dataset_test`
        """
        self.split_df = pd.read_csv(os.path.join(self.data_folder, 'promo_enhan_inter',
                                                 'leave_chrom_out_crossvalidation_split_18377genes.csv'))

        if hasattr(self, "all_ds"):
            self.all_ds.data_h5.close()
            del self.all_ds.data_h5
            self.all_ds.genome.close()
            del self.all_ds.genome

        if self.dataset_name == 'EPInformer':
            self.all_ds = PromoterEnhancerDataset(
                data_folder=self.data_folder,
                expr_type=self.expr_type,
                usePromoterSignal=self.usePromoterSignal,
                signal_type=self.signal_type,
                cell_type=self.cell_type,
                distance_threshold=self.distance_threshold,
                hic_threshold=self.hic_threshold,
                n_enhancers=self.n_enhancers,
                n_extraFeat=self.n_extraFeat,
                zero_dist=self.zero_dist,
                zero_activity=self.zero_activity,
                zero_hic=self.zero_hic,
                omit_enhancers=self.omit_enhancers,
                only_seqs=self.only_seqs,
            )
        elif self.dataset_name == 'gene_express':
            self.all_ds = ExperInteractDataset(
                data_folder=self.data_folder,
                split_df=self.split_df,
                expr_type=self.expr_type,
                cell_type=self.cell_type,
                distance_threshold=self.distance_threshold,
                hic_threshold=self.hic_threshold,
                n_enhancers=self.n_enhancers,
                seq_range=self.seq_range,
                zero_dist=self.zero_dist,
                zero_activity=self.zero_activity,
                zero_hic=self.zero_hic,
                omit_enhancers=self.omit_enhancers,
                only_seqs=self.only_seqs,
                tokenizer_name=self.tokenizer_name,
                pretrained_model=self.pretrained_model,
                pretrained_model_name=self.pretrained_model_name,
                blacklist_ver=self.blacklist_ver,
            )

        cur_fold = 'fold_' + str(self.k_fold)

        train_ensid = self.split_df[self.split_df[cur_fold] == 'train']['ENSID']
        valid_ensid = self.split_df[self.split_df[cur_fold] == 'valid']['ENSID']
        test_ensid = self.split_df[self.split_df[cur_fold] == 'test']['ENSID']

        ensid_list = [eid.decode() for eid in self.all_ds.data_h5['ensid'][:]]
        ensid_df = pd.DataFrame(ensid_list, columns=['ensid'])
        ensid_df['idx'] = np.arange(len(ensid_list))
        ensid_df = ensid_df.set_index('ensid')
        train_idx = ensid_df.loc[[ensid for ensid in train_ensid if ensid in ensid_df.index]]['idx'].to_numpy()
        valid_idx = ensid_df.loc[[ensid for ensid in valid_ensid if ensid in ensid_df.index]]['idx'].to_numpy()
        test_idx = ensid_df.loc[[ensid for ensid in test_ensid if ensid in ensid_df.index]]['idx'].to_numpy()

        self.dataset_train = Subset(self.all_ds, train_idx)
        self.dataset_val = Subset(self.all_ds, valid_idx)
        self.dataset_test = Subset(self.all_ds, test_idx)

        self.collate_fn = None

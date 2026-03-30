from __future__ import annotations

import argparse
import copy
import csv
import inspect
import json
import math
import os
import random
import shlex
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from contextlib import contextmanager
from functools import wraps
from numbers import Integral
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

PREFERRED_PYTHON = Path("/home/ytshi/.conda/envs/GeneExp/bin/python")


def _ensure_runtime_python() -> None:
    if not PREFERRED_PYTHON.exists():
        return
    if Path(sys.executable).resolve() == PREFERRED_PYTHON.resolve():
        return
    try:
        import hydra  # noqa: F401
    except ModuleNotFoundError:
        os.execv(str(PREFERRED_PYTHON), [str(PREFERRED_PYTHON), __file__, *sys.argv[1:]])


_ensure_runtime_python()

import fsspec
import hydra
import numpy as np
import pytorch_lightning as pl
import torch
import torch.distributions as dist
import torch.nn as nn
import torch.nn.functional as F
import wandb
from omegaconf import OmegaConf
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.utilities import rank_zero_only, rank_zero_warn
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error

ORG_DIR = Path(__file__).resolve().parent
SEQ2EXP_ROOT = ORG_DIR.parents[2]
if str(SEQ2EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(SEQ2EXP_ROOT))

from caduceus.configuration_caduceus import CaduceusConfig
from caduceus.modeling_caduceus import Caduceus, CaduceusPreTrainedModel

import src.tasks.metrics as task_metrics
import src.utils as utils
import src.utils.train
from autoresearch.runtime.utils import ensure_dir, now_stamp, outputs_root, slugify
from src.callbacks.validation import ValEveryNGlobalSteps
from src.dataloaders import SequenceDataset
from src.utils import registry
from src.utils.config import instantiate as cfg_instantiate, to_list as cfg_to_list
from src.utils.optim_groups import add_optimizer_hooks


ORG_NAME = "exp009"
CONFIG_DIR = SEQ2EXP_ROOT / "configs"
CONFIG_NAME = "config"

LOCAL_BASELINE_CASE_NAME = "baseline_bimamba_signal_dualcell_parallel_20k_bs8_1kstop_sched50k_fullvaltest_eval24"
CASE_NAME = "signalguided_tokenlearner_bimamba_dualcell_parallel_20k_bs8_1kstop_sched50k_fullvaltest_eval24"
MODEL_CONFIG_NAME = "gene_express_bi_mamba"
EXPERIMENT_NOTES = "exp009 本轮测试 SignalGuidedTokenLearnerBiMamba：保留 GeneExpBiMamba 的 Caduceus 主干，但不再对中心窗口做固定平均池化；改为用原始/平滑/边界信号与 promoter 中心偏置共同生成自适应 token proposal，再用轻量 token self-attention 做读出；一次实验会让 GM12878 与 K562 双细胞并行双卡运行；训练配置显式按 50000 step 长跑口径组织，scheduler 也保持 50k 口径；但比较时只取每个细胞系前 1000 step 的结果并在 1000 step 主动停止，val_check_interval=200；dual-cell gate 会优先使用本地 results.tsv 中的 BiMamba-with-signals 50k-sched 1k baseline，如尚未生成则暂时回退到 2026-03-28 导入的仓库原始 5k step 双细胞结果；results.tsv 主列写双细胞最差值，不做算术平均；只有两个细胞各自都优于各自 baseline 才算真正过线"

LONGRUN_REFERENCE_MAX_STEPS = 50000
COMPARE_STOP_STEP = 1000
COMPARE_STOP_REASON = "compare_stop_reached"
HARD_TIMEOUT_SECONDS = 7200.0
TRAIN_MAX_STEPS = LONGRUN_REFERENCE_MAX_STEPS
TRAIN_LIMIT_TRAIN_BATCHES = 1.0
TRAIN_VAL_CHECK_INTERVAL = 200
FIT_LIMIT_VAL_BATCHES = 1.0
EVAL_LIMIT_VAL_BATCHES = 1.0
EVAL_LIMIT_TEST_BATCHES = 1.0
LONGRUN_SCHEDULER_T_INITIAL = 45000.0
LONGRUN_SCHEDULER_WARMUP_T = 5000.0
LONGRUN_SCHEDULER_LR_MIN = 0.0001
TREND_WINDOW_SIZE = 20
TREND_NUM_BINS = 10
TREND_PRINT_EVERY = 10

CELL_TYPES: Tuple[str, ...] = ("GM12878", "K562")
FORBIDDEN_GPU_INDICES = {2, 5, 6}
GPU_MEMORY_USED_MAX_MB = 512
GPU_UTILIZATION_MAX = 10
GPU_SELECTION_ORDER: Tuple[int, ...] = (1, 4, 7, 0, 3)

# 这些数值只作为 fallback gate 阈值。
# exp009 会优先读取当前 org results.tsv 里本地生成的
# “BiMamba with signals + 50k 调度 + 1k 提前停止”的 baseline 行；
# 如果尚未生成，再回退到这里的导入 5k 双细胞结果。
FALLBACK_CELL_BASELINES: Dict[str, Dict[str, float]] = {
    "GM12878": {
        "test_mse": 0.20907224714756012,
        "test_mae": 0.3445743918418884,
        "test_pearson": 0.8752347826957703,
    },
    "K562": {
        "test_mse": 0.19504696130752563,
        "test_mae": 0.32499173283576965,
        "test_pearson": 0.8555711507797241,
    },
}

BASE_OVERRIDES_TEMPLATE = [
    "experiment=hg38/gene_express",
    "train.single_CV=11",
    "dataset.expr_type=CAGE",
    "dataset.data_folder=/data1/ytshi/GeneExp",
    "dataset.seq_range=20000",
    "dataset.batch_size=8",
    "dataset.batch_size_eval=24",
    "train.global_batch_size=8",
    "trainer.accumulate_grad_batches=1",
    "wandb.mode=offline",
    "train.use_test_as_val=true",
]

MODEL_OVERRIDES = [
    "task=gene_pred",
    "model._name_=SignalGuidedTokenLearnerBiMamba",
    "model.config.n_layer=4",
    "+model.num_learned_tokens=12",
    "+model.num_promoter_tokens=2",
    "+model.token_refiner_layers=2",
    "+model.token_refiner_heads=4",
    "+model.token_dropout=0.1",
    "+model.token_scorer_hidden=128",
    "+model.signal_fine_smoothing=17",
    "+model.signal_coarse_smoothing=129",
    "+model.hidden_fine_smoothing=33",
    "+model.hidden_coarse_smoothing=257",
]

# ==== 研究方向约束 ====
# exp009 的默认 baseline 现在是纯 GeneExpBiMamba（带 signals 的 Caduceus）路线，而不是 anchor 路线。
# 这个 baseline 只是新的起点，不是要求后续照搬旧的 BiMamba 实现。
# 但 exp009 后续研究必须整体摆脱 exp005 那套 distribution / prior / posterior / 学习 mask / 过滤词 主链。
# 后续改动必须整体落在 program.md 里“用户主想法（多模态分词）”的大框架内。
# 这里的关键不是继续微调旧的 distribution / prior / posterior / overlap-threshold 支线，
# 而是主动摆脱“学习逐 bp mask，再用 mask 过滤词”的旧范式。
# 可以参考用户之前的 anchor / peak aware / BiMamba 路线，但只能参考其设计动机：
# 例如结构化信息压缩、局部显著性建模、边界敏感性、多分辨率组织方式。
# 不要照搬旧模块，不要复刻旧实现，更不要回到旧的 mask 生成逻辑。
# 后续优先方向应是更显式的多模态 token 设计：
# - 直接提出 token proposal / token group / token merge-split
# - 在多分辨率、可重叠 token 之间做对齐与路由
# - 把 sequence 与功能模态融合到 token 表征本身，而不只是用来调 mask
# 其中列举的具体机制、数学变换、边界形式都只是启发；某个子想法不 work 可以丢，
# 但不能退回到与上述方向无关的旧搜索空间。


def base_overrides_for_cell(cell_type: str) -> List[str]:
    return list(BASE_OVERRIDES_TEMPLATE) + [f"dataset.cell_type={cell_type}"]

# ==== 工具函数 ====
def discard_kwargs(fn: Callable | None) -> Callable | None:
    if fn is None:
        return None

    signature = inspect.signature(fn)
    accepts_kwargs = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in signature.parameters.values())

    @wraps(fn)
    def wrapped(*args, **kwargs):
        if accepts_kwargs:
            return fn(*args, **kwargs)
        allowed = {k: v for k, v in kwargs.items() if k in signature.parameters}
        return fn(*args, **allowed)

    return wrapped


def rank_zero_experiment(fn: Callable) -> Callable:
    @wraps(fn)
    def experiment(self):
        @rank_zero_only
        def get_experiment():
            return fn(self)

        return get_experiment() or DummyExperiment()

    return experiment


class DummyExperiment:
    def nop(self, *args, **kwargs):
        pass

    def __getattr__(self, _):
        return self.nop

    def __getitem__(self, idx):
        return self

    def __setitem__(self, *args, **kwargs):
        pass


class CustomWandbLogger(WandbLogger):
    @property
    @rank_zero_experiment
    def experiment(self):
        if self._experiment is None:
            if self._offline:
                os.environ["WANDB_MODE"] = "dryrun"

            attach_id = getattr(self, "_attach_id", None)
            if wandb.run is not None:
                rank_zero_warn(
                    "There is a wandb run already in progress and newly created instances of "
                    "`WandbLogger` will reuse this run."
                )
                self._experiment = wandb.run
            elif attach_id is not None and hasattr(wandb, "_attach"):
                self._experiment = wandb._attach(attach_id)
            else:
                while True:
                    try:
                        self._experiment = wandb.init(**self._wandb_init)
                        break
                    except Exception as exc:
                        src.utils.train.get_logger(__name__).error("wandb init failed: %s", exc)
                        time.sleep(random.randint(30, 60))

                if getattr(self._experiment, "define_metric", None):
                    self._experiment.define_metric("trainer/global_step")
                    self._experiment.define_metric("*", step_metric="trainer/global_step", step_sync=True)

        return self._experiment


def register_resolvers() -> None:
    OmegaConf.register_new_resolver("eval", eval, replace=True)
    OmegaConf.register_new_resolver("div_up", lambda x, y: (x + y - 1) // y, replace=True)
    OmegaConf.register_new_resolver("min", lambda x, y: min([x, y]), replace=True)


def compose_cfg(overrides: List[str]):
    with hydra.initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        return hydra.compose(config_name=CONFIG_NAME, overrides=overrides)


def fsspec_exists(filename: str | os.PathLike[str] | None) -> bool:
    if filename in (None, "", "None"):
        return False
    fs, _ = fsspec.core.url_to_fs(str(filename))
    return fs.exists(str(filename))


@contextmanager
def pushd(path: Path):
    old_cwd = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old_cwd)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Autoresearch org runner: {ORG_NAME}")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--cell-type", choices=CELL_TYPES)
    parser.add_argument("--parent-run-name")
    parser.add_argument("--parent-run-dir")
    parser.add_argument("--command-str")
    parser.add_argument("--cell-row-output")
    parser.add_argument("--assigned-gpu", type=int)
    return parser.parse_args()


def build_experiment_overrides(*, run_name: str, run_dir: Path) -> List[str]:
    return [
        "train.test=False",
        "callbacks.model_checkpoint.save_top_k=1",
        "callbacks.model_checkpoint.save_last=True",
        "callbacks.model_checkpoint.filename=best",
        "callbacks.model_checkpoint_every_epoch.save_top_k=0",
        "callbacks.model_checkpoint_every_epoch.save_last=False",
        f"wandb.group=autoresearch_{ORG_NAME}",
        f"wandb.name={run_name}",
        f"wandb.id={run_name}",
        f"hydra.run.dir={run_dir.as_posix()}",
        f"trainer.max_steps={TRAIN_MAX_STEPS}",
        "trainer.max_epochs=null",
        f"trainer.limit_train_batches={TRAIN_LIMIT_TRAIN_BATCHES}",
        f"trainer.val_check_interval={TRAIN_VAL_CHECK_INTERVAL}",
        f"scheduler.t_initial={LONGRUN_SCHEDULER_T_INITIAL}",
        f"scheduler.warmup_t={LONGRUN_SCHEDULER_WARMUP_T}",
        f"scheduler.lr_min={LONGRUN_SCHEDULER_LR_MIN}",
        f"trainer.limit_val_batches={FIT_LIMIT_VAL_BATCHES}",
        "+trainer.limit_test_batches=0.0",
        "trainer.num_sanity_val_steps=0",
        "+trainer.enable_progress_bar=False",
        f"+callbacks.quick_loss_trend.window_size={TREND_WINDOW_SIZE}",
        f"+callbacks.quick_loss_trend.num_bins={TREND_NUM_BINS}",
        f"+callbacks.quick_loss_trend.print_every_n_steps={TREND_PRINT_EVERY}",
        "+callbacks.quick_loss_trend.print_val_every_check=True",
        "+callbacks.quick_loss_trend.output_file=quick_loss_metrics.json",
    ]


def experiment_overrides(*, cell_type: str, run_name: str, run_dir: Path) -> List[str]:
    return (
        base_overrides_for_cell(cell_type)
        + [f"model={MODEL_CONFIG_NAME}"]
        + list(MODEL_OVERRIDES)
        + build_experiment_overrides(run_name=run_name, run_dir=run_dir)
    )


def current_commit() -> str:
    try:
        git_root = SEQ2EXP_ROOT.parents[1]
        return subprocess.check_output(["git", "-C", str(git_root), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def parse_visible_gpu_indices() -> Optional[set[int]]:
    raw = os.environ.get("CUDA_VISIBLE_DEVICES")
    if raw is None or raw.strip() == "":
        return None
    indices: set[int] = set()
    for token in raw.split(","):
        token = token.strip()
        if token == "":
            continue
        try:
            indices.add(int(token))
        except ValueError:
            continue
    return indices


def query_gpu_inventory() -> Dict[int, Dict[str, object]]:
    gpu_rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,pci.bus_id,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    process_rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory",
            "--format=csv,noheader",
        ],
        text=True,
    ).splitlines()

    inventory: Dict[int, Dict[str, object]] = {}
    uuid_to_index: Dict[str, int] = {}
    for raw_line in gpu_rows:
        line = raw_line.strip()
        if not line:
            continue
        index_s, gpu_uuid, bus_id, memory_used_s, utilization_s = [part.strip() for part in line.split(",", 4)]
        index = int(index_s)
        inventory[index] = {
            "uuid": gpu_uuid,
            "bus_id": bus_id,
            "memory_used_mb": int(memory_used_s),
            "utilization_gpu": int(utilization_s),
            "has_compute_process": False,
            "processes": [],
        }
        uuid_to_index[gpu_uuid] = index

    for raw_line in process_rows:
        line = raw_line.strip()
        if not line:
            continue
        gpu_uuid, pid_s, process_name, used_memory = [part.strip() for part in line.split(",", 3)]
        index = uuid_to_index.get(gpu_uuid)
        if index is None:
            continue
        inventory[index]["has_compute_process"] = True
        inventory[index]["processes"].append(
            {
                "pid": int(pid_s),
                "process_name": process_name,
                "used_gpu_memory": used_memory,
            }
        )
    return inventory


def select_parallel_gpu_indices(required_count: int) -> List[int]:
    inventory = query_gpu_inventory()
    visible_gpu_indices = parse_visible_gpu_indices()
    preferred_rank = {gpu_index: rank for rank, gpu_index in enumerate(GPU_SELECTION_ORDER)}
    available: List[int] = []
    rejected: List[str] = []

    for gpu_index, info in sorted(inventory.items()):
        if visible_gpu_indices is not None and gpu_index not in visible_gpu_indices:
            rejected.append(f"gpu{gpu_index}:not_visible")
            continue
        if gpu_index in FORBIDDEN_GPU_INDICES:
            rejected.append(f"gpu{gpu_index}:forbidden")
            continue
        if bool(info["has_compute_process"]):
            rejected.append(f"gpu{gpu_index}:busy")
            continue
        if int(info["memory_used_mb"]) > GPU_MEMORY_USED_MAX_MB:
            rejected.append(f"gpu{gpu_index}:memory_used={info['memory_used_mb']}MB")
            continue
        if int(info["utilization_gpu"]) > GPU_UTILIZATION_MAX:
            rejected.append(f"gpu{gpu_index}:util={info['utilization_gpu']}%")
            continue
        available.append(gpu_index)

    available.sort(key=lambda gpu_index: (preferred_rank.get(gpu_index, len(preferred_rank)), gpu_index))
    if len(available) < required_count:
        rejected_str = "; ".join(rejected) if rejected else "none"
        raise RuntimeError(
            f"可用 GPU 不足：需要 {required_count} 张，当前可用 {len(available)} 张。"
            f"允许列表={available}，拒绝原因={rejected_str}"
        )
    return available[:required_count]


def average_result_list(outputs: List[Dict[str, float]]) -> Dict[str, float]:
    averaged = defaultdict(float)
    for result_dict in outputs:
        for key, value in result_dict.items():
            averaged[key] += value
    if outputs:
        for key in averaged:
            averaged[key] /= len(outputs)
    return dict(averaged)


def format_metric(value: object) -> str:
    if value in (None, ""):
        return "n/a"
    try:
        return f"{float(value):.6f}"
    except Exception:
        return str(value)


def mean_metric(values: Sequence[object]) -> Optional[float]:
    parsed: List[float] = []
    for value in values:
        if value in (None, ""):
            continue
        try:
            parsed.append(float(value))
        except Exception:
            continue
    if not parsed:
        return None
    return float(sum(parsed) / len(parsed))


def sum_metric(values: Sequence[object]) -> Optional[float]:
    parsed: List[float] = []
    for value in values:
        if value in (None, ""):
            continue
        try:
            parsed.append(float(value))
        except Exception:
            continue
    if not parsed:
        return None
    return float(sum(parsed))


def max_metric(values: Sequence[object]) -> Optional[float]:
    parsed: List[float] = []
    for value in values:
        if value in (None, ""):
            continue
        try:
            parsed.append(float(value))
        except Exception:
            continue
    if not parsed:
        return None
    return float(max(parsed))


def current_model_name_for_results() -> str:
    for override in MODEL_OVERRIDES:
        if override.startswith("model._name_="):
            return override.split("=", 1)[1]
    return MODEL_CONFIG_NAME


def parse_optional_float(value: object) -> Optional[float]:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_local_cell_baselines(results_path: Path) -> Optional[Dict[str, Dict[str, float]]]:
    if not results_path.exists():
        return None

    latest_match: Optional[Dict[str, Dict[str, float]]] = None
    try:
        with results_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                if row.get("case_name") != LOCAL_BASELINE_CASE_NAME:
                    continue
                if row.get("status") != "ok":
                    continue

                gm = {
                    "test_mse": parse_optional_float(row.get("gm12878_test_mse")),
                    "test_mae": parse_optional_float(row.get("gm12878_test_mae")),
                    "test_pearson": parse_optional_float(row.get("gm12878_test_pearson")),
                }
                k562 = {
                    "test_mse": parse_optional_float(row.get("k562_test_mse")),
                    "test_mae": parse_optional_float(row.get("k562_test_mae")),
                    "test_pearson": parse_optional_float(row.get("k562_test_pearson")),
                }
                if all(value is not None for value in gm.values()) and all(value is not None for value in k562.values()):
                    latest_match = {
                        "GM12878": {k: float(v) for k, v in gm.items() if v is not None},
                        "K562": {k: float(v) for k, v in k562.items() if v is not None},
                    }
    except Exception:
        return None

    return latest_match


def resolve_cell_baselines(results_path: Path) -> Dict[str, Dict[str, float]]:
    local = load_local_cell_baselines(results_path)
    if local is not None:
        return local
    return FALLBACK_CELL_BASELINES

# ==== baseline 模型定义 ====
def entropy(mask: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    return (-mask * torch.log(mask + eps) - (1 - mask) * torch.log(1 - mask + eps)).mean()


def smooth_max(tensor: torch.Tensor, window_size: int) -> torch.Tensor:
    tensor = tensor.unsqueeze(1)
    return F.max_pool1d(tensor, kernel_size=window_size, stride=1, padding=(window_size - 1) // 2).squeeze(1)


def smooth_avg(signal: torch.Tensor, window_size: int) -> torch.Tensor:
    if window_size <= 1:
        return signal
    if window_size % 2 == 0:
        window_size += 1
    signal_t = signal.transpose(1, 2)
    smoothed = F.avg_pool1d(signal_t, kernel_size=window_size, stride=1, padding=(window_size - 1) // 2)
    return smoothed.transpose(1, 2)


def boundary_strength(signal: torch.Tensor) -> torch.Tensor:
    left = torch.cat([signal[:, :1, :], signal[:, :-1, :]], dim=1)
    right = torch.cat([signal[:, 1:, :], signal[:, -1:, :]], dim=1)
    return 0.5 * (signal - left).abs() + 0.5 * (right - signal).abs()


def adaptive_prior_gain(
    prior_signal: torch.Tensor,
    value_logit: torch.Tensor,
    short_boundary_logit: torch.Tensor,
    long_boundary_logit: torch.Tensor,
    boundary_mix_logit: torch.Tensor,
    resolution_logit: torch.Tensor,
    overlap_boundary_logit: torch.Tensor,
    overlap_mix_logit: torch.Tensor,
    overlap_confidence_logit: torch.Tensor,
    overlap_peak_enhance_logit: torch.Tensor,
    overlap_threshold_logit: torch.Tensor,
    overlap_tail_clip_logit: torch.Tensor,
) -> torch.Tensor:
    short_boundary = boundary_strength(prior_signal)
    long_boundary = boundary_strength(smooth_avg(prior_signal, window_size=17))
    overlap_boundary = smooth_avg(short_boundary, window_size=5)
    centered_signal = prior_signal - prior_signal.mean(dim=1, keepdim=True)
    centered_short_boundary = short_boundary - short_boundary.mean(dim=1, keepdim=True)
    centered_long_boundary = long_boundary - long_boundary.mean(dim=1, keepdim=True)
    centered_overlap_boundary = overlap_boundary - overlap_boundary.mean(dim=1, keepdim=True)
    signal_gate = torch.sigmoid(centered_signal * value_logit.view(1, 1, -1))
    short_boundary_gate = torch.sigmoid(centered_short_boundary * short_boundary_logit.view(1, 1, -1))
    long_boundary_gate = torch.sigmoid(centered_long_boundary * long_boundary_logit.view(1, 1, -1))
    overlap_boundary_gate = torch.sigmoid(centered_overlap_boundary * overlap_boundary_logit.view(1, 1, -1))
    resolution_base = torch.sigmoid(resolution_logit).view(1, 1, -1)
    resolution_context = torch.sigmoid(centered_short_boundary - centered_long_boundary)
    short_resolution_weight = 0.5 * resolution_base + 0.5 * resolution_context
    boundary_gate = (
        short_resolution_weight * short_boundary_gate
        + (1.0 - short_resolution_weight) * long_boundary_gate
    )
    boundary_disagreement = torch.abs(centered_short_boundary - centered_long_boundary)
    boundary_stability = torch.exp(-boundary_disagreement)
    boundary_gate = 0.5 + (boundary_gate - 0.5) * (0.5 + 0.5 * boundary_stability)
    boundary_salience = 0.5 * (
        torch.tanh(torch.abs(centered_short_boundary)) + torch.tanh(torch.abs(centered_long_boundary))
    )
    signal_peakness = torch.tanh(torch.abs(centered_signal))
    overlap_confidence = boundary_salience * boundary_stability
    peak_enhance = torch.sigmoid(overlap_peak_enhance_logit).view(1, 1, -1)
    overlap_confidence = overlap_confidence * (1.0 + 0.5 * peak_enhance * signal_peakness)
    overlap_threshold_bias = 0.15 * torch.sigmoid(overlap_threshold_logit).view(1, 1, -1)
    overlap_threshold = 0.2 + overlap_threshold_bias * (1.0 - signal_peakness)

    def ste_binary_gate(gate_soft: torch.Tensor) -> torch.Tensor:
        gate_hard = (gate_soft >= 0.5).to(dtype=gate_soft.dtype)
        return gate_hard - gate_soft.detach() + gate_soft

    tail_confidence_gate = ste_binary_gate(torch.sigmoid((0.35 - overlap_confidence) * 16.0))
    tail_peak_gate = ste_binary_gate(torch.sigmoid((0.30 - signal_peakness) * 16.0))
    tail_noise_gate = ste_binary_gate(torch.sigmoid((0.25 - boundary_salience) * 14.0))
    tail_sparse_gate = tail_confidence_gate * tail_peak_gate * tail_noise_gate
    tail_clip_strength = 0.12 * torch.sigmoid(overlap_tail_clip_logit).view(1, 1, -1)
    overlap_threshold = overlap_threshold + tail_clip_strength * tail_sparse_gate

    overlap_confidence_bias = torch.sigmoid(overlap_confidence_logit).view(1, 1, -1)
    overlap_activation = torch.sigmoid((overlap_confidence - overlap_threshold) * (4.0 + 4.0 * overlap_confidence_bias))
    overlap_mix = torch.sigmoid(overlap_mix_logit).view(1, 1, -1) * overlap_activation
    boundary_gate = (1.0 - overlap_mix) * boundary_gate + overlap_mix * overlap_boundary_gate
    boundary_mix = torch.sigmoid(boundary_mix_logit).view(1, 1, -1)
    return 0.8 + 0.4 * ((1.0 - boundary_mix) * signal_gate + boundary_mix * boundary_gate)


def gated_signal_fusion(
    seq_input_embeds: torch.Tensor,
    signal_input_embeds: torch.Tensor,
    signal_mix_logit: torch.Tensor,
    signal_interaction_mix_logit: torch.Tensor,
    signal_gate_layer: nn.Linear,
    interaction_norm: nn.LayerNorm,
    interaction_scale_logit: torch.Tensor,
) -> torch.Tensor:
    global_signal_mix = torch.sigmoid(signal_mix_logit).view(1, 1, -1)
    global_signal_mix = global_signal_mix.to(device=seq_input_embeds.device, dtype=seq_input_embeds.dtype)
    global_interaction_mix = torch.sigmoid(signal_interaction_mix_logit).view(1, 1, -1)
    global_interaction_mix = global_interaction_mix.to(device=seq_input_embeds.device, dtype=seq_input_embeds.dtype)
    global_interaction_scale = torch.sigmoid(interaction_scale_logit).view(1, 1, -1)
    global_interaction_scale = global_interaction_scale.to(device=seq_input_embeds.device, dtype=seq_input_embeds.dtype)
    gate_inputs = torch.cat(
        [
            seq_input_embeds,
            signal_input_embeds,
            seq_input_embeds * signal_input_embeds,
            torch.abs(seq_input_embeds - signal_input_embeds),
        ],
        dim=-1,
    )
    token_mix_logits = signal_gate_layer(gate_inputs)
    signal_mix_logits, interaction_mix_logits = torch.chunk(token_mix_logits, chunks=2, dim=-1)
    token_signal_mix = torch.sigmoid(signal_mix_logits)

    interaction_competition = torch.softmax(
        torch.stack([signal_mix_logits, interaction_mix_logits], dim=-1),
        dim=-1,
    )[..., 1]
    token_interaction_mix = 0.5 * torch.sigmoid(interaction_mix_logits) + 0.5 * interaction_competition

    signal_mix = global_signal_mix * token_signal_mix
    interaction_mix = global_interaction_mix * token_interaction_mix * global_interaction_scale
    interaction_term = interaction_norm(seq_input_embeds * signal_input_embeds)
    return seq_input_embeds + signal_input_embeds * signal_mix + interaction_term * interaction_mix


def beta_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.exp(torch.lgamma(a) + torch.lgamma(b) - torch.lgamma(a + b))


def kldivergence_kuma(distribution, prior_alpha, prior_beta):
    distribution.a = distribution.concentration1
    distribution.b = distribution.concentration0
    kl = 1.0 / (1 + distribution.a * distribution.b) * beta_fn(distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (2 + distribution.a * distribution.b) * beta_fn(2.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (3 + distribution.a * distribution.b) * beta_fn(3.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (4 + distribution.a * distribution.b) * beta_fn(4.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (5 + distribution.a * distribution.b) * beta_fn(5.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (6 + distribution.a * distribution.b) * beta_fn(6.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (7 + distribution.a * distribution.b) * beta_fn(7.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (8 + distribution.a * distribution.b) * beta_fn(8.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (9 + distribution.a * distribution.b) * beta_fn(9.0 * distribution.a.reciprocal(), distribution.b)
    kl += 1.0 / (10 + distribution.a * distribution.b) * beta_fn(10.0 * distribution.a.reciprocal(), distribution.b)
    kl *= (prior_beta - 1) * distribution.b
    psi_b_taylor_approx = torch.log(distribution.b) - 1.0 / (2 * distribution.b) - 1.0 / (12 * distribution.b ** 2)
    kl += (distribution.a - prior_alpha) / distribution.a * (-0.57721 - psi_b_taylor_approx - 1 / distribution.b)
    kl += torch.log(distribution.a * distribution.b) + torch.log(beta_fn(prior_alpha, prior_beta))
    kl += -(distribution.b - 1) / distribution.b
    return kl


class ModelMaskLocal(CaduceusPreTrainedModel):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.promo_len = config.center_len
        assert not (config.test_top and config.test_soft)
        assert not (config.use_bio_mask and config.use_peak_mask)

        self.seq_input_layer = nn.Linear(config.base_size, config.d_model)
        if config.interact == "concat":
            self.signal_input_layer = nn.Linear(config.signal_size, config.d_model)
            self.signal_mix_logit = nn.Parameter(torch.zeros(config.d_model))
            self.signal_interaction_mix_logit = nn.Parameter(torch.full((config.d_model,), -2.0))
            self.signal_gate_layer = nn.Linear(config.d_model * 4, config.d_model * 2)
            self.signal_interaction_norm = nn.LayerNorm(config.d_model)
            self.signal_interaction_scale_logit = nn.Parameter(torch.full((config.d_model,), -2.5))

        gen_config = copy.deepcopy(config)
        gen_config.n_layer = config.gen_n_layer
        self.generator = Caduceus(gen_config, ignore_embed_layer=True)

        prior_weight = [float(x) for x in config.prior_weight.split(",")]
        prior_weight = [x / sum(prior_weight) for x in prior_weight]
        prior_weight = torch.log(torch.tensor(prior_weight, dtype=torch.float32))
        self.prior_weights = nn.Parameter(prior_weight, requires_grad=config.dist_param_grad)

        signal_beta = [float(x) for x in config.prior_beta.split(",")]
        signal_beta = torch.tensor(signal_beta, dtype=torch.float32)
        self.signal_betas = nn.Parameter(signal_beta, requires_grad=config.dist_param_grad)
        num_prior_channels = int(signal_beta.numel())
        self.prior_value_logit = nn.Parameter(torch.zeros(num_prior_channels))
        self.prior_short_boundary_logit = nn.Parameter(torch.zeros(num_prior_channels))
        self.prior_long_boundary_logit = nn.Parameter(torch.zeros(num_prior_channels))
        self.prior_boundary_mix_logit = nn.Parameter(torch.full((num_prior_channels,), -0.2))
        self.prior_resolution_logit = nn.Parameter(torch.full((num_prior_channels,), -0.4))
        self.prior_overlap_boundary_logit = nn.Parameter(torch.zeros(num_prior_channels))
        self.prior_overlap_mix_logit = nn.Parameter(torch.full((num_prior_channels,), -2.0))
        self.prior_overlap_confidence_logit = nn.Parameter(torch.full((num_prior_channels,), -0.2))
        self.prior_overlap_peak_enhance_logit = nn.Parameter(torch.full((num_prior_channels,), -0.8))
        self.prior_overlap_threshold_logit = nn.Parameter(torch.full((num_prior_channels,), -0.6))
        self.prior_overlap_tail_clip_logit = nn.Parameter(torch.full((num_prior_channels,), -0.8))
        self.mask_output = nn.Linear(config.d_model, 2)
        self.post_init()

    def couple_post_dist(self):
        seq_alpha, seq_beta = self.post_distributions.concentration1, self.post_distributions.concentration0
        weights = F.softmax(self.prior_weights, dim=0)
        sig_alpha_total = torch.tensor(0.0, dtype=seq_alpha.dtype, device=seq_alpha.device)
        sig_beta_total = torch.tensor(0.0, dtype=seq_alpha.dtype, device=seq_alpha.device)
        for idx, prior_dist in enumerate(self.prior_dists):
            sig_alpha, sig_beta = prior_dist.concentration1, prior_dist.concentration0
            sig_alpha_total = sig_alpha_total + sig_alpha * weights[idx]
            sig_beta_total = sig_beta_total + sig_beta * weights[idx]

        if self.config.only_x_sig:
            x_alpha = sig_alpha_total
            x_beta = sig_beta_total
        else:
            x_alpha = seq_alpha + sig_alpha_total
            x_beta = seq_beta + sig_beta_total
        x_alpha = x_alpha * self.config.z_scale
        x_beta = x_beta * self.config.z_scale
        self.z_distribution = dist.Beta(x_alpha, x_beta)

    def posterior_dist(self, logit, eps: float = 1e-8):
        alpha = F.softplus(logit[..., 1]) + self.config.beta_min
        beta = F.softplus(logit[..., 0]) + self.config.beta_min
        if self.config.post_dist == "kuma":
            self.post_distributions = dist.kumaraswamy.Kumaraswamy(alpha, beta)
        else:
            self.post_distributions = dist.Beta(alpha + eps, beta + eps)

    def prior_dist(self, signals, eps: float = 1e-8, peak_mask=None):
        del peak_mask
        if self.config.prior_signal == "h3k27ac":
            prior_signal = signals[..., 0].unsqueeze(-1)
        elif self.config.prior_signal == "DHS":
            prior_signal = signals[..., 1].unsqueeze(-1)
        elif self.config.prior_signal == "hic":
            prior_signal = signals[..., 2].unsqueeze(-1)
        else:
            prior_signal = signals
        num_prior_channels = prior_signal.shape[-1]
        prior_gain = adaptive_prior_gain(
            prior_signal=prior_signal,
            value_logit=self.prior_value_logit[:num_prior_channels],
            short_boundary_logit=self.prior_short_boundary_logit[:num_prior_channels],
            long_boundary_logit=self.prior_long_boundary_logit[:num_prior_channels],
            boundary_mix_logit=self.prior_boundary_mix_logit[:num_prior_channels],
            resolution_logit=self.prior_resolution_logit[:num_prior_channels],
            overlap_boundary_logit=self.prior_overlap_boundary_logit[:num_prior_channels],
            overlap_mix_logit=self.prior_overlap_mix_logit[:num_prior_channels],
            overlap_confidence_logit=self.prior_overlap_confidence_logit[:num_prior_channels],
            overlap_peak_enhance_logit=self.prior_overlap_peak_enhance_logit[:num_prior_channels],
            overlap_threshold_logit=self.prior_overlap_threshold_logit[:num_prior_channels],
            overlap_tail_clip_logit=self.prior_overlap_tail_clip_logit[:num_prior_channels],
        )
        self.prior_dists = []
        for i in range(num_prior_channels):
            cur_alpha = (prior_signal[..., i] + self.config.beta_min) * self.config.prior_scale_factor
            cur_alpha = cur_alpha * prior_gain[..., i]
            if self.config.max_pool_size > 0:
                cur_alpha = smooth_max(cur_alpha, window_size=self.config.max_pool_size)
            distribution = dist.Beta(
                cur_alpha + eps,
                (self.signal_betas[i] + self.config.beta_min) * self.config.prior_scale_factor,
            )
            self.prior_dists.append(distribution)

        if self.config.use_include_list and (not self.config.mask_region_hard):
            include_alpha = self.includelist.to(signals.dtype) * self.config.include_alpha
            self.prior_dists.append(dist.Beta(include_alpha + eps, eps))

    def forward(self, seqs, signals, mask_regions=None, bio_mask=None, peak_mask=None, rna_feat=None):
        del bio_mask, rna_feat
        if self.config.merge_peak_mask:
            signals = signals * peak_mask.unsqueeze(-1)

        self.includelist, self.blacklist = mask_regions[..., 0], mask_regions[..., 1]
        bs, seq_len, _ = seqs.shape
        seq_input_embeds = self.seq_input_layer(seqs)
        inputs_embeds = seq_input_embeds
        if self.config.interact == "concat":
            signals = signals[..., : self.config.signal_size]
            signal_input_embeds = self.signal_input_layer(signals)
            fused_embeds = gated_signal_fusion(
                seq_input_embeds,
                signal_input_embeds,
                self.signal_mix_logit,
                self.signal_interaction_mix_logit,
                self.signal_gate_layer,
                self.signal_interaction_norm,
                self.signal_interaction_scale_logit,
            )
            if self.config.gen_signal:
                inputs_embeds = fused_embeds

        outputs = self.generator(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            output_hidden_states=False,
            return_dict=False,
        )
        logits = self.mask_output(outputs)
        self.posterior_dist(logits)
        self.prior_dist(signals, peak_mask=peak_mask)

        z_dist = self.z_distribution if self.config.decouple_x else self.post_distributions
        if self.config.post_sample:
            soft_mask = z_dist.mean
            if self.config.test_top:
                top_num = int(seq_len * self.config.test_top_percent)
                _, indices = torch.topk(soft_mask, top_num, dim=-1)
                mask = torch.zeros_like(soft_mask)
                mask[torch.arange(bs).unsqueeze(-1).expand_as(indices), indices] = 1.0
            elif self.config.test_soft:
                mask = soft_mask
            else:
                if self.config.pool_mask != 0:
                    soft_mask = smooth_max(soft_mask, self.config.pool_mask)
                mask = (soft_mask >= self.config.sample_threshold).float()
        else:
            mask = F.gumbel_softmax(logits, tau=self.config.gumbel_temp, hard=True, dim=-1)[:, :, 1]
        mask[self.blacklist] = 0.0
        if self.config.use_include_list and self.config.mask_region_hard:
            mask[self.includelist] = 1.0
        start = (seq_len - self.promo_len) // 2
        mask[:, start:start + self.promo_len] = 1.0
        return mask


class GeneBiMambaMIRNPLocal(CaduceusPreTrainedModel):
    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        self.promo_len = config.center_len
        assert not (config.test_top and config.test_soft)
        assert not (config.use_bio_mask and config.use_peak_mask)
        assert (config.test_soft + config.test_hard + config.test_top) <= 1

        self.seq_input_layer = nn.Linear(config.base_size, config.d_model)
        if config.interact == "concat":
            self.signal_input_layer = nn.Linear(config.signal_size, config.d_model)
            self.signal_mix_logit = nn.Parameter(torch.zeros(config.d_model))
            self.signal_interaction_mix_logit = nn.Parameter(torch.full((config.d_model,), -2.0))
            self.signal_gate_layer = nn.Linear(config.d_model * 4, config.d_model * 2)
            self.signal_interaction_norm = nn.LayerNorm(config.d_model)
            self.signal_interaction_scale_logit = nn.Parameter(torch.full((config.d_model,), -2.5))

        if config.pos_enc:
            self.pos_emb = nn.Parameter(torch.zeros(1, config.seq_range, config.d_model))

        if config.use_mask_model:
            self.mask_model = ModelMaskLocal(config, **kwargs)
            checkpoint = torch.load(config.mask_model)
            new_state_dict = {k.replace("model.", ""): v for k, v in checkpoint["state_dict"].items()}
            load = self.mask_model.load_state_dict(new_state_dict, strict=False)
            assert len(load.missing_keys) == 0
            for param in self.mask_model.parameters():
                param.requires_grad = False
        elif (not self.config.use_bio_mask) and (not self.config.use_peak_mask):
            gen_config = copy.deepcopy(config)
            gen_config.n_layer = config.gen_n_layer
            self.generator = Caduceus(gen_config, ignore_embed_layer=True)

            prior_weight = [float(x) for x in config.prior_weight.split(",")]
            prior_weight = [x / sum(prior_weight) for x in prior_weight]
            prior_weight = torch.log(torch.tensor(prior_weight, dtype=torch.float32))
            self.prior_weights = nn.Parameter(prior_weight, requires_grad=config.dist_param_grad)

            signal_beta = [float(x) for x in config.prior_beta.split(",")]
            signal_beta = torch.tensor(signal_beta, dtype=torch.float32)
            self.signal_betas = nn.Parameter(signal_beta, requires_grad=config.dist_param_grad)
            num_prior_channels = int(signal_beta.numel())
            self.prior_value_logit = nn.Parameter(torch.zeros(num_prior_channels))
            self.prior_short_boundary_logit = nn.Parameter(torch.zeros(num_prior_channels))
            self.prior_long_boundary_logit = nn.Parameter(torch.zeros(num_prior_channels))
            self.prior_boundary_mix_logit = nn.Parameter(torch.full((num_prior_channels,), -0.2))
            self.prior_resolution_logit = nn.Parameter(torch.full((num_prior_channels,), -0.4))
            self.prior_overlap_boundary_logit = nn.Parameter(torch.zeros(num_prior_channels))
            self.prior_overlap_mix_logit = nn.Parameter(torch.full((num_prior_channels,), -2.0))
            self.prior_overlap_confidence_logit = nn.Parameter(torch.full((num_prior_channels,), -0.2))
            self.prior_overlap_peak_enhance_logit = nn.Parameter(torch.full((num_prior_channels,), -0.8))
            self.prior_overlap_threshold_logit = nn.Parameter(torch.full((num_prior_channels,), -0.6))
            self.prior_overlap_tail_clip_logit = nn.Parameter(torch.full((num_prior_channels,), -0.8))
            self.mask_output = nn.Linear(config.d_model, 2)

            if config.only_x_sig:
                for param in self.generator.parameters():
                    param.requires_grad = False
                for param in self.mask_output.parameters():
                    param.requires_grad = False

        if config.enc_prd_ps:
            self.encoder = self.generator
        else:
            enc_config = copy.deepcopy(config)
            enc_config.n_layer = config.enc_n_layer
            self.encoder = Caduceus(enc_config, ignore_embed_layer=True)

        self.pToExpr = nn.Sequential(
            nn.Linear(config.d_model + config.rna_feat_dim if config.useRNAFeat else config.d_model, config.d_model),
            nn.ReLU(),
            nn.Linear(config.d_model, config.d_model),
            nn.ReLU(),
            nn.Linear(config.d_model, 1),
        )

        marginal_mean = torch.tensor([config.marginal_mean])
        self.marginal_beta = (1 - marginal_mean) / marginal_mean
        self.marginal_alpha = torch.tensor([1.0])
        self.post_init()

    def couple_post_dist(self):
        seq_alpha, seq_beta = self.post_distributions.concentration1, self.post_distributions.concentration0
        weights = F.softmax(self.prior_weights, dim=0)
        sig_alpha_total = torch.tensor(0.0, dtype=seq_alpha.dtype, device=seq_alpha.device)
        sig_beta_total = torch.tensor(0.0, dtype=seq_alpha.dtype, device=seq_alpha.device)
        for idx, prior_dist in enumerate(self.prior_dists):
            sig_alpha, sig_beta = prior_dist.concentration1, prior_dist.concentration0
            sig_alpha_total = sig_alpha_total + sig_alpha * weights[idx]
            sig_beta_total = sig_beta_total + sig_beta * weights[idx]
        if self.config.only_x_sig:
            x_alpha = sig_alpha_total
            x_beta = sig_beta_total
        else:
            x_alpha = seq_alpha + sig_alpha_total
            x_beta = seq_beta + sig_beta_total
        self.z_distribution = dist.Beta(x_alpha * self.config.z_scale, x_beta * self.config.z_scale)

    def posterior_dist(self, logit, eps: float = 1e-8):
        alpha = F.softplus(logit[..., 1]) + self.config.beta_min
        beta = F.softplus(logit[..., 0]) + self.config.beta_min
        if self.config.post_dist == "kuma":
            self.post_distributions = dist.kumaraswamy.Kumaraswamy(alpha, beta)
        else:
            self.post_distributions = dist.Beta(alpha + eps, beta + eps)

    def prior_dist(self, signals, eps: float = 1e-8, peak_mask=None):
        del peak_mask
        if self.config.prior_signal == "h3k27ac":
            prior_signal = signals[..., 0].unsqueeze(-1)
        elif self.config.prior_signal == "DHS":
            prior_signal = signals[..., 1].unsqueeze(-1)
        elif self.config.prior_signal == "hic":
            prior_signal = signals[..., 2].unsqueeze(-1)
        else:
            prior_signal = signals
        num_prior_channels = prior_signal.shape[-1]
        prior_gain = adaptive_prior_gain(
            prior_signal=prior_signal,
            value_logit=self.prior_value_logit[:num_prior_channels],
            short_boundary_logit=self.prior_short_boundary_logit[:num_prior_channels],
            long_boundary_logit=self.prior_long_boundary_logit[:num_prior_channels],
            boundary_mix_logit=self.prior_boundary_mix_logit[:num_prior_channels],
            resolution_logit=self.prior_resolution_logit[:num_prior_channels],
            overlap_boundary_logit=self.prior_overlap_boundary_logit[:num_prior_channels],
            overlap_mix_logit=self.prior_overlap_mix_logit[:num_prior_channels],
            overlap_confidence_logit=self.prior_overlap_confidence_logit[:num_prior_channels],
            overlap_peak_enhance_logit=self.prior_overlap_peak_enhance_logit[:num_prior_channels],
            overlap_threshold_logit=self.prior_overlap_threshold_logit[:num_prior_channels],
            overlap_tail_clip_logit=self.prior_overlap_tail_clip_logit[:num_prior_channels],
        )
        self.prior_dists = []
        for i in range(num_prior_channels):
            cur_alpha = (prior_signal[..., i] + self.config.beta_min) * self.config.prior_scale_factor
            cur_alpha = cur_alpha * prior_gain[..., i]
            if self.config.max_pool_size > 0:
                cur_alpha = smooth_max(cur_alpha, window_size=self.config.max_pool_size)
            distribution = dist.Beta(
                cur_alpha + eps,
                (self.signal_betas[i] + self.config.beta_min) * self.config.prior_scale_factor,
            )
            self.prior_dists.append(distribution)
        if self.config.use_include_list and (not self.config.mask_region_hard):
            include_alpha = self.includelist.to(signals.dtype) * self.config.include_alpha
            self.prior_dists.append(dist.Beta(include_alpha + eps, eps))

    def kl_divergence(self):
        if self.config.decouple_x:
            marginal_alpha = (self.marginal_alpha * self.config.marginal_scale).to(self.prior_weights.device)
            marginal_beta = (self.marginal_beta * self.config.marginal_scale).to(self.prior_weights.device)
            marginal_z_dist = dist.Beta(marginal_alpha, marginal_beta)
            kl_loss = dist.kl_divergence(self.z_distribution, marginal_z_dist)
            return torch.mean(torch.mean(kl_loss, dim=1))

        weights = F.softmax(self.prior_weights, dim=0)
        post_dist = self.post_distributions
        kl_loss_total = torch.tensor(0.0, dtype=self.prior_weights.dtype, device=self.prior_weights.device)
        for idx, prior_dist in enumerate(self.prior_dists):
            if self.config.post_dist == "beta":
                kl_loss = dist.kl_divergence(post_dist, prior_dist)
            elif self.config.post_dist == "kuma":
                kl_loss = kldivergence_kuma(post_dist, prior_dist.concentration1, prior_dist.concentration0)
            else:
                raise NotImplementedError(self.config.post_dist)
            kl_loss_total = kl_loss_total + weights[idx] * torch.mean(torch.mean(kl_loss, dim=1))
        return kl_loss_total

    def aux_loss(self, mask):
        kl_loss = self.kl_divergence() if self.config.aux_loss_kl else None
        l_padded_mask = torch.cat([mask[:, 0].unsqueeze(1), mask], dim=1)
        r_padded_mask = torch.cat([mask, mask[:, -1].unsqueeze(1)], dim=1)
        continuity_cost = (
            torch.mean(torch.mean(torch.abs(l_padded_mask - r_padded_mask), dim=1))
            if self.config.aux_loss_con
            else None
        )
        return {"kl_loss": kl_loss, "continuity_loss": continuity_cost}

    def forward(self, seqs, signals, mask_regions=None, bio_mask=None, peak_mask=None, rna_feat=None):
        if self.config.merge_peak_mask:
            signals = signals * peak_mask.unsqueeze(-1)

        self.includelist, self.blacklist = mask_regions[..., 0], mask_regions[..., 1]
        bs, seq_len, _ = seqs.shape
        seq_input_embeds = self.seq_input_layer(seqs)
        if self.config.pos_enc:
            seq_input_embeds = seq_input_embeds + self.pos_emb
        inputs_embeds_enc = inputs_embeds = seq_input_embeds

        if self.config.interact == "concat":
            signals = signals[..., : self.config.signal_size]
            signal_input_embeds = self.signal_input_layer(signals)
            fused_embeds = gated_signal_fusion(
                seq_input_embeds,
                signal_input_embeds,
                self.signal_mix_logit,
                self.signal_interaction_mix_logit,
                self.signal_gate_layer,
                self.signal_interaction_norm,
                self.signal_interaction_scale_logit,
            )
            inputs_embeds_enc = fused_embeds
            if self.config.gen_signal or self.config.enc_prd_ps:
                inputs_embeds = fused_embeds

        if self.config.use_bio_mask:
            mask = bio_mask[..., 1]
            aux_infor = {"mask": mask}
        elif self.config.use_peak_mask:
            mask = peak_mask
            aux_infor = {"mask": mask}
        elif self.config.use_mask_model:
            mask = self.mask_model(
                seqs=seqs,
                signals=signals,
                mask_regions=mask_regions,
                bio_mask=bio_mask,
                peak_mask=peak_mask,
                rna_feat=rna_feat,
            )
            top_num = int(self.config.top_mask_percent * seq_len)
            topk_indices = torch.topk(mask, top_num, dim=1).indices
            binary_mask = torch.zeros_like(mask)
            binary_mask.scatter_(1, topk_indices, 1)
            mask = binary_mask
            aux_infor = {"mask": mask}
        else:
            outputs = self.generator(
                input_ids=None,
                inputs_embeds=inputs_embeds,
                output_hidden_states=False,
                return_dict=False,
            )
            logits = self.mask_output(outputs)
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
                        batch_indices = torch.arange(bs, device=soft_mask.device).unsqueeze(-1).expand_as(indices)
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
                        mask = (soft_mask >= self.config.sample_threshold).float()
                    else:
                        mask = soft_mask
                else:
                    soft_mask = z_dist.rsample()
                    if self.config.pool_mask != 0:
                        soft_mask = smooth_max(soft_mask, self.config.pool_mask)
                    if self.config.post_hard_dist:
                        hard_mask = (soft_mask >= self.config.sample_threshold).float()
                        mask = hard_mask - soft_mask.detach() + soft_mask
                    else:
                        mask = soft_mask.clone()
            else:
                mask = F.gumbel_softmax(logits, tau=self.config.gumbel_temp, hard=True, dim=-1)[:, :, 1]

            mask[self.blacklist] = 0.0
            if self.config.use_include_list and self.config.mask_region_hard:
                mask[self.includelist] = 1.0
            start = (seq_len - self.promo_len) // 2
            mask[:, start:start + self.promo_len] = 1.0
            aux_infor = self.aux_loss(mask=mask)
            aux_infor["mask"] = mask

        if self.config.pos_enc:
            valid_counts = mask.sum(dim=1)
            max_valid_len = valid_counts.max()
            padded_inputs_embeds_enc = torch.full(
                (bs, int(max_valid_len), self.config.d_model),
                0,
                dtype=inputs_embeds_enc.dtype,
                device=inputs_embeds_enc.device,
            )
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

        hidden_states = outputs_enc
        if self.config.pos_enc and self.config.center_len:
            valid_counts_left = mask[:, : seq_len // 2].sum(dim=1) - self.promo_len // 2
            promo_indices = valid_counts_left.unsqueeze(1) + torch.arange(
                self.promo_len, device=outputs_enc.device
            ).unsqueeze(0)
            batch_indices = promo_indices.unsqueeze(-1).expand(-1, -1, outputs_enc.shape[-1]).to(torch.int64)
            hidden_states = outputs_enc.gather(1, batch_indices)
        elif self.config.center_len:
            start_index = (hidden_states.shape[1] - self.config.center_len) // 2
            end_index = start_index + self.config.center_len
            hidden_states = hidden_states[:, start_index:end_index, :]

        hidden_states = torch.mean(hidden_states, dim=1)
        p_embed = torch.cat([hidden_states, rna_feat], dim=-1) if self.config.useRNAFeat else hidden_states
        logits = self.pToExpr(p_embed).float()
        return logits, aux_infor, mask


class TokenRefinementBlock(nn.Module):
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
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_inputs = self.attn_norm(x)
        attn_out, _ = self.self_attn(attn_inputs, attn_inputs, attn_inputs, need_weights=False)
        x = x + self.out_dropout(attn_out)
        x = x + self.ff(self.ff_norm(x))
        return x


class SignalGuidedTokenLearnerBiMamba(CaduceusPreTrainedModel):
    def __init__(self, config: CaduceusConfig, device=None, dtype=None, **kwargs):
        del device, dtype
        local_kwargs = dict(kwargs)
        self.num_learned_tokens = int(local_kwargs.pop("num_learned_tokens", 12))
        self.num_promoter_tokens = max(1, int(local_kwargs.pop("num_promoter_tokens", 2)))
        self.token_refiner_layers = int(local_kwargs.pop("token_refiner_layers", 2))
        self.token_refiner_heads = int(local_kwargs.pop("token_refiner_heads", 4))
        self.token_dropout_p = float(local_kwargs.pop("token_dropout", 0.1))
        self.token_scorer_hidden = int(local_kwargs.pop("token_scorer_hidden", config.d_model))
        self.signal_fine_smoothing = int(local_kwargs.pop("signal_fine_smoothing", 17))
        self.signal_coarse_smoothing = int(local_kwargs.pop("signal_coarse_smoothing", 129))
        self.hidden_fine_smoothing = int(local_kwargs.pop("hidden_fine_smoothing", 33))
        self.hidden_coarse_smoothing = int(local_kwargs.pop("hidden_coarse_smoothing", 257))
        super().__init__(config)
        self.promo_len = int(config.center_len)
        self.unused_kwargs = dict(local_kwargs)

        if config.interact == "concat":
            input_dim = config.base_size + config.signal_size
        elif config.interact == "no_signal":
            input_dim = config.base_size
        else:
            raise NotImplementedError(f"SignalGuidedTokenLearnerBiMamba 仅支持 interact=concat/no_signal，收到 {config.interact}")

        self.input_layer = nn.Linear(input_dim, config.d_model)
        self.input_norm = nn.LayerNorm(config.d_model)
        self.input_dropout = nn.Dropout(self.token_dropout_p)
        self.caduceus = Caduceus(config, ignore_embed_layer=True)
        self.hidden_norm = nn.LayerNorm(config.d_model)

        signal_feature_dim = config.signal_size * 5 + 1
        self.signal_feature_proj = nn.Sequential(
            nn.Linear(signal_feature_dim, config.d_model),
            nn.GELU(),
            nn.Linear(config.d_model, config.d_model),
        )
        proposal_input_dim = config.d_model * 4
        self.proposal_mlp = nn.Sequential(
            nn.LayerNorm(proposal_input_dim),
            nn.Linear(proposal_input_dim, self.token_scorer_hidden),
            nn.GELU(),
            nn.Dropout(self.token_dropout_p),
            nn.Linear(self.token_scorer_hidden, self.token_scorer_hidden),
            nn.GELU(),
        )
        self.token_score_head = nn.Linear(self.token_scorer_hidden, self.num_learned_tokens)
        self.token_temperature = nn.Parameter(torch.ones(self.num_learned_tokens))
        self.readout_gate = nn.Linear(config.d_model, 1)
        self.token_refiner = nn.ModuleList(
            [
                TokenRefinementBlock(
                    d_model=config.d_model,
                    num_heads=self.token_refiner_heads,
                    dropout=self.token_dropout_p,
                )
                for _ in range(self.token_refiner_layers)
            ]
        )
        self.token_output_norm = nn.LayerNorm(config.d_model)
        self.pToExpr = nn.Sequential(
            nn.LayerNorm(config.d_model + config.rna_feat_dim if config.useRNAFeat else config.d_model),
            nn.Linear(config.d_model + config.rna_feat_dim if config.useRNAFeat else config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(self.token_dropout_p),
            nn.Linear(config.d_model, config.d_model),
            nn.GELU(),
            nn.Dropout(self.token_dropout_p),
            nn.Linear(config.d_model, 1),
        )
        self.post_init()

    def _center_bias(self, sequence_length: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        positions = torch.arange(sequence_length, device=device, dtype=dtype)
        center = 0.5 * float(sequence_length - 1)
        promo_half = max(float(self.promo_len) / 2.0, 1.0)
        bias = torch.exp(-0.5 * ((positions - center) / promo_half) ** 2)
        return bias.view(1, sequence_length, 1)

    def _promoter_bounds(self, sequence_length: int) -> Tuple[int, int]:
        width = min(sequence_length, max(1, self.promo_len))
        start = max(0, (sequence_length - width) // 2)
        end = min(sequence_length, start + width)
        return start, end

    def _signal_feature_stack(self, signals: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        signal_fine = smooth_avg(signals, self.signal_fine_smoothing)
        signal_coarse = smooth_avg(signals, self.signal_coarse_smoothing)
        signal_boundary = boundary_strength(signal_fine)
        signal_delta = signal_fine - signal_coarse
        signal_saliency = (
            signals.abs().mean(dim=-1)
            + signal_boundary.abs().mean(dim=-1)
            + signal_delta.abs().mean(dim=-1)
        )
        return torch.cat([signals, signal_fine, signal_coarse, signal_boundary, signal_delta], dim=-1), signal_saliency

    def _promoter_anchor_tokens(
        self,
        hidden_states: torch.Tensor,
        signal_saliency: torch.Tensor,
    ) -> torch.Tensor:
        sequence_length = hidden_states.shape[1]
        start, end = self._promoter_bounds(sequence_length)
        promoter_hidden = hidden_states[:, start:end, :]
        promoter_saliency = signal_saliency[:, start:end]
        promoter_mean = promoter_hidden.mean(dim=1)
        promoter_weights = torch.softmax(promoter_saliency, dim=-1)
        promoter_peak = torch.bmm(promoter_weights.unsqueeze(1), promoter_hidden).squeeze(1)
        tokens = [promoter_mean, promoter_peak]
        if self.num_promoter_tokens > 2:
            promoter_mixture = torch.softmax(promoter_saliency * 0.5, dim=-1)
            promoter_context = torch.bmm(promoter_mixture.unsqueeze(1), promoter_hidden).squeeze(1)
            tokens.extend([promoter_context for _ in range(self.num_promoter_tokens - 2)])
        return torch.stack(tokens[: self.num_promoter_tokens], dim=1)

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
        del bio_mask, mask_regions, peak_mask, output_hidden_states, return_dict
        signals = signals[..., : self.config.signal_size]
        if self.config.interact == "concat":
            inputs = torch.cat([seqs, signals], dim=-1)
        else:
            inputs = seqs
        inputs_embeds = self.input_dropout(self.input_norm(self.input_layer(inputs)))
        hidden_states = self.caduceus(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            output_hidden_states=False,
            return_dict=False,
        )
        hidden_states = self.hidden_norm(hidden_states)

        center_bias = self._center_bias(hidden_states.shape[1], hidden_states.device, hidden_states.dtype)
        signal_features, signal_saliency = self._signal_feature_stack(signals)
        signal_features = torch.cat([signal_features, center_bias.expand(hidden_states.shape[0], -1, -1)], dim=-1)
        signal_context = self.signal_feature_proj(signal_features)
        hidden_fine = smooth_avg(hidden_states, self.hidden_fine_smoothing)
        hidden_coarse = smooth_avg(hidden_states, self.hidden_coarse_smoothing)
        proposal_inputs = torch.cat([hidden_states, hidden_fine, hidden_coarse, signal_context], dim=-1)
        proposal_hidden = self.proposal_mlp(proposal_inputs)

        token_logits = self.token_score_head(proposal_hidden).transpose(1, 2)
        token_temperature = self.token_temperature.abs().view(1, -1, 1).clamp_min(0.5)
        center_logits = center_bias.transpose(1, 2)
        token_logits = token_logits / token_temperature + 0.5 * center_logits
        token_weights = torch.softmax(token_logits, dim=-1)
        learned_tokens = torch.matmul(token_weights, hidden_states)

        promoter_tokens = self._promoter_anchor_tokens(hidden_states, signal_saliency + center_bias.squeeze(-1))
        tokens = torch.cat([promoter_tokens, learned_tokens], dim=1)
        for block in self.token_refiner:
            tokens = block(tokens)
        tokens = self.token_output_norm(tokens)
        readout_weights = torch.softmax(self.readout_gate(tokens).squeeze(-1), dim=-1)
        pooled_tokens = torch.sum(tokens * readout_weights.unsqueeze(-1), dim=1)

        p_embed = torch.cat([pooled_tokens, rna_feat], dim=-1) if self.config.useRNAFeat else pooled_tokens
        logits = self.pToExpr(p_embed).float()
        return logits


# ==== task / loss / metric 定义 ====
class BaseTaskLocal:
    def __init__(self, dataset=None, model=None, loss=None, loss_val=None, metrics=None):
        self.dataset = dataset
        self.model = model
        self.metric_names = cfg_to_list(metrics) if metrics is not None else []
        self.loss = discard_kwargs(cfg_instantiate(task_metrics.output_metric_fns, loss, partial=True))
        self.loss_val = self.loss
        if loss_val is not None:
            self.loss_val = discard_kwargs(cfg_instantiate(task_metrics.output_metric_fns, loss_val, partial=True))

    def metrics(self, x, y, **kwargs):
        output_metrics = {
            name: discard_kwargs(task_metrics.output_metric_fns[name])(x, y, **kwargs)
            for name in self.metric_names
            if name in task_metrics.output_metric_fns
        }
        loss_metrics = {
            name: discard_kwargs(task_metrics.loss_metric_fns[name])(x, y, self.loss, **kwargs)
            for name in self.metric_names
            if name in task_metrics.loss_metric_fns
        }
        return {**output_metrics, **loss_metrics}


class GeneExpTaskLocal(BaseTaskLocal):
    def forward(self, batch, model):
        seqs, bio_mask, peak_mask, rna_feat, signals, mask_regions, y_expr, eid = batch
        del eid
        del bio_mask, peak_mask, mask_regions
        pred_expr = model(
            seqs=seqs,
            signals=signals,
            rna_feat=rna_feat,
        )
        return pred_expr, y_expr, {}


class ExtractRationaleTaskLocal(BaseTaskLocal):
    def forward(self, batch, model):
        seqs, bio_mask, peak_mask, rna_feat, signals, mask_regions, y_expr, eid = batch
        del eid
        pred_expr, aux_infor, _ = model(
            seqs=seqs,
            signals=signals,
            mask_regions=mask_regions,
            bio_mask=bio_mask,
            peak_mask=peak_mask,
            rna_feat=rna_feat,
        )
        return pred_expr, y_expr, aux_infor


class MMTokenize0323GenePredTaskLocal(BaseTaskLocal):
    def forward(self, batch, model):
        seqs, bio_mask, peak_mask, rna_feat, signals, mask_regions, y_expr, eid = batch
        del eid
        pred_expr, aux_info, _ = model(
            seqs=seqs,
            signals=signals,
            mask_regions=mask_regions,
            bio_mask=bio_mask,
            peak_mask=peak_mask,
            rna_feat=rna_feat,
        )
        return pred_expr, y_expr, aux_info


def build_local_model(model_cfg):
    model_name = model_cfg.get("_name_")
    if model_name == "GeneExpBiMamba":
        model_hparams = OmegaConf.to_container(model_cfg, resolve=True)
        model_hparams.pop("_name_", None)
        config = model_hparams.pop("config")
        if isinstance(config, dict):
            config = dict(config)
            config.pop("_target_", None)
            config = CaduceusConfig(**config)
        model_cls = hydra.utils.get_class(registry.model[model_name])
        return model_cls(config, **model_hparams)
    if model_name == "SignalGuidedTokenLearnerBiMamba":
        model_hparams = OmegaConf.to_container(model_cfg, resolve=True)
        model_hparams.pop("_name_", None)
        config = model_hparams.pop("config")
        if isinstance(config, dict):
            config = dict(config)
            config.pop("_target_", None)
            config = CaduceusConfig(**config)
        return SignalGuidedTokenLearnerBiMamba(config, **model_hparams)
    if model_name != "BiMambaMIRNP":
        model_cfg_copy = copy.deepcopy(model_cfg)
        config = model_cfg_copy.get("config")
        if OmegaConf.is_dict(config) and config.get("_target_") is not None:
            model_cfg_copy["config"] = hydra.utils.instantiate(config)
        return utils.instantiate(registry.model, model_cfg_copy)
    model_hparams = OmegaConf.to_container(model_cfg, resolve=True)
    model_hparams.pop("_name_")
    config = model_hparams.pop("config")
    if isinstance(config, dict) and config.get("_target_") is not None:
        config = hydra.utils.instantiate(config)
    return GeneBiMambaMIRNPLocal(config, **model_hparams)


def build_local_task(task_cfg, dataset, model):
    task_hparams = OmegaConf.to_container(task_cfg, resolve=True)
    task_name = task_hparams.pop("_name_")
    if task_name == "gene_expression":
        return GeneExpTaskLocal(dataset=dataset, model=model, **task_hparams)
    if task_name == "extract_rationale":
        return ExtractRationaleTaskLocal(dataset=dataset, model=model, **task_hparams)
    if task_name == "mm_tokenize_0323_gene_pred":
        return MMTokenize0323GenePredTaskLocal(dataset=dataset, model=model, **task_hparams)
    raise NotImplementedError(f"{ORG_NAME} 目前只支持本地 task=gene_expression / extract_rationale / mm_tokenize_0323_gene_pred，收到 {task_name}")

# ==== Lightning 训练模块 ====
class OrgLightningModule(pl.LightningModule):
    def __init__(self, config):
        super().__init__()
        self.save_hyperparameters(config, logger=False)
        self.dataset = SequenceDataset.registry[self.hparams.dataset._name_](**self.hparams.dataset)
        if not self.hparams.train.disable_dataset:
            self.dataset.setup()

        self.model = build_local_model(self.hparams.model)
        self.task = build_local_task(self.hparams.task, dataset=self.dataset, model=self.model)
        self.loss = self.task.loss
        self.loss_val = getattr(self.task, "loss_val", self.task.loss)
        self.metrics_fn = self.task.metrics
        self.val_loader_names: List[str] = []
        self.test_loader_names: List[str] = []
        self.reset_eval_buffers()

    def reset_eval_buffers(self):
        self.all_preds_val, self.all_labels_val = [], []
        self.all_preds_test, self.all_labels_test = [], []
        self.mask_count_val, self.mask_count_test = [], []

    def forward(self, batch):
        return self.task.forward(batch, self.model)

    def device_gather(self, tensor_gather):
        if self.trainer.world_size > 1:
            tensor_gather = self.all_gather(tensor_gather)
            tensor_gather = tensor_gather.reshape(-1, *tensor_gather.shape[2:])
        return tensor_gather

    def _shared_step(self, batch, batch_idx, prefix="train"):
        del batch_idx
        x, y, w = self.forward(batch)
        cur_batch_size = int(y.shape[0]) if torch.is_tensor(y) else len(y)

        loss_fn = self.loss if prefix == "train" else self.loss_val
        loss_dict = loss_fn(x, y, **w)
        total_loss = sum(loss_dict.values())
        metrics = self.metrics_fn(x, y, **w)
        metrics.update(loss_dict)
        metrics["total_loss"] = total_loss
        if "mask" in w:
            metrics["mask_entropy"] = entropy(w["mask"])
        metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}

        self.log_dict(
            metrics,
            prog_bar=True,
            add_dataloader_idx=False,
            sync_dist=True,
            batch_size=cur_batch_size,
        )

        if prefix != "train":
            if "mask" in w:
                avg_mask_count = torch.sum(w["mask"], dim=1)
                avg_mask_count = self.device_gather(avg_mask_count)
                getattr(self, f"mask_count_{prefix.split('/')[0]}").extend(list(avg_mask_count.detach().cpu().numpy()))

            x = self.device_gather(x)
            y = self.device_gather(y)
            getattr(self, f"all_preds_{prefix.split('/')[0]}").extend(list(x.flatten().detach().cpu().numpy()))
            getattr(self, f"all_labels_{prefix.split('/')[0]}").extend(list(y.flatten().detach().cpu().numpy()))

        return total_loss

    def eval_metrics(self, prefix: str):
        all_preds = getattr(self, f"all_preds_{prefix}")
        all_labels = getattr(self, f"all_labels_{prefix}")
        mask_count = getattr(self, f"mask_count_{prefix}")
        if len(all_preds) == 0:
            return {}

        preds = np.asarray(all_preds, dtype=np.float64)
        labels = np.asarray(all_labels, dtype=np.float64)
        finite_mask = np.isfinite(preds) & np.isfinite(labels)
        preds = preds[finite_mask]
        labels = labels[finite_mask]

        if preds.size == 0:
            mse = mae = 1.0
            r_value = peasonr = 0.0
        else:
            mse = mean_squared_error(labels, preds)
            mae = mean_absolute_error(labels, preds)
            if preds.size < 2 or np.allclose(preds, preds[0]) or np.allclose(labels, labels[0]):
                r_value = peasonr = 0.0
            else:
                _, _, r_value, _, _ = stats.linregress(preds, labels)
                peasonr, _ = stats.pearsonr(preds, labels)

        avg_mask_num = float(np.mean(mask_count)) if len(mask_count) > 0 else 0.0
        avg_mask_percent = avg_mask_num / float(self.hparams.dataset.seq_range)
        return {
            f"{prefix}/mse": torch.tensor(mse, dtype=torch.float32),
            f"{prefix}/mae": torch.tensor(mae, dtype=torch.float32),
            f"{prefix}/r_square": torch.tensor(r_value**2, dtype=torch.float32),
            f"{prefix}/peasonr": torch.tensor(peasonr, dtype=torch.float32),
            f"{prefix}/avg_num_mask": torch.tensor(avg_mask_num, dtype=torch.float32),
            f"{prefix}/avg_percent_mask": torch.tensor(avg_mask_percent, dtype=torch.float32),
        }

    def on_train_epoch_start(self):
        self.reset_eval_buffers()

    def on_validation_epoch_start(self):
        self.reset_eval_buffers()

    def on_test_epoch_start(self):
        self.reset_eval_buffers()

    def training_step(self, batch, batch_idx, dataloader_idx=0):
        del dataloader_idx
        loss = self._shared_step(batch, batch_idx, prefix="train")
        self.log_dict(
            {"trainer/epoch": float(self.current_epoch)},
            on_step=False,
            on_epoch=True,
            prog_bar=False,
            add_dataloader_idx=False,
            sync_dist=True,
            batch_size=int(batch[0].shape[0]),
        )
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        prefix = self.val_loader_names[dataloader_idx] if self.val_loader_names else "val"
        return self._shared_step(batch, batch_idx, prefix=prefix)

    def test_step(self, batch, batch_idx, dataloader_idx=0):
        prefix = self.test_loader_names[dataloader_idx] if self.test_loader_names else "test"
        return self._shared_step(batch, batch_idx, prefix=prefix)

    def validation_epoch_end(self, outputs):
        del outputs
        metrics = self.eval_metrics("val")
        self.log_dict(metrics, prog_bar=True, add_dataloader_idx=False, sync_dist=True)

    def test_epoch_end(self, outputs):
        del outputs
        metrics = self.eval_metrics("test")
        self.log_dict(metrics, prog_bar=True, add_dataloader_idx=False, sync_dist=True)

    def configure_optimizers(self):
        if "optimizer_param_grouping" in self.hparams.train:
            add_optimizer_hooks(self.model, **self.hparams.train.optimizer_param_grouping)

        all_params = list(self.parameters())
        params = [p for p in all_params if not hasattr(p, "_optim")]
        optimizer = utils.instantiate(registry.optimizer, self.hparams.optimizer, params)

        optimizer_cfg = copy.deepcopy(self.hparams.optimizer)
        del optimizer_cfg._name_

        hps = [getattr(p, "_optim") for p in all_params if hasattr(p, "_optim")]
        hps = [dict(s) for s in sorted(list(dict.fromkeys(frozenset(hp.items()) for hp in hps)))]
        for hp in hps:
            special_params = [p for p in all_params if getattr(p, "_optim", None) == hp]
            optimizer.add_param_group({"params": special_params, **optimizer_cfg, **hp})

        if self.hparams.train.layer_decay["_name_"] is not None:
            get_num_layer = utils.instantiate(
                registry.layer_decay,
                self.hparams.train.layer_decay["_name_"],
                partial=True,
            )
            layer_wise_groups = {}
            num_max_layers = 0
            for name, p in self.named_parameters():
                layer_id = get_num_layer(name)
                if layer_id not in layer_wise_groups:
                    layer_wise_groups[layer_id] = {
                        "params": [],
                        "lr": None,
                        "weight_decay": self.hparams.optimizer.weight_decay,
                    }
                layer_wise_groups[layer_id]["params"].append(p)
                num_max_layers = max(num_max_layers, layer_id)

            optimizer.param_groups = []
            for layer_id, group in layer_wise_groups.items():
                group["lr"] = self.hparams.optimizer.lr * (
                    self.hparams.train.layer_decay.decay ** (num_max_layers - layer_id)
                )
                optimizer.add_param_group(group)

        if "scheduler" not in self.hparams:
            return optimizer
        lr_scheduler = utils.instantiate(registry.scheduler, self.hparams.scheduler, optimizer)
        scheduler = {
            "scheduler": lr_scheduler,
            "interval": self.hparams.train.interval,
            "monitor": self.hparams.train.monitor,
            "name": "trainer/lr",
        }
        return [optimizer], [scheduler]

    def train_dataloader(self):
        return self.dataset.train_dataloader(**self.hparams.loader)

    def _eval_dataloaders_names(self, loaders, prefix):
        if isinstance(loaders, dict):
            return [f"{prefix}/{k}" if k is not None else prefix for k in loaders.keys()], list(loaders.values())
        if isinstance(loaders, (list, tuple)):
            return [f"{prefix}/{i}" for i in range(len(loaders))], list(loaders)
        return [prefix], [loaders]

    def val_dataloader(self):
        if self.hparams.train.get("use_test_as_val", False):
            val_loaders = self.dataset.test_dataloader(**self.hparams.loader)
        else:
            val_loaders = self.dataset.val_dataloader(**self.hparams.loader)
        self.val_loader_names, val_loaders = self._eval_dataloaders_names(val_loaders, "val")
        return val_loaders

    def test_dataloader(self):
        test_loaders = self.dataset.test_dataloader(**self.hparams.loader)
        self.test_loader_names, test_loaders = self._eval_dataloaders_names(test_loaders, "test")
        return test_loaders


# ==== 时间预算控制 ====
class StepBudgetCallback(pl.Callback):
    def __init__(
        self,
        step_budget: int,
        hard_timeout_seconds: float,
        reference_max_steps: int | None = None,
        stop_reason_label: str = COMPARE_STOP_REASON,
        print_every_n_steps: int = 10,
    ) -> None:
        super().__init__()
        self.step_budget = int(step_budget)
        self.hard_timeout_seconds = float(hard_timeout_seconds)
        self.reference_max_steps = None if reference_max_steps is None else int(reference_max_steps)
        self.stop_reason_label = str(stop_reason_label)
        self.print_every_n_steps = int(print_every_n_steps)
        self.fit_started_at: float | None = None
        self.current_step_started_at: float | None = None
        self.total_training_seconds = 0.0
        self.last_step_seconds = 0.0
        self.last_seen_global_step = 0
        self.timed_steps = 0
        self.stop_reason = ""

    def _maybe_sync(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def on_fit_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        del pl_module
        self.fit_started_at = time.time()
        self.current_step_started_at = None
        self.total_training_seconds = 0.0
        self.last_step_seconds = 0.0
        self.last_seen_global_step = int(trainer.global_step)
        self.timed_steps = 0
        self.stop_reason = ""
        print(
            f"[StepBudget] compare_stop={self.step_budget} steps "
            f"reference_max_steps={self.reference_max_steps if self.reference_max_steps is not None else 'n/a'} "
            f"hard_timeout={self.hard_timeout_seconds:.1f}s"
        )

    def on_train_batch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule, batch: Any, batch_idx: int) -> None:
        del trainer, pl_module, batch, batch_idx
        if self.current_step_started_at is None:
            self._maybe_sync()
            self.current_step_started_at = time.time()

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        del pl_module, outputs, batch, batch_idx
        current_global_step = int(trainer.global_step)
        if current_global_step > self.last_seen_global_step and self.current_step_started_at is not None:
            self._maybe_sync()
            dt = time.time() - self.current_step_started_at
            self.last_step_seconds = dt
            self.current_step_started_at = None
            self.last_seen_global_step = current_global_step
            self.total_training_seconds += dt
            self.timed_steps += 1
            if self.print_every_n_steps > 0 and (
                current_global_step == 1 or current_global_step % self.print_every_n_steps == 0
            ):
                compare_progress = min(current_global_step / self.step_budget, 1.0)
                if self.reference_max_steps and self.reference_max_steps > 0:
                    reference_progress = min(current_global_step / self.reference_max_steps, 1.0)
                else:
                    reference_progress = None
                remaining_steps = max(0, self.step_budget - current_global_step)
                message = (
                    f"[StepBudget] step={current_global_step} compare_progress={compare_progress * 100:.1f}% "
                    f"timed={self.total_training_seconds:.1f}s remaining_steps={remaining_steps} "
                    f"step_dt={dt:.3f}s"
                )
                if reference_progress is not None:
                    message += f" reference_progress={reference_progress * 100:.1f}%"
                print(message)
            if current_global_step >= self.step_budget:
                self.stop_reason = self.stop_reason_label
                trainer.should_stop = True

        if self.fit_started_at is not None and (time.time() - self.fit_started_at) >= self.hard_timeout_seconds:
            self.stop_reason = "hard_timeout_reached"
            trainer.should_stop = True

    def summary(self) -> Dict[str, float | str]:
        total_seconds = 0.0 if self.fit_started_at is None else max(0.0, time.time() - self.fit_started_at)
        return {
            "training_seconds": float(self.total_training_seconds),
            "total_seconds": float(total_seconds),
            "last_step_seconds": float(self.last_step_seconds),
            "num_steps": int(self.last_seen_global_step),
            "timed_steps": int(self.timed_steps),
            "stop_reason": self.stop_reason or (self.stop_reason_label if self.last_seen_global_step >= self.step_budget else "finished"),
        }


# ==== trainer 与训练执行 ====
def create_trainer(config, extra_callbacks: List[pl.Callback] | None = None):
    log = src.utils.train.get_logger(__name__)
    callbacks: List[pl.Callback] = []
    logger = None

    if config.get("wandb") is not None:
        logger = CustomWandbLogger(
            config=utils.to_dict(config, recursive=True),
            settings=wandb.Settings(start_method="fork"),
            **config.wandb,
        )

    if "callbacks" in config:
        for _name_, callback in config.callbacks.items():
            if config.get("wandb") is None and _name_ in ["learning_rate_monitor"]:
                continue
            log.info("Instantiating callback <%s>", registry.callbacks[_name_])
            callback._name_ = _name_
            callbacks.append(utils.instantiate(registry.callbacks, callback))

    if extra_callbacks:
        callbacks.extend(extra_callbacks)

    n_devices = config.trainer.get("devices", 1)
    if isinstance(n_devices, Sequence) and not isinstance(n_devices, str):
        n_devices = len(n_devices)
    if n_devices > 1 and config.trainer.get("strategy", None) is None:
        config.trainer.strategy = dict(
            _target_="pytorch_lightning.strategies.DDPStrategy",
            find_unused_parameters=False,
            gradient_as_bucket_view=True,
        )

    micro_batch_size = int(config.dataset.get("batch_size", 1))
    trainer_devices = config.trainer.get("devices", 1)
    if isinstance(trainer_devices, Sequence) and not isinstance(trainer_devices, str):
        trainer_device_count = len(trainer_devices)
    else:
        trainer_device_count = int(trainer_devices)
    trainer_num_nodes = int(config.trainer.get("num_nodes", 1))
    accumulate_grad_batches = int(config.trainer.get("accumulate_grad_batches", 1))
    effective_global_batch_size = micro_batch_size * trainer_device_count * trainer_num_nodes * accumulate_grad_batches
    configured_global_batch_size = config.train.get("global_batch_size", None)
    log.info(
        "Batch setup | micro_batch=%s devices=%s nodes=%s accumulate_grad_batches=%s "
        "effective_global_batch=%s configured_global_batch=%s",
        micro_batch_size,
        trainer_device_count,
        trainer_num_nodes,
        accumulate_grad_batches,
        effective_global_batch_size,
        configured_global_batch_size,
    )

    raw_val_check_interval = config.trainer.get("val_check_interval", None)
    val_interval_mode = "native"
    val_every_n_global_steps = None
    if (
        raw_val_check_interval is not None
        and not isinstance(raw_val_check_interval, bool)
        and (
            isinstance(raw_val_check_interval, Integral)
            or (
                isinstance(raw_val_check_interval, float)
                and raw_val_check_interval >= 1
                and float(raw_val_check_interval).is_integer()
            )
        )
    ):
        val_every_n_global_steps = int(raw_val_check_interval)
        callbacks.append(ValEveryNGlobalSteps(val_every_n_global_steps))
        config.trainer.val_check_interval = 1.0
        config.trainer.check_val_every_n_epoch = 10**9
        val_interval_mode = "global_step"

    log.info(
        "Validation interval setup | val_check_interval_raw=%s val_check_interval_mode=%s "
        "val_every_n_global_steps=%s lightning_val_check_interval=%s "
        "check_val_every_n_epoch=%s accumulate_grad_batches=%s",
        raw_val_check_interval,
        val_interval_mode,
        val_every_n_global_steps,
        config.trainer.get("val_check_interval", None),
        config.trainer.get("check_val_every_n_epoch", None),
        accumulate_grad_batches,
    )
    log.info("Instantiating trainer <%s>", config.trainer._target_)
    return hydra.utils.instantiate(config.trainer, callbacks=callbacks, logger=logger)


def run_training(config) -> Dict[str, Any]:
    log = src.utils.train.get_logger(__name__)
    if config.train.seed is not None:
        pl.seed_everything(config.train.seed, workers=True)

    if config.train.single_CV:
        config.dataset.k_fold = int(config.train.single_CV)

    budget_callback = StepBudgetCallback(
        step_budget=COMPARE_STOP_STEP,
        hard_timeout_seconds=HARD_TIMEOUT_SECONDS,
        reference_max_steps=TRAIN_MAX_STEPS,
        stop_reason_label=COMPARE_STOP_REASON,
        print_every_n_steps=TREND_PRINT_EVERY,
    )
    trainer = create_trainer(config, extra_callbacks=[budget_callback])
    model = OrgLightningModule(config)

    if config.train.get("pretrained_model_path", None) is not None:
        model = OrgLightningModule.load_from_checkpoint(
            config.train.pretrained_model_path,
            config=config,
            strict=config.train.pretrained_model_strict_load,
        )

    if config.train.validate_at_start:
        log.info("Running validation before training")
        trainer.validate(model)

    log.info("%s %s", f"{config.train.ckpt=}", f"{fsspec_exists(config.train.ckpt)=}")
    if config.train.ckpt is not None and fsspec_exists(config.train.ckpt):
        trainer.fit(model, ckpt_path=config.train.ckpt)
    else:
        trainer.fit(model)

    best_val_ckpt = None
    checkpoint_callback = getattr(trainer, "checkpoint_callback", None)
    if checkpoint_callback is not None:
        callback_best = getattr(checkpoint_callback, "best_model_path", "")
        if callback_best and fsspec_exists(callback_best):
            best_val_ckpt = callback_best

    if best_val_ckpt is None and config.train.ckpt is not None and fsspec_exists(config.train.ckpt):
        best_val_ckpt = config.train.ckpt

    if best_val_ckpt is None:
        fallback_path = os.path.join(
            model.hparams.callbacks.model_checkpoint.dirpath,
            f"{model.hparams.callbacks.model_checkpoint.filename}.ckpt",
        )
        if fsspec_exists(fallback_path):
            best_val_ckpt = fallback_path

    eval_config = copy.deepcopy(config)
    eval_config.trainer.limit_val_batches = EVAL_LIMIT_VAL_BATCHES
    eval_config.trainer.limit_test_batches = EVAL_LIMIT_TEST_BATCHES
    eval_config.trainer.devices = 1
    if "strategy" in eval_config.get("trainer", {}):
        del eval_config["trainer"]["strategy"]

    eval_model = OrgLightningModule(eval_config)
    eval_trainer = create_trainer(eval_config)
    if best_val_ckpt is not None:
        val_outputs = eval_trainer.validate(eval_model, ckpt_path=best_val_ckpt)
        test_outputs = eval_trainer.test(eval_model, ckpt_path=best_val_ckpt)
    else:
        val_outputs = eval_trainer.validate(eval_model)
        test_outputs = eval_trainer.test(eval_model)

    summary = budget_callback.summary()
    summary["final_val"] = average_result_list(val_outputs)
    summary["final_test"] = average_result_list(test_outputs)
    summary["best_val_ckpt"] = best_val_ckpt or ""
    summary["peak_vram_mb"] = (
        float(torch.cuda.max_memory_allocated() / 1024 / 1024) if torch.cuda.is_available() else 0.0
    )
    return summary


# ==== 结果记录 ====
def append_results(path: Path, row: Dict[str, object]) -> None:
    fieldnames = [
        "case_name",
        "model_name",
        "commit",
        "run_name",
        "run_dir",
        "status",
        "val_mse",
        "test_mse",
        "test_mae",
        "test_pearson",
        "training_seconds",
        "total_seconds",
        "peak_vram_gb",
        "num_steps",
        "stop_reason",
        "gm12878_val_mse",
        "gm12878_test_mse",
        "gm12878_test_mae",
        "gm12878_test_pearson",
        "k562_val_mse",
        "k562_test_mse",
        "k562_test_mae",
        "k562_test_pearson",
        "dualcell_gate_pass",
        "dualcell_gate_reason",
        "dualcell_worst_mse_ratio",
        "dualcell_worst_mae_ratio",
        "dualcell_worst_pearson_ratio",
        "notes",
        "command",
    ]
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


# ==== 单实验入口 ====
def run_single_cell_experiment(
    *,
    cell_type: str,
    parent_run_name: str,
    parent_run_dir: Path,
    command_str: str,
) -> Dict[str, object]:
    cell_run_name = f"{parent_run_name}_{cell_type.lower()}"
    cell_run_dir = ensure_dir(parent_run_dir / cell_type.lower())
    overrides = experiment_overrides(cell_type=cell_type, run_name=cell_run_name, run_dir=cell_run_dir)

    row: Dict[str, object] = {
        "cell_type": cell_type,
        "case_name": CASE_NAME,
        "model_name": current_model_name_for_results(),
        "commit": current_commit(),
        "run_name": cell_run_name,
        "run_dir": str(cell_run_dir),
        "status": "pending",
        "notes": EXPERIMENT_NOTES,
        "command": command_str,
    }

    (cell_run_dir / "run_command.sh").write_text("#!/usr/bin/env bash\n" + command_str + "\n", encoding="utf-8")
    (cell_run_dir / "org_overrides.json").write_text(
        json.dumps(
            {
                "cell_type": cell_type,
                "base_overrides": base_overrides_for_cell(cell_type),
                "model_overrides": MODEL_OVERRIDES,
                "final_overrides": overrides,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    try:
        register_resolvers()
        config = compose_cfg(overrides)
        with pushd(cell_run_dir):
            env_wandb_dir = os.environ.get("WANDB_DIR")
            os.environ["WANDB_DIR"] = str(cell_run_dir / "wandb")
            try:
                config = utils.train.process_config(config)
                utils.train.print_config(config, resolve=True)
                summary = run_training(config)
            finally:
                if env_wandb_dir is None:
                    os.environ.pop("WANDB_DIR", None)
                else:
                    os.environ["WANDB_DIR"] = env_wandb_dir
    except Exception:
        row["status"] = "failed"
        (cell_run_dir / "failure_trace.txt").write_text(traceback.format_exc(), encoding="utf-8")
    else:
        row["status"] = "ok"
        final_val = summary.get("final_val", {}) if isinstance(summary, dict) else {}
        final_test = summary.get("final_test", {}) if isinstance(summary, dict) else {}
        row["val_mse"] = final_val.get("val/mse")
        row["test_mse"] = final_test.get("test/mse")
        row["test_mae"] = final_test.get("test/mae")
        row["test_pearson"] = final_test.get("test/peasonr")
        row["training_seconds"] = summary.get("training_seconds")
        row["total_seconds"] = summary.get("total_seconds")
        row["peak_vram_gb"] = (
            float(summary["peak_vram_mb"]) / 1024.0 if summary.get("peak_vram_mb") is not None else None
        )
        row["num_steps"] = summary.get("num_steps")
        row["stop_reason"] = summary.get("stop_reason")
        (cell_run_dir / "experiment_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        quick_metrics_path = cell_run_dir / "quick_loss_metrics.json"
        if quick_metrics_path.exists():
            try:
                existing = json.loads(quick_metrics_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
                existing["final_val"] = final_val
            existing["final_test"] = final_test
            existing["step_budget"] = {
                "compare_stop_step": COMPARE_STOP_STEP,
                "reference_max_steps": TRAIN_MAX_STEPS,
                "training_seconds": summary.get("training_seconds"),
                "total_seconds": summary.get("total_seconds"),
                "num_steps": summary.get("num_steps"),
                "stop_reason": summary.get("stop_reason"),
                "peak_vram_mb": summary.get("peak_vram_mb"),
            }
            existing["cell_type"] = cell_type
            quick_metrics_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        if wandb.run is not None:
            wandb.finish()
    return row


def child_cell_failure_row(
    *,
    cell_type: str,
    parent_run_name: str,
    parent_run_dir: Path,
    command_str: str,
    assigned_gpu: int,
    reason: str,
) -> Dict[str, object]:
    cell_run_name = f"{parent_run_name}_{cell_type.lower()}"
    cell_run_dir = parent_run_dir / cell_type.lower()
    return {
        "cell_type": cell_type,
        "case_name": CASE_NAME,
        "model_name": current_model_name_for_results(),
        "commit": current_commit(),
        "run_name": cell_run_name,
        "run_dir": str(cell_run_dir),
        "status": "failed",
        "notes": EXPERIMENT_NOTES,
        "command": command_str,
        "stop_reason": reason,
        "assigned_gpu": assigned_gpu,
    }


def load_child_cell_row(
    *,
    cell_type: str,
    parent_run_name: str,
    parent_run_dir: Path,
    command_str: str,
    assigned_gpu: int,
    row_path: Path,
    returncode: int,
) -> Dict[str, object]:
    if row_path.exists():
        try:
            row = json.loads(row_path.read_text(encoding="utf-8"))
        except Exception:
            row = child_cell_failure_row(
                cell_type=cell_type,
                parent_run_name=parent_run_name,
                parent_run_dir=parent_run_dir,
                command_str=command_str,
                assigned_gpu=assigned_gpu,
                reason=f"row_json_parse_failed:returncode={returncode}",
            )
        else:
            row["assigned_gpu"] = assigned_gpu
            if returncode != 0 and row.get("status") == "ok":
                row["status"] = "failed"
                row["stop_reason"] = f"child_returncode_{returncode}"
        return row
    return child_cell_failure_row(
        cell_type=cell_type,
        parent_run_name=parent_run_name,
        parent_run_dir=parent_run_dir,
        command_str=command_str,
        assigned_gpu=assigned_gpu,
        reason=f"missing_row_json:returncode={returncode}",
    )


def launch_parallel_cell_runs(
    *,
    parent_run_name: str,
    parent_run_dir: Path,
    command_str: str,
    assigned_gpus: Sequence[int],
) -> Tuple[List[Dict[str, object]], List[int]]:
    child_processes: List[Dict[str, object]] = []

    try:
        for cell_type, assigned_gpu in zip(CELL_TYPES, assigned_gpus):
            cell_run_dir = ensure_dir(parent_run_dir / cell_type.lower())
            row_path = cell_run_dir / "cell_row.json"
            log_path = cell_run_dir / "run_parallel.log"
            child_cmd = [
                sys.executable,
                str(ORG_DIR / "train.py"),
                "--cell-type",
                cell_type,
                "--parent-run-name",
                parent_run_name,
                "--parent-run-dir",
                str(parent_run_dir),
                "--command-str",
                command_str,
                "--cell-row-output",
                str(row_path),
                "--assigned-gpu",
                str(assigned_gpu),
            ]
            child_env = os.environ.copy()
            child_env["CUDA_VISIBLE_DEVICES"] = str(assigned_gpu)
            log_fh = log_path.open("w", encoding="utf-8")
            process = subprocess.Popen(
                child_cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                text=True,
                env=child_env,
            )
            child_processes.append(
                {
                    "cell_type": cell_type,
                    "assigned_gpu": assigned_gpu,
                    "row_path": row_path,
                    "log_path": log_path,
                    "process": process,
                    "log_fh": log_fh,
                }
            )

        for child in child_processes:
            child["returncode"] = int(child["process"].wait())
    except Exception:
        for child in child_processes:
            process = child.get("process")
            if process is not None and process.poll() is None:
                process.terminate()
        raise
    finally:
        for child in child_processes:
            log_fh = child.get("log_fh")
            if log_fh is not None:
                log_fh.close()

    cell_rows: List[Dict[str, object]] = []
    for child in child_processes:
        cell_rows.append(
            load_child_cell_row(
                cell_type=str(child["cell_type"]),
                parent_run_name=parent_run_name,
                parent_run_dir=parent_run_dir,
                command_str=command_str,
                assigned_gpu=int(child["assigned_gpu"]),
                row_path=Path(child["row_path"]),
                returncode=int(child.get("returncode", 1)),
            )
        )
    return cell_rows, assigned_gpus


def aggregate_dual_cell_row(
    *,
    run_name: str,
    run_dir: Path,
    command_str: str,
    cell_rows: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    cell_baselines = resolve_cell_baselines(ORG_DIR / "results.tsv")
    cell_key_map = {
        "GM12878": "gm12878",
        "K562": "k562",
    }

    def metric_value(cell_row: Dict[str, object], key: str) -> Optional[float]:
        value = cell_row.get(key)
        if value in (None, ""):
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def ratio(value: Optional[float], baseline: float) -> Optional[float]:
        if value is None or baseline == 0:
            return None
        return float(value) / float(baseline)

    row: Dict[str, object] = {
        "case_name": CASE_NAME,
        "model_name": current_model_name_for_results(),
        "commit": current_commit(),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "status": "failed",
        "notes": EXPERIMENT_NOTES + "；results.tsv 主列写双细胞最差值；必须 GM12878 与 K562 各自同时优于各自 baseline 才算过线",
        "command": command_str,
        "dualcell_gate_pass": "false",
        "dualcell_gate_reason": "dual_cell_run_failed",
    }

    if not cell_rows:
        return row

    if not all(cell_row.get("status") == "ok" for cell_row in cell_rows):
        row["stop_reason"] = "dual_cell_run_failed"
        return row

    row["status"] = "ok"
    row["training_seconds"] = max_metric(cell_row.get("training_seconds") for cell_row in cell_rows)
    row["total_seconds"] = max_metric(cell_row.get("total_seconds") for cell_row in cell_rows)

    peak_values = [cell_row.get("peak_vram_gb") for cell_row in cell_rows if cell_row.get("peak_vram_gb") not in (None, "")]
    if peak_values:
        row["peak_vram_gb"] = max(float(value) for value in peak_values)

    step_values = [cell_row.get("num_steps") for cell_row in cell_rows if cell_row.get("num_steps") not in (None, "")]
    if step_values:
        row["num_steps"] = int(sum(int(value) for value in step_values))

    stop_reasons = [str(cell_row.get("stop_reason", "")) for cell_row in cell_rows]
    if stop_reasons and len(set(stop_reasons)) == 1:
        row["stop_reason"] = f"dual_cell::{stop_reasons[0]}"
    else:
        row["stop_reason"] = "dual_cell::" + ";".join(stop_reasons)

    gate_failures: List[str] = []
    val_mse_values: List[float] = []
    test_mse_values: List[float] = []
    test_mae_values: List[float] = []
    test_pearson_values: List[float] = []
    worst_mse_ratio: Optional[float] = None
    worst_mae_ratio: Optional[float] = None
    worst_pearson_ratio: Optional[float] = None

    for cell_row in cell_rows:
        cell_type = str(cell_row.get("cell_type", ""))
        cell_key = cell_key_map.get(cell_type)
        if cell_key is None:
            continue

        val_mse = metric_value(cell_row, "val_mse")
        test_mse = metric_value(cell_row, "test_mse")
        test_mae = metric_value(cell_row, "test_mae")
        test_pearson = metric_value(cell_row, "test_pearson")

        row[f"{cell_key}_val_mse"] = val_mse
        row[f"{cell_key}_test_mse"] = test_mse
        row[f"{cell_key}_test_mae"] = test_mae
        row[f"{cell_key}_test_pearson"] = test_pearson

        if val_mse is not None:
            val_mse_values.append(val_mse)
        if test_mse is not None:
            test_mse_values.append(test_mse)
        if test_mae is not None:
            test_mae_values.append(test_mae)
        if test_pearson is not None:
            test_pearson_values.append(test_pearson)

        baseline = cell_baselines.get(cell_type, {})
        mse_ratio = ratio(test_mse, float(baseline.get("test_mse", 0.0)))
        mae_ratio = ratio(test_mae, float(baseline.get("test_mae", 0.0)))
        pearson_ratio = ratio(test_pearson, float(baseline.get("test_pearson", 0.0)))
        if mse_ratio is not None:
            worst_mse_ratio = mse_ratio if worst_mse_ratio is None else max(worst_mse_ratio, mse_ratio)
        if mae_ratio is not None:
            worst_mae_ratio = mae_ratio if worst_mae_ratio is None else max(worst_mae_ratio, mae_ratio)
        if pearson_ratio is not None:
            worst_pearson_ratio = pearson_ratio if worst_pearson_ratio is None else min(worst_pearson_ratio, pearson_ratio)

        failures: List[str] = []
        baseline_test_mse = baseline.get("test_mse")
        baseline_test_mae = baseline.get("test_mae")
        baseline_test_pearson = baseline.get("test_pearson")
        if test_mse is None or baseline_test_mse is None or not (test_mse < float(baseline_test_mse)):
            failures.append("test_mse")
        if test_mae is None or baseline_test_mae is None or not (test_mae < float(baseline_test_mae)):
            failures.append("test_mae")
        if test_pearson is None or baseline_test_pearson is None or not (test_pearson > float(baseline_test_pearson)):
            failures.append("test_pearson")
        if failures:
            gate_failures.append(f"{cell_type}:{','.join(failures)}")

    if val_mse_values:
        row["val_mse"] = max(val_mse_values)
    if test_mse_values:
        row["test_mse"] = max(test_mse_values)
    if test_mae_values:
        row["test_mae"] = max(test_mae_values)
    if test_pearson_values:
        row["test_pearson"] = min(test_pearson_values)

    row["dualcell_worst_mse_ratio"] = worst_mse_ratio
    row["dualcell_worst_mae_ratio"] = worst_mae_ratio
    row["dualcell_worst_pearson_ratio"] = worst_pearson_ratio
    if gate_failures:
        row["dualcell_gate_pass"] = "false"
        row["dualcell_gate_reason"] = ";".join(gate_failures)
    else:
        row["dualcell_gate_pass"] = "true"
        row["dualcell_gate_reason"] = "pass"
    return row


def run_experiment(*, dry_run: bool) -> Dict[str, object]:
    run_root = ensure_dir(outputs_root() / ORG_NAME)
    run_name = f"{slugify(ORG_NAME)}_{slugify(CASE_NAME)}_{now_stamp()}"
    run_dir = run_root / run_name
    cmd = [sys.executable, str(ORG_DIR / "train.py")]
    command_str = " ".join(shlex.quote(part) for part in cmd)

    row: Dict[str, object] = {
        "case_name": CASE_NAME,
        "model_name": current_model_name_for_results(),
        "commit": current_commit(),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "status": "dry_run" if dry_run else "pending",
        "notes": EXPERIMENT_NOTES + "；一次实验会并行跑 GM12878 与 K562 两个细胞系；results.tsv 主列写双细胞最差值；只有两个细胞各自都优于各自 baseline 才算过线",
        "command": command_str,
    }
    if dry_run:
        return row

    ensure_dir(run_dir)
    (run_dir / "run_command.sh").write_text("#!/usr/bin/env bash\n" + command_str + "\n", encoding="utf-8")
    try:
        assigned_gpus = select_parallel_gpu_indices(len(CELL_TYPES))
    except Exception as exc:
        row["status"] = "failed"
        row["stop_reason"] = "parallel_gpu_unavailable"
        row["dualcell_gate_pass"] = "false"
        row["dualcell_gate_reason"] = "parallel_gpu_unavailable"
        row["notes"] = EXPERIMENT_NOTES + f"；并行双卡启动失败：{exc}"
        return row

    (run_dir / "org_overrides.json").write_text(
        json.dumps(
            {
                "cell_types": list(CELL_TYPES),
                "execution_mode": "dual_cell_parallel_two_gpu",
                "assigned_gpus": assigned_gpus,
                "base_overrides_template": BASE_OVERRIDES_TEMPLATE,
                "model_overrides": MODEL_OVERRIDES,
                "training_plan": {
                    "reference_max_steps": TRAIN_MAX_STEPS,
                    "compare_stop_step": COMPARE_STOP_STEP,
                    "scheduler_t_initial": LONGRUN_SCHEDULER_T_INITIAL,
                    "scheduler_warmup_t": LONGRUN_SCHEDULER_WARMUP_T,
                    "scheduler_lr_min": LONGRUN_SCHEDULER_LR_MIN,
                    "val_check_interval": TRAIN_VAL_CHECK_INTERVAL,
                },
                "comparison_rule": {
                    "summary_columns": {
                        "val_mse": "worst_cell_max",
                        "test_mse": "worst_cell_max",
                        "test_mae": "worst_cell_max",
                        "test_pearson": "worst_cell_min",
                    },
                    "gate": "GM12878 与 K562 各自同时满足 test_mse 更低、test_mae 更低、test_pearson 更高",
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    try:
        cell_rows, _ = launch_parallel_cell_runs(
            parent_run_name=run_name,
            parent_run_dir=run_dir,
            command_str=command_str,
            assigned_gpus=assigned_gpus,
        )
    except Exception as exc:
        row["status"] = "failed"
        row["stop_reason"] = "parallel_launch_failed"
        row["dualcell_gate_pass"] = "false"
        row["dualcell_gate_reason"] = "parallel_launch_failed"
        row["notes"] = EXPERIMENT_NOTES + f"；并行子进程启动或等待失败：{exc}"
        (run_dir / "failure_trace.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return row

    cell_baselines = resolve_cell_baselines(ORG_DIR / "results.tsv")
    row = aggregate_dual_cell_row(run_name=run_name, run_dir=run_dir, command_str=command_str, cell_rows=cell_rows)
    (run_dir / "experiment_summary.json").write_text(
        json.dumps(
            {
                "execution_mode": "dual_cell_parallel_two_gpu",
                "assigned_gpus": assigned_gpus,
                "aggregation": "worst_cell",
                "cell_types": list(CELL_TYPES),
                "cell_baselines": cell_baselines,
                "training_plan": {
                    "reference_max_steps": TRAIN_MAX_STEPS,
                    "compare_stop_step": COMPARE_STOP_STEP,
                    "scheduler_t_initial": LONGRUN_SCHEDULER_T_INITIAL,
                    "scheduler_warmup_t": LONGRUN_SCHEDULER_WARMUP_T,
                    "scheduler_lr_min": LONGRUN_SCHEDULER_LR_MIN,
                    "val_check_interval": TRAIN_VAL_CHECK_INTERVAL,
                },
                "comparison_rule": {
                    "summary_columns": "results.tsv 主列写双细胞最差值，不做算术平均",
                    "gate": "GM12878 与 K562 各自同时满足 test_mse 更低、test_mae 更低、test_pearson 更高",
                },
                "aggregate_row": row,
                "per_cell": cell_rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return row


def main() -> int:
    args = parse_args()
    if args.cell_type is not None:
        missing_args = [
            name
            for name, value in [
                ("--parent-run-name", args.parent_run_name),
                ("--parent-run-dir", args.parent_run_dir),
                ("--command-str", args.command_str),
                ("--cell-row-output", args.cell_row_output),
            ]
            if not value
        ]
        if missing_args:
            raise SystemExit(f"缺少子进程必要参数：{', '.join(missing_args)}")
        row = run_single_cell_experiment(
            cell_type=args.cell_type,
            parent_run_name=str(args.parent_run_name),
            parent_run_dir=Path(str(args.parent_run_dir)),
            command_str=str(args.command_str),
        )
        if args.assigned_gpu is not None:
            row["assigned_gpu"] = int(args.assigned_gpu)
        Path(str(args.cell_row_output)).write_text(json.dumps(row, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[{row['case_name']}:{args.cell_type}] status={row['status']} "
            f"val_mse={format_metric(row.get('val_mse'))} "
            f"test_mse={format_metric(row.get('test_mse'))} "
            f"test_mae={format_metric(row.get('test_mae'))} "
            f"test_pearson={format_metric(row.get('test_pearson'))} "
            f"assigned_gpu={args.assigned_gpu if args.assigned_gpu is not None else 'n/a'}"
        )
        return 0 if row.get("status") == "ok" else 1

    row = run_experiment(dry_run=args.dry_run)
    print(
        f"[{row['case_name']}] status={row['status']} "
        f"val_mse={format_metric(row.get('val_mse'))} "
        f"test_mse={format_metric(row.get('test_mse'))} "
        f"test_mae={format_metric(row.get('test_mae'))} "
        f"test_pearson={format_metric(row.get('test_pearson'))} "
        f"dualcell_gate_pass={row.get('dualcell_gate_pass', '')}"
    )
    if not args.dry_run:
        append_results(ORG_DIR / "results.tsv", row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

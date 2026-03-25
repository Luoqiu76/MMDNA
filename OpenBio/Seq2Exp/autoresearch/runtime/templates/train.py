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
from dataclasses import dataclass, field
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
from transformers import AutoModelForMaskedLM

import src.tasks.metrics as task_metrics
import src.utils as utils
import src.utils.train
from autoresearch.runtime.metrics import summarize_case
from autoresearch.runtime.parser import parse_quick_metrics
from autoresearch.runtime.utils import ensure_dir, now_stamp, outputs_root, slugify
from src.callbacks.validation import ValEveryNGlobalSteps
from src.dataloaders import SequenceDataset
from src.utils import registry
from src.utils.config import instantiate as cfg_instantiate, to_list as cfg_to_list
from src.utils.optim_groups import add_optimizer_hooks


ORG_NAME = ORG_DIR.name
CONFIG_DIR = SEQ2EXP_ROOT / "configs"
CONFIG_NAME = "config"

TIME_BUDGET_SECONDS = 300.0
WARMUP_GLOBAL_STEPS = 10
HARD_TIMEOUT_SECONDS = 600.0
TRAIN_MAX_STEPS = 200
TRAIN_LIMIT_TRAIN_BATCHES = 200
TRAIN_VAL_CHECK_INTERVAL = 10
FIT_LIMIT_VAL_BATCHES = 0.1
EVAL_LIMIT_VAL_BATCHES = 0.1
EVAL_LIMIT_TEST_BATCHES = 0.1
TREND_WINDOW_SIZE = 20
TREND_NUM_BINS = 10
TREND_PRINT_EVERY = 10

BASE_OVERRIDES = [
    "experiment=hg38/gene_express",
    "train.single_CV=11",
    "dataset.expr_type=CAGE",
    "dataset.cell_type=GM12878",
    "dataset.data_folder=/data1/ytshi/GeneExp",
    "dataset.seq_range=20000",
    "dataset.batch_size=1",
    "dataset.batch_size_eval=1",
    "wandb.mode=offline",
    "train.use_test_as_val=true",
]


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


@dataclass
class ExperimentCase:
    case_name: str
    model_name: str
    overrides: List[str] = field(default_factory=list)
    notes: str = ""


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


def build_cases() -> list[ExperimentCase]:
    return [
        ExperimentCase(
            case_name="baseline_bimamba_20k",
            model_name="gene_express_bimamba_MI_RNP",
            overrides=[
                "task=extract_rationale",
                "task.loss.kl_loss_weight=0.01",
                "model.config.prior_scale_factor=10.0",
                "model.config.marginal_mean=0.1",
                "model.config.beta_min=1",
            ],
            notes="20k 序列长度下的 baseline 时间预算基线",
        ),
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Autoresearch org runner: {ORG_NAME}")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--python-bin", type=str, default=sys.executable)
    parser.add_argument("--case", action="append", default=[], help="只运行指定 case_name，可重复传入")
    return parser.parse_args()


def select_cases(case_names: List[str]) -> List[ExperimentCase]:
    all_cases = build_cases()
    if not case_names:
        return all_cases
    wanted = set(case_names)
    selected = [case for case in all_cases if case.case_name in wanted]
    missing = sorted(wanted - {case.case_name for case in selected})
    if missing:
        raise SystemExit(f"未找到这些 case: {', '.join(missing)}")
    return selected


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


def case_overrides(case: ExperimentCase, run_name: str, run_dir: Path) -> List[str]:
    return list(BASE_OVERRIDES) + [f"model={case.model_name}"] + list(case.overrides) + build_experiment_overrides(
        run_name=run_name, run_dir=run_dir
    )


def current_commit() -> str:
    try:
        git_root = SEQ2EXP_ROOT.parents[1]
        return subprocess.check_output(["git", "-C", str(git_root), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def average_result_list(outputs: List[Dict[str, float]]) -> Dict[str, float]:
    averaged = defaultdict(float)
    for result_dict in outputs:
        for key, value in result_dict.items():
            averaged[key] += value
    if outputs:
        for key in averaged:
            averaged[key] /= len(outputs)
    return dict(averaged)


def entropy(mask: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    return (-mask * torch.log(mask + eps) - (1 - mask) * torch.log(1 - mask + eps)).mean()


def smooth_max(tensor: torch.Tensor, window_size: int) -> torch.Tensor:
    tensor = tensor.unsqueeze(1)
    return F.max_pool1d(tensor, kernel_size=window_size, stride=1, padding=(window_size - 1) // 2).squeeze(1)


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
        self.prior_dists = []
        for i in range(prior_signal.shape[-1]):
            cur_alpha = (prior_signal[..., i] + self.config.beta_min) * self.config.prior_scale_factor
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
            if self.config.gen_signal:
                inputs_embeds = seq_input_embeds + signal_input_embeds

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
        self.prior_dists = []
        for i in range(prior_signal.shape[-1]):
            cur_alpha = (prior_signal[..., i] + self.config.beta_min) * self.config.prior_scale_factor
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
            inputs_embeds_enc = seq_input_embeds + signal_input_embeds
            if self.config.gen_signal or self.config.enc_prd_ps:
                inputs_embeds = seq_input_embeds + signal_input_embeds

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
            z_dist = self.z_distribution if self.config.decouple_x else self.post_distributions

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


def _compute_stride(span_size: int, stride_ratio: float) -> int:
    return max(1, int(round(span_size * stride_ratio)))


def _compute_span_starts(sequence_length: int, span_size: int, stride_ratio: float) -> List[int]:
    if sequence_length <= span_size:
        return [0]
    stride = _compute_stride(span_size, stride_ratio)
    starts = list(range(0, sequence_length - span_size + 1, stride))
    last_start = sequence_length - span_size
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def _to_int(value: Any, default: int) -> int:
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
    if model_cfg is None:
        return "caduceus", default_layers, default_d_model
    model_name = model_cfg.get("_name_", None)
    if model_name not in {"GeneExpBiMamba", "GeneExpMamba", "BiMambaMIRNP"}:
        raise ValueError(f"当前仅支持从 GeneExpBiMamba/GeneExpMamba/BiMambaMIRNP 解析 backbone，收到: {model_name}")
    cfg = model_cfg.get("config", {}) or {}
    resolved_layers = _to_int(cfg.get("n_layer", cfg.get("enc_n_layer", default_layers)), default_layers)
    resolved_d_model = _to_int(cfg.get("d_model", default_d_model), default_d_model)
    return "caduceus", resolved_layers, resolved_d_model


class FeedForwardBlock(nn.Module):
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
    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.query_norm = nn.LayerNorm(d_model)
        self.context_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.out_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = FeedForwardBlock(d_model=d_model, mlp_ratio=4, dropout=dropout)

    def forward(self, latents: torch.Tensor, context: torch.Tensor):
        attn_out, _ = self.cross_attn(
            query=self.query_norm(latents),
            key=self.context_norm(context),
            value=self.context_norm(context),
            need_weights=False,
        )
        latents = latents + self.out_dropout(attn_out)
        latents = latents + self.ff(self.ff_norm(latents))
        return latents


class SelfAttentionBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.attn_norm = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, num_heads, dropout=dropout, batch_first=True)
        self.out_dropout = nn.Dropout(dropout)
        self.ff_norm = nn.LayerNorm(d_model)
        self.ff = FeedForwardBlock(d_model=d_model, mlp_ratio=4, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.self_attn(
            query=self.attn_norm(x),
            key=self.attn_norm(x),
            value=self.attn_norm(x),
            need_weights=False,
        )
        x = x + self.out_dropout(attn_out)
        x = x + self.ff(self.ff_norm(x))
        return x


class GenomicBackboneLocal(nn.Module):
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
            raise NotImplementedError(backbone_name)
        self.seq_in_dim = seq_in_dim
        self.epi_in_dim = epi_in_dim
        self.d_model = d_model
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
        fused_inputs = torch.cat([sequence, epi], dim=-1)
        inputs_embeds = self.input_dropout(self.input_norm(self.input_layer(fused_inputs)))
        hidden_states = self.backbone(
            input_ids=None,
            inputs_embeds=inputs_embeds,
            output_hidden_states=False,
            return_dict=False,
        )
        return self.output_norm(hidden_states)


class LatentTokenAggregatorLocal(nn.Module):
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
        self.latent_tokens = nn.Parameter(torch.randn(num_latent_tokens, d_model) * (d_model ** -0.5))
        self.cross_blocks = nn.ModuleList(
            [CrossAttentionBlock(d_model=d_model, num_heads=num_heads, dropout=dropout) for _ in range(cross_attention_layers)]
        )
        self.self_blocks = nn.ModuleList(
            [SelfAttentionBlock(d_model=d_model, num_heads=num_heads, dropout=dropout) for _ in range(self_attention_layers)]
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(self, span_embeddings: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, List[torch.Tensor]]]:
        latent_tokens = self.latent_tokens.unsqueeze(0).expand(span_embeddings.size(0), -1, -1)
        for block in self.cross_blocks:
            latent_tokens = block(latent_tokens, span_embeddings)
        for block in self.self_blocks:
            latent_tokens = block(latent_tokens)
        return self.output_norm(latent_tokens), {}


class PostTokenBackboneLocal(nn.Module):
    def __init__(
        self,
        d_model: int = 128,
        backbone_type: str = "none",
        num_layers: int = 1,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.backbone_type = str(backbone_type).lower()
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
            self.backbone = nn.TransformerEncoder(encoder_layer=encoder_layer, num_layers=num_layers)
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
            raise ValueError(backbone_type)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.backbone_type == "caduceus":
            out = self.backbone(
                input_ids=None,
                inputs_embeds=tokens,
                output_hidden_states=False,
                return_dict=False,
            )
        else:
            out = self.backbone(tokens)
        return self.output_norm(out)


def build_span_metadata(
    sequence_length: int,
    span_sizes: Sequence[int],
    stride_ratio: float,
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    starts_all: List[int] = []
    ends_all: List[int] = []
    scale_ids_all: List[int] = []
    counts_per_scale: List[int] = []
    for scale_id, span_size in enumerate(span_sizes):
        starts = _compute_span_starts(sequence_length, int(span_size), float(stride_ratio))
        counts_per_scale.append(len(starts))
        for start in starts:
            end = min(start + int(span_size), sequence_length)
            starts_all.append(start)
            ends_all.append(end)
            scale_ids_all.append(scale_id)
    return {
        "starts": torch.tensor(starts_all, dtype=torch.long, device=device),
        "ends": torch.tensor(ends_all, dtype=torch.long, device=device),
        "scale_ids": torch.tensor(scale_ids_all, dtype=torch.long, device=device),
        "counts_per_scale": torch.tensor(counts_per_scale, dtype=torch.long, device=device),
    }


def mean_pool_multiscale(
    hidden_states: torch.Tensor,
    span_sizes: Sequence[int],
    stride_ratio: float,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    hidden_states_cf = hidden_states.transpose(1, 2)
    pooled: List[torch.Tensor] = []
    metadata = build_span_metadata(hidden_states.size(1), span_sizes, stride_ratio, hidden_states.device)
    for span_size in span_sizes:
        starts = _compute_span_starts(hidden_states.size(1), int(span_size), float(stride_ratio))
        if hidden_states.size(1) <= span_size:
            pooled.append(hidden_states_cf.mean(dim=-1).transpose(1, 0).transpose(0, 1).unsqueeze(1))
            continue
        stride = _compute_stride(int(span_size), float(stride_ratio))
        windows = hidden_states_cf.unfold(dimension=2, size=int(span_size), step=stride)
        pooled_scale = windows.mean(dim=-1).transpose(1, 2)
        last_regular_start = hidden_states.size(1) - int(span_size)
        if starts[-1] != last_regular_start:
            tail = hidden_states_cf[..., starts[-1]:starts[-1] + int(span_size)]
            pooled_scale = torch.cat([pooled_scale, tail.mean(dim=-1).unsqueeze(1)], dim=1)
        pooled.append(pooled_scale)
    return torch.cat(pooled, dim=1), metadata


def center_interval(sequence_length: int, center_keep_len: int) -> Tuple[int, int]:
    keep_len = max(1, min(int(center_keep_len), int(sequence_length)))
    start = max(0, (int(sequence_length) - keep_len) // 2)
    end = min(int(sequence_length), start + keep_len)
    return start, end


def span_overlap_ratio(
    span_metadata: Dict[str, torch.Tensor],
    region_start: int,
    region_end: int,
) -> torch.Tensor:
    starts = span_metadata["starts"].to(dtype=torch.float32)
    ends = span_metadata["ends"].to(dtype=torch.float32)
    overlap_start = torch.maximum(starts, torch.full_like(starts, float(region_start)))
    overlap_end = torch.minimum(ends, torch.full_like(ends, float(region_end)))
    overlap = (overlap_end - overlap_start).clamp_min(0.0)
    span_length = (ends - starts).clamp_min(1.0)
    return overlap / span_length


def span_scale_mask(
    span_metadata: Dict[str, torch.Tensor],
    span_sizes: Sequence[int],
    allowed_span_sizes: Sequence[int],
) -> torch.Tensor:
    allowed = {int(v) for v in allowed_span_sizes}
    counts = span_metadata["counts_per_scale"].tolist()
    mask = torch.zeros(int(span_metadata["starts"].numel()), dtype=torch.bool, device=span_metadata["starts"].device)
    offset = 0
    for scale_id, count in enumerate(counts):
        if int(span_sizes[scale_id]) in allowed:
            mask[offset:offset + int(count)] = True
        offset += int(count)
    return mask


def select_spans(
    span_embeddings: torch.Tensor,
    span_metadata: Dict[str, torch.Tensor],
    keep_mask: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    keep_mask = keep_mask.to(dtype=torch.bool, device=span_embeddings.device)
    filtered_embeddings = span_embeddings[:, keep_mask, :]
    filtered_starts = span_metadata["starts"][keep_mask]
    filtered_ends = span_metadata["ends"][keep_mask]
    filtered_scale_ids = span_metadata["scale_ids"][keep_mask]
    counts = []
    for scale_id in range(int(span_metadata["counts_per_scale"].numel())):
        counts.append(int((filtered_scale_ids == scale_id).sum().item()))
    filtered_metadata = {
        "starts": filtered_starts,
        "ends": filtered_ends,
        "scale_ids": filtered_scale_ids,
        "counts_per_scale": torch.tensor(counts, dtype=torch.long, device=span_embeddings.device),
    }
    return filtered_embeddings, filtered_metadata


class PrototypePredictionHeadLocal(nn.Module):
    def __init__(self, d_model: int, dropout: float, use_rna_feat: bool, rna_feat_dim: int, num_outputs: int) -> None:
        super().__init__()
        head_input_dim = d_model + (rna_feat_dim if use_rna_feat else 0)
        self.use_rna_feat = use_rna_feat
        self.net = nn.Sequential(
            nn.LayerNorm(head_input_dim),
            nn.Linear(head_input_dim, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, num_outputs),
        )

    def forward(self, pooled_tokens: torch.Tensor, rna_feat: Optional[torch.Tensor]) -> torch.Tensor:
        if self.use_rna_feat:
            if rna_feat is None:
                raise ValueError("use_rna_feat=True 时必须提供 rna_feat。")
            pooled_tokens = torch.cat([pooled_tokens, rna_feat], dim=-1)
        return self.net(pooled_tokens).float()


class GenomicMultimodalPrototypeBaseLocal(nn.Module):
    def __init__(
        self,
        seq_in_dim: int = 4,
        epi_in_dim: int = 3,
        d_model: int = 128,
        span_sizes: Sequence[int] = (8, 16, 32, 64),
        stride_ratio: float = 0.5,
        num_latent_tokens: int = 32,
        backbone_layers: int = 4,
        dropout: float = 0.1,
        num_outputs: int = 1,
        use_rna_feat: bool = True,
        rna_feat_dim: int = 9,
        pre_token_backbone: Optional[Dict[str, Any]] = None,
        post_token_backbone: Any = "caduceus",
        post_token_backbone_layers: int = 2,
        post_token_num_heads: int = 4,
        num_attention_heads: int = 4,
        cross_attention_layers: int = 1,
        self_attention_layers: int = 1,
        create_default_backbone: bool = True,
        **kwargs,
    ) -> None:
        super().__init__()
        self.unused_kwargs = dict(kwargs)
        self.seq_in_dim = seq_in_dim
        self.epi_in_dim = epi_in_dim
        self.d_model = d_model
        self.d_output = num_outputs
        self.num_outputs = num_outputs
        self.use_rna_feat = use_rna_feat
        self.rna_feat_dim = rna_feat_dim
        self.span_sizes = tuple(int(v) for v in span_sizes)
        self.stride_ratio = float(stride_ratio)
        self.num_latent_tokens = int(num_latent_tokens)
        self.num_attention_heads = int(num_attention_heads)
        self.dropout = float(dropout)

        resolved_backbone_name, resolved_backbone_layers, resolved_d_model = _resolve_caduceus_from_model_cfg(
            pre_token_backbone,
            default_layers=backbone_layers,
            default_d_model=d_model,
        )
        if resolved_d_model != d_model:
            raise ValueError("pre_token_backbone d_model mismatch")

        resolved_post_type = post_token_backbone
        resolved_post_layers = post_token_backbone_layers
        if post_token_backbone is not None and not isinstance(post_token_backbone, str):
            resolved_post_type, resolved_post_layers, resolved_post_d_model = _resolve_caduceus_from_model_cfg(
                post_token_backbone,
                default_layers=post_token_backbone_layers,
                default_d_model=d_model,
            )
            if resolved_post_d_model != d_model:
                raise ValueError("post_token_backbone d_model mismatch")

        self.backbone = None
        if create_default_backbone:
            self.backbone = GenomicBackboneLocal(
                seq_in_dim=seq_in_dim,
                epi_in_dim=epi_in_dim,
                d_model=d_model,
                n_layers=resolved_backbone_layers,
                dropout=dropout,
                backbone_name=resolved_backbone_name,
            )
        self.default_aggregator = LatentTokenAggregatorLocal(
            d_model=d_model,
            num_latent_tokens=num_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=num_attention_heads,
            dropout=dropout,
        )
        self.post_token_backbone = PostTokenBackboneLocal(
            d_model=d_model,
            backbone_type=resolved_post_type,
            num_layers=resolved_post_layers,
            num_heads=post_token_num_heads,
            dropout=dropout,
        )
        self.head = PrototypePredictionHeadLocal(
            d_model=d_model,
            dropout=dropout,
            use_rna_feat=use_rna_feat,
            rna_feat_dim=rna_feat_dim,
            num_outputs=num_outputs,
        )

    def compute_hidden_states(self, seqs: torch.Tensor, signals: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.backbone is None:
            raise RuntimeError("当前模型未创建默认 backbone。")
        return {"hidden_states": self.backbone(seqs, signals)}

    def compute_tokens(
        self,
        hidden_bundle: Dict[str, torch.Tensor],
        seqs: torch.Tensor,
        signals: torch.Tensor,
        bio_mask: Optional[torch.Tensor],
        peak_mask: Optional[torch.Tensor],
        mask_regions: Optional[torch.Tensor],
        return_dict: bool,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        raise NotImplementedError

    def forward(
        self,
        seqs: torch.Tensor,
        signals: torch.Tensor,
        rna_feat: Optional[torch.Tensor] = None,
        bio_mask: Optional[torch.Tensor] = None,
        peak_mask: Optional[torch.Tensor] = None,
        mask_regions: Optional[torch.Tensor] = None,
        return_dict: bool = False,
        **kwargs,
    ):
        del kwargs
        hidden_bundle = self.compute_hidden_states(seqs, signals)
        tokens, aux = self.compute_tokens(
            hidden_bundle=hidden_bundle,
            seqs=seqs,
            signals=signals,
            bio_mask=bio_mask,
            peak_mask=peak_mask,
            mask_regions=mask_regions,
            return_dict=return_dict,
        )
        final_tokens = self.post_token_backbone(tokens)
        pooled_tokens = final_tokens.mean(dim=1)
        logits = self.head(pooled_tokens, rna_feat)
        if not return_dict:
            return logits
        output: Dict[str, Any] = {
            "logits": logits,
            "tokens": tokens,
            "final_tokens": final_tokens,
            "pooled_tokens": pooled_tokens,
        }
        output.update(hidden_bundle)
        output.update(aux)
        return output


class PromoterDistalBudgetedModelLocal(GenomicMultimodalPrototypeBaseLocal):
    def __init__(
        self,
        center_keep_len=2000,
        promoter_latent_tokens=16,
        distal_latent_tokens=16,
        promoter_span_sizes=(4, 8, 16),
        distal_span_sizes=(16, 32, 64),
        cross_attention_layers=1,
        self_attention_layers=1,
        **kwargs,
    ) -> None:
        kwargs.pop("num_latent_tokens", None)
        super().__init__(
            num_latent_tokens=int(promoter_latent_tokens) + int(distal_latent_tokens),
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            **kwargs,
        )
        self.center_keep_len = int(center_keep_len)
        self.promoter_latent_tokens = int(promoter_latent_tokens)
        self.distal_latent_tokens = int(distal_latent_tokens)
        self.promoter_span_sizes = tuple(int(v) for v in promoter_span_sizes)
        self.distal_span_sizes = tuple(int(v) for v in distal_span_sizes)
        self.promoter_aggregator = LatentTokenAggregatorLocal(
            d_model=self.d_model,
            num_latent_tokens=self.promoter_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=self.num_attention_heads,
            dropout=self.dropout,
        )
        self.distal_aggregator = LatentTokenAggregatorLocal(
            d_model=self.d_model,
            num_latent_tokens=self.distal_latent_tokens,
            cross_attention_layers=cross_attention_layers,
            self_attention_layers=self_attention_layers,
            num_heads=self.num_attention_heads,
            dropout=self.dropout,
        )

    def _aggregate_or_zero(self, aggregator, embeddings, batch_size, device, dtype, num_tokens):
        if embeddings.size(1) == 0:
            return torch.zeros(batch_size, num_tokens, self.d_model, device=device, dtype=dtype)
        tokens, _ = aggregator(embeddings)
        return tokens

    def compute_tokens(self, hidden_bundle, seqs, signals, bio_mask, peak_mask, mask_regions, return_dict):
        del seqs, signals, bio_mask, peak_mask, mask_regions, return_dict
        hidden_states = hidden_bundle["hidden_states"]
        span_embeddings, span_metadata = mean_pool_multiscale(
            hidden_states,
            span_sizes=self.span_sizes,
            stride_ratio=self.stride_ratio,
        )
        center_start, center_end = center_interval(hidden_states.size(1), self.center_keep_len)
        overlap_ratio = span_overlap_ratio(span_metadata, center_start, center_end)
        center_mask = overlap_ratio > 0.0
        promoter_mask = center_mask & span_scale_mask(span_metadata, self.span_sizes, self.promoter_span_sizes)
        distal_mask = (~center_mask) & span_scale_mask(span_metadata, self.span_sizes, self.distal_span_sizes)

        promoter_embeddings, promoter_metadata = select_spans(span_embeddings, span_metadata, promoter_mask)
        distal_embeddings, distal_metadata = select_spans(span_embeddings, span_metadata, distal_mask)

        promoter_tokens = self._aggregate_or_zero(
            self.promoter_aggregator,
            promoter_embeddings,
            hidden_states.size(0),
            hidden_states.device,
            hidden_states.dtype,
            self.promoter_latent_tokens,
        )
        distal_tokens = self._aggregate_or_zero(
            self.distal_aggregator,
            distal_embeddings,
            hidden_states.size(0),
            hidden_states.device,
            hidden_states.dtype,
            self.distal_latent_tokens,
        )
        tokens = torch.cat([promoter_tokens, distal_tokens], dim=1)
        aux = {
            "span_embeddings": span_embeddings,
            "span_metadata": span_metadata,
            "promoter_metadata": promoter_metadata,
            "distal_metadata": distal_metadata,
            "center_overlap_ratio": overlap_ratio,
        }
        return tokens, aux


class PromoterDistalBudgetedAnchorModelLocal(PromoterDistalBudgetedModelLocal):
    def forward(self, *args, return_dict: bool = False, **kwargs):
        if return_dict:
            return super().forward(*args, return_dict=True, **kwargs)
        logits = super().forward(*args, return_dict=False, **kwargs)
        zero = logits.new_zeros(())
        aux = {
            "signal_recon_loss": zero,
            "segmentation_loss": zero,
            "merge_recon_loss": zero,
            "boundary_entropy_loss": zero,
            "aux_model_name": self.__class__.__name__,
        }
        return logits, aux, None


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
        pred_expr = model(
            seqs=seqs,
            signals=signals,
            mask_regions=mask_regions,
            bio_mask=bio_mask,
            peak_mask=peak_mask,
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


LOCAL_TASKS = {
    "gene_expression": GeneExpTaskLocal,
    "extract_rationale": ExtractRationaleTaskLocal,
    "mm_tokenize_0323_gene_pred": MMTokenize0323GenePredTaskLocal,
}


def build_local_model(model_cfg):
    model_hparams = OmegaConf.to_container(model_cfg, resolve=True)
    model_name = model_hparams.pop("_name_")
    if model_name == "BiMambaMIRNP":
        config = model_hparams.pop("config")
        if isinstance(config, dict) and config.get("_target_") is not None:
            config = hydra.utils.instantiate(config)
        return GeneBiMambaMIRNPLocal(config, **model_hparams)
    if model_name == "PromoterDistalBudgetedAnchorModel":
        return PromoterDistalBudgetedAnchorModelLocal(**model_hparams)
    raise NotImplementedError(f"{ORG_NAME} 目前只支持本地模型: BiMambaMIRNP / PromoterDistalBudgetedAnchorModel，收到 {model_name}")


def build_local_task(task_cfg, dataset, model):
    task_hparams = OmegaConf.to_container(task_cfg, resolve=True)
    task_name = task_hparams.pop("_name_")
    task_cls = LOCAL_TASKS.get(task_name)
    if task_cls is None:
        raise NotImplementedError(f"{ORG_NAME} 目前未本地化 task={task_name}")
    return task_cls(dataset=dataset, model=model, **task_hparams)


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


class WallClockBudgetCallback(pl.Callback):
    def __init__(
        self,
        time_budget_seconds: float,
        warmup_global_steps: int,
        hard_timeout_seconds: float,
        print_every_n_steps: int = 10,
    ) -> None:
        super().__init__()
        self.time_budget_seconds = float(time_budget_seconds)
        self.warmup_global_steps = int(warmup_global_steps)
        self.hard_timeout_seconds = float(hard_timeout_seconds)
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
            f"[TimeBudget] budget={self.time_budget_seconds:.1f}s "
            f"warmup_global_steps={self.warmup_global_steps} "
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
            if current_global_step > self.warmup_global_steps:
                self.total_training_seconds += dt
                self.timed_steps += 1
            if self.print_every_n_steps > 0 and (
                current_global_step == 1 or current_global_step % self.print_every_n_steps == 0
            ):
                progress = min(self.total_training_seconds / self.time_budget_seconds, 1.0)
                remaining = max(0.0, self.time_budget_seconds - self.total_training_seconds)
                print(
                    f"[TimeBudget] step={current_global_step} progress={progress * 100:.1f}% "
                    f"timed={self.total_training_seconds:.1f}s remaining={remaining:.1f}s "
                    f"step_dt={dt:.3f}s"
                )
            if current_global_step > self.warmup_global_steps and self.total_training_seconds >= self.time_budget_seconds:
                self.stop_reason = "time_budget_reached"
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
            "stop_reason": self.stop_reason or "finished",
        }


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

    budget_callback = WallClockBudgetCallback(
        time_budget_seconds=TIME_BUDGET_SECONDS,
        warmup_global_steps=WARMUP_GLOBAL_STEPS,
        hard_timeout_seconds=HARD_TIMEOUT_SECONDS,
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


def append_results(path: Path, rows: List[Dict[str, object]]) -> None:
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
        "notes",
        "command",
    ]
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        if write_header:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})


def run_case(*, case: ExperimentCase, python_bin: str, dry_run: bool) -> Dict[str, object]:
    run_root = ensure_dir(outputs_root() / ORG_NAME)
    run_name = f"{slugify(ORG_NAME)}_{slugify(case.case_name)}_{now_stamp()}"
    run_dir = run_root / run_name
    overrides = case_overrides(case, run_name, run_dir)
    cmd = [python_bin, str(ORG_DIR / "train.py"), "--case", case.case_name]

    row: Dict[str, object] = {
        "case_name": case.case_name,
        "model_name": case.model_name,
        "commit": current_commit(),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "status": "dry_run" if dry_run else "pending",
        "notes": case.notes,
        "command": " ".join(shlex.quote(part) for part in cmd),
    }
    if dry_run:
        return row

    ensure_dir(run_dir)
    (run_dir / "run_command.sh").write_text(
        "#!/usr/bin/env bash\n" + " ".join(shlex.quote(part) for part in cmd) + "\n",
        encoding="utf-8",
    )
    (run_dir / "org_overrides.json").write_text(
        json.dumps(
            {"base_overrides": BASE_OVERRIDES, "case_overrides": case.overrides, "final_overrides": overrides},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    try:
        register_resolvers()
        config = compose_cfg(overrides)
        with pushd(run_dir):
            env_wandb_dir = os.environ.get("WANDB_DIR")
            os.environ["WANDB_DIR"] = str(run_dir / "wandb")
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
        (run_dir / "failure_trace.txt").write_text(traceback.format_exc(), encoding="utf-8")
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
        row["peak_vram_gb"] = float(summary["peak_vram_mb"]) / 1024.0 if summary.get("peak_vram_mb") is not None else None
        row["num_steps"] = summary.get("num_steps")
        row["stop_reason"] = summary.get("stop_reason")
        (run_dir / "experiment_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        quick_metrics_path = run_dir / "quick_loss_metrics.json"
        payload = parse_quick_metrics(quick_metrics_path)
        if quick_metrics_path.exists():
            try:
                existing = json.loads(quick_metrics_path.read_text(encoding="utf-8"))
            except Exception:
                existing = {}
            existing["final_val"] = final_val
            existing["final_test"] = final_test
            existing["time_budget"] = {
                "training_seconds": summary.get("training_seconds"),
                "total_seconds": summary.get("total_seconds"),
                "num_steps": summary.get("num_steps"),
                "stop_reason": summary.get("stop_reason"),
                "peak_vram_mb": summary.get("peak_vram_mb"),
            }
            quick_metrics_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        else:
            row.update(payload)
    finally:
        if wandb.run is not None:
            wandb.finish()
    return row


def main() -> int:
    args = parse_args()
    cases = select_cases(args.case)
    rows: List[Dict[str, object]] = []
    for case in cases:
        row = run_case(case=case, python_bin=args.python_bin, dry_run=args.dry_run)
        rows.append(row)
        print(f"[{row['case_name']}] status={row['status']} {summarize_case(row)}")
    if not args.dry_run:
        append_results(ORG_DIR / "results.tsv", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

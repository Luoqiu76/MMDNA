#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class CaseDef:
    case_name: str
    model_name: str
    group: str
    overrides: List[str]


@dataclass
class VariantDef:
    variant_name: str
    overrides: List[str]


@dataclass
class Job:
    round_idx: int
    case_name: str
    model_name: str
    group: str
    variant_name: str
    overrides: List[str]
    run_kind: str = "full"
    repair_attempt: int = 0
    parent_run_name: str = ""
    original_variant_name: str = ""
    safe_retry: bool = False


COMMON_OVERRIDES = [
    "experiment=hg38/gene_express",
    "model=genomic_multimodal_family",
    "task=gene_pred",
    "train.single_CV=11",
    "train.gpu_mem=25",
    "dataset.expr_type=CAGE",
    "dataset.cell_type=GM12878",
    "dataset.data_folder=/data1/ytshi/GeneExp",
    "dataset.batch_size=1",
    "dataset.batch_size_eval=1",
    "model.pre_token_backbone.config.n_layer=4",
    "model.post_token_backbone.config.n_layer=2",
]

DEFAULT_QUICK_ARGS = {
    "max_steps": 200,
    "val_check_interval": "10",
    "limit_train_batches": 200,
    "limit_val_batches": 0.1,
    "limit_test_batches": 0.1,
    "window_size": 20,
    "num_bins": 10,
    "print_every": 10,
}

SAFE_RETRY_OVERRIDES = [
    "model.num_latent_tokens=16",
    "model.post_token_backbone_layers=1",
]

BAD_GPU_INDICES = {"2", "5", "6"}
BAD_GPU_BUS_IDS = {"00000000:3D:00.0", "00000000:89:00.0", "00000000:B1:00.0"}

STRONG_TARGET_MSE = 0.292
CURRENT_BEST_PROTO_MSE = 0.2953847647
PLAIN_CADUCEUS_L6_MSE = 0.3239744604

STAGE1_LOCAL_VARIANTS = {
    "smix_fine_base": [
        VariantDef("neighbor_stride0375", ["model.stride_ratio=0.375"]),
        VariantDef("neighbor_latent24", ["model.num_latent_tokens=24"]),
    ],
    "smix_fine_stride025": [
        VariantDef("neighbor_stride020", ["model.stride_ratio=0.2"]),
        VariantDef("neighbor_stride030", ["model.stride_ratio=0.3"]),
    ],
    "smix_fine_stride0375": [
        VariantDef("neighbor_stride03125", ["model.stride_ratio=0.3125"]),
        VariantDef("neighbor_stride04375", ["model.stride_ratio=0.4375"]),
    ],
    "smix_fine_latent24": [
        VariantDef("neighbor_latent20", ["model.num_latent_tokens=20"]),
        VariantDef("neighbor_latent28", ["model.num_latent_tokens=28"]),
    ],
    "smix_fine_latent40": [
        VariantDef("neighbor_latent36", ["model.num_latent_tokens=36"]),
        VariantDef("neighbor_latent44", ["model.num_latent_tokens=44"]),
    ],
    "smix_fine_pre6": [
        VariantDef("neighbor_pre5", ["model.pre_token_backbone.config.n_layer=5"]),
        VariantDef("neighbor_pre7", ["model.pre_token_backbone.config.n_layer=7"]),
    ],
    "smix_fine_post1": [
        VariantDef("neighbor_post2", ["model.post_token_backbone.config.n_layer=2"]),
        VariantDef("neighbor_post3", ["model.post_token_backbone.config.n_layer=3"]),
    ],
    "smix_fine_lr3e4": [
        VariantDef("neighbor_lr2e4", ["optimizer.lr=2e-4"]),
        VariantDef("neighbor_lr4e4", ["optimizer.lr=4e-4"]),
    ],
}

STAGE2_LOCAL_VARIANTS = {
    "CenterProtectedScaleMixtureModel": [
        VariantDef("center_1k", ["model.center_keep_len=1000"]),
        VariantDef("center_4k", ["model.center_keep_len=4000"]),
    ],
    "PromoterDistalBudgetedModel": [
        VariantDef("center_1k", ["model.center_keep_len=1000"]),
        VariantDef("center_4k", ["model.center_keep_len=4000"]),
    ],
    "SignalConditionedScaleMixtureModel": [
        VariantDef("lr3e4", ["optimizer.lr=3e-4"]),
        VariantDef("stride0375", ["model.stride_ratio=0.375"]),
    ],
    "DistalSignalPruningModel": [
        VariantDef("keep015", ["model.distal_keep_ratio=0.15"]),
        VariantDef("keep035", ["model.distal_keep_ratio=0.35"]),
    ],
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prototype quick_iter controller.")
    parser.add_argument("--python-bin", type=str, default="python")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--search-id", type=str, required=True)
    parser.add_argument("--controller-session", type=str, default="")
    parser.add_argument("--worker-prefix", type=str, default="mmsearch_gpu")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--gpu-memory-threshold", type=int, default=1024)
    parser.add_argument("--gpu-util-threshold", type=int, default=10)
    parser.add_argument("--gpu-wait-seconds", type=int, default=60)
    parser.add_argument("--gpu-max-wait-seconds", type=int, default=1800)
    parser.add_argument(
        "--baseline-metrics",
        type=str,
        default="outputs/quick_iter/20260320_qi_baseline_bimamba_auxloss/quick_loss_metrics.json",
    )
    parser.add_argument("--target-improvement", type=float, default=0.03)
    parser.add_argument("--strong-target-mse", type=float, default=STRONG_TARGET_MSE)
    parser.add_argument("--current-best-proto-mse", type=float, default=CURRENT_BEST_PROTO_MSE)
    parser.add_argument("--plain-caduceus-l6-mse", type=float, default=PLAIN_CADUCEUS_L6_MSE)
    parser.add_argument("--historical-champion-mse", type=float, default=CURRENT_BEST_PROTO_MSE)
    parser.add_argument("--anchor-test-mse", type=float, default=None)
    parser.add_argument("--round1-matrix", type=str, default="")
    parser.add_argument("--round2-matrix", type=str, default="")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-cases", type=int, default=2)
    parser.add_argument("--smoke-steps", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=5)
    parser.add_argument("--max-repair-attempts", type=int, default=2)
    return parser.parse_args()


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_case_matrix(path: Path) -> List[CaseDef]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return [
        CaseDef(
            case_name=str(item["case_name"]),
            model_name=str(item["model_name"]),
            group=str(item.get("group", "unknown")),
            overrides=[str(v) for v in item.get("overrides", [])],
        )
        for item in data
    ]


def _slugify(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()
    return text or "run"


def _classify_error(log_path: Path) -> tuple[str, str]:
    if not log_path.exists():
        return "unknown", ""
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    lower = text.lower()
    excerpt = "\n".join(text.strip().splitlines()[-40:])
    if "out of memory" in lower or "cuda oom" in lower:
        return "oom", excerpt
    if "configcompositionexception" in lower or "hydra.errors" in lower:
        return "hydra", excerpt
    if "modulenotfounderror" in lower or "importerror" in lower:
        return "import", excerpt
    if "traceback" in lower:
        return "runtime", excerpt
    return "unknown", excerpt


def _query_idle_gpus(max_workers: int, memory_threshold: int, util_threshold: int) -> List[str]:
    try:
        import pynvml  # type: ignore
    except Exception:
        return []

    extra_bad_gpu_indices = {
        item.strip()
        for item in os.environ.get("EXTRA_BAD_GPU_INDICES", "").split(",")
        if item.strip()
    }
    bad_gpu_indices = BAD_GPU_INDICES | extra_bad_gpu_indices

    candidates: List[tuple[int, int, str]] = []
    pynvml.nvmlInit()
    device_count = int(pynvml.nvmlDeviceGetCount())
    for idx in range(device_count):
        gpu_idx = str(idx)
        if gpu_idx in bad_gpu_indices:
            continue
        try:
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            pci_info = pynvml.nvmlDeviceGetPciInfo(handle)
            bus_id = pci_info.busId.decode() if isinstance(pci_info.busId, bytes) else str(pci_info.busId)
            if bus_id in BAD_GPU_BUS_IDS:
                continue
            mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
            util_info = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem_used_mb = int(mem_info.used // (1024 * 1024))
            gpu_util = int(util_info.gpu)
            try:
                compute_procs = pynvml.nvmlDeviceGetComputeRunningProcesses(handle)
            except Exception:
                compute_procs = []
            if compute_procs:
                continue
            if mem_used_mb >= memory_threshold:
                continue
            if gpu_util >= util_threshold:
                continue
            candidates.append((mem_used_mb, gpu_util, gpu_idx))
        except Exception:
            continue

    candidates.sort()
    return [idx for _, _, idx in candidates[:max_workers]]


def _ensure_tmux_session(session_name: str, cwd: Path) -> None:
    exists = subprocess.run(["tmux", "has-session", "-t", session_name], capture_output=True)
    if exists.returncode == 0:
        return
    subprocess.run(["tmux", "new-session", "-d", "-s", session_name, "-c", str(cwd)], check=True)


def _kill_tmux_session(session_name: str) -> None:
    subprocess.run(["tmux", "kill-session", "-t", session_name], capture_output=True)


def _send_job_to_worker(
    *,
    repo_root: Path,
    worker_session: str,
    script_path: Path,
) -> None:
    subprocess.run(["tmux", "send-keys", "-t", worker_session, f"bash {shlex.quote(str(script_path))}", "C-m"], check=True)


def _build_run_name(job: Job, sequence_no: int) -> str:
    parts = [
        f"r{job.round_idx:02d}",
        f"{sequence_no:02d}",
        _slugify(job.case_name),
    ]
    if job.variant_name:
        parts.append(_slugify(job.variant_name))
    if job.run_kind != "full":
        parts.append(_slugify(job.run_kind))
    if job.repair_attempt > 0:
        parts.append(f"retry{job.repair_attempt}")
    return "_".join(parts)


def _build_quick_args(job: Job, run_dir: Path, run_name: str, smoke_steps: int = 3) -> List[str]:
    args = dict(DEFAULT_QUICK_ARGS)
    if job.run_kind in {"smoke", "smoke_only"}:
        args["max_steps"] = smoke_steps
        args["limit_train_batches"] = smoke_steps
        args["val_check_interval"] = "1"
        args["limit_val_batches"] = 0.05
        args["limit_test_batches"] = 0.05

    cmd = [
        "tools/quick_iter/run_quick_experiment.py",
        "--python-bin",
        "PYTHON_BIN_PLACEHOLDER",
        "--run-root",
        str(run_dir.parent),
        "--run-name",
        run_name,
        "--max-steps",
        str(args["max_steps"]),
        "--val-check-interval",
        str(args["val_check_interval"]),
        "--limit-train-batches",
        str(args["limit_train_batches"]),
        "--limit-val-batches",
        str(args["limit_val_batches"]),
        "--limit-test-batches",
        str(args["limit_test_batches"]),
        "--window-size",
        str(args["window_size"]),
        "--num-bins",
        str(args["num_bins"]),
        "--print-every",
        str(args["print_every"]),
        "--overrides",
    ]
    cmd.extend(COMMON_OVERRIDES)
    cmd.append(f"model._name_={job.model_name}")
    cmd.extend(job.overrides)
    return cmd


def _write_dispatch_script(
    *,
    repo_root: Path,
    python_bin: str,
    gpu_id: str,
    dispatch_dir: Path,
    job: Job,
    run_dir: Path,
    run_name: str,
    status_path: Path,
    session_log_path: Path,
    smoke_steps: int,
) -> Path:
    dispatch_dir.mkdir(parents=True, exist_ok=True)
    script_path = dispatch_dir / f"{run_name}.sh"
    run_dir.mkdir(parents=True, exist_ok=True)
    quick_args = _build_quick_args(job, run_dir, run_name, smoke_steps=smoke_steps)
    quick_args = [python_bin if part == "PYTHON_BIN_PLACEHOLDER" else part for part in quick_args]
    cmd = [python_bin] + quick_args
    payload = {
        "run_name": run_name,
        "round_idx": job.round_idx,
        "case_name": job.case_name,
        "model_name": job.model_name,
        "variant_name": job.variant_name,
        "run_kind": job.run_kind,
        "repair_attempt": job.repair_attempt,
    }
    script = "\n".join(
        [
            "#!/usr/bin/env bash",
            "set -euo pipefail",
            f"cd {shlex.quote(str(repo_root))}",
            f"export CUDA_VISIBLE_DEVICES={shlex.quote(gpu_id)}",
            f"mkdir -p {shlex.quote(str(run_dir))}",
            f"echo '[Dispatch] {run_name} gpu={gpu_id}' | tee -a {shlex.quote(str(session_log_path))}",
            "START_TS=$(date +%s)",
            "set +e",
            "set -o pipefail",
            " ".join(shlex.quote(part) for part in cmd) + f" 2>&1 | tee -a {shlex.quote(str(session_log_path))}",
            "EXIT_CODE=${PIPESTATUS[0]}",
            "set -e",
            "END_TS=$(date +%s)",
            "export START_TS END_TS EXIT_CODE",
            "python - <<'PY'",
            "import json",
            "import os",
            "from pathlib import Path",
            f"status_path = Path({json.dumps(str(status_path.resolve()), ensure_ascii=False)})",
            f"payload = {json.dumps(payload, ensure_ascii=False)}",
            "payload['return_code'] = int(os.environ['EXIT_CODE'])",
            "payload['status'] = 'ok' if payload['return_code'] == 0 else 'failed'",
            "payload['duration_sec'] = float(int(os.environ['END_TS']) - int(os.environ['START_TS']))",
            f"payload['run_dir'] = {json.dumps(str(run_dir.resolve()), ensure_ascii=False)}",
            f"payload['metrics_path'] = {json.dumps(str((run_dir / 'quick_loss_metrics.json').resolve()), ensure_ascii=False)}",
            f"payload['quick_info_path'] = {json.dumps(str((run_dir / 'quick_run_info.json').resolve()), ensure_ascii=False)}",
            f"payload['session_log_path'] = {json.dumps(str(session_log_path.resolve()), ensure_ascii=False)}",
            f"payload['gpu_id'] = {json.dumps(gpu_id, ensure_ascii=False)}",
            "status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')",
            "PY",
            f"echo \"[Dispatch Done] {run_name} exit=${{EXIT_CODE}}\" | tee -a {shlex.quote(str(session_log_path))}",
        ]
    )
    script_path.write_text(script + "\n", encoding="utf-8")
    script_path.chmod(0o755)
    return script_path


def _best_record(manifest: Dict[str, Any], round_idx: Optional[int] = None) -> Optional[Dict[str, Any]]:
    best_rec = None
    best_key = None
    for rec in manifest.get("runs", []):
        if rec.get("run_kind") == "smoke":
            continue
        if round_idx is not None and int(rec.get("round_idx", -1)) != int(round_idx):
            continue
        if rec.get("status") != "ok":
            continue
        test_mse = rec.get("test_mse")
        if test_mse is None:
            continue
        key = (
            float(test_mse),
            float(rec.get("val_mse", float("inf"))),
            float(rec.get("train_latest_window_mean", float("inf"))),
        )
        if best_key is None or key < best_key:
            best_key = key
            best_rec = rec
    return best_rec


def _has_metric_below(manifest: Dict[str, Any], threshold: float, round_idx: Optional[int] = None) -> bool:
    best = _best_record(manifest, round_idx=round_idx)
    return bool(best and best.get("test_mse") is not None and float(best["test_mse"]) < float(threshold))


def _read_metrics_summary(metrics_path: Path) -> Dict[str, Optional[float]]:
    data = _read_json(metrics_path)
    return {
        "test_mse": _safe_float(_safe_get(data, "final_test", "test/mse")),
        "val_mse": _safe_float(_safe_get(data, "final_val", "val/mse")),
        "test_mae": _safe_float(_safe_get(data, "final_test", "test/mae")),
        "test_pearson": _safe_float(_safe_get(data, "final_test", "test/peasonr")),
        "train_mean_loss": _safe_float(_safe_get(data, "train", "mean_loss")),
        "train_latest_window_mean": _safe_float(_safe_get(data, "train", "latest_window_mean")),
    }


def _safe_get(data: Dict[str, Any], *path: str) -> Any:
    cur: Any = data
    for part in path:
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except Exception:
        return None


def _run_analyzer(repo_root: Path, python_bin: str, manifest_path: Path) -> None:
    subprocess.run(
        [
            python_bin,
            "tools/quick_iter/prototype_search/analyze_prototype_search.py",
            "--manifest",
            str(manifest_path),
        ],
        cwd=str(repo_root),
        check=True,
    )


def _append_round_jobs(round_idx: int, cases: List[CaseDef], run_kind: str = "full") -> List[Job]:
    return [
        Job(
            round_idx=round_idx,
            case_name=case.case_name,
            model_name=case.model_name,
            group=case.group,
            variant_name="",
            overrides=list(case.overrides),
            run_kind=run_kind,
        )
        for case in cases
    ]


def _build_variant_jobs(round_idx: int, rec: Dict[str, Any], variants: List[VariantDef]) -> List[Job]:
    jobs: List[Job] = []
    base_overrides = [str(v) for v in rec.get("overrides", [])]
    for variant in variants:
        jobs.append(
            Job(
                round_idx=round_idx,
                case_name=str(rec.get("case_name", "")),
                model_name=str(rec.get("model_name", "")),
                group=str(rec.get("group", "unknown")),
                variant_name=variant.variant_name,
                overrides=base_overrides + list(variant.overrides),
                run_kind="full",
            )
        )
    return jobs


def _best_model(manifest: Dict[str, Any]) -> Optional[str]:
    best = None
    best_key = None
    for rec in manifest.get("runs", []):
        if rec.get("run_kind") == "smoke":
            continue
        if rec.get("status") != "ok" or rec.get("test_mse") is None:
            continue
        key = (
            float(rec["test_mse"]),
            float(rec.get("val_mse", float("inf"))),
            float(rec.get("train_latest_window_mean", float("inf"))),
        )
        if best_key is None or key < best_key:
            best_key = key
            best = str(rec.get("model_name", ""))
    return best


def _dispatch_round(
    *,
    repo_root: Path,
    python_bin: str,
    run_dir: Path,
    dispatch_dir: Path,
    args: argparse.Namespace,
    jobs: List[Job],
    manifest: Dict[str, Any],
    worker_sessions: Dict[str, str],
    manifest_path: Path,
) -> None:
    active: Dict[str, Dict[str, Any]] = {}
    pending = list(jobs)
    launch_sequence = 0

    while pending or active:
        for gpu_id, session_name in worker_sessions.items():
            if gpu_id in active or not pending:
                continue
            job = pending.pop(0)
            launch_sequence += 1
            run_name = _build_run_name(job, launch_sequence)
            job_run_dir = run_dir / f"round{job.round_idx}" / run_name
            status_path = job_run_dir / "dispatch_status.json"
            session_log_path = job_run_dir / "dispatch_session.log"
            script_path = _write_dispatch_script(
                repo_root=repo_root,
                python_bin=python_bin,
                gpu_id=gpu_id,
                dispatch_dir=dispatch_dir,
                job=job,
                run_dir=job_run_dir,
                run_name=run_name,
                status_path=status_path,
                session_log_path=session_log_path,
                smoke_steps=args.smoke_steps,
            )
            _send_job_to_worker(repo_root=repo_root, worker_session=session_name, script_path=script_path)
            active[gpu_id] = {
                "job": job,
                "run_name": run_name,
                "run_dir": job_run_dir,
                "status_path": status_path,
                "session_log_path": session_log_path,
                "launched_at": time.time(),
                "gpu_id": gpu_id,
            }
            manifest["runs"].append(
                {
                    "round_idx": job.round_idx,
                    "case_name": job.case_name,
                    "model_name": job.model_name,
                    "group": job.group,
                    "variant_name": job.variant_name,
                    "run_kind": job.run_kind,
                    "repair_attempt": job.repair_attempt,
                    "parent_run_name": job.parent_run_name,
                    "original_variant_name": job.original_variant_name,
                    "safe_retry": job.safe_retry,
                    "overrides": list(job.overrides),
                    "run_name": run_name,
                    "status": "running",
                    "gpu_id": gpu_id,
                    "run_dir": str(job_run_dir.resolve()),
                    "metrics_path": str((job_run_dir / "quick_loss_metrics.json").resolve()),
                }
            )
            _write_json(manifest_path, manifest)

        time.sleep(args.poll_seconds)
        finished_gpu_ids: List[str] = []
        for gpu_id, state in active.items():
            status_path = state["status_path"]
            if not status_path.exists():
                continue
            status_payload = _read_json(status_path)
            run_name = state["run_name"]
            run_dir_current = Path(state["run_dir"])
            error_type, error_excerpt = _classify_error(Path(state["session_log_path"]))
            metrics_summary = _read_metrics_summary(run_dir_current / "quick_loss_metrics.json")
            for rec in manifest["runs"]:
                if rec.get("run_name") != run_name:
                    continue
                rec.update(
                    {
                        "status": status_payload.get("status", "unknown"),
                        "return_code": int(status_payload.get("return_code", -1)),
                        "duration_sec": float(status_payload.get("duration_sec", 0.0)),
                        "error_type": error_type,
                        "error_excerpt": error_excerpt,
                        "test_mse": metrics_summary["test_mse"],
                        "val_mse": metrics_summary["val_mse"],
                        "test_mae": metrics_summary["test_mae"],
                        "test_pearson": metrics_summary["test_pearson"],
                        "train_mean_loss": metrics_summary["train_mean_loss"],
                        "train_latest_window_mean": metrics_summary["train_latest_window_mean"],
                    }
                )
                break

            job = state["job"]
            exit_code = int(status_payload.get("return_code", -1))
            if exit_code != 0:
                if error_type == "oom" and job.run_kind != "safe_retry" and not job.safe_retry:
                    pending.append(
                        Job(
                            round_idx=job.round_idx,
                            case_name=job.case_name,
                            model_name=job.model_name,
                            group=job.group,
                            variant_name=(job.variant_name + "__safe").strip("_"),
                            overrides=list(job.overrides) + SAFE_RETRY_OVERRIDES,
                            run_kind="safe_retry",
                            repair_attempt=job.repair_attempt + 1,
                            parent_run_name=run_name,
                            original_variant_name=job.variant_name,
                            safe_retry=True,
                        )
                    )
                elif job.run_kind not in {"smoke", "smoke_only"} and job.repair_attempt < args.max_repair_attempts:
                    pending.append(
                        Job(
                            round_idx=job.round_idx,
                            case_name=job.case_name,
                            model_name=job.model_name,
                            group=job.group,
                            variant_name=(job.variant_name or "base"),
                            overrides=list(job.overrides),
                            run_kind="smoke",
                            repair_attempt=job.repair_attempt + 1,
                            parent_run_name=run_name,
                            original_variant_name=job.variant_name,
                        )
                    )
                elif job.run_kind in {"smoke", "smoke_only"} and job.repair_attempt <= args.max_repair_attempts:
                    pass
            elif job.run_kind == "smoke":
                pending.append(
                    Job(
                        round_idx=job.round_idx,
                        case_name=job.case_name,
                        model_name=job.model_name,
                        group=job.group,
                        variant_name=job.original_variant_name,
                        overrides=list(job.overrides),
                        run_kind="full",
                        repair_attempt=job.repair_attempt,
                        parent_run_name=job.parent_run_name,
                    )
                )

            finished_gpu_ids.append(gpu_id)

        if finished_gpu_ids:
            _write_json(manifest_path, manifest)
            _run_analyzer(repo_root, python_bin, manifest_path)
            for gpu_id in finished_gpu_ids:
                active.pop(gpu_id, None)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[3]
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    dispatch_dir = run_dir / "_dispatch"
    manifest_path = run_dir / "search_manifest.json"

    round1_path = Path(args.round1_matrix).resolve() if args.round1_matrix else Path(__file__).resolve().with_name("prototype_matrix_round1.json")
    round2_path = Path(args.round2_matrix).resolve() if args.round2_matrix else Path(__file__).resolve().with_name("prototype_matrix_round2.json")
    baseline_metrics = Path(args.baseline_metrics)
    if not baseline_metrics.is_absolute():
        baseline_metrics = (repo_root / baseline_metrics).resolve()

    baseline_payload = _read_json(baseline_metrics)
    baseline_test_mse = _safe_float(_safe_get(baseline_payload, "final_test", "test/mse"))
    if baseline_test_mse is None:
        raise FileNotFoundError(f"无法从 baseline 指标读取 test/mse: {baseline_metrics}")
    target_test_mse = float(args.strong_target_mse)

    round1_cases = _load_case_matrix(round1_path)
    round2_cases = _load_case_matrix(round2_path)
    if args.smoke:
        round1_cases = round1_cases[: max(1, args.smoke_cases)]

    waited = 0
    gpu_ids: List[str] = []
    while waited <= args.gpu_max_wait_seconds:
        gpu_ids = _query_idle_gpus(
            max_workers=max(1, min(args.max_workers, 2)),
            memory_threshold=args.gpu_memory_threshold,
            util_threshold=args.gpu_util_threshold,
        )
        if gpu_ids or args.dry_run:
            break
        print(f"[WaitGPU] no idle GPU, retry in {args.gpu_wait_seconds}s")
        time.sleep(args.gpu_wait_seconds)
        waited += args.gpu_wait_seconds
    if not gpu_ids and not args.dry_run:
        manifest = {
            "search_id": args.search_id,
            "created_at": datetime.now().isoformat(),
            "baseline_metrics_path": str(baseline_metrics),
            "baseline_test_mse": baseline_test_mse,
            "target_test_mse": target_test_mse,
            "current_best_proto_mse": float(args.current_best_proto_mse),
            "plain_caduceus_l6_mse": float(args.plain_caduceus_l6_mse),
            "controller_session": args.controller_session,
            "worker_sessions": [],
            "completed_rounds": [],
            "runs": [],
            "status": "no_idle_gpu",
        }
        _write_json(manifest_path, manifest)
        raise SystemExit("no idle GPU found within wait budget")

    worker_sessions = {gpu_id: f"{args.worker_prefix}{gpu_id}_{args.search_id}" for gpu_id in gpu_ids}
    manifest: Dict[str, Any] = {
        "search_id": args.search_id,
        "created_at": datetime.now().isoformat(),
        "baseline_metrics_path": str(baseline_metrics),
        "baseline_test_mse": baseline_test_mse,
        "target_test_mse": target_test_mse,
        "current_best_proto_mse": float(args.current_best_proto_mse),
        "plain_caduceus_l6_mse": float(args.plain_caduceus_l6_mse),
        "historical_champion_mse": float(args.historical_champion_mse),
        "anchor_test_mse": (float(args.anchor_test_mse) if args.anchor_test_mse is not None else None),
        "extra_bad_gpu_indices": sorted(
            item for item in os.environ.get("EXTRA_BAD_GPU_INDICES", "").split(",") if item.strip()
        ),
        "controller_session": args.controller_session,
        "worker_sessions": worker_sessions,
        "completed_rounds": [],
        "runs": [],
        "status": "dry_run" if args.dry_run else "running",
        "gpu_ids": gpu_ids,
    }
    _write_json(manifest_path, manifest)

    print(f"[PrototypeSearch] repo={repo_root}")
    print(f"[PrototypeSearch] run_dir={run_dir}")
    print(f"[PrototypeSearch] baseline_test_mse={baseline_test_mse:.9f}")
    print(f"[PrototypeSearch] target_test_mse={target_test_mse:.9f}")
    print(f"[PrototypeSearch] current_best_proto_mse={float(args.current_best_proto_mse):.9f}")
    print(f"[PrototypeSearch] plain_caduceus_l6_mse={float(args.plain_caduceus_l6_mse):.9f}")
    print(f"[PrototypeSearch] historical_champion_mse={float(args.historical_champion_mse):.9f}")
    print(f"[PrototypeSearch] anchor_test_mse={args.anchor_test_mse}")
    print(f"[PrototypeSearch] extra_bad_gpu_indices={sorted(item for item in os.environ.get('EXTRA_BAD_GPU_INDICES', '').split(',') if item.strip())}")
    print(f"[PrototypeSearch] gpu_ids={gpu_ids}")
    print(f"[PrototypeSearch] controller_session={args.controller_session}")
    print(f"[PrototypeSearch] worker_sessions={worker_sessions}")

    if args.dry_run:
        planned_jobs = _append_round_jobs(1, round1_cases, run_kind="smoke_only" if args.smoke else "full")
        manifest["planned_round1"] = [
            {
                "case_name": job.case_name,
                "model_name": job.model_name,
                "group": job.group,
                "variant_name": job.variant_name,
                "overrides": job.overrides,
            }
            for job in planned_jobs
        ]
        manifest["planned_round2"] = [
            {
                "case_name": case.case_name,
                "model_name": case.model_name,
                "group": case.group,
                "overrides": case.overrides,
            }
            for case in round2_cases
        ]
        _write_json(manifest_path, manifest)
        return

    try:
        for session_name in worker_sessions.values():
            _ensure_tmux_session(session_name, repo_root)

        round1_jobs = _append_round_jobs(1, round1_cases, run_kind="smoke_only" if args.smoke else "full")
        _dispatch_round(
            repo_root=repo_root,
            python_bin=args.python_bin,
            run_dir=run_dir,
            dispatch_dir=dispatch_dir,
            args=args,
            jobs=round1_jobs,
            manifest=manifest,
            worker_sessions=worker_sessions,
            manifest_path=manifest_path,
        )
        manifest["completed_rounds"].append(1)
        _write_json(manifest_path, manifest)

        if args.smoke:
            manifest["status"] = "completed_smoke"
            _write_json(manifest_path, manifest)
            _run_analyzer(repo_root, args.python_bin, manifest_path)
            print(f"[PrototypeSearch Smoke Done] manifest={manifest_path}")
            return

        round1_best = _best_record(manifest, round_idx=1)
        if round1_best and float(round1_best.get("test_mse", float("inf"))) < float(args.strong_target_mse):
            round2_jobs = _build_variant_jobs(
                2,
                round1_best,
                STAGE1_LOCAL_VARIANTS.get(str(round1_best.get("case_name", "")), []),
            )
            if round2_jobs:
                _dispatch_round(
                    repo_root=repo_root,
                    python_bin=args.python_bin,
                    run_dir=run_dir,
                    dispatch_dir=dispatch_dir,
                    args=args,
                    jobs=round2_jobs,
                    manifest=manifest,
                    worker_sessions=worker_sessions,
                    manifest_path=manifest_path,
                )
                manifest["completed_rounds"].append(2)
                manifest["status"] = "completed"
                _write_json(manifest_path, manifest)
                _run_analyzer(repo_root, args.python_bin, manifest_path)
                print(f"[PrototypeSearch Done] manifest={manifest_path}")
                return

        round2_jobs = _append_round_jobs(2, round2_cases, run_kind="full")
        _dispatch_round(
            repo_root=repo_root,
            python_bin=args.python_bin,
            run_dir=run_dir,
            dispatch_dir=dispatch_dir,
            args=args,
            jobs=round2_jobs,
            manifest=manifest,
            worker_sessions=worker_sessions,
            manifest_path=manifest_path,
        )
        manifest["completed_rounds"].append(2)
        _write_json(manifest_path, manifest)

        best_round2 = _best_record(manifest, round_idx=2)
        if best_round2 and float(best_round2.get("test_mse", float("inf"))) < float(args.current_best_proto_mse):
            round3_jobs = _build_variant_jobs(
                3,
                best_round2,
                STAGE2_LOCAL_VARIANTS.get(str(best_round2.get("model_name", "")), []),
            )
            if round3_jobs:
                _dispatch_round(
                    repo_root=repo_root,
                    python_bin=args.python_bin,
                    run_dir=run_dir,
                    dispatch_dir=dispatch_dir,
                    args=args,
                    jobs=round3_jobs,
                    manifest=manifest,
                    worker_sessions=worker_sessions,
                    manifest_path=manifest_path,
                )
                manifest["completed_rounds"].append(3)
                _write_json(manifest_path, manifest)

        manifest["status"] = "completed"
        _write_json(manifest_path, manifest)
        _run_analyzer(repo_root, args.python_bin, manifest_path)
        print(f"[PrototypeSearch Done] manifest={manifest_path}")
    finally:
        for session_name in worker_sessions.values():
            _kill_tmux_session(session_name)


if __name__ == "__main__":
    main()

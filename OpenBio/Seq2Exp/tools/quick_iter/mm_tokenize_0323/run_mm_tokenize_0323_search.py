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


BAD_GPU_INDICES = {"2", "5", "6"}
BAD_GPU_BUS_IDS = {"00000000:3D:00.0", "00000000:89:00.0", "00000000:B1:00.0"}

COMMON_OVERRIDES = [
    "experiment=hg38/gene_express",
    "model=mm_tokenize_0323_family",
    "task=mm_tokenize_0323_gene_pred",
    "train.single_CV=11",
    "train.gpu_mem=25",
    "dataset.expr_type=CAGE",
    "dataset.cell_type=GM12878",
    "dataset.data_folder=/data1/ytshi/GeneExp",
    "dataset.batch_size=1",
    "dataset.batch_size_eval=1",
    "wandb.mode=offline",
]


@dataclass
class CaseDef:
    case_name: str
    model_name: str
    group: str
    overrides: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Independent mm_tokenize_0323 quick search.")
    parser.add_argument("--python-bin", type=str, default="python")
    parser.add_argument("--run-dir", type=str, required=True)
    parser.add_argument("--search-id", type=str, required=True)
    parser.add_argument("--controller-session", type=str, default="")
    parser.add_argument("--worker-prefix", type=str, default="mmtok_gpu")
    parser.add_argument("--matrix", type=str, required=True)
    parser.add_argument("--mode", choices=["smoke", "full"], default="full")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--gpu-memory-threshold", type=int, default=1024)
    parser.add_argument("--gpu-util-threshold", type=int, default=10)
    parser.add_argument("--gpu-wait-seconds", type=int, default=60)
    parser.add_argument("--gpu-max-wait-seconds", type=int, default=1800)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--smoke-steps", type=int, default=3)
    parser.add_argument("--poll-seconds", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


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
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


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
            if mem_used_mb >= memory_threshold or gpu_util >= util_threshold:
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


def _send_job_to_worker(worker_session: str, script_path: Path) -> None:
    subprocess.run(["tmux", "send-keys", "-t", worker_session, f"bash {shlex.quote(str(script_path))}", "C-m"], check=True)


def _build_quick_args(case: CaseDef, run_dir: Path, run_name: str, mode: str, max_steps: int, smoke_steps: int) -> List[str]:
    steps = smoke_steps if mode == "smoke" else max_steps
    limit_train_batches = smoke_steps if mode == "smoke" else max_steps
    val_batches = 0.05 if mode == "smoke" else 0.1
    test_batches = 0.05 if mode == "smoke" else 0.1
    val_check_interval = "1" if mode == "smoke" else "10"
    cmd = [
        "tools/quick_iter/run_quick_experiment.py",
        "--python-bin",
        "PYTHON_BIN_PLACEHOLDER",
        "--run-root",
        str(run_dir.parent),
        "--run-name",
        run_name,
        "--max-steps",
        str(steps),
        "--val-check-interval",
        str(val_check_interval),
        "--limit-train-batches",
        str(limit_train_batches),
        "--limit-val-batches",
        str(val_batches),
        "--limit-test-batches",
        str(test_batches),
        "--window-size",
        "20",
        "--num-bins",
        "10",
        "--print-every",
        "10",
        "--overrides",
    ]
    cmd.extend(COMMON_OVERRIDES)
    cmd.append(f"model._name_={case.model_name}")
    cmd.extend(case.overrides)
    return cmd


def _write_dispatch_script(
    *,
    repo_root: Path,
    python_bin: str,
    gpu_id: str,
    dispatch_dir: Path,
    case: CaseDef,
    run_dir: Path,
    run_name: str,
    status_path: Path,
    session_log_path: Path,
    mode: str,
    max_steps: int,
    smoke_steps: int,
) -> Path:
    dispatch_dir.mkdir(parents=True, exist_ok=True)
    script_path = dispatch_dir / f"{run_name}.sh"
    run_dir.mkdir(parents=True, exist_ok=True)
    quick_args = _build_quick_args(case, run_dir, run_name, mode=mode, max_steps=max_steps, smoke_steps=smoke_steps)
    quick_args = [python_bin if part == "PYTHON_BIN_PLACEHOLDER" else part for part in quick_args]
    cmd = [python_bin] + quick_args
    payload = {
        "run_name": run_name,
        "case_name": case.case_name,
        "model_name": case.model_name,
        "group": case.group,
        "overrides": list(case.overrides),
        "mode": mode,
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
            "import json, os",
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


def _run_analyzer(repo_root: Path, python_bin: str, manifest_path: Path) -> None:
    subprocess.run(
        [
            python_bin,
            "tools/quick_iter/mm_tokenize_0323/analyze_mm_tokenize_0323.py",
            "--manifest",
            str(manifest_path),
        ],
        cwd=str(repo_root),
        check=True,
    )


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[3]
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    dispatch_dir = run_dir / "_dispatch"
    manifest_path = run_dir / "search_manifest.json"
    cases = _load_case_matrix(Path(args.matrix).resolve())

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
        payload = {
            "search_id": args.search_id,
            "created_at": datetime.now().isoformat(),
            "mode": args.mode,
            "status": "no_idle_gpu",
            "runs": [],
        }
        _write_json(manifest_path, payload)
        raise SystemExit("no idle GPU found")

    worker_sessions = {gpu_id: f"{args.worker_prefix}{gpu_id}_{args.search_id}" for gpu_id in gpu_ids}
    payload: Dict[str, Any] = {
        "search_id": args.search_id,
        "created_at": datetime.now().isoformat(),
        "mode": args.mode,
        "controller_session": args.controller_session,
        "worker_sessions": worker_sessions,
        "runs": [],
        "status": "running",
    }
    _write_json(manifest_path, payload)

    print(f"[MMTokenize0323] repo={repo_root}")
    print(f"[MMTokenize0323] run_dir={run_dir}")
    print(f"[MMTokenize0323] mode={args.mode}")
    print(f"[MMTokenize0323] gpu_ids={gpu_ids}")
    print(f"[MMTokenize0323] controller_session={args.controller_session}")
    print(f"[MMTokenize0323] worker_sessions={worker_sessions}")
    if args.dry_run:
        return

    for session_name in worker_sessions.values():
        _ensure_tmux_session(session_name, cwd=repo_root)

    active: Dict[str, Dict[str, Any]] = {}
    pending = list(cases)
    launch_idx = 0

    while pending or active:
        for gpu_id, session_name in worker_sessions.items():
            if gpu_id in active or not pending:
                continue
            case = pending.pop(0)
            launch_idx += 1
            run_name = f"{args.mode[:1]}_{launch_idx:02d}_{_slugify(case.case_name)}"
            case_run_dir = run_dir / run_name
            status_path = case_run_dir / "dispatch_status.json"
            session_log_path = case_run_dir / "dispatch_session.log"
            script_path = _write_dispatch_script(
                repo_root=repo_root,
                python_bin=args.python_bin,
                gpu_id=gpu_id,
                dispatch_dir=dispatch_dir,
                case=case,
                run_dir=case_run_dir,
                run_name=run_name,
                status_path=status_path,
                session_log_path=session_log_path,
                mode=args.mode,
                max_steps=args.max_steps,
                smoke_steps=args.smoke_steps,
            )
            _send_job_to_worker(session_name, script_path)
            active[gpu_id] = {
                "case": case,
                "run_name": run_name,
                "run_dir": case_run_dir,
                "status_path": status_path,
                "session_log_path": session_log_path,
            }
            payload["runs"].append(
                {
                    "run_name": run_name,
                    "case_name": case.case_name,
                    "model_name": case.model_name,
                    "group": case.group,
                    "overrides": list(case.overrides),
                    "status": "running",
                    "gpu_id": gpu_id,
                    "run_dir": str(case_run_dir.resolve()),
                    "metrics_path": str((case_run_dir / "quick_loss_metrics.json").resolve()),
                }
            )
            _write_json(manifest_path, payload)

        time.sleep(args.poll_seconds)
        finished = []
        for gpu_id, state in active.items():
            status_path = state["status_path"]
            if not status_path.exists():
                continue
            status_payload = _read_json(status_path)
            metrics = _read_metrics_summary(Path(state["run_dir"]) / "quick_loss_metrics.json")
            for rec in payload["runs"]:
                if rec["run_name"] != state["run_name"]:
                    continue
                rec.update(status_payload)
                rec.update(metrics)
                break
            finished.append(gpu_id)

        if finished:
            _write_json(manifest_path, payload)
            _run_analyzer(repo_root, args.python_bin, manifest_path)
            for gpu_id in finished:
                active.pop(gpu_id, None)

    payload["status"] = "completed"
    _write_json(manifest_path, payload)
    _run_analyzer(repo_root, args.python_bin, manifest_path)
    print(f"[MMTokenize0323 Done] manifest={manifest_path}")


if __name__ == "__main__":
    main()

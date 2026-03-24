#!/home/ytshi/.conda/envs/GeneExp/bin/python
from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


VAL_EVENT_RE = re.compile(
    r"Epoch\s+(?P<epoch>\d+),\s+global step\s+(?P<step>\d+):\s+'val/mse'\s+"
    r"(?:(?:reached\s+(?P<mse>\d+\.\d+))|(?:was not in top 1))"
)


@dataclass
class RunSpec:
    label: str
    log_path: Path
    gpu_index: Optional[int] = None


@dataclass
class ValEvent:
    epoch: int
    step: int
    mse: Optional[float]
    raw: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Watch three long-run training logs.")
    parser.add_argument("--interval", type=int, default=30, help="Refresh interval in seconds.")
    parser.add_argument(
        "--run",
        action="append",
        nargs=3,
        metavar=("LABEL", "LOG_PATH", "GPU"),
        help="Run spec triplet; can be repeated.",
    )
    return parser.parse_args()


def default_runs() -> List[RunSpec]:
    return [
        RunSpec(
            label="baseline",
            log_path=Path(
                "/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_baseline/"
                "20260323_lb_bs8_accum8_fresh_vci5000_retry/train_stdout.log"
            ),
            gpu_index=7,
        ),
        RunSpec(
            label="anchor",
            log_path=Path(
                "/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_mm_tokenize_0323/"
                "20260324_lmmtok_anchor_seq20k_bs8_50k/train_stdout.log"
            ),
            gpu_index=3,
        ),
        RunSpec(
            label="peakaware_raw",
            log_path=Path(
                "/data1/ytshi/AIRS/OpenBio/Seq2Exp/outputs/longrun_mm_tokenize_0323/"
                "20260324_lmmtok_peakaware_seq20k_bs8_50k/train_stdout.log"
            ),
            gpu_index=4,
        ),
    ]


def build_runs(args: argparse.Namespace) -> List[RunSpec]:
    if not args.run:
        return default_runs()
    runs: List[RunSpec] = []
    for label, log_path, gpu in args.run:
        runs.append(RunSpec(label=label, log_path=Path(log_path), gpu_index=int(gpu)))
    return runs


def parse_events(log_path: Path) -> List[ValEvent]:
    if not log_path.exists():
        return []
    events: List[ValEvent] = []
    with log_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            m = VAL_EVENT_RE.search(line)
            if not m:
                continue
            mse = m.group("mse")
            events.append(
                ValEvent(
                    epoch=int(m.group("epoch")),
                    step=int(m.group("step")),
                    mse=float(mse) if mse is not None else None,
                    raw=line.rstrip(),
                )
            )
    return events


def best_mse(events: List[ValEvent]) -> Optional[float]:
    vals = [e.mse for e in events if e.mse is not None]
    return min(vals) if vals else None


def latest_event(events: List[ValEvent]) -> Optional[ValEvent]:
    return events[-1] if events else None


def now_str() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())


def fetch_gpu_table() -> Dict[int, str]:
    nvidia_smi = shutil.which("nvidia-smi") or "/usr/bin/nvidia-smi"
    cmd = [
        nvidia_smi,
        "--query-gpu=index,pci.bus_id,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
    except Exception as exc:
        return {-1: f"nvidia-smi failed: {exc}"}
    table: Dict[int, str] = {}
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        idx = int(parts[0])
        table[idx] = f"gpu={idx} pci={parts[1]} mem={parts[2]}MiB util={parts[3]}%"
    return table


def print_history(runs: List[RunSpec], cache: Dict[str, List[ValEvent]]) -> None:
    print(f"[{now_str()}] Historical progress snapshot")
    for run in runs:
        events = cache[run.label]
        print(f"\n== {run.label} ==")
        print(f"log: {run.log_path}")
        if not events:
            print("no val history yet")
            continue
        for event in events:
            mse_txt = f"{event.mse:.5f}" if event.mse is not None else "no_improve"
            print(f"step={event.step:>6} epoch={event.epoch:>2} val/mse={mse_txt}")
        best = best_mse(events)
        last = latest_event(events)
        best_txt = f"{best:.5f}" if best is not None else "n/a"
        last_txt = f"{last.step}" if last is not None else "n/a"
        print(f"best={best_txt} latest_step={last_txt}")
    print("")
    sys.stdout.flush()


def print_summary(runs: List[RunSpec], cache: Dict[str, List[ValEvent]], gpu_table: Dict[int, str]) -> None:
    print(f"[{now_str()}] Current summary")
    gpu_error = gpu_table.get(-1)
    if gpu_error is not None:
        print(f"! gpu probe failed: {gpu_error}")
    for run in runs:
        events = cache[run.label]
        best = best_mse(events)
        last = latest_event(events)
        best_txt = f"{best:.5f}" if best is not None else "n/a"
        if last is None:
            latest_txt = "no_val_yet"
        elif last.mse is None:
            latest_txt = f"step={last.step} no_improve"
        else:
            latest_txt = f"step={last.step} val/mse={last.mse:.5f}"
        gpu_txt = gpu_table.get(run.gpu_index, "gpu_status=n/a") if run.gpu_index is not None else "gpu_status=n/a"
        print(f"- {run.label}: best={best_txt} | {latest_txt} | {gpu_txt}")
    print("")
    sys.stdout.flush()


def main() -> int:
    args = parse_args()
    runs = build_runs(args)

    cache: Dict[str, List[ValEvent]] = {run.label: parse_events(run.log_path) for run in runs}
    printed_counts: Dict[str, int] = {run.label: len(cache[run.label]) for run in runs}

    print_history(runs, cache)
    print_summary(runs, cache, fetch_gpu_table())

    while True:
        time.sleep(args.interval)
        changed = False
        for run in runs:
            events = parse_events(run.log_path)
            old_count = printed_counts[run.label]
            cache[run.label] = events
            if len(events) > old_count:
                for event in events[old_count:]:
                    mse_txt = f"{event.mse:.5f}" if event.mse is not None else "no_improve"
                    print(
                        f"[{now_str()}] update {run.label}: "
                        f"step={event.step} epoch={event.epoch} val/mse={mse_txt}"
                    )
                printed_counts[run.label] = len(events)
                changed = True
        print_summary(runs, cache, fetch_gpu_table())
        if changed:
            sys.stdout.flush()


if __name__ == "__main__":
    raise SystemExit(main())

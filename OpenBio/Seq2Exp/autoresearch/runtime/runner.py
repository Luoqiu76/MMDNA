from __future__ import annotations

import csv
import shlex
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from autoresearch.runtime.parser import parse_quick_metrics
from autoresearch.runtime.utils import ensure_dir, outputs_root, seq2exp_root, slugify, now_stamp


@dataclass
class ExperimentCase:
    case_name: str
    model_name: str
    overrides: List[str] = field(default_factory=list)
    notes: str = ""


def default_python_bin() -> str:
    return sys.executable


def run_matrix(
    *,
    org_name: str,
    results_tsv: Path,
    base_overrides: Iterable[str],
    cases: Iterable[ExperimentCase],
    run_name_prefix: str = "",
    python_bin: Optional[str] = None,
    dry_run: bool = False,
) -> List[Dict[str, object]]:
    results: List[Dict[str, object]] = []
    base_overrides = list(base_overrides)
    python_bin = python_bin or default_python_bin()
    for case in cases:
        result = run_case(
            org_name=org_name,
            base_overrides=base_overrides,
            case=case,
            run_name_prefix=run_name_prefix,
            python_bin=python_bin,
            dry_run=dry_run,
        )
        results.append(result)
    if not dry_run:
        append_results(results_tsv, results)
    return results


def run_case(
    *,
    org_name: str,
    base_overrides: List[str],
    case: ExperimentCase,
    run_name_prefix: str,
    python_bin: str,
    dry_run: bool,
) -> Dict[str, object]:
    repo_root = seq2exp_root()
    run_root = ensure_dir(outputs_root() / org_name)
    prefix = slugify(run_name_prefix or org_name)
    run_name = f"{prefix}_{slugify(case.case_name)}_{now_stamp()}"
    cmd = [
        python_bin,
        "tools/quick_iter/run_quick_experiment.py",
        "--python-bin",
        python_bin,
        "--run-root",
        str(run_root),
        "--run-name",
        run_name,
        "--max-steps",
        "200",
        "--val-check-interval",
        "10",
        "--limit-train-batches",
        "200",
        "--limit-val-batches",
        "0.1",
        "--limit-test-batches",
        "0.1",
        "--window-size",
        "20",
        "--num-bins",
        "10",
        "--print-every",
        "10",
        "--overrides",
        *base_overrides,
        f"model._name_={case.model_name}",
        *case.overrides,
    ]
    result: Dict[str, object] = {
        "case_name": case.case_name,
        "model_name": case.model_name,
        "run_name": run_name,
        "run_dir": str(run_root / run_name),
        "notes": case.notes,
        "command": " ".join(shlex.quote(c) for c in cmd),
    }
    if dry_run:
        result["status"] = "dry_run"
        return result

    proc = subprocess.run(cmd, cwd=str(repo_root), text=True)
    result["status"] = "ok" if proc.returncode == 0 else f"failed:{proc.returncode}"
    metrics = parse_quick_metrics(run_root / run_name / "quick_loss_metrics.json")
    result.update(metrics)
    return result


def append_results(path: Path, rows: List[Dict[str, object]]) -> None:
    ensure_dir(path.parent)
    fieldnames = [
        "case_name",
        "model_name",
        "run_name",
        "run_dir",
        "status",
        "val_mse",
        "test_mse",
        "test_mae",
        "test_pearson",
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


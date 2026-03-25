from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path


def seq2exp_root() -> Path:
    return Path(__file__).resolve().parents[2]


def autoresearch_root() -> Path:
    return Path(__file__).resolve().parents[1]


def orgs_root() -> Path:
    return autoresearch_root() / "orgs"


def templates_root() -> Path:
    return autoresearch_root() / "runtime" / "templates"


def outputs_root() -> Path:
    return seq2exp_root() / "outputs" / "autoresearch"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def now_stamp() -> str:
    return datetime.utcnow().strftime("%Y%m%d_%H%M%S")


def slugify(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


from __future__ import annotations

from pathlib import Path
from string import Template

from autoresearch.runtime.utils import ensure_dir, orgs_root, templates_root


TEMPLATE_FILES = {
    "train.py": "train.py",
    "program.md": "program.md",
    "notes.md": "notes.md",
    "results.tsv": "results.tsv",
    "__init__.py": "__init__.py",
}


def next_org_name() -> str:
    root = ensure_dir(orgs_root())
    used = []
    for item in root.iterdir():
        if item.is_dir() and item.name.startswith("exp") and item.name[3:].isdigit():
            used.append(int(item.name[3:]))
    next_idx = (max(used) + 1) if used else 1
    return f"exp{next_idx:03d}"


def create_org_workspace(name: str, force: bool = False) -> Path:
    org_dir = ensure_dir(orgs_root() / name)
    ctx = {
        "org_name": name,
        "org_dir": str(org_dir),
    }
    for dst_name, src_name in TEMPLATE_FILES.items():
        dst = org_dir / dst_name
        if dst.exists() and not force:
            continue
        template_text = (templates_root() / src_name).read_text(encoding="utf-8")
        dst.write_text(Template(template_text).safe_substitute(ctx), encoding="utf-8")
    return org_dir


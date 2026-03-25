#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

AUTOSEARCH_DIR = Path(__file__).resolve().parent
SEQ2EXP_ROOT = AUTOSEARCH_DIR.parent
if str(SEQ2EXP_ROOT) not in sys.path:
    sys.path.insert(0, str(SEQ2EXP_ROOT))

from autoresearch.runtime.workspace import create_org_workspace, next_org_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a new autoresearch org workspace.")
    parser.add_argument("--name", type=str, default="", help="Workspace name, e.g. exp001")
    parser.add_argument("--force", action="store_true", help="Overwrite existing files in the workspace.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    name = args.name.strip() or next_org_name()
    org_dir = create_org_workspace(name=name, force=args.force)
    print(f"org={name}")
    print(f"path={org_dir}")
    print(f"train={org_dir / 'train.py'}")
    print(f"program={org_dir / 'program.md'}")
    print(f"results={org_dir / 'results.tsv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

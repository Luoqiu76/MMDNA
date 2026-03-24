from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict
import sys

import pytorch_lightning as pl
from omegaconf import OmegaConf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from train import SequenceLightningModule, create_trainer


def _average_results(results) -> Dict[str, float]:
    if not results:
        return {}
    avg: Dict[str, float] = {}
    for result in results:
        for key, value in result.items():
            avg[key] = avg.get(key, 0.0) + float(value)
    for key in list(avg.keys()):
        avg[key] /= len(results)
    return avg


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate an official Seq2Exp checkpoint on the full val set.")
    parser.add_argument("--config-json", required=True, help="Resolved config.json used as the evaluation base.")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path to validate.")
    parser.add_argument("--output-dir", required=True, help="Directory to write validation outputs.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config_json, "r", encoding="utf-8") as f:
        cfg = OmegaConf.create(json.load(f))

    cfg.train.only_test = False
    cfg.train.test = False
    cfg.train.ckpt = None
    cfg.train.remove_val_loader_in_eval = False
    cfg.train.remove_test_loader_in_eval = True
    cfg.trainer.devices = 1
    if "strategy" in cfg.trainer:
        del cfg.trainer["strategy"]
    cfg.wandb = None

    pl.seed_everything(int(cfg.train.seed), workers=True)

    trainer = create_trainer(cfg)
    model = SequenceLightningModule(cfg)
    results = trainer.validate(model, ckpt_path=args.ckpt)
    avg = _average_results(results)

    metrics_path = output_dir / "val_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(avg, f, indent=2, ensure_ascii=False)

    print(json.dumps(avg, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

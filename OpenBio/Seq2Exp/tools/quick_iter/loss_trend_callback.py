from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytorch_lightning as pl
import torch


class QuickLossTrendCallback(pl.Callback):
    """
    记录训练 step loss 并输出趋势摘要（窗口均值 / 分段均值）。

    输出文件（默认）:
    - `quick_loss_metrics.json`
    """

    def __init__(
        self,
        window_size: int = 20,
        num_bins: int = 10,
        print_every_n_steps: int = 10,
        print_val_every_check: bool = True,
        output_file: str = "quick_loss_metrics.json",
    ) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.num_bins = int(num_bins)
        self.print_every_n_steps = int(print_every_n_steps)
        self.print_val_every_check = bool(print_val_every_check)
        self.output_file = output_file
        self.train_step_losses: List[float] = []
        self.train_pred_losses: List[float] = []
        self.train_total_losses: List[float] = []
        self.train_aux_losses: List[float] = []
        self.train_step_records: List[Dict[str, float]] = []
        self.val_snapshots: List[Dict[str, float]] = []

    def _extract_loss(self, outputs: Any) -> float | None:
        if outputs is None:
            return None
        if torch.is_tensor(outputs):
            return float(outputs.detach().cpu().item())
        if isinstance(outputs, dict):
            for k in ("loss", "total_loss"):
                if k in outputs and torch.is_tensor(outputs[k]):
                    return float(outputs[k].detach().cpu().item())
        return None

    def _latest_window_mean(self) -> float | None:
        if len(self.train_step_losses) == 0:
            return None
        w = max(1, self.window_size)
        arr = self.train_step_losses[-w:]
        return float(sum(arr) / len(arr))

    def _bin_means(self, values: List[float]) -> List[float]:
        if len(values) == 0:
            return []
        k = max(1, self.num_bins)
        n = len(values)
        out = []
        for i in range(k):
            start = int(i * n / k)
            end = int((i + 1) * n / k)
            if end <= start:
                continue
            chunk = values[start:end]
            out.append(float(sum(chunk) / len(chunk)))
        return out

    def _metrics_to_float(self, metrics: Dict[str, Any], prefixes: List[str]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for k, v in metrics.items():
            if not any(k.startswith(p) for p in prefixes):
                continue
            if torch.is_tensor(v):
                out[k] = float(v.detach().cpu().item())
            elif isinstance(v, (int, float)):
                out[k] = float(v)
        return out

    def _read_existing(self, path: Path) -> Dict[str, Any]:
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _get_lr(self, trainer: pl.Trainer) -> float | None:
        try:
            opt = trainer.optimizers[0]
            if len(opt.param_groups) == 0:
                return None
            return float(opt.param_groups[0].get("lr", 0.0))
        except Exception:
            return None

    def _metric_float(self, trainer: pl.Trainer, key: str) -> Optional[float]:
        try:
            metrics = dict(trainer.callback_metrics)
            if key not in metrics:
                return None
            v = metrics[key]
            if torch.is_tensor(v):
                return float(v.detach().cpu().item())
            if isinstance(v, (int, float)):
                return float(v)
            return None
        except Exception:
            return None

    def _checkpoint_info(self, trainer: pl.Trainer) -> Dict[str, Any]:
        info: Dict[str, Any] = {}
        ckpt_cb = getattr(trainer, "checkpoint_callback", None)
        if ckpt_cb is not None:
            info["best_model_path"] = str(getattr(ckpt_cb, "best_model_path", ""))
            info["best_model_score"] = (
                float(ckpt_cb.best_model_score.detach().cpu().item())
                if getattr(ckpt_cb, "best_model_score", None) is not None
                else None
            )
            info["last_model_path"] = str(getattr(ckpt_cb, "last_model_path", ""))
        ckpt_dir = Path.cwd() / "checkpoints"
        if ckpt_dir.exists():
            info["checkpoint_files"] = sorted([p.name for p in ckpt_dir.glob("*.ckpt")])
        return info

    def _write_payload(self, trainer: pl.Trainer, extra: Dict[str, Any] | None = None) -> None:
        if not trainer.is_global_zero:
            return
        out_path = Path.cwd() / self.output_file
        payload = self._read_existing(out_path)

        if len(self.train_step_losses) > 0:
            pred_mean = float(sum(self.train_pred_losses) / len(self.train_pred_losses)) if len(self.train_pred_losses) > 0 else None
            total_mean = float(sum(self.train_total_losses) / len(self.train_total_losses)) if len(self.train_total_losses) > 0 else None
            aux_mean = float(sum(self.train_aux_losses) / len(self.train_aux_losses)) if len(self.train_aux_losses) > 0 else None
            payload["train"] = {
                "num_steps": len(self.train_step_losses),
                "first_loss": float(self.train_step_losses[0]),
                "last_loss": float(self.train_step_losses[-1]),
                "mean_loss": float(sum(self.train_step_losses) / len(self.train_step_losses)),
                "min_loss": float(min(self.train_step_losses)),
                "mean_pred_loss": pred_mean,
                "mean_total_loss": total_mean,
                "mean_aux_loss": aux_mean,
                "window_size": self.window_size,
                "latest_window_mean": self._latest_window_mean(),
                "bin_means": self._bin_means(self.train_step_losses),
                "step_losses": self.train_step_losses,
                "pred_step_losses": self.train_pred_losses,
                "total_step_losses": self.train_total_losses,
                "aux_step_losses": self.train_aux_losses,
                "step_records": self.train_step_records,
            }

        if len(self.val_snapshots) > 0:
            payload["val_snapshots"] = self.val_snapshots

        if extra:
            payload.update(extra)

        payload["checkpoint"] = self._checkpoint_info(trainer)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def on_train_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        self.train_step_losses = []
        self.train_pred_losses = []
        self.train_total_losses = []
        self.train_aux_losses = []
        self.val_snapshots = []

    def on_train_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        loss = self._extract_loss(outputs)
        if loss is None:
            return

        # 基于 train.py 的 log_dict 输出，读取分项损失。
        pred_loss = self._metric_float(trainer, "train/pred_loss")
        total_loss = self._metric_float(trainer, "train/total_loss")
        if total_loss is None:
            total_loss = float(loss)
        aux_loss = (float(total_loss) - float(pred_loss)) if pred_loss is not None else None

        self.train_step_losses.append(loss)
        if pred_loss is not None:
            self.train_pred_losses.append(float(pred_loss))
        self.train_total_losses.append(float(total_loss))
        if aux_loss is not None:
            self.train_aux_losses.append(float(aux_loss))

        gstep = int(trainer.global_step)
        win = self._latest_window_mean()
        self.train_step_records.append(
            {
                "step": float(gstep),
                "loss": float(loss),
                "pred_loss": float(pred_loss) if pred_loss is not None else -1.0,
                "total_loss": float(total_loss),
                "aux_loss": float(aux_loss) if aux_loss is not None else -1.0,
                "window_mean": float(win) if win is not None else float(loss),
                "lr": float(self._get_lr(trainer)) if self._get_lr(trainer) is not None else -1.0,
            }
        )
        if self.print_every_n_steps > 0:
            if gstep == 1 or gstep % self.print_every_n_steps == 0:
                msg = (
                    f"[QuickLoss] step={gstep} "
                    f"total={float(total_loss):.6f} "
                    f"window_mean({self.window_size})={win:.6f}"
                )
                if pred_loss is not None:
                    msg += f" pred={float(pred_loss):.6f}"
                if aux_loss is not None:
                    msg += f" aux={float(aux_loss):.6f}"
                print(msg)

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        metrics = self._metrics_to_float(dict(trainer.callback_metrics), prefixes=["val/"])
        if len(metrics) > 0:
            metrics["global_step"] = float(trainer.global_step)
            self.val_snapshots.append(metrics)
            if self.print_val_every_check and trainer.is_global_zero:
                msg_items = []
                for k in ("val/total_loss", "val/mse", "val/mae", "val/r_square"):
                    if k in metrics:
                        msg_items.append(f"{k}={metrics[k]:.6f}")
                msg = " ".join(msg_items) if msg_items else str(metrics)
                print(f"[QuickVal] step={int(trainer.global_step)} {msg}")

    def on_fit_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        final_val = self._metrics_to_float(dict(trainer.callback_metrics), prefixes=["val/"])
        self._write_payload(trainer, extra={"final_val": final_val})

    def on_test_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        final_test = self._metrics_to_float(dict(trainer.callback_metrics), prefixes=["test/"])
        self._write_payload(trainer, extra={"final_test": final_test})

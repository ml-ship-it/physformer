from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple
import json
import time

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LambdaLR
from tqdm import tqdm

from .losses import LogBathymetryLoss, physics_reconstruction_loss
from ..utils.io import ensure_dir


@dataclass
class EpochMetrics:
    total_loss: float
    rmse: float
    rmsle: float
    phys_loss: float
    duration_sec: float


class PhysFormerTrainer:
    def __init__(self, model: nn.Module, dataloaders: Dict, config: Dict, device: torch.device):
        self.model = model.to(device)
        self.dataloaders = dataloaders
        self.config = config
        self.device = device
        train_cfg = config["train"]
        optim_cfg = config["optimizer"]
        self.mse = nn.MSELoss()
        self.log_loss = LogBathymetryLoss(alpha=train_cfg.get("log_loss_alpha", 0.5))
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=optim_cfg["lr"],
            betas=tuple(optim_cfg.get("betas", [0.9, 0.999])),
            weight_decay=optim_cfg.get("weight_decay", 0.05),
        )
        self.scaler = torch.cuda.amp.GradScaler(enabled=bool(config.get("mixed_precision", False) and device.type == "cuda"))
        self.warmup_epochs = int(train_cfg.get("warmup_epochs", 5))
        self.num_epochs = int(train_cfg["num_epochs"])
        self.grad_clip = float(train_cfg.get("grad_clip", 2.0))
        self.output_dir = Path(config["output_dir"])
        ensure_dir(self.output_dir / "checkpoints")
        ensure_dir(self.output_dir / "logs")

        def lr_lambda(epoch):
            return float(epoch + 1) / max(1, self.warmup_epochs) if epoch < self.warmup_epochs else 1.0

        self.warmup_scheduler = LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        self.cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, self.num_epochs - self.warmup_epochs),
            eta_min=optim_cfg.get("min_lr", 1e-7),
        )

    def _forward_losses(self, batch) -> Tuple[torch.Tensor, dict]:
        image = batch["image"].to(self.device, non_blocking=True)
        target_depth = batch["depth"].to(self.device, non_blocking=True)
        outputs = self.model(image)
        rmse = torch.sqrt(self.mse(outputs["depth"], target_depth) + 1e-12)
        rmsle = 2.0 * self.log_loss(outputs["depth"], target_depth)
        phys = physics_reconstruction_loss(image, outputs)
        total = rmse + rmsle + phys
        return total, {"rmse": rmse, "rmsle": rmsle, "phys_loss": phys, "image": image, "pred": outputs, "target": target_depth}

    def _run_epoch(self, split: str, epoch: int) -> EpochMetrics:
        is_train = split == "train"
        self.model.train(is_train)
        total_values, rmse_values, rmsle_values, phys_values = [], [], [], []
        start = time.time()
        context = torch.enable_grad() if is_train else torch.no_grad()
        with context:
            iterator = tqdm(self.dataloaders[split], leave=False, desc=f"{split} {epoch+1}")
            for batch in iterator:
                if is_train:
                    self.optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=self.scaler.is_enabled()):
                    total_loss, parts = self._forward_losses(batch)
                if is_train:
                    self.scaler.scale(total_loss).backward()
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                total_values.append(float(total_loss.detach().cpu()))
                rmse_values.append(float(parts["rmse"].detach().cpu()))
                rmsle_values.append(float(parts["rmsle"].detach().cpu()))
                phys_values.append(float(parts["phys_loss"].detach().cpu()))
        duration = time.time() - start
        return EpochMetrics(
            total_loss=sum(total_values) / max(1, len(total_values)),
            rmse=sum(rmse_values) / max(1, len(rmse_values)),
            rmsle=sum(rmsle_values) / max(1, len(rmsle_values)),
            phys_loss=sum(phys_values) / max(1, len(phys_values)),
            duration_sec=duration,
        )

    def fit(self):
        best_rmse = float("inf")
        patience = int(self.config["train"].get("patience", 20))
        stale_epochs = 0
        history = []
        for epoch in range(self.num_epochs):
            train_metrics = self._run_epoch("train", epoch)
            val_metrics = self._run_epoch("val", epoch)
            if epoch < self.warmup_epochs:
                self.warmup_scheduler.step()
            else:
                self.cosine_scheduler.step()
            record = {
                "epoch": epoch,
                "train": train_metrics.__dict__,
                "val": val_metrics.__dict__,
                "lr": self.optimizer.param_groups[0]["lr"],
            }
            history.append(record)
            self._append_jsonl(record, self.output_dir / "logs" / "history.jsonl")
            if val_metrics.rmse < best_rmse:
                best_rmse = val_metrics.rmse
                stale_epochs = 0
                self._save_checkpoint(epoch, best_only=True)
            else:
                stale_epochs += 1
                if stale_epochs >= patience:
                    break
        return history

    def evaluate(self, split: str = "test"):
        ckpt = self.config.get("evaluation", {}).get("checkpoint")
        if ckpt:
            state = torch.load(ckpt, map_location=self.device)
            self.model.load_state_dict(state["state_dict"])
        metrics = self._run_epoch(split, 0)
        result = metrics.__dict__
        with open(self.output_dir / "logs" / f"{split}_metrics.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        return result

    def _save_checkpoint(self, epoch: int, best_only: bool = False):
        path = self.output_dir / "checkpoints" / ("best.pth" if best_only else f"epoch_{epoch:03d}.pth")
        torch.save({"epoch": epoch + 1, "state_dict": self.model.state_dict()}, path)

    @staticmethod
    def _append_jsonl(record, path: Path):
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

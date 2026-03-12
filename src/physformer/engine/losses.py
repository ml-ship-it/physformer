from __future__ import annotations

import torch
import torch.nn as nn


class LogBathymetryLoss(nn.Module):
    def __init__(self, alpha: float = 0.5, epsilon: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.epsilon = epsilon

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        y = torch.clamp(true, min=self.epsilon)
        y_hat = torch.clamp(pred, min=self.epsilon)
        error = torch.log(y) - torch.log(y_hat)
        mean_error = torch.mean(error)
        mean_sq_error = torch.mean(error * error)
        variance = torch.clamp(mean_sq_error - self.alpha * mean_error * mean_error, min=0.0)
        return torch.sqrt(variance + 1e-12)


def physics_reconstruction_loss(batch_image: torch.Tensor, prediction: dict) -> torch.Tensor:
    _, _, height, width = batch_image.shape
    center_rrs = batch_image[:, :, height // 2, width // 2]
    center_rrs_subsurface = 2 * center_rrs / (1 + 3 * center_rrs + 1e-6)
    exp_term = torch.exp(-prediction["g"] * prediction["depth"])
    reconstructed = prediction["rdp"] + (prediction["rb"] - prediction["rdp"]) * exp_term
    relative_error = torch.abs(reconstructed - center_rrs_subsurface) / (center_rrs_subsurface + 1e-6)
    absolute_error = torch.abs(reconstructed - center_rrs_subsurface)
    return torch.mean(relative_error) + 10.0 * torch.mean(absolute_error)

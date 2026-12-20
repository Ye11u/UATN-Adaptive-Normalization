from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


VALID_MODES = {"source", "tbn", "fixed", "shift", "uncertainty", "uncertainty_gated", "bias_variance"}


@dataclass
class NormSettings:
    mode: str = "source"
    fixed_alpha: float = 0.5
    shift_tau: float = 1.0
    batch_reference: float = 16.0
    uncertainty_mix: float = 0.5
    alpha_max: float = 1.0
    class_reliability: float = 1.0
    between_mean_correction: bool = True
    shift_gate_threshold: float = 0.0


class AdaptiveBatchNorm2d(nn.Module):
    """Frozen BN affine parameters with selectable source/target interpolation.

    No running statistic is updated at test time. ``class_reliability`` is set
    externally from source-BN pseudo-label diversity, so no ground-truth target
    label leaks into adaptation.
    """

    def __init__(self, source: nn.BatchNorm2d):
        super().__init__()
        if not source.track_running_stats:
            raise ValueError("Source BatchNorm must track running statistics")
        self.num_features = source.num_features
        self.eps = source.eps
        self.weight = nn.Parameter(source.weight.detach().clone(), requires_grad=False)
        self.bias = nn.Parameter(source.bias.detach().clone(), requires_grad=False)
        self.register_buffer("running_mean", source.running_mean.detach().clone())
        self.register_buffer("running_var", source.running_var.detach().clone())
        self.settings = NormSettings()
        self.last_alpha = 0.0
        self.last_shift = 0.0
        self.last_gate_open = 0.0

    def configure(self, settings: NormSettings) -> None:
        if settings.mode not in VALID_MODES:
            raise ValueError(f"Unknown mode: {settings.mode}")
        self.settings = settings

    def _alpha(self, x: torch.Tensor, target_mean: torch.Tensor, target_var: torch.Tensor) -> torch.Tensor:
        s = self.settings
        if s.mode == "source":
            return x.new_tensor(0.0)
        if s.mode == "tbn":
            return x.new_tensor(1.0)
        if s.mode == "fixed":
            return x.new_tensor(s.fixed_alpha).clamp(0.0, 1.0)

        if s.mode == "bias_variance":
            # Estimate risk in standardized first and raw second moments.
            z = (x - self.running_mean[None, :, None, None]) / (
                self.running_var[None, :, None, None] + self.eps
            ).sqrt()
            moments = torch.cat((z.mean((2, 3)), z.square().mean((2, 3)) - 1), dim=1)
            b = x.shape[0]
            # One prior degree of freedom prevents zero estimated variance at B=1.
            sampling = (b * moments.var(0, unbiased=False) + 1) / b**2
            signal = (moments.mean(0).square() - sampling).mean().clamp_min(0)
            risk = sampling.mean() + 0.25 * (1 - s.class_reliability)
            return s.alpha_max * signal / (signal + risk + self.eps)

        # Standardized discrepancy: dimensionless and comparable across layers.
        mean_gap = (target_mean - self.running_mean).square() / (self.running_var + self.eps)
        var_gap = (target_var - self.running_var).square() / (self.running_var.square() + self.eps)
        distance = 0.5 * (mean_gap.mean() + var_gap.mean())
        shift = 1.0 - torch.exp(-distance / max(s.shift_tau, self.eps))
        self.last_shift = float(shift.detach())
        if s.mode == "shift":
            return (s.alpha_max * shift).clamp(0.0, 1.0)

        batch_reliability = 1.0 - torch.exp(x.new_tensor(-float(x.shape[0]) / s.batch_reference))
        class_rel = x.new_tensor(s.class_reliability).clamp(0.0, 1.0)
        reliability = s.uncertainty_mix * batch_reliability + (1.0 - s.uncertainty_mix) * class_rel
        alpha = (s.alpha_max * shift * reliability).clamp(0.0, 1.0)
        if s.mode == "uncertainty_gated":
            gate_open = shift > s.shift_gate_threshold
            self.last_gate_open = float(gate_open.detach())
            alpha = alpha * gate_open
        return alpha

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("AdaptiveBatchNorm2d expects NCHW input")
        self.last_shift = 0.0
        self.last_gate_open = 0.0
        if self.settings.mode == "source":
            self.last_alpha = 0.0
            return F.batch_norm(x, self.running_mean, self.running_var, self.weight, self.bias, eps=self.eps)
        target_mean = x.mean(dim=(0, 2, 3))
        target_var = x.var(dim=(0, 2, 3), unbiased=False)
        alpha = self._alpha(x, target_mean, target_var)
        self.last_alpha = float(alpha.detach())

        mean = (1.0 - alpha) * self.running_mean + alpha * target_mean
        # Correct mixture variance includes the between-mean term.
        var = (1.0 - alpha) * self.running_var + alpha * target_var
        if self.settings.between_mean_correction:
            var = var + alpha * (1.0 - alpha) * (self.running_mean - target_mean).square()
        return F.batch_norm(x, mean, var, self.weight, self.bias, training=False, momentum=0.0, eps=self.eps)


def convert_batchnorm(module: nn.Module) -> nn.Module:
    """Recursively replace BatchNorm2d while preserving learned state."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, AdaptiveBatchNorm2d(child))
        else:
            convert_batchnorm(child)
    return module


def set_adaptation(model: nn.Module, **kwargs: float | str) -> None:
    settings = NormSettings(**kwargs)
    for module in model.modules():
        if isinstance(module, AdaptiveBatchNorm2d):
            module.configure(settings)


def adaptation_diagnostics(model: nn.Module) -> tuple[float, float]:
    layers = [m for m in model.modules() if isinstance(m, AdaptiveBatchNorm2d)]
    if not layers:
        return 0.0, 0.0
    return (
        sum(m.last_alpha for m in layers) / len(layers),
        sum(m.last_shift for m in layers) / len(layers),
    )


def gate_diagnostics(model: nn.Module) -> float:
    layers = [m for m in model.modules() if isinstance(m, AdaptiveBatchNorm2d)]
    return sum(m.last_gate_open for m in layers) / len(layers) if layers else 0.0


def pseudo_label_diversity(logits: torch.Tensor, num_classes: int) -> float:
    """Normalized entropy of the hard pseudo-label histogram in [0, 1]."""
    labels = logits.argmax(dim=1)
    counts = torch.bincount(labels, minlength=num_classes).float()
    probs = counts / counts.sum().clamp_min(1.0)
    nz = probs > 0
    entropy = -(probs[nz] * probs[nz].log()).sum()
    denom = torch.log(logits.new_tensor(float(num_classes))).clamp_min(1e-12)
    return float((entropy / denom).clamp(0.0, 1.0))


def label_diversity(labels: torch.Tensor, num_classes: int) -> float:
    """Normalized entropy of a stored hard-label history in [0, 1]."""
    counts = torch.bincount(labels.long(), minlength=num_classes).float()
    probs = counts / counts.sum().clamp_min(1.0)
    nz = probs > 0
    entropy = -(probs[nz] * probs[nz].log()).sum()
    denom = torch.log(counts.new_tensor(float(num_classes))).clamp_min(1e-12)
    return float((entropy / denom).clamp(0.0, 1.0))


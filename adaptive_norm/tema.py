"""CPU port of TEMA with layer-wise rectification (Su et al., AAAI 2024).

Uses the authors' CIFAR-10-C momentum schedule and two-pass inference.
The diagonal Gaussian divergence is computed analytically on the CPU.
"""
import torch
from torch import nn
from torch.nn import functional as F


class TEMALayer(nn.Module):
    def __init__(self, source, momentum):
        super().__init__()
        self.source = source
        self.momentum = momentum
        self.register_buffer("mean", torch.zeros_like(source.running_mean))
        self.register_buffer("var", torch.ones_like(source.running_var))
        self.source_fraction = 0.0
        self.collect = False

    def forward(self, x):
        mean_s, var_s = self.source.running_mean, self.source.running_var
        if self.collect:
            var, mean = torch.var_mean(x, dim=(0, 2, 3), correction=1)
            self.mean.lerp_(mean, self.momentum)
            self.var.lerp_(var, self.momentum)
            vs, vt = var_s + self.source.eps, self.var + self.source.eps
            delta = (mean_s - self.mean).square()
            self.divergence = 0.25 * (vs / vt + vt / vs - 2 + delta * (1 / vs + 1 / vt)).sum()
        a = self.source_fraction
        mean = a * mean_s + (1 - a) * self.mean
        var = a * var_s + (1 - a) * self.var + a * (1 - a) * (mean_s - self.mean).square()
        return F.batch_norm(x, mean, var, self.source.weight, self.source.bias, eps=self.source.eps)


class TEMA(nn.Module):
    def __init__(self, model, batch_size):
        super().__init__()
        self.model = model
        momentum = 0.01 if batch_size <= 2 else 0.1 if batch_size <= 16 else 1.0
        self.layers = []
        for parent in list(model.modules()):
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.BatchNorm2d):
                    layer = TEMALayer(child, momentum)
                    setattr(parent, name, layer)
                    self.layers.append(layer)
        self.register_buffer("prior", torch.zeros(len(self.layers)))

    def forward(self, x):
        for layer, prior in zip(self.layers, self.prior):
            layer.collect = True
            layer.source_fraction = prior
        self.model(x)
        distances = torch.stack([layer.divergence for layer in self.layers])
        norm = (distances - distances.mean()) / distances.std(correction=0).clamp_min(1e-8)
        weights = 0.25 * (1 + norm.clamp(-1, 1))
        for layer, weight in zip(self.layers, weights):
            layer.collect = False
            layer.source_fraction = weight
        self.prior.lerp_(weights, 0.1)
        return self.model(x)

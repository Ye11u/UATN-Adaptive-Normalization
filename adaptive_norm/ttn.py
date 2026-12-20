"""Small-CNN implementation of TTN equations (2)–(6), Lim et al., ICLR 2023."""
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.transforms import RandomAffine


class TTNLayer(nn.Module):
    def __init__(self, source, prior):
        super().__init__()
        self.source = source
        self.alpha = nn.Parameter(prior.clone())
        self.register_buffer("prior", prior.clone())

    def forward(self, x):
        v, m = torch.var_mean(x, (0, 2, 3), correction=0)
        ms, vs = self.source.running_mean, self.source.running_var
        a = self.alpha
        mean = torch.lerp(ms, m, a)
        var = torch.lerp(vs, v, a) + a * (1 - a) * (ms - m).square()
        z = (x - mean[None, :, None, None]) * (var + self.source.eps).rsqrt()[None, :, None, None]
        return z * self.source.weight[None, :, None, None] + self.source.bias[None, :, None, None]


def install_ttn(model, priors):
    layers = []
    for parent in list(model.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.BatchNorm2d):
                layer = TTNLayer(child, priors[len(layers)])
                setattr(parent, name, layer)
                layers.append(layer)
    return layers


def fit_ttn(model, dataset, device, seed, samples=128, epochs=5, batch_size=64):
    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:samples].tolist()
    subset = Subset(dataset, indices)
    model.eval().requires_grad_(False)
    params = []
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            params.extend((layer.weight.requires_grad_(True), layer.bias.requires_grad_(True)))
    augment = RandomAffine(degrees=16, translate=(0.12, 0.12), scale=(0.8, 1.2))
    similarities = [torch.zeros_like(p) for p in params]
    for x, y in DataLoader(subset, batch_size=1):
        x, y = x.to(device), y.to(device)
        clean = torch.autograd.grad(F.cross_entropy(model(x), y), params)
        shifted = torch.autograd.grad(F.cross_entropy(model(augment(x)), y), params)
        for total, g, h in zip(similarities, clean, shifted):
            total.add_(g.sign() * h.sign())
    scores = torch.cat(similarities) / len(subset)
    scores = (scores - scores.min()) / (scores.max() - scores.min()).clamp_min(1e-8)
    gamma_beta = scores.split([p.numel() for p in params])
    priors = [(1 - (g + b) / 2).square() for g, b in zip(gamma_beta[::2], gamma_beta[1::2])]
    model.requires_grad_(False)
    layers = install_ttn(model, priors)
    optimizer = torch.optim.Adam([layer.alpha for layer in layers], lr=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, generator=generator)
    for _ in range(epochs):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(augment(x))
            penalty = torch.cat([(layer.alpha - layer.prior).square() for layer in layers]).mean()
            optimizer.zero_grad(set_to_none=True)
            (F.cross_entropy(logits, y) + penalty).backward()
            optimizer.step()
            with torch.no_grad():
                for layer in layers:
                    layer.alpha.clamp_(0, 1)
        scheduler.step()
    return [layer.alpha.detach().cpu() for layer in layers]

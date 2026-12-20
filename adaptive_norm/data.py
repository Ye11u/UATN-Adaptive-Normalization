from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence
import io
from functools import lru_cache
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms


CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def load_digits_pilot(train: bool, corruption: str = "clean", severity: int = 0) -> Dataset:
    from sklearn.datasets import load_digits

    data = load_digits()
    images = torch.from_numpy(data.images).float().unsqueeze(1) / 16
    return _gray_split(images, data.target, train, corruption, severity, size=16)


@lru_cache(maxsize=1)
def _read_neu_archive(path: str) -> tuple[torch.Tensor, np.ndarray]:
    from PIL import Image

    aliases = [
        ("crazing", "cr"), ("inclusion", "in"), ("patches", "pa"),
        ("pitted_surface", "ps"), ("rolled-in_scale", "rs"), ("scratches", "sc"),
    ]
    images, targets = [], []
    with ZipFile(path) as archive:
        for name in sorted(archive.namelist()):
            p = Path(name)
            if p.suffix.lower() not in {".bmp", ".png", ".jpg", ".jpeg"} or "__MACOSX" in p.parts:
                continue
            candidates = {part.lower() for part in p.parts[:-1]}
            candidates.add(p.stem.lower().rsplit("_", 1)[0])
            matches = [i for i, keys in enumerate(aliases) if candidates.intersection(keys)]
            if not matches and candidates.intersection({"gg", "sp", "rp"}):
                continue
            if len(matches) != 1:
                raise ValueError(f"Unrecognized or ambiguous NEU image class: {name}")
            with Image.open(io.BytesIO(archive.read(name))) as image:
                images.append(transforms.ToTensor()(image.convert("L").resize((32, 32), Image.Resampling.BILINEAR)))
            targets.append(matches[0])
    counts = np.bincount(targets, minlength=6)
    if not np.all(counts >= 300):
        raise ValueError(f"Expected at least 300 images per selected NEU class, found {counts}")
    labels = np.array(targets)
    rng = np.random.default_rng(1401)
    keep = np.concatenate([rng.choice(np.flatnonzero(labels == c), 300, replace=False) for c in range(6)])
    return torch.stack([images[i] for i in keep]), labels[keep]


def load_neu_pilot(path: str, train: bool, corruption: str = "clean", severity: int = 0) -> Dataset:
    images, labels = _read_neu_archive(path)
    return _gray_split(images, labels, train, corruption, severity, size=32)


def _gray_split(images, labels, train, corruption, severity, size) -> Dataset:
    from sklearn.model_selection import train_test_split

    fit, test = train_test_split(
        np.arange(len(labels)), test_size=0.25, random_state=730, stratify=labels
    )
    indices = fit if train else test
    images = images[indices]
    if images.shape[-1] != size:
        images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
    images = images.repeat(1, 3, 1, 1)
    generator = torch.Generator().manual_seed(864)
    if corruption != "clean":
        images = torch.stack([_synthetic_corruption(x, corruption, severity, generator) for x in images])
    return TensorDatasetWithTargets((images - 0.30) / 0.35, torch.from_numpy(labels[indices]))


class TensorDatasetWithTargets(Dataset):
    def __init__(self, images: torch.Tensor, labels: torch.Tensor):
        self.images = images
        self.targets = labels.tolist()

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.images[index], int(self.targets[index])


def _synthetic_corruption(x: torch.Tensor, name: str, severity: int, generator: torch.Generator) -> torch.Tensor:
    """Deterministic, lightweight shifts; not claimed to reproduce CIFAR-10-C."""
    strength = severity / 5.0
    if name == "clean":
        return x
    if name == "gaussian_noise":
        noise = torch.randn(x.shape, generator=generator, dtype=x.dtype)
        return (x + noise * (0.08 + 0.20 * strength)).clamp(0, 1)
    if name == "brightness":
        return (x + 0.35 * strength).clamp(0, 1)
    if name == "contrast":
        center = x.mean(dim=(1, 2), keepdim=True)
        return ((x - center) * (1.0 - 0.75 * strength) + center).clamp(0, 1)
    if name == "blur":
        kernel = 3 if severity <= 2 else 5
        return F.avg_pool2d(x.unsqueeze(0), kernel, stride=1, padding=kernel // 2).squeeze(0)
    raise ValueError(f"Unknown synthetic corruption: {name}")


def load_cifar10(
    root: str | Path,
    train: bool,
    download: bool,
    max_samples: int | None = None,
) -> Dataset:
    transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR_MEAN, CIFAR_STD)])
    dataset = datasets.CIFAR10(root=str(root), train=train, download=download, transform=transform)
    if max_samples is not None:
        dataset = Subset(dataset, range(min(max_samples, len(dataset))))
    return dataset


def load_shifted_cifar10(
    root: str | Path,
    cifar10c_root: str | Path | None,
    corruption: str,
    severity: int,
    seed: int,
    download: bool,
    max_samples: int | None,
) -> Dataset:
    """Load official CIFAR-10-C arrays when present, otherwise generate named shifts.

    CIFAR-10-C stores 10k samples for each of five severities in one .npy file.
    Synthetic fallback is explicitly labeled in result output via the config.
    """
    if cifar10c_root and corruption != "clean":
        croot = Path(cifar10c_root)
        image_path = croot / f"{corruption}.npy"
        label_path = croot / "labels.npy"
        if not image_path.exists() or not label_path.exists():
            raise FileNotFoundError(
                f"Official CIFAR-10-C files not found: {image_path} and {label_path}. "
                "Set cifar10c_root to null only for explicitly synthetic pilot shifts."
            )
        else:
            start, stop = (severity - 1) * 10_000, severity * 10_000
            images = torch.from_numpy(np.load(image_path, mmap_mode="r")[start:stop].copy()).permute(0, 3, 1, 2).float() / 255.0
            labels = torch.from_numpy(np.load(label_path, mmap_mode="r")[:10_000].copy()).long()
            if max_samples is not None:
                images, labels = images[:max_samples], labels[:max_samples]
            mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
            std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
            return TensorDatasetWithTargets((images - mean) / std, labels)

    base = datasets.CIFAR10(root=str(root), train=False, download=download, transform=transforms.ToTensor())
    limit = min(max_samples or len(base), len(base))
    g = torch.Generator().manual_seed(seed + 1009 * severity)
    images, labels = [], []
    for i in range(limit):
        image, label = base[i]
        images.append(_synthetic_corruption(image, corruption, severity, g))
        labels.append(label)
    tensor = torch.stack(images)
    mean = torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD).view(1, 3, 1, 1)
    return TensorDatasetWithTargets((tensor - mean) / std, torch.tensor(labels))


def dataset_targets(dataset: Dataset) -> np.ndarray:
    if isinstance(dataset, Subset):
        base = dataset_targets(dataset.dataset)
        return base[np.asarray(dataset.indices)]
    if not hasattr(dataset, "targets"):
        raise TypeError("Dataset must expose targets")
    return np.asarray(dataset.targets, dtype=np.int64)


def class_imbalanced_order(
    labels: Sequence[int] | np.ndarray,
    chunk_size: int,
    dirichlet_alpha: float | None,
    seed: int,
) -> list[int]:
    """Order all samples into locally imbalanced chunks without dropping data.

    ``None`` yields an i.i.d.-like shuffle. Smaller Dirichlet alpha yields stronger
    temporal class concentration. Labels are used only to construct the benchmark,
    never by the adaptive normalization method.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    if dirichlet_alpha is None:
        return rng.permutation(len(labels)).tolist()
    classes = np.unique(labels)
    queues = {int(c): list(rng.permutation(np.flatnonzero(labels == c))) for c in classes}
    order: list[int] = []
    while len(order) < len(labels):
        available = np.array([len(queues[int(c)]) > 0 for c in classes])
        probs = rng.dirichlet(np.full(len(classes), dirichlet_alpha)) * available
        if probs.sum() == 0:
            break
        probs /= probs.sum()
        n = min(chunk_size, len(labels) - len(order))
        requested = rng.multinomial(n, probs)
        chunk: list[int] = []
        for c, take in zip(classes, requested):
            q = queues[int(c)]
            actual = min(int(take), len(q))
            chunk.extend(q[-actual:] if actual else [])
            if actual:
                del q[-actual:]
        # Fill allocation shortfalls from remaining classes.
        if len(chunk) < n:
            remaining = [idx for c in classes for idx in queues[int(c)]]
            rng.shuffle(remaining)
            for idx in remaining[: n - len(chunk)]:
                c = int(labels[idx])
                queues[c].remove(idx)
                chunk.append(idx)
        rng.shuffle(chunk)
        order.extend(chunk)
    if len(order) != len(labels) or len(set(order)) != len(labels):
        raise RuntimeError("Stream construction must use every sample exactly once")
    return order


from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from adaptive_norm.data import CIFAR_MEAN, CIFAR_STD, load_digits_pilot, load_neu_pilot
from adaptive_norm.model import SmallCifarCNN
from adaptive_norm.utils import device_from_config, load_config, seed_everything


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/quick.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--all-seeds", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = device_from_config(cfg["experiment"]["device"])
    torch.set_num_threads(int(cfg["experiment"].get("num_threads", 4)))

    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    if cfg["data"].get("dataset") == "digits":
        dataset = load_digits_pilot(train=True)
    elif cfg["data"].get("dataset") == "neu":
        dataset = load_neu_pilot(cfg["data"]["archive"], train=True)
    else:
        dataset = datasets.CIFAR10(
            root=cfg["data"]["root"], train=True, download=cfg["data"]["download"], transform=train_tf
        )
    max_train = cfg["training"].get("max_samples")
    if max_train:
        dataset = Subset(dataset, range(min(int(max_train), len(dataset))))
    seeds = cfg["experiment"]["seeds"] if args.all_seeds else [args.seed or cfg["experiment"]["seeds"][0]]
    for seed in seeds:
        seed_everything(int(seed))
        generator = torch.Generator().manual_seed(int(seed))
        loader = DataLoader(
            dataset, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=0, generator=generator
        )
        model = SmallCifarCNN(num_classes=cfg["model"]["num_classes"], width=cfg["model"]["width"]).to(device)
        optimizer = torch.optim.SGD(
            model.parameters(), lr=cfg["training"]["lr"], momentum=0.9, weight_decay=5e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["training"]["epochs"])
        criterion = nn.CrossEntropyLoss()
        for epoch in range(cfg["training"]["epochs"]):
            model.train()
            total_loss = correct = seen = 0
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad(set_to_none=True)
                logits = model(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.detach()) * len(labels)
                correct += int((logits.argmax(1) == labels).sum())
                seen += len(labels)
            scheduler.step()
            print(f"seed={seed} epoch={epoch + 1:02d} loss={total_loss / seen:.4f} acc={correct / seen:.4f}")
        checkpoint = Path(cfg["model"]["checkpoint"].format(seed=seed))
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"model": model.state_dict(), "config": cfg, "seed": seed}, checkpoint)
        print(f"saved={checkpoint}")


if __name__ == "__main__":
    main()


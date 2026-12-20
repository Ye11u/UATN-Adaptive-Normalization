from __future__ import annotations

import argparse
import csv
import itertools
from collections import deque
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from adaptive_norm.data import class_imbalanced_order, dataset_targets, load_cifar10, load_digits_pilot, load_neu_pilot, load_shifted_cifar10
from adaptive_norm.metrics import classification_metrics
from adaptive_norm.model import SmallCifarCNN
from adaptive_norm.tema import TEMA
from adaptive_norm.ttn import TTNLayer, fit_ttn, install_ttn
from adaptive_norm.normalization import (
    adaptation_diagnostics,
    gate_diagnostics,
    convert_batchnorm,
    pseudo_label_diversity,
    label_diversity,
    set_adaptation,
)
from adaptive_norm.utils import device_from_config, load_config, seed_everything


def method_settings(method: str, cfg: dict, class_reliability: float) -> dict:
    common = cfg["normalization"]
    mapping = {
        "source": "source",
        "tbn": "tbn",
        "fixed": "fixed",
        "shift_only": "shift",
        "uncertainty_aware": "uncertainty",
        "uatn_v2": "uncertainty",
        "uatn_v3": "uncertainty_gated",
        "bias_variance": "bias_variance",
        "batch_only": "uncertainty",
        "class_only": "uncertainty",
        "uncertainty_no_var_correction": "uncertainty",
    }
    uncertainty_mix = float(common["uncertainty_mix"])
    if method == "batch_only":
        uncertainty_mix = 1.0
    elif method == "class_only":
        uncertainty_mix = 0.0
    return {
        "mode": mapping[method],
        "fixed_alpha": float(common["fixed_alpha"]),
        "shift_tau": float(common["shift_tau"]),
        "batch_reference": float(common["batch_reference"]),
        "uncertainty_mix": uncertainty_mix,
        "alpha_max": float(common["alpha_max"]),
        "class_reliability": class_reliability,
        "between_mean_correction": method != "uncertainty_no_var_correction",
        "shift_gate_threshold": float(common.get("shift_gate_threshold", 0.0)),
    }


@torch.inference_mode()
def evaluate_method(model, loader, method: str, cfg: dict, device: torch.device) -> dict[str, float]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    losses: list[float] = []
    alphas: list[float] = []
    shifts: list[float] = []
    diversities: list[float] = []
    gate_rates: list[float] = []
    rolling_labels: deque[int] = deque(maxlen=int(cfg["normalization"].get("rolling_window", 16)))
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        # Pre-adaptation source pass supplies label-free pseudo-label diversity.
        diversity = 0.0
        if method in {"uncertainty_aware", "uatn_v2", "uatn_v3", "class_only", "uncertainty_no_var_correction", "bias_variance"}:
            set_adaptation(model, **method_settings("source", cfg, 1.0))
            source_logits = model(images)
            if method in {"uatn_v2", "uatn_v3"}:
                rolling_labels.extend(source_logits.argmax(1).cpu().tolist())
                diversity = label_diversity(
                    torch.tensor(list(rolling_labels)), cfg["model"]["num_classes"]
                )
            else:
                diversity = pseudo_label_diversity(source_logits, cfg["model"]["num_classes"])
        if method not in {"ttn", "tema"}:
            set_adaptation(model, **method_settings(method, cfg, diversity))
        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
        alpha, shift = adaptation_diagnostics(model)
        if method == "tema":
            alpha = 1 - sum(float(layer.source_fraction) for layer in model.layers) / len(model.layers)
        elif method == "ttn":
            alpha = float(torch.cat([layer.alpha for layer in model.modules() if isinstance(layer, TTNLayer)]).mean())
        y_true.extend(labels.cpu().tolist())
        y_pred.extend(logits.argmax(1).cpu().tolist())
        losses.append(float(loss))
        alphas.append(alpha)
        shifts.append(shift)
        gate_rates.append(gate_diagnostics(model) if method == "uatn_v3" else 0.0)
        diversities.append(diversity)
    metrics = classification_metrics(y_true, y_pred, cfg["model"]["num_classes"])
    metrics.update({
        "nll": sum(losses) / len(y_true),
        "mean_alpha": sum(alphas) / len(alphas),
        "mean_shift_score": sum(shifts) / len(shifts),
        "mean_pseudo_diversity": (sum(diversities) / len(diversities)
                                  if method in {"uncertainty_aware", "uatn_v2", "uatn_v3", "class_only",
                                                "uncertainty_no_var_correction", "bias_variance"} else None),
        "mean_gate_open_rate": sum(gate_rates) / len(gate_rates),
        "n_samples": len(y_true),
    })
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/quick.yaml")
    parser.add_argument("--methods", nargs="+")
    parser.add_argument("--output")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = device_from_config(cfg["experiment"]["device"])
    torch.set_num_threads(int(cfg["experiment"].get("num_threads", 4)))
    checkpoints: dict[int, dict] = {}
    ttn_weights: dict[int, list] = {}
    methods = args.methods or cfg["evaluation"]["methods"]

    rows: list[dict] = []
    grid = itertools.product(
        cfg["experiment"]["seeds"],
        cfg["evaluation"]["corruptions"],
        cfg["evaluation"]["severities"],
        cfg["evaluation"]["batch_sizes"],
        cfg["evaluation"]["stream_dirichlet_alpha"],
    )
    dataset_name = cfg["data"].get("dataset", "cifar10")
    for seed, corruption, severity, batch_size, stream_alpha in grid:
        if corruption == "clean" and severity != cfg["evaluation"]["severities"][0]:
            continue
        severity = 0 if corruption == "clean" else severity
        seed_everything(int(seed))
        if int(seed) not in checkpoints:
            checkpoint_path = cfg["model"]["checkpoint"].format(seed=seed)
            checkpoints[int(seed)] = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        checkpoint = checkpoints[int(seed)]
        if dataset_name == "digits":
            dataset = load_digits_pilot(False, corruption, severity)
        elif dataset_name == "neu":
            dataset = load_neu_pilot(cfg["data"]["archive"], False, corruption, severity)
        else:
            dataset = load_shifted_cifar10(
                root=cfg["data"]["root"],
                cifar10c_root=cfg["data"].get("cifar10c_root"),
                corruption=corruption,
                severity=int(severity),
                seed=int(seed),
                download=cfg["data"]["download"],
                max_samples=cfg["evaluation"].get("max_samples"),
            )
        shift_source = f"{dataset_name}_clean" if corruption == "clean" else f"{dataset_name}_synthetic"
        if dataset_name == "cifar10" and corruption != "clean" and cfg["data"].get("cifar10c_root"):
            shift_source = "cifar10c"
        alpha = None if stream_alpha == "balanced" else float(stream_alpha)
        order = class_imbalanced_order(
            dataset_targets(dataset), int(cfg["evaluation"]["stream_chunk_size"]), alpha, int(seed)
        )
        loader = DataLoader(Subset(dataset, order), batch_size=int(batch_size), shuffle=False, num_workers=0)
        for method in methods:
            model = SmallCifarCNN(
                num_classes=cfg["model"]["num_classes"], width=cfg["model"]["width"]
            )
            model.load_state_dict(checkpoint["model"])
            if method == "ttn":
                if seed not in ttn_weights:
                    if dataset_name == "neu":
                        source_data = load_neu_pilot(cfg["data"]["archive"], train=True)
                    elif dataset_name == "digits":
                        source_data = load_digits_pilot(train=True)
                    else:
                        source_data = load_cifar10(cfg["data"]["root"], True, cfg["data"]["download"],
                                                   cfg["training"].get("max_samples"))
                    ttn_weights[seed] = fit_ttn(model.to(device), source_data, device, seed,
                                                **cfg.get("ttn", {}))
                    model = SmallCifarCNN(cfg["model"]["num_classes"], cfg["model"]["width"])
                    model.load_state_dict(checkpoint["model"])
                install_ttn(model, ttn_weights[seed])
            elif method == "tema":
                model = TEMA(model, int(batch_size))
            else:
                convert_batchnorm(model)
            model.to(device).eval()
            metrics = evaluate_method(model, loader, method, cfg, device)
            row = {
                "seed": seed,
                "corruption": corruption,
                "severity": severity,
                "batch_size": batch_size,
                "stream_alpha": stream_alpha,
                "method": method,
                "shift_source": shift_source,
                **metrics,
            }
            rows.append(row)
            print(f"seed={seed} {corruption}/{severity} B={batch_size} stream={stream_alpha} "
                  f"{method} BA={metrics['balanced_accuracy']:.4f}")

    out = Path(args.output or cfg["evaluation"]["output_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"saved={out}")


if __name__ == "__main__":
    main()


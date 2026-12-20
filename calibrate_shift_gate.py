from __future__ import annotations

import argparse
import json
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from adaptive_norm.data import load_neu_pilot
from adaptive_norm.model import SmallCifarCNN
from adaptive_norm.normalization import AdaptiveBatchNorm2d, convert_batchnorm, label_diversity, set_adaptation
from adaptive_norm.utils import device_from_config, load_config, seed_everything
from evaluate import method_settings


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="results/uatn_v3_shift_calibration.json")
    args = parser.parse_args()
    cfg = load_config(args.config)
    device = device_from_config(cfg["experiment"]["device"])
    torch.set_num_threads(int(cfg["experiment"].get("num_threads", 4)))
    percentile = float(cfg["normalization"].get("shift_gate_percentile", 95.0))
    source_data = load_neu_pilot(cfg["data"]["archive"], train=True)
    all_scores: list[float] = []
    per_seed: dict[str, dict[str, float]] = {}

    for seed in cfg["experiment"]["seeds"]:
        seed_everything(int(seed))
        checkpoint = torch.load(cfg["model"]["checkpoint"].format(seed=seed), map_location="cpu", weights_only=False)
        model = SmallCifarCNN(cfg["model"]["num_classes"], cfg["model"]["width"])
        model.load_state_dict(checkpoint["model"])
        convert_batchnorm(model)
        model.to(device).eval()
        history: deque[int] = deque(maxlen=int(cfg["normalization"]["rolling_window"]))
        seed_scores: list[float] = []
        for images, _ in DataLoader(source_data, batch_size=1, shuffle=False, num_workers=0):
            images = images.to(device)
            set_adaptation(model, **method_settings("source", cfg, 1.0))
            source_logits = model(images)
            history.extend(source_logits.argmax(1).cpu().tolist())
            diversity = label_diversity(torch.tensor(list(history)), cfg["model"]["num_classes"])
            set_adaptation(model, **method_settings("uatn_v2", cfg, diversity))
            model(images)
            seed_scores.extend(m.last_shift for m in model.modules() if isinstance(m, AdaptiveBatchNorm2d))
        all_scores.extend(seed_scores)
        per_seed[str(seed)] = {
            "n_layer_scores": len(seed_scores),
            "mean": float(np.mean(seed_scores)),
            "p95": float(np.percentile(seed_scores, percentile)),
        }

    result = {
        "calibration_data": "NEU source-side clean training split; labels unused",
        "batch_size": 1,
        "rolling_window": int(cfg["normalization"]["rolling_window"]),
        "percentile": percentile,
        "n_layer_scores": len(all_scores),
        "threshold": float(np.percentile(all_scores, percentile)),
        "mean": float(np.mean(all_scores)),
        "per_seed": per_seed,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

from collections import OrderedDict

import torch


def load_weights(model, path, device="cpu"):
    """Load a checkpoint saved by train.py (handles 'module.' prefixes and thop buffers)."""
    try:
        ckpt = torch.load(path, map_location=device, weights_only=False)
    except TypeError:  # PyTorch < 1.13 has no weights_only argument
        ckpt = torch.load(path, map_location=device)
    sd = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    clean = OrderedDict()
    for k, v in sd.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if k.endswith("total_ops") or k.endswith("total_params"):
            continue
        clean[k] = v
    model.load_state_dict(clean, strict=True)
    return ckpt.get("epoch") if isinstance(ckpt, dict) else None

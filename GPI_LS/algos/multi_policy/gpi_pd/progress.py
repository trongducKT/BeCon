"""Terminal progress helpers for GPI-LS runs."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch as th


def log_progress(message: str) -> None:
    """Print a GPI-LS progress line immediately."""
    print(f"[gpi_ls] {message}", flush=True)


def format_weight(weight: Any) -> str:
    """Format a weight vector compactly for terminal logs."""
    return np.array2string(np.asarray(weight), precision=4, suppress_small=True)


def describe_device(device: Any) -> str:
    """Return a human-readable CPU/GPU description for a torch device."""
    resolved = th.device(device)
    if resolved.type == "cuda":
        if th.cuda.is_available():
            index = resolved.index if resolved.index is not None else th.cuda.current_device()
            return f"{resolved} (GPU: {th.cuda.get_device_name(index)})"
        return f"{resolved} (GPU requested, but torch.cuda.is_available()=False)"
    return f"{resolved} (CPU)"


def progress_interval(total_timesteps: int, eval_freq: int | None = None) -> int:
    """Log roughly ten progress updates per train iteration, capped by eval frequency."""
    total_timesteps = max(1, int(total_timesteps))
    interval = max(1, total_timesteps // 10)
    if eval_freq is not None and eval_freq > 0:
        interval = min(interval, int(eval_freq))
    return max(1, interval)

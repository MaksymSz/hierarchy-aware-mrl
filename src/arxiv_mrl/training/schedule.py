"""Per-step learning-rate multiplier: linear warmup, then constant or cosine decay to zero."""

import math

SCHEDULES = ("constant", "cosine")


def lr_multiplier(step: int, total_steps: int, warmup_ratio: float, schedule: str) -> float:
    """Factor applied to the base learning rate at optimizer ``step`` (0-based)."""
    if schedule not in SCHEDULES:
        raise ValueError(f"Unknown lr schedule {schedule!r}; choose from {SCHEDULES}")
    warmup = int(total_steps * warmup_ratio)
    if step < warmup:
        return (step + 1) / warmup
    if schedule == "constant":
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))

"""Validate protocols before allocating a market or neural network."""

import json
import math
from pathlib import Path

DEFAULTS = dict(
    seed=917, supply="legacy", duration_min=5, duration_max=15, gap_min=5, gap_max=20,
    order_cap=32, ask_cap=10_000_000, free_visibility=False,
    half_life=100, device="cpu", threads=1, hidden=128, rollout=32,
    mode="adaptive", lr=0.0003, temperature=1.0, debug_start=0, debug_end=0,
    checkpoint_interval=10_000, commit_interval=32, rate=0,
    budget_gb=5.0, floor_gb=20.0, ram_gb=24.0, vram_gb=6.0,
)
MODES = ("adaptive", "random", "frozen", "wait")
SUPPLIES = ("legacy", "staggered", "starting")
LIMITS = ("budget_gb", "floor_gb", "ram_gb", "vram_gb", "rate")


def configuration(path=None, **overrides):
    supplied = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else {}
    values = DEFAULTS | supplied | {k: v for k, v in overrides.items() if v is not None}
    if extra := values.keys() - DEFAULTS.keys():
        raise ValueError(f"Unknown settings: {sorted(extra)}")
    for key, default in DEFAULTS.items():
        value = values[key]
        if type(default) is float:
            if type(value) not in (float, int) or not math.isfinite(value):
                raise ValueError(f"Expected finite number for {key}")
        elif type(value) is not type(default):
            raise ValueError(f"Expected {type(default).__name__} for {key}")
        if type(default) in (float, int):
            minimum_zero = key in ("rate", "seed", "debug_start", "debug_end", "floor_gb", "gap_min", "gap_max")
            if value < 0 or (value == 0 and not minimum_zero):
                raise ValueError(f"Invalid {key}={value}")
    if values["mode"] not in MODES or values["device"] not in ("cpu", "cuda"):
        raise ValueError("Unknown policy mode or device")
    if values["supply"] not in SUPPLIES:
        raise ValueError("Unknown inventory supply mode")
    if values["duration_min"] > values["duration_max"] or values["duration_max"] > 20:
        raise ValueError("Inclusive auction durations must fit 500 attempts in 10,000 ticks")
    if values["gap_min"] > values["gap_max"] or values["ask_cap"] >= 2**31:
        raise ValueError("Invalid gap range or ask limit")
    start, end = values["debug_start"], values["debug_end"]
    if (start == 0) != (end == 0) or start > end:
        raise ValueError("Set both debug bounds to positive ordered ticks, or both to zero")
    if values["seed"] >= 2**63:
        raise ValueError("Use a seed below 2^63")
    return values

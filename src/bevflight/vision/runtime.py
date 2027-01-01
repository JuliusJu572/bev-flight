"""Pick a local PyTorch device, with a per-process budget for Apple GPUs."""

from __future__ import annotations

import torch


def setup(device="auto", *, memory_gib=3.0, threads=2):
    if not memory_gib > 0 or threads < 1:
        raise ValueError("positive memory budget and thread count required")
    torch.set_num_threads(threads)
    if device == "auto":
        device = (
            "mps"
            if torch.backends.mps.is_available()
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable. Try --device auto")
    if device == "mps":
        if not torch.backends.mps.is_available():
            raise ValueError("MPS unavailable. Try --device auto")
        budget = min(0.45, memory_gib * 2**30 / torch.mps.recommended_max_memory())
        torch.mps.set_per_process_memory_fraction(budget)
    return device


def used_mib(device):
    if device == "mps":
        return round(torch.mps.driver_allocated_memory() / 2**20)
    if device == "cuda":
        return round(torch.cuda.max_memory_reserved() / 2**20)
    return 0

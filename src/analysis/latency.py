"""Single-shot (batch=1) and TorchScript inference latency profiling for real-time QEC decoding."""
from typing import Dict
import time
import numpy as np
import torch
import torch.nn as nn


def export_torchscript(model: nn.Module, input_dim: int) -> torch.jit.ScriptModule:
    """Trace a PyTorch decoder into an optimized TorchScript module."""
    model.eval()
    dev = next(model.parameters()).device
    example = torch.zeros((1, input_dim), dtype=torch.float32, device=dev)
    with torch.no_grad():
        traced = torch.jit.trace(model, example, check_trace=False)
        traced = torch.jit.freeze(traced)
        try:
            traced = torch.jit.optimize_for_inference(traced)
        except Exception:
            pass
    return traced


@torch.no_grad()
def profile_single_shot_latency(
    runner,
    syndromes: np.ndarray,
    num_shots: int = 200,
    warmup: int = 25,
    device: torch.device | None = None,
) -> Dict[str, float]:
    """Profile real-time single-shot (batch=1) latency in microseconds.

    Returns mean_us, median_us, and p95_us.
    """
    dev = device or torch.device("cpu")
    n = min(num_shots, len(syndromes))
    x_all = torch.from_numpy(syndromes[:n].astype(np.float32)).to(dev)

    # Warmup
    w = min(warmup, n)
    for i in range(w):
        _ = runner(x_all[i : i + 1])
    if dev.type == "cuda":
        torch.cuda.synchronize()

    times_us = np.empty(n, dtype=np.float64)
    for i in range(n):
        inp = x_all[i : i + 1]
        t0 = time.perf_counter()
        _ = runner(inp)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        times_us[i] = (time.perf_counter() - t0) * 1e6

    return {
        "mean_us": float(np.mean(times_us)),
        "median_us": float(np.median(times_us)),
        "p95_us": float(np.percentile(times_us, 95)),
    }


@torch.no_grad()
def profile_batched_latency(
    runner,
    syndromes: np.ndarray,
    batch_size: int = 1024,
    device: torch.device | None = None,
) -> float:
    """Profile batched throughput latency (us/shot)."""
    dev = device or torch.device("cpu")
    x_tensor = torch.from_numpy(syndromes.astype(np.float32)).to(dev)
    _ = runner(x_tensor[: min(64, len(x_tensor))])
    if dev.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for i in range(0, len(x_tensor), batch_size):
        _ = runner(x_tensor[i : i + batch_size])
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return float((elapsed / max(len(syndromes), 1)) * 1e6)

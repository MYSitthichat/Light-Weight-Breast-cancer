from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch


def count_parameters(model: torch.nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def measure_latency(
    model: torch.nn.Module,
    device: torch.device,
    input_size: int,
    batch_size: int = 32,
    warmup: int = 5,
    iters: int = 20,
) -> dict:
    model.eval()
    dummy = torch.randn(batch_size, 3, input_size, input_size, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            model(dummy)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
    per_image_ms = (elapsed / iters / batch_size) * 1000
    throughput = batch_size * iters / elapsed
    return {
        "inference_latency_ms": per_image_ms,
        "throughput_img_per_s": throughput,
        "batch_size_timing": batch_size,
        "device": str(device),
    }


def checkpoint_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024) if path.exists() else 0.0


def measure_flops_m(model: torch.nn.Module, input_size: int, device: torch.device) -> float | None:
    try:
        from thop import profile

        model.eval()
        dummy = torch.randn(1, 3, input_size, input_size, device=device)
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
        return float(macs) / 1e6
    except Exception:
        return None


def build_model_profile(
    model_id: str,
    model: torch.nn.Module,
    input_size: int,
    device: torch.device,
    checkpoint_path: Path | None = None,
    batch_size: int = 32,
) -> dict:
    total, trainable = count_parameters(model)
    profile = {
        "model_id": model_id,
        "total_params": total,
        "trainable_params": trainable,
        "input_size": input_size,
    }
    profile.update(measure_latency(model, device, input_size, batch_size=batch_size))
    flops_m = measure_flops_m(model, input_size, device)
    if flops_m is not None:
        profile["flops_m"] = flops_m
    if checkpoint_path and checkpoint_path.exists():
        profile["checkpoint_size_mb"] = checkpoint_size_mb(checkpoint_path)
    return profile


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")

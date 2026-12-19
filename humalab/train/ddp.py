"""Multi-GPU Distributed Data Parallel (DDP) training utilities for Lagrange Core v1.4."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch
import torch.distributed as dist


@dataclass
class DDPContext:
    enabled: bool
    rank: int
    local_rank: int
    world_size: int
    device: torch.device

    @property
    def is_master(self) -> bool:
        return self.rank == 0


def init_ddp(backend: str = "nccl", default_device: str = "cuda:0") -> DDPContext:
    """Initialize PyTorch DDP automatically when launched via ``torchrun``; otherwise single-GPU.

    Sets CUDA device BEFORE ``dist.init_process_group`` to prevent NCCL from binding all ranks
    to ``cuda:0`` (P1-14).
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))

    if world_size > 1:
        use_backend = backend if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        if not dist.is_initialized():
            kwargs = {"backend": use_backend, "rank": rank, "world_size": world_size}
            if use_backend == "nccl" and torch.cuda.is_available():
                try:
                    dist.init_process_group(**kwargs, device_id=device)
                except TypeError:
                    dist.init_process_group(**kwargs)
            else:
                dist.init_process_group(**kwargs)
        return DDPContext(enabled=True, rank=rank, local_rank=local_rank, world_size=world_size, device=device)

    dev = torch.device(default_device if (torch.cuda.is_available() and "cuda" in default_device) else "cpu")
    return DDPContext(enabled=False, rank=0, local_rank=0, world_size=1, device=dev)


def sync_gradients(
    module: torch.nn.Module,
    ctx: DDPContext,
    local_sample_count: Optional[int] = None,
) -> int:
    """All-reduce parameter gradients across DDP ranks with deterministic collective ordering (P1-39).

    Guarantees zero collective mismatch even when a rank has ``p.grad is None`` or 0 local valid
    samples. When ``local_sample_count`` is provided, performs exact global sample-count-weighted
    averaging and returns the total global valid sample count across all ranks.
    """
    if not ctx.enabled or ctx.world_size <= 1:
        return int(local_sample_count) if local_sample_count is not None else 1

    if local_sample_count is not None:
        cnt_t = torch.tensor([float(local_sample_count)], dtype=torch.float32, device=ctx.device)
        dist.all_reduce(cnt_t, op=dist.ReduceOp.SUM)
        global_count = int(round(float(cnt_t.item())))
        denom = float(max(1, global_count))
        weight = float(local_sample_count)
    else:
        global_count = ctx.world_size
        denom = float(ctx.world_size)
        weight = 1.0

    for p in module.parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            buf = torch.zeros_like(p.data)
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
            if global_count > 0:
                p.grad = buf.div_(denom)
        else:
            if local_sample_count is not None:
                p.grad.mul_(weight)
            dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
            p.grad.div_(denom)
    return global_count


def broadcast_parameters(module: torch.nn.Module, ctx: DDPContext, src: int = 0) -> None:
    """Broadcast BOTH parameters AND buffers (e.g. RunningNorm stats) from src rank to all workers (P0-13)."""
    if not ctx.enabled or ctx.world_size <= 1:
        return
    for p in module.parameters():
        dist.broadcast(p.data, src=src)
    for b in module.buffers():
        dist.broadcast(b.data, src=src)


def reduce_metrics(
    metrics: Dict[str, float],
    ctx: DDPContext,
    schema_keys: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """All-reduce scalar metric dictionary across DDP ranks with fixed schema ordering (N33)."""
    if not ctx.enabled or ctx.world_size <= 1:
        return dict(metrics)
    keys = list(schema_keys) if schema_keys is not None else sorted(metrics.keys())
    if not keys:
        return {}
    vals = torch.tensor([float(metrics.get(k, 0.0)) for k in keys], dtype=torch.float32, device=ctx.device)
    dist.all_reduce(vals, op=dist.ReduceOp.SUM)
    vals /= float(ctx.world_size)
    return {k: float(vals[i].item()) for i, k in enumerate(keys)}


def cleanup_ddp(ctx: DDPContext) -> None:
    if ctx.enabled and dist.is_initialized():
        dist.destroy_process_group()

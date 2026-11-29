# SPDX-License-Identifier: Apache-2.0
"""Built-in stage live-reload plugin for ``sglang_omni``."""

from __future__ import annotations

import hashlib
import hmac
import os
import weakref
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
from torch import nn

from sglang_omni.plugins.live_runtime import (
    get_stage_admin_op,
    register_stage_admin_op,
)

ACTION_LIVE_HOT_RELOAD_FORWARD = "live_hot_reload_forward"
ACTION_LIVE_RESTORE_FORWARD = "live_restore_forward"
ACTION_LIVE_RESET_STAGE_STATE = "live_reset_stage_state"

ParameterLayout = dict[str, tuple[tuple[int, ...], str, str]]


@runtime_checkable
class _HasModel(Protocol):
    model: nn.Module


@runtime_checkable
class _HasModelRunner(Protocol):
    model_runner: object


@runtime_checkable
class _HasScheduler(Protocol):
    scheduler: object


@runtime_checkable
class _CacheFlushable(Protocol):
    def flush_cache(self) -> object: ...


@runtime_checkable
class _CudaGraphRecapturable(Protocol):
    def recapture_cuda_graphs(self) -> object: ...


class ProcessStateDriftError(RuntimeError):
    """Raised when a live-reload step mutates process-global PyTorch or env state."""


@dataclass(frozen=True)
class ProcessStateSnapshot:
    grad_enabled: bool
    inference_mode_enabled: bool
    default_dtype: str
    env_digest: str
    cuda_device: int | None


class ProcessStateGuard:
    """Capture and verify process-global execution state without logging secrets."""

    @staticmethod
    def _env_digest() -> str:
        hasher = hashlib.sha256()
        for key, value in sorted(os.environ.items()):
            hasher.update(f"{key}={value}\0".encode("utf-8", errors="surrogateescape"))
        return hasher.hexdigest()

    @classmethod
    def capture(cls) -> ProcessStateSnapshot:
        cuda_device = torch.cuda.current_device() if torch.cuda.is_available() else None
        return ProcessStateSnapshot(
            grad_enabled=torch.is_grad_enabled(),
            inference_mode_enabled=torch.is_inference_mode_enabled(),
            default_dtype=str(torch.get_default_dtype()),
            env_digest=cls._env_digest(),
            cuda_device=cuda_device,
        )

    @classmethod
    def verify(cls, baseline: ProcessStateSnapshot) -> None:
        current = cls.capture()
        drifted: list[str] = []
        for field_name in (
            "grad_enabled",
            "inference_mode_enabled",
            "default_dtype",
            "cuda_device",
        ):
            before = baseline.__dict__[field_name]
            after = current.__dict__[field_name]
            if before != after:
                drifted.append(f"{field_name}({before}->{after})")
        if not hmac.compare_digest(current.env_digest, baseline.env_digest):
            drifted.append("env_digest")
        if drifted:
            raise ProcessStateDriftError(
                "Process state drifted during live operation: " + ", ".join(drifted)
            )


@dataclass
class _ForwardSlot:
    original_forward: Callable[..., object]
    active_sha256: str | None
    layout: ParameterLayout


_FORWARD_SLOTS: weakref.WeakKeyDictionary[nn.Module, _ForwardSlot] = (
    weakref.WeakKeyDictionary()
)


def parameter_layout(model: nn.Module) -> ParameterLayout:
    """Snapshot parameter and buffer shapes, dtypes, and devices."""
    layout: ParameterLayout = {
        f"param:{name}": (tuple(p.shape), str(p.dtype), str(p.device))
        for name, p in model.named_parameters()
    }
    for name, buf in model.named_buffers():
        layout[f"buffer:{name}"] = (tuple(buf.shape), str(buf.dtype), str(buf.device))
    return layout


def _resolve_stage_components(
    stage: object,
) -> tuple[object | None, object | None, nn.Module | None]:
    scheduler = stage.scheduler if isinstance(stage, _HasScheduler) else None
    runner = (
        scheduler.model_runner
        if isinstance(scheduler, _HasModelRunner)
        else (stage.model_runner if isinstance(stage, _HasModelRunner) else None)
    )
    for host in (runner, scheduler, stage):
        if isinstance(host, _HasModel) and isinstance(host.model, nn.Module):
            return scheduler, runner, host.model
    return scheduler, runner, None


def _reset_caches_and_graphs(
    scheduler: object | None,
    runner: object | None,
    *,
    flush_cache: bool,
    recapture_graphs: bool,
) -> dict[str, bool]:
    flushed = False
    recaptured = False
    if flush_cache:
        for target in (scheduler, runner):
            if isinstance(target, _CacheFlushable):
                target.flush_cache()
                flushed = True
    if recapture_graphs:
        for target in (runner, scheduler):
            if isinstance(target, _CudaGraphRecapturable):
                target.recapture_cuda_graphs()
                recaptured = True
    return {"cache_flushed": flushed, "cuda_graphs_recaptured": recaptured}


def handle_live_hot_reload_forward(
    stage: object, payload: dict[str, object]
) -> dict[str, object]:
    """Verify and swap ``model.forward`` with rollback on layout or state drift."""
    source = payload.get("source")
    expected_sha256 = payload.get("sha256")
    if not isinstance(source, str) or not source.strip():
        raise ValueError("'source' must be a non-empty Python source string")
    if not isinstance(expected_sha256, str) or not expected_sha256.strip():
        raise ValueError("'sha256' must be a non-empty hex digest string")

    scheduler, runner, model = _resolve_stage_components(stage)
    if model is None:
        raise RuntimeError(
            "Stage does not expose a torch.nn.Module for live forward reload"
        )

    baseline_state = ProcessStateGuard.capture()
    previous_forward = model.forward
    slot = _FORWARD_SLOTS.get(model)
    created_slot = slot is None
    if slot is None:
        slot = _ForwardSlot(previous_forward, None, parameter_layout(model))
        _FORWARD_SLOTS[model] = slot

    try:
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(digest, expected_sha256.strip().lower()):
            raise ValueError(f"SHA-256 mismatch for live forward payload: got {digest}")
        namespace: dict[str, object] = {}
        exec(compile(source, "<live_hot_reload_forward>", "exec"), namespace, namespace)
        factory = namespace.get("make_forward")
        if not callable(factory):
            raise ValueError(
                "Live forward source must define callable 'make_forward(original_forward)'"
            )
        new_forward = factory(slot.original_forward)
        if not callable(new_forward):
            raise TypeError("'make_forward(original_forward)' must return a callable")
        model.forward = new_forward
        if parameter_layout(model) != slot.layout:
            raise RuntimeError(
                "Parameter or buffer layout changed during live_hot_reload_forward"
            )
        ProcessStateGuard.verify(baseline_state)
    except Exception:
        model.forward = previous_forward
        if created_slot:
            _FORWARD_SLOTS.pop(model, None)
        raise

    slot.active_sha256 = digest
    reset_info = _reset_caches_and_graphs(
        scheduler,
        runner,
        flush_cache=bool(payload.get("reset_state", False)),
        recapture_graphs=bool(payload.get("recapture_cuda_graphs", False)),
    )
    return {
        "success": True,
        "message": "live forward reloaded",
        "data": {"sha256": digest, **reset_info},
    }


def handle_live_restore_forward(
    stage: object, payload: dict[str, object]
) -> dict[str, object]:
    """Restore the original ``model.forward`` and verify layout and process state."""
    scheduler, runner, model = _resolve_stage_components(stage)
    if model is None:
        raise RuntimeError(
            "Stage does not expose a torch.nn.Module for live forward restore"
        )
    baseline_state = ProcessStateGuard.capture()
    slot = _FORWARD_SLOTS.get(model)
    if slot is None:
        return {
            "success": True,
            "message": "no active live forward override to restore",
            "data": {"restored": False},
        }

    model.forward = slot.original_forward
    slot.active_sha256 = None
    if parameter_layout(model) != slot.layout:
        raise RuntimeError(
            "Parameter or buffer layout drifted relative to original baseline"
        )
    ProcessStateGuard.verify(baseline_state)
    reset_info = _reset_caches_and_graphs(
        scheduler,
        runner,
        flush_cache=bool(payload.get("reset_state", False)),
        recapture_graphs=bool(payload.get("recapture_cuda_graphs", False)),
    )
    return {
        "success": True,
        "message": "live forward restored",
        "data": {"restored": True, **reset_info},
    }


def handle_live_reset_stage_state(
    stage: object, payload: dict[str, object]
) -> dict[str, object]:
    """Flush stage caches, optionally clear CUDA cache, and reseed RNG."""
    scheduler, runner, _ = _resolve_stage_components(stage)
    reset_info = _reset_caches_and_graphs(
        scheduler,
        runner,
        flush_cache=bool(payload.get("flush_cache", True)),
        recapture_graphs=bool(payload.get("recapture_cuda_graphs", False)),
    )
    cuda_cache_cleared = False
    if bool(payload.get("clear_cuda_cache", False)) and torch.cuda.is_available():
        torch.cuda.empty_cache()
        cuda_cache_cleared = True

    seed = payload.get("seed")
    seeded: int | None = None
    if seed is not None:
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError("'seed' must be an integer")
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        seeded = seed

    return {
        "success": True,
        "message": "stage state reset",
        "data": {
            **reset_info,
            "cuda_cache_cleared": cuda_cache_cleared,
            "seed": seeded,
        },
    }


def register_builtin_live_reload() -> tuple[str, ...]:
    """Register built-in live-reload ops without overwriting external plugins."""
    ops = (
        (ACTION_LIVE_HOT_RELOAD_FORWARD, handle_live_hot_reload_forward),
        (ACTION_LIVE_RESTORE_FORWARD, handle_live_restore_forward),
        (ACTION_LIVE_RESET_STAGE_STATE, handle_live_reset_stage_state),
    )
    registered: list[str] = []
    for action, handler in ops:
        if get_stage_admin_op(action) is None:
            register_stage_admin_op(action, handler)
            registered.append(action)
    return tuple(registered)


__all__ = [
    "ACTION_LIVE_HOT_RELOAD_FORWARD",
    "ACTION_LIVE_RESET_STAGE_STATE",
    "ACTION_LIVE_RESTORE_FORWARD",
    "ParameterLayout",
    "ProcessStateDriftError",
    "ProcessStateGuard",
    "ProcessStateSnapshot",
    "handle_live_hot_reload_forward",
    "handle_live_reset_stage_state",
    "handle_live_restore_forward",
    "parameter_layout",
    "register_builtin_live_reload",
]

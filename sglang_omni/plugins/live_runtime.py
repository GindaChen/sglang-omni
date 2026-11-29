# SPDX-License-Identifier: Apache-2.0
"""Opt-in registry for stage-scoped live-runtime admin operations."""

from __future__ import annotations

import os
import threading
from collections.abc import Callable
from typing import Protocol, overload

from sglang_omni.proto.admin import (
    ADMIN_CONTINUE_GENERATION,
    ADMIN_DESTROY_WEIGHTS_UPDATE_GROUP,
    ADMIN_INIT_WEIGHTS_UPDATE_GROUP,
    ADMIN_MODEL_INFO,
    ADMIN_PAUSE_GENERATION,
    ADMIN_UPDATE_WEIGHTS_FROM_DISK,
    ADMIN_UPDATE_WEIGHTS_FROM_DISTRIBUTED,
    ADMIN_UPDATE_WEIGHTS_FROM_TENSOR,
    ADMIN_WEIGHTS_CHECKER,
)

LIVE_RUNTIME_ENV = "SGLANG_OMNI_ENABLE_LIVE_RUNTIME"

BUILTIN_ADMIN_ACTIONS: frozenset[str] = frozenset(
    {
        ADMIN_MODEL_INFO,
        ADMIN_PAUSE_GENERATION,
        ADMIN_CONTINUE_GENERATION,
        ADMIN_UPDATE_WEIGHTS_FROM_DISK,
        ADMIN_UPDATE_WEIGHTS_FROM_TENSOR,
        ADMIN_UPDATE_WEIGHTS_FROM_DISTRIBUTED,
        ADMIN_INIT_WEIGHTS_UPDATE_GROUP,
        ADMIN_DESTROY_WEIGHTS_UPDATE_GROUP,
        ADMIN_WEIGHTS_CHECKER,
    }
)


class StageAdminOpHandler(Protocol):
    """Callable invoked by ``Stage.run_admin_operation`` for a plugin action."""

    def __call__(self, stage: object, payload: dict[str, object]) -> object: ...


_REGISTRY_LOCK = threading.Lock()
_STAGE_ADMIN_OPS: dict[str, StageAdminOpHandler] = {}


def is_live_runtime_enabled() -> bool:
    """Return True only when ``SGLANG_OMNI_ENABLE_LIVE_RUNTIME`` is truthy."""
    raw = os.environ.get(LIVE_RUNTIME_ENV, "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


@overload
def register_stage_admin_op(
    action: str,
    handler: StageAdminOpHandler,
    *,
    replace: bool = False,
) -> StageAdminOpHandler: ...


@overload
def register_stage_admin_op(
    action: str,
    handler: None = None,
    *,
    replace: bool = False,
) -> Callable[[StageAdminOpHandler], StageAdminOpHandler]: ...


def register_stage_admin_op(
    action: str,
    handler: StageAdminOpHandler | None = None,
    *,
    replace: bool = False,
) -> StageAdminOpHandler | Callable[[StageAdminOpHandler], StageAdminOpHandler]:
    """Register a stage-scoped admin op by direct call or decorator.

    Built-in ``ADMIN_*`` actions from ``sglang_omni.proto.admin`` cannot be
    shadowed.
    """
    normalized = action.strip()
    if not normalized:
        raise ValueError("Stage admin action name must be non-empty")
    if normalized in BUILTIN_ADMIN_ACTIONS:
        raise ValueError(f"Cannot shadow built-in stage admin action {normalized!r}")

    def _register(fn: StageAdminOpHandler) -> StageAdminOpHandler:
        if not callable(fn):
            raise TypeError(
                f"Handler for stage admin action {normalized!r} must be callable"
            )
        with _REGISTRY_LOCK:
            if normalized in _STAGE_ADMIN_OPS and not replace:
                raise ValueError(
                    f"Stage admin action {normalized!r} is already registered"
                )
            _STAGE_ADMIN_OPS[normalized] = fn
        return fn

    if handler is not None:
        return _register(handler)
    return _register


def get_stage_admin_op(action: str) -> StageAdminOpHandler | None:
    """Look up a registered stage-scoped admin op handler."""
    with _REGISTRY_LOCK:
        return _STAGE_ADMIN_OPS.get(action)


def list_stage_admin_ops() -> tuple[str, ...]:
    """Return registered stage admin action names in sorted order."""
    with _REGISTRY_LOCK:
        return tuple(sorted(_STAGE_ADMIN_OPS))


def unregister_stage_admin_op(action: str) -> bool:
    """Remove a registered stage admin op; return True if it existed."""
    with _REGISTRY_LOCK:
        return _STAGE_ADMIN_OPS.pop(action, None) is not None


def clear_live_runtime_registries() -> None:
    """Clear all registered live-runtime stage admin ops."""
    with _REGISTRY_LOCK:
        _STAGE_ADMIN_OPS.clear()


__all__ = [
    "BUILTIN_ADMIN_ACTIONS",
    "LIVE_RUNTIME_ENV",
    "StageAdminOpHandler",
    "clear_live_runtime_registries",
    "get_stage_admin_op",
    "is_live_runtime_enabled",
    "list_stage_admin_ops",
    "register_stage_admin_op",
    "unregister_stage_admin_op",
]

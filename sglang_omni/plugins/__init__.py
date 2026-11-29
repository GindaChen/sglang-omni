# SPDX-License-Identifier: Apache-2.0
"""Entry-point discovery for external ``sglang_omni`` plugins."""

from __future__ import annotations

import logging
import os
import threading
from importlib.metadata import EntryPoint, entry_points

logger = logging.getLogger(__name__)

PLUGIN_GROUP = "sglang_omni.plugins"
PLUGINS_ALLOWLIST_ENV = "SGLANG_OMNI_PLUGINS"

_LOAD_LOCK = threading.Lock()
_LOADED = False
_LOADED_PLUGINS: tuple[str, ...] = ()


def _parse_allowlist() -> set[str] | None:
    raw = os.environ.get(PLUGINS_ALLOWLIST_ENV, "").strip()
    if not raw:
        return None
    return {item.strip() for item in raw.split(",") if item.strip()}


def _discover_entry_points() -> tuple[EntryPoint, ...]:
    return tuple(entry_points(group=PLUGIN_GROUP))


def load_plugins(*, force: bool = False) -> tuple[str, ...]:
    """Load registered ``sglang_omni.plugins`` entry points once per process.

    When ``SGLANG_OMNI_PLUGINS`` is set to a comma-separated list of entry-point
    names, only matching plugins are loaded. Each entry point may resolve to a
    module or a zero-argument callable.
    """
    global _LOADED, _LOADED_PLUGINS
    with _LOAD_LOCK:
        if _LOADED and not force:
            return _LOADED_PLUGINS

        allowlist = _parse_allowlist()
        loaded: list[str] = []
        for ep in _discover_entry_points():
            if allowlist is not None and ep.name not in allowlist:
                continue
            target = ep.load()
            if callable(target):
                target()
            loaded.append(ep.name)
            logger.info("Loaded sglang_omni plugin: %s", ep.name)

        _LOADED_PLUGINS = tuple(loaded)
        _LOADED = True
        return _LOADED_PLUGINS


def loaded_plugins() -> tuple[str, ...]:
    """Return the names of plugins loaded in this process."""
    with _LOAD_LOCK:
        return _LOADED_PLUGINS


def reset_plugin_loader() -> None:
    """Reset loader state so subsequent ``load_plugins()`` calls re-discover."""
    global _LOADED, _LOADED_PLUGINS
    with _LOAD_LOCK:
        _LOADED = False
        _LOADED_PLUGINS = ()


__all__ = [
    "PLUGINS_ALLOWLIST_ENV",
    "PLUGIN_GROUP",
    "load_plugins",
    "loaded_plugins",
    "reset_plugin_loader",
]

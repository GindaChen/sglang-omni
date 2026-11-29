# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the opt-in stage live-runtime plugin registry."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
from importlib.metadata import EntryPoint
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

import sglang_omni.plugins as plugins_mod
from sglang_omni.plugins.builtin_live_reload import (
    ACTION_LIVE_HOT_RELOAD_FORWARD,
    ACTION_LIVE_RESET_STAGE_STATE,
    ACTION_LIVE_RESTORE_FORWARD,
    ProcessStateDriftError,
    ProcessStateGuard,
    parameter_layout,
    register_builtin_live_reload,
)
from sglang_omni.plugins.live_runtime import (
    BUILTIN_ADMIN_ACTIONS,
    LIVE_RUNTIME_ENV,
    clear_live_runtime_registries,
    get_stage_admin_op,
    is_live_runtime_enabled,
    list_stage_admin_ops,
    register_stage_admin_op,
    unregister_stage_admin_op,
)
from sglang_omni.proto.admin import ADMIN_MODEL_INFO, AdminOperation


class _ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([2.0]))
        self.register_buffer("bias_buf", torch.tensor([1.0]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight + self.bias_buf


class _ToyRunner:
    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.recapture_calls = 0

    def recapture_cuda_graphs(self) -> None:
        self.recapture_calls += 1


class _ToyScheduler:
    def __init__(self, model: nn.Module) -> None:
        self.model_runner = _ToyRunner(model)
        self.tp_rank = 0
        self.flush_calls = 0
        self.admin_calls: list[tuple[str, dict[str, object]]] = []

    def flush_cache(self) -> None:
        self.flush_calls += 1

    def admin(self, action: str, payload: dict[str, object]) -> dict[str, object]:
        self.admin_calls.append((action, payload))
        return {"success": True, "message": "scheduler-ok", "data": {"action": action}}


def _sha256(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


@pytest.fixture(autouse=True)
def _clean_plugin_state(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(LIVE_RUNTIME_ENV, raising=False)
    monkeypatch.delenv(plugins_mod.PLUGINS_ALLOWLIST_ENV, raising=False)
    clear_live_runtime_registries()
    plugins_mod.reset_plugin_loader()
    yield
    clear_live_runtime_registries()
    plugins_mod.reset_plugin_loader()


def test_live_runtime_opt_in_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    assert is_live_runtime_enabled() is False
    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv(LIVE_RUNTIME_ENV, truthy)
        assert is_live_runtime_enabled() is True
    for falsy in ("0", "", "false", "no", "off"):
        monkeypatch.setenv(LIVE_RUNTIME_ENV, falsy)
        assert is_live_runtime_enabled() is False


def test_plugin_entry_point_discovery_allowlist_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []

    class _FakeEP:
        def __init__(self, name: str) -> None:
            self.name = name

        def load(self):
            return lambda: calls.append(self.name)

    fake_eps: tuple[EntryPoint, ...] = (_FakeEP("alpha"), _FakeEP("beta"))  # type: ignore[assignment]
    monkeypatch.setattr(plugins_mod, "_discover_entry_points", lambda: fake_eps)
    monkeypatch.setenv(plugins_mod.PLUGINS_ALLOWLIST_ENV, "beta")

    loaded_first = plugins_mod.load_plugins()
    loaded_second = plugins_mod.load_plugins()

    assert loaded_first == ("beta",)
    assert loaded_second == ("beta",)
    assert calls == ["beta"]
    assert plugins_mod.loaded_plugins() == ("beta",)


def test_registry_direct_decorator_and_builtin_shadow_rejection() -> None:
    def direct_op(stage: object, payload: dict[str, object]) -> dict[str, object]:
        return {"stage": stage, "payload": payload}

    register_stage_admin_op("custom_direct", direct_op)
    assert get_stage_admin_op("custom_direct") is direct_op

    @register_stage_admin_op("custom_decorated")
    def decorated_op(stage: object, payload: dict[str, object]) -> dict[str, object]:
        return {"ok": True}

    assert get_stage_admin_op("custom_decorated") is decorated_op
    assert list_stage_admin_ops() == ("custom_decorated", "custom_direct")

    with pytest.raises(ValueError, match="already registered"):
        register_stage_admin_op("custom_direct", decorated_op)

    register_stage_admin_op("custom_direct", decorated_op, replace=True)
    assert get_stage_admin_op("custom_direct") is decorated_op

    for builtin_action in BUILTIN_ADMIN_ACTIONS:
        with pytest.raises(ValueError, match="Cannot shadow built-in"):
            register_stage_admin_op(builtin_action, direct_op)

    assert unregister_stage_admin_op("custom_direct") is True
    assert unregister_stage_admin_op("custom_direct") is False
    assert get_stage_admin_op("custom_direct") is None


def test_process_state_guard_detects_drift_without_leaking_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    baseline = ProcessStateGuard.capture()
    ProcessStateGuard.verify(baseline)

    secret_val = "super-secret-token-value-12345"
    monkeypatch.setenv("LIVE_TEST_SECRET_VAR", secret_val)
    with pytest.raises(ProcessStateDriftError) as exc_info:
        ProcessStateGuard.verify(baseline)
    assert "env_digest" in str(exc_info.value)
    assert secret_val not in str(exc_info.value)


def test_builtin_live_reload_swap_restore_and_reset() -> None:
    model = _ToyModel()
    scheduler = _ToyScheduler(model)
    stage = SimpleNamespace(name="stage0", role="single", scheduler=scheduler)

    layout = parameter_layout(model)
    assert "param:weight" in layout
    assert "buffer:bias_buf" in layout

    registered = register_builtin_live_reload()
    assert set(registered) == {
        ACTION_LIVE_HOT_RELOAD_FORWARD,
        ACTION_LIVE_RESTORE_FORWARD,
        ACTION_LIVE_RESET_STAGE_STATE,
    }

    x = torch.tensor([3.0])
    assert torch.allclose(model(x), torch.tensor([7.0]))

    source = (
        "def make_forward(original_forward):\n"
        "    def patched(x):\n"
        "        return original_forward(x) + 10.0\n"
        "    return patched\n"
    )
    hot_reload = get_stage_admin_op(ACTION_LIVE_HOT_RELOAD_FORWARD)
    restore = get_stage_admin_op(ACTION_LIVE_RESTORE_FORWARD)
    reset_state = get_stage_admin_op(ACTION_LIVE_RESET_STAGE_STATE)
    assert hot_reload is not None and restore is not None and reset_state is not None

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        hot_reload(stage, {"source": source, "sha256": "0" * 64})
    assert torch.allclose(model(x), torch.tensor([7.0]))

    res = hot_reload(
        stage,
        {
            "source": source,
            "sha256": _sha256(source),
            "reset_state": True,
            "recapture_cuda_graphs": True,
        },
    )
    assert res["success"] is True
    assert scheduler.flush_calls == 1
    assert scheduler.model_runner.recapture_calls == 1
    assert torch.allclose(model(x), torch.tensor([17.0]))

    restore_res = restore(stage, {})
    assert restore_res["success"] is True
    assert restore_res["data"]["restored"] is True
    assert torch.allclose(model(x), torch.tensor([7.0]))

    reset_res = reset_state(stage, {"seed": 42, "flush_cache": True})
    assert reset_res["success"] is True
    assert scheduler.flush_calls == 2
    first_draw = torch.rand(4)
    reset_state(stage, {"seed": 42, "flush_cache": False})
    second_draw = torch.rand(4)
    assert torch.equal(first_draw, second_draw)


def test_builtin_live_reload_rolls_back_on_state_and_layout_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _ToyModel()
    stage = SimpleNamespace(
        name="stage0", role="single", scheduler=_ToyScheduler(model)
    )
    register_builtin_live_reload()
    hot_reload = get_stage_admin_op(ACTION_LIVE_HOT_RELOAD_FORWARD)
    assert hot_reload is not None

    x = torch.tensor([2.0])
    assert torch.allclose(model(x), torch.tensor([5.0]))

    drifting_source = (
        "import os\n"
        "def make_forward(original_forward):\n"
        "    os.environ['LIVE_DRIFT_MARKER'] = '1'\n"
        "    return lambda x: original_forward(x) * 99.0\n"
    )
    try:
        with pytest.raises(ProcessStateDriftError):
            hot_reload(
                stage, {"source": drifting_source, "sha256": _sha256(drifting_source)}
            )
    finally:
        monkeypatch.delenv("LIVE_DRIFT_MARKER", raising=False)
        os.environ.pop("LIVE_DRIFT_MARKER", None)

    assert torch.allclose(model(x), torch.tensor([5.0]))


def test_external_plugin_takes_precedence_over_builtin() -> None:
    def external_handler(
        stage: object, payload: dict[str, object]
    ) -> dict[str, object]:
        return {"success": True, "message": "external"}

    register_stage_admin_op(ACTION_LIVE_HOT_RELOAD_FORWARD, external_handler)
    registered = register_builtin_live_reload()
    assert ACTION_LIVE_HOT_RELOAD_FORWARD not in registered
    assert get_stage_admin_op(ACTION_LIVE_HOT_RELOAD_FORWARD) is external_handler


def _import_stage_runtime(monkeypatch: pytest.MonkeyPatch):
    try:
        from sglang_omni.pipeline.stage import runtime as runtime_mod

        return runtime_mod
    except ModuleNotFoundError as exc:
        if exc.name != "sglang":
            raise
        stub_platform = SimpleNamespace(
            device_type="cpu",
            get_torch_profiler=lambda: SimpleNamespace(),
            is_cuda=lambda: False,
            is_cpu=lambda: True,
        )
        platforms_stub = SimpleNamespace(current_platform=stub_platform)
        monkeypatch.setitem(sys.modules, "sglang_omni.platforms", platforms_stub)
        from sglang_omni.pipeline.stage import runtime as runtime_mod

        return runtime_mod


def test_stage_runtime_admin_hook_respects_gate_and_dispatches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Stage.run_admin_operation does nothing when disabled and dispatches when enabled."""
    runtime_mod = _import_stage_runtime(monkeypatch)

    monkeypatch.setattr(runtime_mod, "_LIVE_RUNTIME_INITIALIZED", False)

    model = _ToyModel()
    scheduler = _ToyScheduler(model)

    stage = object.__new__(runtime_mod.Stage)
    stage.name = "decode"
    stage.role = "single"
    stage.scheduler = scheduler

    # 1. Gate OFF: built-in reload is not dispatched; scheduler.admin handles it.
    op_off = AdminOperation(
        op_id="op-off",
        action=ACTION_LIVE_RESET_STAGE_STATE,
        payload={"seed": 7},
    )
    with mock.patch.dict(sys.modules):
        result_off = asyncio.run(stage.run_admin_operation(op_off))
    assert result_off.success is True
    assert result_off.message == "scheduler-ok"
    assert runtime_mod._LIVE_RUNTIME_INITIALIZED is False
    assert scheduler.flush_calls == 0

    # 2. Gate ON: lazily initializes plugins and dispatches built-in stage op.
    monkeypatch.setenv(LIVE_RUNTIME_ENV, "1")
    monkeypatch.setattr(plugins_mod, "_discover_entry_points", lambda: ())

    op_on = AdminOperation(
        op_id="op-on",
        action=ACTION_LIVE_RESET_STAGE_STATE,
        payload={"seed": 123, "flush_cache": True},
    )
    result_on = asyncio.run(stage.run_admin_operation(op_on))
    assert result_on.success is True
    assert result_on.message == "stage state reset"
    assert result_on.data["cache_flushed"] is True
    assert result_on.data["seed"] == 123
    assert scheduler.flush_calls == 1

    # 3. Built-in ADMIN_* ops still route to scheduler.admin even when gate is ON.
    op_builtin = AdminOperation(op_id="op-info", action=ADMIN_MODEL_INFO, payload={})
    result_info = asyncio.run(stage.run_admin_operation(op_builtin))
    assert result_info.success is True
    assert result_info.message == "scheduler-ok"
    assert scheduler.admin_calls[-1][0] == ADMIN_MODEL_INFO

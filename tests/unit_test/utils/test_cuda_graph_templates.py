# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for CUDA graph template retention and stage recapture."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch
from torch import nn

from sglang_omni.utils.cuda_graph_templates import (
    RecapturableCudaGraphRunner,
    create_cuda_graph,
    finalize_cuda_graph,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_module(module_name: str, rel_path: str) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        if exc.name != "sglang":
            raise
        spec = importlib.util.spec_from_file_location(
            module_name, _REPO_ROOT / rel_path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


_device_graph_mod = _load_module(
    "sglang_omni.platforms.device_graph", "sglang_omni/platforms/device_graph.py"
)
_whisper_graph_mod = _load_module(
    "sglang_omni.models.whisper_asr.encoder_cuda_graph",
    "sglang_omni/models/whisper_asr/encoder_cuda_graph.py",
)
_nemotron_graph_mod = _load_module(
    "sglang_omni.models.nemotron_transcribe.encoder_cuda_graph",
    "sglang_omni/models/nemotron_transcribe/encoder_cuda_graph.py",
)

CudaDeviceGraphBackend = _device_graph_mod.CudaDeviceGraphBackend
WhisperEncoderCudaGraphRunner = _whisper_graph_mod.WhisperEncoderCudaGraphRunner
EncoderCudaGraphs = _nemotron_graph_mod.EncoderCudaGraphs


class _FakeCudaGraph:
    def __init__(self, *, keep_graph: bool = False) -> None:
        self.keep_graph = keep_graph
        self.instantiated = 0
        self.replayed = 0
        self.reset_calls = 0

    def instantiate(self) -> None:
        self.instantiated += 1

    def replay(self) -> None:
        self.replayed += 1

    def reset(self) -> None:
        self.reset_calls += 1


class _FakeStream:
    def __init__(self, device: object = None) -> None:
        self.device = device

    def wait_stream(self, other: object) -> None:
        del other

    def synchronize(self) -> None:
        return None


@contextmanager
def _fake_cuda_graph_ctx(
    cuda_graph: _FakeCudaGraph, **kwargs: object
) -> Iterator[None]:
    del cuda_graph, kwargs
    yield


@contextmanager
def _noop_ctx(*args: object, **kwargs: object) -> Iterator[None]:
    del args, kwargs
    yield


def _patch_fake_cuda(
    monkeypatch: pytest.MonkeyPatch, created: list[_FakeCudaGraph]
) -> None:
    def _make_graph(*, keep_graph: bool = False) -> _FakeCudaGraph:
        g = _FakeCudaGraph(keep_graph=keep_graph)
        created.append(g)
        return g

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _make_graph)
    monkeypatch.setattr(torch.cuda, "graph", _fake_cuda_graph_ctx)
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(
        torch.cuda, "current_stream", lambda device=None: _FakeStream(device)
    )
    monkeypatch.setattr(torch.cuda, "stream", _noop_ctx)
    monkeypatch.setattr(torch.cuda, "device", _noop_ctx)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (16 * 1024**3, 16 * 1024**3)
    )


def test_create_and_finalize_cuda_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    created: list[_FakeCudaGraph] = []
    _patch_fake_cuda(monkeypatch, created)

    g_default, needs_inst = create_cuda_graph()
    assert g_default.keep_graph is False
    assert needs_inst is False
    finalize_cuda_graph(g_default, needs_inst)
    assert g_default.instantiated == 0

    g_kept, needs_inst = create_cuda_graph(keep_graph=True)
    assert g_kept.keep_graph is True
    assert needs_inst is True
    finalize_cuda_graph(g_kept, needs_inst)
    assert g_kept.instantiated == 1


def test_create_cuda_graph_falls_back_on_type_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def _legacy_ctor(**kwargs: object) -> _FakeCudaGraph:
        calls.append(dict(kwargs))
        if "keep_graph" in kwargs:
            raise TypeError("unexpected keyword argument 'keep_graph'")
        return _FakeCudaGraph(keep_graph=False)

    monkeypatch.setattr(torch.cuda, "CUDAGraph", _legacy_ctor)

    graph, needs_inst = create_cuda_graph(keep_graph=True)
    assert graph.keep_graph is False
    assert needs_inst is False
    assert calls == [{"keep_graph": True}, {}]


def test_cuda_device_graph_backend_keep_graph_instantiates_after_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeCudaGraph] = []
    _patch_fake_cuda(monkeypatch, created)

    backend = CudaDeviceGraphBackend()
    with backend.capture(keep_graph=True) as graph:
        assert graph.keep_graph is True
        assert graph.instantiated == 0
    assert graph.instantiated == 1

    with backend.capture(keep_graph=False) as graph_default:
        assert graph_default.keep_graph is False
        assert graph_default.instantiated == 0
    assert graph_default.instantiated == 0


def test_whisper_encoder_runner_keep_graph_and_recapture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeCudaGraph] = []
    _patch_fake_cuda(monkeypatch, created)

    class _ToyEncoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(2.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.scale

    encoder = _ToyEncoder()
    runner = WhisperEncoderCudaGraphRunner(
        encoder,
        num_mel_bins=4,
        input_feature_len=6,
        warmup_iters=1,
        keep_graph=True,
    )
    assert isinstance(runner, RecapturableCudaGraphRunner)
    assert runner.keep_graph is True

    # Capture directly on CPU by routing capture() past the device.type check.
    runner.device = torch.device("cpu")
    runner.capture_bucket(2)
    runner.capture_bucket(4)
    assert runner.captured_buckets == (2, 4)
    assert len(created) == 2
    assert all(g.keep_graph and g.instantiated == 1 for g in created)

    first_graphs = list(created)
    recaptured_buckets: list[tuple[int, ...]] = []
    orig_capture_bucket = runner.capture_bucket

    def _cpu_capture(buckets: list[int] | tuple[int, ...]) -> None:
        recaptured_buckets.append(tuple(buckets))
        for b in buckets:
            orig_capture_bucket(b)

    monkeypatch.setattr(runner, "capture", _cpu_capture)
    result = runner.recapture_cuda_graphs()
    assert result == (2, 4)
    assert recaptured_buckets == [(2, 4)]
    assert all(g.reset_calls == 1 for g in first_graphs)
    assert len(created) == 4
    assert all(g.keep_graph and g.instantiated == 1 for g in created[2:])


def test_nemotron_encoder_cuda_graphs_keep_graph_and_recapture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[_FakeCudaGraph] = []
    _patch_fake_cuda(monkeypatch, created)

    scale = [1.0]

    def _forward(
        hidden_states: torch.Tensor, valid_key_mask: torch.Tensor | None
    ) -> torch.Tensor:
        del valid_key_mask
        return hidden_states * scale[0]

    runner = EncoderCudaGraphs(_forward, keep_graph=True)
    assert isinstance(runner, RecapturableCudaGraphRunner)
    assert runner.keep_graph is True

    x = torch.ones(2, 3)
    out1 = runner(x, None)
    assert torch.allclose(out1, torch.ones(2, 3))
    assert len(created) == 1
    assert created[0].keep_graph is True
    assert created[0].instantiated == 1
    assert created[0].replayed == 1

    scale[0] = 3.0
    count = runner.recapture_cuda_graphs()
    assert count == 1
    assert created[0].reset_calls == 1
    assert len(created) == 2
    assert created[1].keep_graph is True
    assert created[1].instantiated == 1
    out2 = runner(x, None)
    assert torch.allclose(out2, torch.full((2, 3), 3.0))

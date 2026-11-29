# SPDX-License-Identifier: Apache-2.0
"""Reusable helpers for CUDA graph template retention and recapture."""

from __future__ import annotations

import logging
from typing import Protocol, runtime_checkable

import torch

logger = logging.getLogger(__name__)


@runtime_checkable
class RecapturableCudaGraphRunner(Protocol):
    """Protocol for stage CUDA graph runners that can retain templates and recapture."""

    keep_graph: bool

    def recapture_cuda_graphs(self) -> object:
        """Reset existing captured graphs and re-capture active shapes/buckets."""
        ...


def create_cuda_graph(*, keep_graph: bool = False) -> tuple[torch.cuda.CUDAGraph, bool]:
    """Create a ``torch.cuda.CUDAGraph`` and report whether ``instantiate()`` is needed.

    When ``keep_graph=True``, PyTorch retains the underlying ``cudaGraph_t``
    template after ``capture_end()`` so callers must explicitly invoke
    :func:`finalize_cuda_graph` (which calls ``graph.instantiate()``) before
    replay. Older PyTorch/CUDA builds that reject ``keep_graph=True`` with
    ``TypeError`` fall back cleanly to a standard ``torch.cuda.CUDAGraph()``.
    """
    if not keep_graph:
        return torch.cuda.CUDAGraph(), False
    try:
        return torch.cuda.CUDAGraph(keep_graph=True), True
    except TypeError:
        logger.warning(
            "torch.cuda.CUDAGraph(keep_graph=True) is unsupported by this runtime; "
            "falling back to standard CUDAGraph()"
        )
        return torch.cuda.CUDAGraph(), False


def finalize_cuda_graph(graph: torch.cuda.CUDAGraph, needs_instantiate: bool) -> None:
    """Instantiate a captured graph when template retention deferred instantiation."""
    if needs_instantiate:
        graph.instantiate()


__all__ = [
    "RecapturableCudaGraphRunner",
    "create_cuda_graph",
    "finalize_cuda_graph",
]

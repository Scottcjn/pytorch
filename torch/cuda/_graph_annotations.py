"""Annotate CUDA graph kernel nodes during capture.

During CUDA graph capture, ``mark_kernels`` uses ``cudaGraphGetNodes``
to count nodes before and after the wrapped region.  Nodes at indices
``[before, after)`` are the ones added within the scope.  Each kernel
or memcpy node found is annotated by its ``toolsId`` so it can later
be matched to profiler trace events.

The annotations can be pickled and later merged into a Chrome profiler
trace using ``torch.cuda._annotate_cuda_graph_trace``.

Requires ``cuda.bindings`` package and a CUDA driver that supports
``cudaGraphNodeGetToolsId`` (CUDA >= 13.1 or appropriate cuda-compat).
When unavailable, ``mark_kernels`` silently becomes a no-op.

Usage during capture::

    from torch.cuda._graph_annotations import (
        enable_annotations,
        mark_kernels,
        resolve_pending_annotations,
        remap_to_exec_graph,
    )

    enable_annotations()

    with torch.cuda.graph(graph):
        with mark_kernels("phase_A"):
            y = workload_a(x)
        with mark_kernels("phase_B"):
            z = workload_b(y)
        resolve_pending_annotations()

    remap_to_exec_graph(graph)
"""

from collections import defaultdict
from contextlib import contextmanager
from logging import getLogger
from typing import Any

import torch

try:
    from cuda.bindings import runtime as _cuda_runtime

    _HAS_CUDA_BINDINGS = True
except (ImportError, ModuleNotFoundError):
    _cuda_runtime = None  # type: ignore[assignment]
    _HAS_CUDA_BINDINGS = False


logger = getLogger(__name__)


# Tri-state: None = not probed, True = available, False = unavailable.
# Deferred to first use to avoid premature CUDA initialization.
_tools_id_available: bool | None = None

# Global kill switch. When False, mark_kernels is a no-op.
_annotations_enabled: bool = False


def enable_annotations() -> None:
    """Enable kernel annotation recording."""
    global _annotations_enabled
    _annotations_enabled = True


def disable_annotations() -> None:
    """Disable kernel annotation recording."""
    global _annotations_enabled
    _annotations_enabled = False


def _is_tools_id_unavailable() -> bool:
    """Return True if we already know cudaGraphNodeGetToolsId is missing."""
    if not _HAS_CUDA_BINDINGS:
        return True
    if _tools_id_available is False:
        return True
    if not hasattr(_cuda_runtime, "cudaGraphNodeGetToolsId"):
        return True
    return False


def _check_cuda(result: Any) -> Any:
    err, *out = result
    if err != _cuda_runtime.cudaError_t.cudaSuccess:
        _, err_str = _cuda_runtime.cudaGetErrorString(err)
        if isinstance(err_str, bytes):
            err_str = err_str.decode()
        raise RuntimeError(f"CUDA error: {err} ({err_str})")
    if len(out) == 0:
        return None
    if len(out) == 1:
        return out[0]
    return out


def _get_tools_id(node: Any) -> int | None:
    """Return the toolsId for a graph node, or None if unavailable."""
    global _tools_id_available
    if _tools_id_available is None:
        try:
            tools_id = _check_cuda(_cuda_runtime.cudaGraphNodeGetToolsId(node))
        except Exception:
            _tools_id_available = False
            logger.info(
                "cudaGraphNodeGetToolsId not available; "
                "CUDA graph kernel annotations will be disabled"
            )
            return None
        _tools_id_available = True
        return tools_id
    return _check_cuda(_cuda_runtime.cudaGraphNodeGetToolsId(node))


def _get_capture_graph(stream: Any) -> Any:
    """Return the graph handle for the active capture, or None."""
    status, _id, graph, _deps, _edge_data, _num_deps = _check_cuda(
        _cuda_runtime.cudaStreamGetCaptureInfo(stream)
    )
    if (
        status
        != _cuda_runtime.cudaStreamCaptureStatus.cudaStreamCaptureStatusActive
    ):
        return None
    return graph


def _get_node_count(graph: Any) -> int:
    """Return the number of nodes currently in the graph."""
    _, num = _check_cuda(_cuda_runtime.cudaGraphGetNodes(graph, numNodes=0))
    return num


# toolsId -> list of annotation objects.
_kernel_annotations: defaultdict[int, list[Any]] = defaultdict(list)

# Node types we annotate.
_ANNOTATABLE_TYPES: set[Any] | None = None


def _get_annotatable_types() -> set[Any]:
    global _ANNOTATABLE_TYPES
    if _ANNOTATABLE_TYPES is None:
        _ANNOTATABLE_TYPES = {
            _cuda_runtime.cudaGraphNodeType.cudaGraphNodeTypeKernel,
            _cuda_runtime.cudaGraphNodeType.cudaGraphNodeTypeMemcpy,
        }
    return _ANNOTATABLE_TYPES


# Pending scopes: (annotation, start_node_index, end_node_index).
_pending_scopes: list[tuple[Any, int, int]] = []

# Graph handle saved during capture for post-capture resolution.
_capture_graph: Any = None


@contextmanager  # type: ignore[arg-type]
def mark_kernels(annotation: Any):
    """Context manager that records node index ranges for later annotation.

    During capture, calls ``cudaGraphGetNodes`` to count graph nodes before
    and after the scope.  Nodes at indices ``[before, after)`` were added
    inside the scope.  After capture, ``resolve_pending_annotations``
    enumerates all nodes and annotates kernel/memcpy nodes in those ranges.

    Must be called inside an active ``torch.cuda.graph()`` capture.  If the
    current stream is not capturing, or if ``cudaGraphNodeGetToolsId`` is not
    available, the context manager is a no-op.

    Args:
        annotation: Arbitrary object appended to the annotation list for
            every kernel/memcpy node whose index falls within this scope.
    """
    if not _annotations_enabled or _is_tools_id_unavailable():
        yield
        return

    stream = _cuda_runtime.cudaStream_t(
        init_value=torch.cuda.current_stream().cuda_stream
    )
    graph = _get_capture_graph(stream)
    if graph is None:
        yield
        return

    global _capture_graph
    _capture_graph = graph

    start_count = _get_node_count(graph)

    yield

    end_count = _get_node_count(graph)

    if end_count > start_count:
        _pending_scopes.append((annotation, start_count, end_count))


def resolve_pending_annotations() -> None:
    """Resolve pending scope index ranges into kernel annotations.

    Enumerates all graph nodes and annotates kernel/memcpy nodes whose
    indices fall within recorded scope ranges. Must be called while still
    inside the ``torch.cuda.graph()`` capture context.
    """
    global _capture_graph
    if not _pending_scopes:
        _capture_graph = None
        return

    # Get a fresh graph handle from the active capture.
    stream = _cuda_runtime.cudaStream_t(
        init_value=torch.cuda.current_stream().cuda_stream
    )
    graph = _get_capture_graph(stream)
    if graph is None:
        graph = _capture_graph
    if graph is None:
        logger.warning("resolve_pending_annotations: no graph handle available")
        _pending_scopes.clear()
        return

    try:
        num = _get_node_count(graph)
        if num == 0:
            _pending_scopes.clear()
            _capture_graph = None
            return

        nodes, num = _check_cuda(
            _cuda_runtime.cudaGraphGetNodes(graph, numNodes=num)
        )
        annotatable = _get_annotatable_types()

        # Sort scopes: outer before inner at same start index.
        sorted_scopes = sorted(
            _pending_scopes, key=lambda s: (s[1], -s[2])
        )
        scope_ptr = 0
        active_stack: list[tuple[int, Any]] = []  # (end_idx, annotation)

        for i in range(num):
            # Pop scopes whose range ended.
            while active_stack and active_stack[-1][0] <= i:
                active_stack.pop()

            # Push scopes that start at or before this index.
            while (
                scope_ptr < len(sorted_scopes)
                and sorted_scopes[scope_ptr][1] <= i
            ):
                _, start_idx, end_idx = sorted_scopes[scope_ptr]
                if end_idx > i:
                    active_stack.append(
                        (end_idx, sorted_scopes[scope_ptr][0])
                    )
                scope_ptr += 1

            if not active_stack:
                continue

            node = nodes[i]
            node_type = _check_cuda(_cuda_runtime.cudaGraphNodeGetType(node))
            if node_type not in annotatable:
                continue

            tools_id = _get_tools_id(node)
            if tools_id is None:
                logger.warning(
                    "resolve_pending_annotations: toolsId unavailable, aborting"
                )
                _pending_scopes.clear()
                _capture_graph = None
                return
            # Innermost scope is on top of the stack.
            _kernel_annotations[tools_id].append(active_stack[-1][1])
    except Exception:
        logger.exception("resolve_pending_annotations failed")
    finally:
        _pending_scopes.clear()
        _capture_graph = None


def remap_to_exec_graph(torch_cuda_graph: torch.cuda.CUDAGraph) -> None:
    """Remap annotation keys from capture graph ID to exec graph ID.

    During capture, toolsId encodes the capture graph's ID in the upper
    32 bits. After instantiation, the profiler uses the exec graph's ID.
    This function rewrites the keys so annotations match the trace.

    Must be called after the ``torch.cuda.graph()`` context exits.
    """
    if not _kernel_annotations:
        return

    exec_handle = _cuda_runtime.cudaGraphExec_t(
        init_value=torch_cuda_graph.raw_cuda_graph_exec()
    )
    exec_graph_id = _check_cuda(_cuda_runtime.cudaGraphExecGetId(exec_handle))

    remapped: dict[int, list[Any]] = {}
    for tools_id, ann_list in _kernel_annotations.items():
        node_id = tools_id & 0xFFFFFFFF
        new_tools_id = (exec_graph_id << 32) | node_id
        if new_tools_id in remapped:
            remapped[new_tools_id].extend(ann_list)
        else:
            remapped[new_tools_id] = list(ann_list)

    _kernel_annotations.clear()
    _kernel_annotations.update(remapped)


def get_kernel_annotations() -> dict[int, list[Any]]:
    """Return the current kernel annotation map (toolsId -> annotations)."""
    return _kernel_annotations


def clear_kernel_annotations() -> None:
    """Clear all recorded kernel annotations and pending scopes."""
    global _capture_graph
    _kernel_annotations.clear()
    _pending_scopes.clear()
    _capture_graph = None

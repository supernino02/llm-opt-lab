"""Read-only, bounded-memory diagnostics for resident ZO tensors."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

import torch


# Bin count is fixed; each tensor snapshot supplies its observed range.
STATE_HISTOGRAM_BINS = 128


def _chunks(tensor: torch.Tensor, chunk_size: int) -> Iterator[torch.Tensor]:
    flat = tensor.detach().view(-1)
    for start in range(0, flat.numel(), chunk_size):
        yield flat.narrow(0, start, min(chunk_size, flat.numel() - start))


@torch.inference_mode()
def tensor_statistics(
    value: torch.Tensor | tuple[torch.Tensor, ...], chunk_size: int
) -> dict[str, Any]:
    """Inspect tensors in two bounded sweeps without modifying them or RNGs.

    The first sweep computes summary statistics and the observed finite range;
    the second counts a linear histogram within that range.
    Unweighted integer bincount works with strict CUDA determinism; floating
    CUDA histc does not. All in-place operations below target new accumulators
    or newly allocated bin indices, never views of the input tensors.
    """
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError("State-statistics chunk_size must be a positive integer.")
    tensors = (value,) if isinstance(value, torch.Tensor) else tuple(value)
    if not tensors:
        raise ValueError("State statistics require at least one state tensor.")
    device = tensors[0].device
    if any(tensor.device != device for tensor in tensors):
        raise ValueError("State tensors must reside on the same device.")

    minimum = torch.full((), float("inf"), dtype=torch.float64, device=device)
    maximum = torch.full((), float("-inf"), dtype=torch.float64, device=device)
    total = torch.zeros((), dtype=torch.float64, device=device)
    count = 0

    # First sweep: reduce all tensors before choosing the histogram bounds.
    for tensor in tensors:
        count += tensor.numel()
        for chunk in _chunks(tensor, chunk_size):
            # FP32 exactly represents the supported FP16/BF16/FP32 state values.
            values = chunk.to(dtype=torch.float32)
            finite = torch.isfinite(values)
            total.add_(torch.where(finite, values, 0.0).sum(dtype=torch.float64))
            minimum.copy_(torch.minimum(
                minimum, torch.where(finite, values, float("inf")).amin()
            ))
            maximum.copy_(torch.maximum(
                maximum, torch.where(finite, values, float("-inf")).amax()
            ))

    # Only small aggregates cross to the host; no state tensors are copied.
    host_min, host_max, host_sum = torch.stack((minimum, maximum, total)).cpu().tolist()
    lower, upper = host_min, host_max
    if lower == upper:
        # Constant state needs a nonzero plotting range. Keep the
        # reported extrema exact and expand only its histogram bounds by 1%.
        padding = abs(lower) * 0.01 if lower else 0.5
        lower -= padding
        upper += padding
    elif lower > upper:
        # Empty/all-nonfinite state has no observed range and no finite counts.
        lower, upper = 0.0, 1.0
    edges = torch.linspace(
        lower, upper, STATE_HISTOGRAM_BINS + 1,
        # Distinct FP32 extrema can be one ULP apart; FP64 avoids repeated edges.
        dtype=torch.float64, device=device,
    )
    # Underflow, k interior bins, overflow, and non-finite input values.
    counts = torch.zeros(STATE_HISTOGRAM_BINS + 3, dtype=torch.int64, device=device)

    # Second sweep: count raw values using the first sweep's global range.
    for tensor in tensors:
        for chunk in _chunks(tensor, chunk_size):
            values = chunk.to(dtype=torch.float32)
            finite = torch.isfinite(values)
            indices = torch.bucketize(values, edges[1:-1], right=True) + 1
            indices.masked_fill_(finite & (values < lower), 0)
            indices.masked_fill_(finite & (values > upper), STATE_HISTOGRAM_BINS + 1)
            indices.masked_fill_(~finite, STATE_HISTOGRAM_BINS + 2)
            counts.add_(torch.bincount(indices, minlength=STATE_HISTOGRAM_BINS + 3))

    host_counts = counts.cpu().tolist()
    nonfinite_count = int(host_counts[-1])
    finite_count = int(count) - nonfinite_count
    return {
        "min": host_min if finite_count else None,
        "mean": host_sum / finite_count if finite_count else None,
        "max": host_max if finite_count else None,
        "count": int(count),
        "finite_count": finite_count,
        "nonfinite_count": nonfinite_count,
        "below_range": int(host_counts[0]),
        "above_range": int(host_counts[-2]),
        "distribution": {
            "counts": [int(entry) for entry in host_counts[1:-2]],
            "bin_edges": edges.cpu().tolist(),
        },
    }


def tensor_statistics_by_family(
    entries: Iterable[tuple[str, torch.Tensor]], chunk_size: int
) -> dict[str, Any]:
    """Reduce the supplied coordinates globally and within each canonical family."""
    tensors = []
    grouped = {}
    for family, tensor in entries:
        tensors.append(tensor)
        grouped.setdefault(family, []).append(tensor)
    statistics = tensor_statistics(tuple(tensors), chunk_size)
    statistics["families"] = {
        family: tensor_statistics(tuple(values), chunk_size)
        for family, values in grouped.items()
    }
    return statistics

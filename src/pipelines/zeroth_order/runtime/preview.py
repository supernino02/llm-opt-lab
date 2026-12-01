"""Rollback storage and process RNG protection for an ZO update preview."""

from contextlib import contextmanager
import random

import numpy as np
import torch

from src.pipelines.zeroth_order.state_values import tensor_leaves


class OwnerStateBackup:
    """Save only the selected storage regions, on their original device.

    Merge overlapping views, including noncontiguous views' bounding spans.
    Restore bytes in place to preserve aliases. Copies use the current stream;
    there are no optimizer-state host transfers or synchronization points.
    """

    def __init__(self, values):
        self._copies = []
        regions = {}
        for tensor in tensor_leaves(values):
            if not tensor.numel():
                continue
            storage = tensor.untyped_storage()
            start = tensor.storage_offset() * tensor.element_size()
            extent = 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))
            regions.setdefault((tensor.device, storage), []).append(
                (start, start + extent * tensor.element_size()))
        for (device, storage), spans in regions.items():
            merged = []
            for start, stop in sorted(spans):
                if merged and start <= merged[-1][1]:
                    merged[-1] = (merged[-1][0], max(stop, merged[-1][1]))
                else:
                    merged.append((start, stop))
            for start, stop in merged:
                source = torch.empty(0, dtype=torch.uint8, device=device)
                source.set_(storage, start, (stop - start,), (1,))
                self._copies.append((source, source.clone()))

    @property
    def nbytes(self):
        return sum(saved.numel() for _, saved in self._copies)

    def restore(self):
        for source, saved in self._copies:
            source.copy_(saved)


def block_state_views(values, shape, start, width):
    """Select a block of coordinate-aligned state; otherwise retain owner scope.

    Block-boundary updates of aligned state are independent across coordinates.
    Structured factors and owner-boundary updates retain the full owner backup.
    No assumption about a strategy name or a state variable name is needed.
    """
    leaves = tensor_leaves(values)
    if not all(t.is_contiguous() and tuple(t.shape) == tuple(shape) for t in leaves):
        return None
    return tuple(t.view(-1).narrow(0, start, width) for t in leaves)


@contextmanager
def preserve_rng(device):
    """Preview hooks may use process RNGs; only the real pass consumes them."""
    python = random.getstate()
    numpy = np.random.get_state()
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    try:
        yield
    finally:
        random.setstate(python)
        np.random.set_state(numpy)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state(cuda, device)

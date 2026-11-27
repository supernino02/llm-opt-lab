"""Logical parameter ranges within vLLM's packed physical tensors."""
import math


def layer_ranges(birth):
    shapes = birth.logical_shapes or (tuple(birth.theta.shape),)
    if sum(math.prod(shape) for shape in shapes) != birth.theta.numel():
        raise ValueError("Logical parameter shapes must partition the physical tensor")
    start = 0
    for shape in shapes:
        stop = start + math.prod(shape)
        yield start, stop, shape
        start = stop


def require_layer_metadata(layout):
    for tensor in layout.tensors:
        if (tensor.runtime_name.endswith((
                ".qkv_proj.weight", ".qkv_proj.bias", ".gate_up_proj.weight", ".gate_up_proj.bias"))
                and not tensor.logical_shapes):
            raise ValueError(f"Paper layer geometry needs architecture metadata for {tensor.runtime_name}")


def active_segments(segments, start, count):
    """Yield parameter offset within this chunk, count, and compact factor range."""
    end = start + count
    for low, high, factor_start, factor_width in segments:
        left, right = max(start, low), min(end, high)
        if left < right:
            if (left-low) % factor_width or (right-left) % factor_width:
                raise ValueError("An execution chunk splits a mathematical curvature row")
            yield left-start, right-left, factor_start, factor_width

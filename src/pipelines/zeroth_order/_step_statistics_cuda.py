"""Fused, deterministic step reductions with at most 256 KiB of scratch.

Only small per-program reductions reach global memory. No atomics are used
across programs, and no tensor values or histogram sizes are read by the host.
Imported lazily by CUDA workers; CPU statistics keep the PyTorch path.
"""
import torch
import triton
import triton.language as tl


MAX_PROGRAMS = 128
BLOCK_SIZE = 1024
BINS = 128


@triton.jit
def _ranges(X, Partial, N, PROGRAMS: tl.constexpr, BLOCK: tl.constexpr):
    program = tl.program_id(0)
    offsets = program * BLOCK + tl.arange(0, BLOCK)
    minimum = tl.full((BLOCK,), float("inf"), tl.float64)
    maximum = tl.full((BLOCK,), -float("inf"), tl.float64)
    total = tl.full((BLOCK,), 0., tl.float64)
    for start in range(0, tl.cdiv(N, PROGRAMS * BLOCK)):
        index = offsets + start * PROGRAMS * BLOCK
        values = tl.load(X + index, index < N, other=0).to(tl.float64)
        finite = (index < N) & (values == values) & (tl.abs(values) != float("inf"))
        minimum = tl.minimum(minimum, tl.where(finite, values, float("inf")))
        maximum = tl.maximum(maximum, tl.where(finite, values, -float("inf")))
        total += tl.where(finite, values, 0.)
    tl.store(Partial + program * 3, tl.min(minimum, 0))
    tl.store(Partial + program * 3 + 1, tl.max(maximum, 0))
    tl.store(Partial + program * 3 + 2, tl.sum(total, 0))


@triton.jit
def _merge_ranges(Partial, Minimum, Maximum, Total, PROGRAMS: tl.constexpr):
    offsets = tl.arange(0, PROGRAMS) * 3
    minimum = tl.min(tl.load(Partial + offsets), 0)
    maximum = tl.max(tl.load(Partial + offsets + 1), 0)
    total = tl.sum(tl.load(Partial + offsets + 2), 0)
    tl.store(Minimum, tl.minimum(tl.load(Minimum), minimum))
    tl.store(Maximum, tl.maximum(tl.load(Maximum), maximum))
    tl.store(Total, tl.load(Total) + total)


@triton.jit
def _bin_indices(values, Edges):
    # Upper-bound search over the 127 interior edges, matching bucketize(right=True).
    lower = tl.full(values.shape, 1, tl.int32)
    upper = tl.full(values.shape, 128, tl.int32)
    for _ in range(7):
        middle = (lower + upper) // 2
        boundary = tl.load(Edges + middle)
        above = values >= boundary
        lower = tl.where(above, middle + 1, lower)
        upper = tl.where(above, upper, middle)
    lower = tl.where(values < tl.load(Edges), 0, lower)
    lower = tl.where(values > tl.load(Edges + 128), 129, lower)
    return tl.where((values != values) | (tl.abs(values) == float("inf")), 130, lower)


@triton.jit
def _histograms(X, FamilyEdges, AllEdges, Partial, N,
                PROGRAMS: tl.constexpr, BLOCK: tl.constexpr, TWO: tl.constexpr):
    program = tl.program_id(0)
    offsets = program * BLOCK + tl.arange(0, BLOCK)
    family_counts = tl.full((256,), 0, tl.int32)
    if TWO:
        all_counts = tl.full((256,), 0, tl.int32)
    for start in range(0, tl.cdiv(N, PROGRAMS * BLOCK)):
        index = offsets + start * PROGRAMS * BLOCK
        values = tl.load(X + index, index < N, other=0).to(tl.float64)
        bins = _bin_indices(values, FamilyEdges)
        family_counts += tl.histogram(bins, 256, mask=index < N)
        if TWO:
            bins = _bin_indices(values, AllEdges)
            all_counts += tl.histogram(bins, 256, mask=index < N)
    columns = tl.arange(0, 256)
    tl.store(Partial + program * 256 + columns, family_counts)
    if TWO:
        tl.store(Partial + (PROGRAMS + program) * 256 + columns, all_counts)


@triton.jit
def _merge_histograms(Partial, FamilyCounts, AllCounts, PROGRAMS: tl.constexpr,
                      TWO: tl.constexpr, WIDTH: tl.constexpr):
    columns = tl.program_id(0) * WIDTH + tl.arange(0, WIDTH)
    rows = tl.arange(0, PROGRAMS)
    mask = columns < 131
    counts = tl.load(Partial + rows[:, None] * 256 + columns[None, :],
                     mask[None, :], other=0).to(tl.int64)
    result = tl.sum(counts, 0) + tl.load(FamilyCounts + columns, mask, other=0)
    tl.store(FamilyCounts + columns, result, mask)
    if TWO:
        counts = tl.load(Partial + (rows[:, None] + PROGRAMS) * 256 + columns[None, :],
                         mask[None, :], other=0).to(tl.int64)
        result = tl.sum(counts, 0) + tl.load(AllCounts + columns, mask, other=0)
        tl.store(AllCounts + columns, result, mask)


def observe_range(values, collector):
    programs = min(MAX_PROGRAMS, triton.next_power_of_2(triton.cdiv(values.numel(), BLOCK_SIZE)))
    partial = torch.empty((programs, 3), dtype=torch.float64, device=values.device)
    _ranges[(programs,)](values, partial, values.numel(), programs, BLOCK_SIZE, enable_fp_fusion=False)
    _merge_ranges[(1,)](partial, collector.minimum, collector.maximum, collector.total, programs)


def observe_histogram(values, family, aggregate):
    programs = min(MAX_PROGRAMS, triton.next_power_of_2(triton.cdiv(values.numel(), BLOCK_SIZE)))
    two = family is not aggregate
    partial = torch.empty((2 if two else 1, programs, 256), dtype=torch.int32, device=values.device)
    _histograms[(programs,)](values, family.edges, aggregate.edges, partial,
                           values.numel(), programs, BLOCK_SIZE, two)
    _merge_histograms[(triton.cdiv(BINS + 3, 32),)](
        partial, family.counts, aggregate.counts, programs, two, 32)

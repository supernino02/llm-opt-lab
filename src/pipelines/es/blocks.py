"""Logical optimizer blocks and bounded physical uses, independent of storage."""
from dataclasses import dataclass
from collections.abc import Iterable


@dataclass(frozen=True)
class BlockUse:
    tensor_index: int
    start: int
    count: int


@dataclass(frozen=True)
class GlobalBlockUses:
    """Reusable traversal whose storage depends on tensor count, not chunk count."""

    sizes: tuple[int, ...]
    width: int

    def __iter__(self):
        for index, size in enumerate(self.sizes):
            for start in range(0, size, self.width):
                yield BlockUse(index, start, min(self.width, size - start))


@dataclass(frozen=True)
class StateBlock:
    owner: int
    index: int
    start: int
    width: int
    uses: Iterable[BlockUse]
    representative: BlockUse


def iter_blocks(layout, chunk_size, strategy=None):
    if layout.chunk_size is not None and layout.chunk_size != chunk_size:
        raise ValueError("Block width differs from the frozen tensor layout")
    if type(chunk_size) is not int or chunk_size <= 0:
        raise ValueError("Block width must be a positive integer")
    if layout.indexing == "global":
        width = min(chunk_size, max(t.numel for t in layout.tensors))
        index = max(range(len(layout.tensors)), key=lambda i: layout.tensors[i].numel)
        uses = GlobalBlockUses(tuple(t.numel for t in layout.tensors), width)
        yield StateBlock(0, 0, 0, width, uses, BlockUse(index, 0, width))
        return
    for owner, group in enumerate(layout.groups):
        descriptor = layout.tensors[group[0]]
        size = descriptor.numel
        stride = chunk_size if strategy is None else strategy.block_width(descriptor.shape, chunk_size)
        full_tensor = getattr(strategy, "full_tensor_execution", False)
        if stride <= 0 or (stride > chunk_size and not (full_tensor and stride == size)):
            raise ValueError("Strategy block width must fit the execution memory budget")
        for index, start in enumerate(range(0, size, stride)):
            width = min(stride, size - start)
            yield StateBlock(owner, index, start, width, tuple(
                BlockUse(i, start, width) for i in group), BlockUse(group[0], start, width))

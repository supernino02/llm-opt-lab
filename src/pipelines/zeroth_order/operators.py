"""Explicit linear operator adapters; storage shape never selects the mathematics."""
from dataclasses import dataclass
import re

import torch


@dataclass(frozen=True)
class OperatorReference:
    name: str | None
    inverse: bool = False

    @classmethod
    def parse(cls, expression):
        if expression is None:
            return cls(None)
        if not isinstance(expression, str):
            raise TypeError("An operator reference must be a string or None")
        inverse = expression.startswith("inv(") and expression.endswith(")")
        name = expression[4:-1] if inverse else expression
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise ValueError(f"Invalid operator {expression!r}; use name or inv(name)")
        return cls(name, inverse)

    def expression(self):
        return f"inv({self.name})" if self.inverse else self.name


@dataclass(frozen=True)
class OperatorContext:
    start: int
    count: int
    block_index: int = 0


class ScalarOperator:
    name = "scalar"

    def apply(self, value, context, direction, inverse=False):
        if isinstance(value, torch.Tensor) and value.numel() != 1:
            raise ValueError("Scalar operator requires one entry")
        if inverse:
            if bool(value == 0):
                raise ValueError("Cannot invert zero scalar state")
            return direction / value
        return direction * value


class DiagonalOperator:
    name = "diagonal"

    def apply(self, value, context, direction, inverse=False):
        diagonal = value.reshape(-1).narrow(0, context.start, context.count)
        diagonal = diagonal.view(direction.shape)
        if inverse and bool((diagonal == 0).any()):
            raise ValueError("Cannot invert a diagonal containing zero")
        return direction / diagonal if inverse else direction * diagonal


class DenseBlockOperator:
    name = "dense_blocks"

    def workspace_bytes(self, birth):
        width = max(birth.block_widths, default=birth.theta.numel())
        size = torch.empty((), dtype=torch.promote_types(torch.float32, birth.state_dtype)).element_size()
        return (4 * width * width + 8 * width) * size

    def apply(self, value, context, direction, inverse=False):
        # A tuple owns one matrix per block; a matrix is reusable across blocks.
        matrix = value[context.block_index] if isinstance(value, (tuple, list)) else value
        count = context.count
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.shape[0] < count:
            raise ValueError("Dense state must contain square matrices covering the active block")
        dtype = torch.promote_types(torch.float32, torch.promote_types(matrix.dtype, direction.dtype))
        active = matrix[:count, :count].to(dtype=dtype)
        vector = direction.reshape(-1).to(dtype=dtype)
        try:
            result = torch.linalg.solve(active, vector) if inverse else active @ vector
        except RuntimeError as exc:
            raise ValueError(f"Cannot apply dense inverse at block {context.block_index}, width {count}") from exc
        return result.to(dtype=direction.dtype).view(direction.shape)


SCALAR = ScalarOperator()
DIAGONAL = DiagonalOperator()
DENSE_BLOCKS = DenseBlockOperator()

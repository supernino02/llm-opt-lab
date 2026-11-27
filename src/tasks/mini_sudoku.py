"""Local Mini Sudoku task and exact-grid evaluator for the YULU runs."""

from __future__ import annotations

import re
from typing import Any, Dict

from src.core.catalog import register_reward


_BOARD_SIZE = 4
_SYMBOLS = frozenset(range(1, _BOARD_SIZE + 1))
_ANSWER_TAG = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)


class _InvalidBoard(ValueError):
    pass




def _parse_board(value: Any, *, name: str, allow_blanks: bool) -> list[list[int]]:
    if not isinstance(value, (list, tuple)) or len(value) != _BOARD_SIZE:
        raise _InvalidBoard(f"{name} must contain exactly four rows.")
    board: list[list[int]] = []
    allowed = {0, *_SYMBOLS} if allow_blanks else set(_SYMBOLS)
    for row_index, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) != _BOARD_SIZE:
            raise _InvalidBoard(f"{name} row {row_index} must contain exactly four values.")
        parsed_row = []
        for column_index, cell in enumerate(row):
            if isinstance(cell, bool) or not isinstance(cell, int) or cell not in allowed:
                raise _InvalidBoard(
                    f"{name}[{row_index}][{column_index}] must be an integer in {sorted(allowed)}."
                )
            parsed_row.append(int(cell))
        board.append(parsed_row)
    return board


def _extract_grid(output: str) -> list[list[int]] | None:
    if not isinstance(output, str) or not output.strip():
        return None
    tagged = _ANSWER_TAG.findall(output)
    body = tagged[-1] if tagged else output
    rows: list[list[int]] = []
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        tokens = stripped.split()
        if len(tokens) == _BOARD_SIZE and all(token in {"1", "2", "3", "4"} for token in tokens):
            rows.append([int(token) for token in tokens])
            continue
        # Untagged responses may contain brief reasoning; only grid-shaped lines
        # are candidates. Tagged answers are strict and contain no extra text.
        if tagged:
            return None
    return rows if len(rows) == _BOARD_SIZE else None


def _is_valid_solution(board: list[list[int]]) -> bool:
    if any(set(row) != _SYMBOLS for row in board):
        return False
    if any(
        {board[row][column] for row in range(_BOARD_SIZE)} != _SYMBOLS
        for column in range(_BOARD_SIZE)
    ):
        return False
    for box_row in (0, 2):
        for box_column in (0, 2):
            values = {
                board[row][column]
                for row in range(box_row, box_row + 2)
                for column in range(box_column, box_column + 2)
            }
            if values != _SYMBOLS:
                return False
    return True




@register_reward("mini_sudoku_correctness")
def mini_sudoku_correctness(
    data_source: str, solution_str: str, ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    grid = _extract_grid(solution_str)
    if grid is None:
        raise ValueError("No valid 4x4 grid found in the output.")

    puzzle = _parse_board(
        ground_truth["puzzle"],
        name="target puzzle",
        allow_blanks=True,
    )
    solution = _parse_board(
        ground_truth["solution"],
        name="target solution",
        allow_blanks=False,
    )

    if not _is_valid_solution(grid):
        return 0.0
    if any(
        puzzle[row][column] and puzzle[row][column] != grid[row][column]
        for row in range(_BOARD_SIZE)
        for column in range(_BOARD_SIZE)
    ):
        return 0.0
    return 1.0 if grid == solution else 0.0


@register_reward("mini_sudoku_format")
def mini_sudoku_format(
    data_source: str,
    solution_str: str,
    ground_truth: Dict[str, Any],
    extra_info: Dict[str, Any] | None = None,
) -> float:
    return float(_extract_grid(solution_str) is not None)


# Named profiles intentionally retain their historical reward scale.
from src.core.catalog import register_reward_profile
register_reward_profile('mini_sudoku', [
        {'name': 'mini_sudoku_format', 'weight': 0.1}, 
        {'name': 'mini_sudoku_correctness', 'weight': 1.0}
    ], normalize_weights=False)

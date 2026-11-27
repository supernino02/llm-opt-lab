"""Acquire and normalize mini_sudoku into canonical train/validation Parquet files."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.data.preparation import PreparationSource, TaskPreprocessor, run_preprocessor
from typing import Any, Dict
import hashlib
import json
from src.tasks.mini_sudoku import _BOARD_SIZE, _parse_board, _is_valid_solution


def _board_to_string(board: list[list[int]], blank: int = 0) -> str:
    return "\n".join(
        " ".join(str(value) if value != blank else "_" for value in row)
        for row in board
    )


class Preprocessor(TaskPreprocessor):
    data_source = "mini_sudoku"
    """800/200 HF Mini Sudoku puzzles with runtime prompt formatting."""

    train_source = PreparationSource(file_name="train.jsonl",
        hf_repo="asadshahab/mini-sudoku", hf_split="train[:800]",
        revision="9c74f2a7fe62b242d269bf883135eb3d331bf7ab")
    validation_source = PreparationSource(file_name="validation.jsonl",
        hf_repo="asadshahab/mini-sudoku", hf_split="validation[:200]",
        revision="9c74f2a7fe62b242d269bf883135eb3d331bf7ab")

    def parse_entry(self, item: Dict[str, Any], *, raw_index: int) -> Dict[str, Any]:
        row_id = str(item.get("id") or hashlib.sha256(
            json.dumps(item, sort_keys=True).encode()
        ).hexdigest()[:20]).strip()
        if not row_id:
            raise ValueError("Mini Sudoku rows require a stable id.")
        def board(value):
            if isinstance(value, str):
                return [[0 if cell == "_" else int(cell) for cell in row.split()]
                        for row in value.strip().splitlines()]
            return value

        puzzle = _parse_board(board(item.get("puzzle", item.get("question"))), name="puzzle", allow_blanks=True)
        solution = _parse_board(board(item.get("solution", item.get("answer"))), name="solution", allow_blanks=False)
        if not _is_valid_solution(solution):
            raise ValueError("Mini Sudoku solution is not a valid 4x4 Sudoku board.")
        for row in range(_BOARD_SIZE):
            for column in range(_BOARD_SIZE):
                clue = puzzle[row][column]
                if clue and clue != solution[row][column]:
                    raise ValueError("Mini Sudoku puzzle contains a clue inconsistent with its solution.")

        puzzle_text = _board_to_string(puzzle)
        prompt = (
            "In 4x4 Mini Sudoku:\n"
            "- Each row must contain each number from 1-4 exactly once\n"
            "- Each column must contain each number 1-4 exactly once\n"
            "- Each 2x2 subgrid must contain each number 1-4 exactly once\n"
            f"Solve this 4x4 Mini Sudoku puzzle:\n{puzzle_text}\n"
            "Format your response as the puzzle above, with spaces separating each number within a row, and newlines separating rows.\n"
        )
        solution_text = _board_to_string(solution)
        return self.make_record(
            prompt=prompt,
            ground_truth={
                "reference_text": solution_text,
                "puzzle": puzzle,
                "solution": solution,
            },
            extra_info={
                "id": row_id,
            },
        )


if __name__ == '__main__':
    run_preprocessor(Preprocessor, default_output_dir=Path(__file__).resolve().parent)

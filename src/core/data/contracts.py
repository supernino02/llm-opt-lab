"""Small immutable contracts shared by dataset loading and pipeline preflight."""

from __future__ import annotations

from dataclasses import dataclass


PROMPT_TOKEN_LENGTH_FIELD = "prompt_token_length"


@dataclass(frozen=True)
class DatasetCapabilities:
    """Token and capacity facts measured from one normalized dataset split."""

    dataset_name: str
    sample_count: int
    supports_prompt_logprobs: bool
    max_prompt_tokens: int
    max_logprob_prompt_tokens: int
    max_response_tokens: int
    max_reference_tokens: int = 0

    def required_model_len(self, include_prompt_logprobs: bool) -> int:
        """Return the largest token sequence reachable by the selected run."""
        generation_length = self.max_prompt_tokens + self.max_response_tokens
        if not include_prompt_logprobs:
            return generation_length
        if not self.supports_prompt_logprobs:
            raise ValueError(
                f"Dataset {self.dataset_name} does not support prompt-logprob evaluation."
            )
        # vLLM generates one token after returning the prompt scores.
        return max(generation_length, self.max_logprob_prompt_tokens + 1)


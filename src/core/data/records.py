"""Canonical, tokenizer-independent task records."""
from typing import Any, Mapping


def record_messages(record: Mapping[str, Any]) -> list[dict[str, Any]]:
    messages = record['prompt']
    if not isinstance(messages, list) or not messages:
        raise ValueError('A task prompt must contain a nonempty message list.')
    for message in messages:
        if not isinstance(message, Mapping) or message.get('role') not in {
            'system', 'developer', 'user', 'assistant', 'tool', 'function'
        } or not isinstance(message.get('content'), (str, list)):
            raise ValueError('Each prompt message requires a role and text or content blocks.')
        if isinstance(message['content'], list) and any(
            not isinstance(block, Mapping) or not isinstance(block.get('type'), str)
            for block in message['content']
        ):
            raise ValueError('Content blocks require a type.')
    return messages


def record_ground_truth(record: Mapping[str, Any]) -> Any:
    reward = record['reward_model']
    if not isinstance(reward, Mapping) or 'ground_truth' not in reward:
        raise ValueError('reward_model requires ground_truth.')
    return reward['ground_truth']


def supervised_text(target: Any, index: int) -> str:
    """Extract the supervised answer shared by native SFT and VERL preparation."""
    value = target.get("reference_text") if isinstance(target, Mapping) else target
    if value is None or not str(value).strip():
        raise ValueError(
            f"Normalized dataset record {index} has no non-empty reference_text required for SFT."
        )
    return str(value)


def supervised_messages(record: Mapping[str, Any], index: int) -> list[dict[str, Any]]:
    """Append the reference assistant answer without rendering or changing the prompt."""
    return record_messages(record) + [{
        "role": "assistant",
        "content": supervised_text(record_ground_truth(record), index),
    }]


def record_extra_info(record: Mapping[str, Any]) -> dict[str, Any]:
    value = record.get('extra_info', {})
    if not isinstance(value, Mapping):
        raise ValueError('extra_info must be a mapping.')
    return dict(value)


def validate_record(record: Mapping[str, Any]) -> None:
    if not isinstance(record.get('data_source'), str) or not record['data_source'].strip():
        raise ValueError('data_source must be a nonempty string.')
    record_messages(record)
    record_ground_truth(record)
    record_extra_info(record)


def make_record(data_source: str, prompt, ground_truth: Any, extra_info=None):
    # Strings are semantic user content, never implicitly chat-rendered here.
    if isinstance(prompt, str):
        prompt = [{'role': 'user', 'content': prompt}]
    record = dict(data_source=data_source, prompt=prompt,
                  reward_model={'style': 'rule', 'ground_truth': ground_truth},
                  extra_info=dict(extra_info or {}))
    validate_record(record)
    return record


def record_prompt(record: Mapping[str, Any]) -> str:
    """Access the native runtime's rendered view, not canonical messages."""
    prompt = record.get('rendered_prompt')
    if not isinstance(prompt, str):
        raise ValueError('Render semantic messages with PromptRenderer first.')
    return prompt


def validate_sample_limit(value: int) -> int:
    if type(value) is not int or (value != -1 and value <= 0):
        raise ValueError('Sample limits must be -1 (all entries) or a positive integer.')
    return value

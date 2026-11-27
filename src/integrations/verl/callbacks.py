"""Native evaluator reuse, including the RandOpt ES callback convention."""
from src.core.evaluation.scoring import compute_score


def es_prompt(record, tokenizer):
    messages = record["prompt"]
    if hasattr(messages, "tolist"):
        messages = messages.tolist()
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )


def es_reward(response, record, **reward_kwargs):
    result = compute_score(
        data_source=record["data_source"], solution_str=response,
        ground_truth=record["reward_model"]["ground_truth"],
        extra_info=record.get("extra_info"), **reward_kwargs,
    )
    return {"reward": result["score"], "reward_info": result}

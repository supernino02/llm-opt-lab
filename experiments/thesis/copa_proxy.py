"""Measure the 16 COPA directions of §6.1 on one CUDA device (float32)."""

import argparse
import csv
from pathlib import Path
import sys

import numpy as np
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from run import OUTPUT, ROOT

sys.path.insert(0, str(ROOT))
from src.core.data.logprobs import build_logprob_inputs
from src.core.data.rendering import PromptRenderer

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


@torch.inference_mode()
def score(model, tokens, starts):
    """Mean reference log probability and greedy exact match, including EOS."""
    means, exact = [], []
    for begin in range(0, len(tokens), 64):
        chunk = tokens[begin : begin + 64]
        ids = torch.zeros(
            (len(chunk), max(map(len, chunk))), dtype=torch.long, device="cuda"
        )
        mask = torch.zeros_like(ids)
        for j, sequence in enumerate(chunk):
            ids[j, : len(sequence)] = torch.as_tensor(sequence, device="cuda")
            mask[j, : len(sequence)] = 1
        hidden = model.model(input_ids=ids, attention_mask=mask).last_hidden_state
        for j, sequence in enumerate(chunk):
            start, stop = starts[begin + j], len(sequence)
            lp = model.lm_head(hidden[j, start - 1 : stop - 1]).float().log_softmax(-1)
            target = ids[j, start:stop]
            means.append(lp.gather(1, target[:, None]).double().mean().item())
            exact.append(bool((lp.argmax(-1) == target).all()))
    return np.array([np.mean(means), 100 * np.mean(exact)])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=OUTPUT / "tables/copa-directions.csv"
    )
    args = parser.parse_args()
    torch.manual_seed(123)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = (
        AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).cuda().eval()
    )
    rows = (
        pq.read_table(ROOT / "data/balanced_copa/train.parquet")
        .slice(0, 1000)
        .to_pylist()
    )
    if len(rows) != 1000:
        raise ValueError(
            "The COPA probe requires the first 1,000 prepared training prompts."
        )
    renderer = PromptRenderer(tokenizer)
    inputs, starts = build_logprob_inputs(
        tokenizer,
        [renderer.render(r["prompt"]) for r in rows],
        [r["reward_model"]["ground_truth"] for r in rows],
    )
    tokens = [item["prompt_token_ids"] for item in inputs]
    params = list(model.parameters())
    anchor = [p.detach().clone() for p in params]
    rng = torch.Generator(device="cuda")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("direction", "delta_log_prob", "delta_accuracy_pp"))
        for direction in range(1, 17):
            endpoints = []
            for sign in (1, -1):
                for i, (p, a) in enumerate(zip(params, anchor)):
                    rng.manual_seed(direction * 1000003 + i)
                    p.copy_(a).add_(
                        torch.randn(
                            p.shape, generator=rng, device=p.device, dtype=p.dtype
                        ),
                        alpha=sign * 0.001,
                    )
                endpoints.append(score(model, tokens, starts))
            writer.writerow((direction, *(endpoints[0] - endpoints[1])))


if __name__ == "__main__":
    main()

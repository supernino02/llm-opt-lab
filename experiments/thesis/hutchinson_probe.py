#!/usr/bin/env python
"""E3 probe: does the final diagonal of HiZOO know the curvature of the single coordinates?

`estimate` computes Hutchinson estimates for the training objective of the RTE runs: the negative mean token
log-probability of the reference responses of the 256 training prompts, tokenized exactly as the pipeline's
log_prob scorer does (PromptRenderer and build_logprob_inputs of the frozen source). With Rademacher probes v,
E[v * Hv] = diag(H) and E[(v * Hv)^2] = diag(H^2) = the squared norms of the rows of H, the curvature scale of each
coordinate. The probes are split into two independent halves A and B, whose agreement measures how reliable each
estimate is: the signed diag(H) needs far more probes than the row norms, because the off-diagonal terms of H enter
every probe as noise. Hessian-vector products use double backpropagation in float32 with eager attention.

`correlate` reads the final diagonals of HiZOO runs (optimizer state of a checkpoint or of an extraction), maps them
from the packed vLLM layout to Hugging Face names, and correlates them with |diag(H)| on a common random sample of
the coordinates with a curvature signal: Spearman over all sampled coordinates and its median within tensors (the
permuted control reassigns the diagonal within blocks of a tensor, so the within-tensor value is the one it
destroys). The split-half agreement of the estimate, computed the same way, bounds what any diagonal can reach.

    python hutchinson_probe.py estimate --model Qwen/Qwen2.5-0.5B-Instruct --out <dir>
    python hutchinson_probe.py correlate --hessian <dir>/diag_hessian.pt --diagonal label=<optimizer.pt> ...
Runs inside a Slurm job with the ES environment; the estimate needs one GPU (a V100-16GB fits at the default token
budget) and writes its progress to <out>/estimate.log while it runs.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


LOG_FILE = None


def log(message):
    line = f"[{time.strftime('%H:%M:%S')}] {message}"
    print(line, flush=True)
    if LOG_FILE is not None:
        with open(LOG_FILE, "a") as handle:
            handle.write(line + "\n")


def objective_inputs(tokenizer, samples, data):
    """Reference sequences of the training prompts, built as the ES pipeline builds them."""
    from src.core.data.dataset import TaskDataset
    from src.core.data.logprobs import build_logprob_inputs
    from src.core.data.records import record_ground_truth, record_messages
    from src.core.data.rendering import PromptRenderer

    records = TaskDataset([str(data)], max_samples=samples, split="train").records
    renderer = PromptRenderer(tokenizer)
    prompts = [renderer.render(record_messages(record)) for record in records]
    targets = [record_ground_truth(record) for record in records]
    sequences, prefixes = build_logprob_inputs(tokenizer, prompts, targets, "rte")
    return [sequence["prompt_token_ids"] for sequence in sequences], prefixes


def batch_loss(model, sequences, prefixes, total, device, pad_id):
    """Sum over the batch of -(mean reference-token log-probability) / total."""
    length = max(len(ids) for ids in sequences)
    input_ids = torch.full(
        (len(sequences), length), pad_id, dtype=torch.long, device=device
    )
    mask = torch.zeros_like(input_ids)
    for row, ids in enumerate(sequences):
        input_ids[row, : len(ids)] = torch.tensor(ids, device=device)
        mask[row, : len(ids)] = 1
    hidden = model.model(input_ids=input_ids, attention_mask=mask).last_hidden_state
    loss = hidden.new_zeros(())
    for row, (ids, prefix) in enumerate(zip(sequences, prefixes)):
        positions = torch.arange(prefix - 1, len(ids) - 1, device=device)
        logits = model.lm_head(hidden[row, positions]).float()
        targets = input_ids[row, positions + 1]
        token_logprob = (
            torch.log_softmax(logits, dim=-1).gather(1, targets[:, None]).squeeze(1)
        )
        loss = loss - token_logprob.mean() / total
    return loss


def micro_batches(sequences, budget):
    """Prompts sorted by length, grouped so that a padded micro-batch holds at most `budget` tokens."""
    batches, current = [], []
    for index in sorted(range(len(sequences)), key=lambda i: len(sequences[i])):
        if current and (len(current) + 1) * len(sequences[index]) > budget:
            batches.append(current)
            current = []
        current.append(index)
    return batches + [current]


def estimate(args):
    global LOG_FILE
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    LOG_FILE = out / "estimate.log"
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float32, attn_implementation="eager"
    ).to(device)
    model.eval()
    names, params = zip(*model.named_parameters())
    sequences, prefixes = objective_inputs(tokenizer, args.samples, args.train_file)
    batches = micro_batches(sequences, args.token_budget)
    pad_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    lengths = sorted(len(ids) for ids in sequences)
    log(
        f"{sum(p.numel() for p in params):,} parameters, {len(sequences)} prompts (tokens: min {lengths[0]}, "
        f"median {lengths[len(lengths) // 2]}, max {lengths[-1]}), {len(batches)} micro-batches, {args.probes} probes"
    )
    # Hv of the current probe accumulates in .grad over the micro-batches; v * Hv goes to the halves, in CPU memory
    halves = {
        "A": [torch.zeros(p.shape) for p in params],
        "B": [torch.zeros(p.shape) for p in params],
    }
    squares = {
        "A": [torch.zeros(p.shape) for p in params],
        "B": [torch.zeros(p.shape) for p in params],
    }
    started = time.time()
    for probe in range(args.probes):
        generator = torch.Generator(device=device).manual_seed(
            args.seed * 100003 + probe
        )
        vectors = [
            torch.randint(
                0, 2, p.shape, generator=generator, device=device, dtype=torch.int8
            )
            .to(torch.float16)
            .mul_(2)
            .sub_(1)
            for p in params
        ]  # +-1, exact in float16
        for parameter in params:
            parameter.grad = None
        objective = 0.0
        for batch in batches:
            loss = batch_loss(
                model,
                [sequences[i] for i in batch],
                [prefixes[i] for i in batch],
                len(sequences),
                device,
                pad_id,
            )
            objective += float(loss.detach())
            gradients = torch.autograd.grad(loss, params, create_graph=True)
            dot = sum(
                (gradient * vector).sum()
                for gradient, vector in zip(gradients, vectors)
            )
            del (
                gradients
            )  # their values are not needed by the second backward, only their graph
            dot.backward(
                inputs=list(params)
            )  # .grad accumulates H_b v over the micro-batches b
            del loss, dot
        key = "A" if probe % 2 == 0 else "B"
        for accumulator, square, vector, parameter in zip(
            halves[key], squares[key], vectors, params
        ):
            if parameter.grad is not None:
                product = (parameter.grad * vector).cpu()  # v * Hv
                accumulator.add_(product)
                square.addcmul_(product, product)
        del vectors
        if probe == 0:
            log(
                f"objective at the model: mean reference-token NLL {objective:.6f} "
                f"(the pipeline logs its negative as the iteration-0 training reward)"
            )
        log(
            f"probe {probe + 1}/{args.probes} ({(time.time() - started) / (probe + 1):.1f} s per probe, "
            f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB)"
        )
        done = probe + 1
        if done % args.save_every == 0 or done == args.probes:
            save_estimate(
                out / "diag_hessian.pt",
                args.model,
                len(sequences),
                names,
                halves,
                squares,
                done,
                args.train_file,
            )


def save_estimate(path, model, samples, names, halves, squares, done, data):
    """Means of v * Hv (A, B) and of (v * Hv)^2 (A2, B2) over each half (A: even probes, B: odd) after `done`."""
    counts = {"A": (done + 1) // 2, "B": done // 2}
    if counts["B"] == 0:
        return
    torch.save(
        {
            "model": model,
            "data": str(data),
            "samples": samples,
            "probes": done,
            "names": list(names),
            **{half: [t / counts[half] for t in halves[half]] for half in ("A", "B")},
            **{
                half + "2": [t / counts[half] for t in squares[half]]
                for half in ("A", "B")
            },
        },
        str(path) + ".tmp",
    )
    Path(str(path) + ".tmp").replace(path)
    log(f"saved {path} ({done} probes)")


def load_diagonal(path, config):
    """Final HiZOO diagonal (Hessian estimate), Hugging Face names, float32 on CPU."""
    from src.core.zo_checkpoint_export import unpack_vllm_decoder_state_dict
    from src.pipelines.zeroth_order.state_values import decode_value

    document = torch.load(path, map_location="cpu", weights_only=False)
    state = decode_value(document["es_state"])
    tensors = document["tensor_layout"]["tensors"]
    sigma = state["sigma"]
    if len(sigma) != len(tensors):
        raise ValueError(
            f"{path}: {len(sigma)} diagonal entries for {len(tensors)} tensors"
        )
    packed = {}
    for entry, tensor in zip(sigma, tensors):
        hessian = entry["hessian"].float()
        if list(hessian.shape) != list(tensor["shape"]):
            raise ValueError(
                f"{path}: shape {tuple(hessian.shape)} of {tensor['runtime_name']}, "
                f"expected {tensor['shape']}"
            )
        packed[tensor["runtime_name"]] = hessian
    return unpack_vllm_decoder_state_dict(packed, config)


def ranks(values):
    """Ranks with ties at their average rank (as scipy.stats.rankdata)."""
    values = values.double()
    order = values.argsort()
    ordered = values[order]
    starts = torch.ones_like(ordered, dtype=torch.bool)
    starts[1:] = ordered[1:] != ordered[:-1]
    group = starts.cumsum(0) - 1
    positions = torch.arange(values.numel(), dtype=torch.float64)
    sums = torch.zeros(int(group[-1]) + 1, dtype=torch.float64).index_add_(
        0, group, positions
    )
    sizes = torch.zeros_like(sums).index_add_(0, group, torch.ones_like(positions))
    result = torch.empty_like(values)
    result[order] = (sums / sizes)[group]
    return result


def spearman(x, y):
    a, b = ranks(x), ranks(y)
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm()))


def correlate(args):
    from transformers import AutoConfig

    estimate_doc = torch.load(args.hessian, map_location="cpu", weights_only=False)
    config = AutoConfig.from_pretrained(estimate_doc["model"])
    names = estimate_doc["names"]
    hessian_a = dict(zip(names, estimate_doc["A"]))
    hessian_b = dict(zip(names, estimate_doc["B"]))
    # coordinates with no curvature signal in either half (embedding rows of tokens absent from the prompts) are
    # left out: their exact zeros would tie and inflate every rank correlation
    signal = {
        n: ((hessian_a[n] != 0) | (hessian_b[n] != 0)).reshape(-1).nonzero().squeeze(1)
        for n in names
    }
    total = sum(t.numel() for t in signal.values())
    generator = torch.Generator().manual_seed(0)
    samples = {}
    for n in names:
        chosen = torch.randperm(signal[n].numel(), generator=generator)[
            : max(1000, round(args.coordinates * signal[n].numel() / total))
        ]
        samples[n] = signal[n][chosen]
    a = torch.cat([hessian_a[n].reshape(-1)[samples[n]] for n in names])
    b = torch.cat([hessian_b[n].reshape(-1)[samples[n]] for n in names])
    tensors = [n for n in names if samples[n].numel() >= 1000]

    def within(x, y):
        """Median over tensors of the Spearman correlation of two per-tensor maps on the sampled coordinates."""
        return float(
            torch.tensor(
                [
                    spearman(x[n].reshape(-1)[samples[n]], y[n].reshape(-1)[samples[n]])
                    for n in tensors
                ]
            ).median()
        )

    reliability = {
        "reliability_A_B": spearman(a, b),
        "reliability_within_tensor_median": within(hessian_a, hessian_b),
        "reliability_absA_absB": spearman(a.abs(), b.abs()),
        "coordinates_without_signal": int(
            sum(t.numel() for t in hessian_a.values()) - total
        ),
        "probes": estimate_doc["probes"],
    }
    rows_a = rows_b = row_norm = None
    if "A2" in estimate_doc:  # row norms of H: sqrt of the mean of (v * Hv)^2
        rows_a = {n: t.sqrt() for n, t in zip(names, estimate_doc["A2"])}
        rows_b = {n: t.sqrt() for n, t in zip(names, estimate_doc["B2"])}
        row_norm = {n: (rows_a[n] ** 2 + rows_b[n] ** 2).sqrt() for n in names}
        reliability["row_norm_reliability"] = spearman(
            torch.cat([rows_a[n].reshape(-1)[samples[n]] for n in names]),
            torch.cat([rows_b[n].reshape(-1)[samples[n]] for n in names]),
        )
        reliability["row_norm_reliability_within_tensor_median"] = within(
            rows_a, rows_b
        )
    log(json.dumps(reliability))
    rows = []
    for item in args.diagonal:
        label, path = item.split("=", 1)
        diagonal = load_diagonal(path, config)
        missing = [n for n in names if n not in diagonal]
        if missing:
            raise ValueError(f"{label}: no diagonal for {missing[:3]} ...")
        h = torch.cat([diagonal[n].reshape(-1)[samples[n]] for n in names])
        per_tensor = torch.tensor(
            [
                spearman(
                    diagonal[n].reshape(-1)[samples[n]],
                    (hessian_a[n] + hessian_b[n]).reshape(-1)[samples[n]].abs(),
                )
                for n in tensors
            ]
        )
        row = {
            "label": label,
            "path": path,
            "coordinates": int(h.numel()),
            "log_h_sd": float(h.log().std()),
            "spearman_h_absAB": spearman(h, (a + b).abs()),
            "spearman_h_A": spearman(h, a),
            "spearman_h_B": spearman(h, b),
            "within_tensor_median": float(per_tensor.median()),
            "within_tensor_positive_share": float((per_tensor > 0).double().mean()),
        }
        if row_norm is not None:
            row["spearman_h_row_norm"] = spearman(
                h, torch.cat([row_norm[n].reshape(-1)[samples[n]] for n in names])
            )
            row["row_norm_within_tensor_median"] = float(
                torch.tensor(
                    [
                        spearman(
                            diagonal[n].reshape(-1)[samples[n]],
                            row_norm[n].reshape(-1)[samples[n]],
                        )
                        for n in tensors
                    ]
                ).median()
            )
        rows.append({**row, **reliability})
        log(json.dumps(rows[-1]))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=1) + "\n")
    log(f"saved {out}")


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("estimate")
    one.add_argument("--model", required=True)
    one.add_argument("--out", required=True)
    one.add_argument("--samples", type=int, default=256)
    one.add_argument("--probes", type=int, default=128)
    one.add_argument(
        "--train-file", type=Path, default=ROOT / "data/SUPER_GLUE/RTE/train.parquet"
    )
    one.add_argument(
        "--token-budget",
        type=int,
        default=384,
        help="padded tokens per micro-batch (1024 runs out of memory on a V100-16GB)",
    )
    one.add_argument(
        "--save-every",
        type=int,
        default=16,
        help="save the running estimate every N probes",
    )
    one.add_argument(
        "--seed", type=int, default=1, help="Rademacher probe seed used for the thesis"
    )
    two = sub.add_parser("correlate")
    two.add_argument("--hessian", required=True)
    two.add_argument(
        "--diagonal", action="append", required=True, help="label=path/to/optimizer.pt"
    )
    two.add_argument("--coordinates", type=float, default=2e7)
    two.add_argument("--out", required=True)
    args = parser.parse_args()
    (estimate if args.command == "estimate" else correlate)(args)


if __name__ == "__main__":
    main()

# §6.5 Benchmarking the Methods

[Experiment index](../README.md) · [Run instructions](../README.md#run-a-configuration) · [Recorded runs](../DATASET.md)

## Training grid

[Table B.1](6.5-benchmark.yaml) defines the same 36 configurations for each of SNLI, SST-5, TREC and balanced COPA on Qwen2.5-0.5B, 1.5B and 3B Instruct. The 432 recipes use seed 123. Each run trains on all 256 prompts at every update and measures accuracy on 1,024 validation prompts (500 for COPA). The zeroth-order objective is the log probability of the reference response; SFT minimizes the corresponding cross-entropy for 100 AdamW steps.

| Method | MeZO | HiZOO | s-HiZOO | LOZO | ES | SNES | Greedy | SFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Settings per task and model | 5 | 5 | 5 | 4 | 9 | 4 | 1 | 3 |

To list the grid or inspect a configuration without starting a run:

```bash
python experiments/thesis/run.py list 6.5
python experiments/thesis/run.py show s65-trec-15b-lozo-s0.0001-lr1e-06
python experiments/thesis/run.py show s65-snli-05b-snes-eta0.01
```

**Selecting ES for SNES and greedy search.** The benchmark column headed SNES uses `z-snes` in the training and held-out recipes. Both inherit the perturbation scale of the best ES trial for the same task and model. SNES also inherits the ES mean step: the native SNES learning rate is the ES learning rate divided by its scale. With all nine seed-123 ES final validations under `THESIS_OUTPUT`, the launcher selects the highest final accuracy for that seed, breaking ties by the higher reference log probability. The thesis reports a median over repetitions. Otherwise it uses the ES choice recorded in the catalog. Nine choices are recorded; for SST-5 at 0.5B, TREC at 1.5B and COPA at 1.5B, Table B.3 gives the accuracy but does not identify the winning scale and rate. To supply a known choice directly, pass its ES case ID with `--best-es` before the dependent case. For example, using the recorded SNLI 0.5B choice:

```bash
python experiments/thesis/run.py show --best-es s65-snli-05b-es-s0.0005-lr0.0005 s65-snli-05b-greedy
```

**Reading Table B.3.** The [reference CSV](reference/6.5-table-b3.csv) transcribes all twelve rows. `pretrained_pct` is the initial accuracy; each method’s `median_pct` and `mad_pct` give the median last-validation accuracy and its median absolute deviation across seeds 123, 456 and 789, in percentage points. A seed-123 run supplies one observation toward that summary. s-HiZOO is part of Table B.1; Table B.3 has no separate accuracy column for it.

The [benchmark cost table](reference/6.5-cost.csv) gives the printed training GPU-hours, as medians per method. Its total includes the full grid and the two additional repetitions of the selected configuration.

## Held-out test evaluation

The [held-out catalog](heldout.yaml) specifies these evaluation recipes. The five test settings are SNLI at 0.5B, 1.5B and 3B and TREC at 0.5B and 3B. Each has a pretrained case and cases for MeZO, HiZOO, s-HiZOO, LOZO, ES and SNES. These cases perform zero training updates. They score all 1,000 SNLI or 500 TREC test prompts in the `training_batch` metrics and the original validation prompts separately. The [seed-123 measurements](reference/6.5-heldout-seed123.csv) use accuracy fractions. The [summary](reference/6.5-heldout-summary.csv) gives medians and median absolute deviations in percentage points with the number of observed seeds in each cell.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/SNLI --task SUPER_GLUE/trec
python experiments/thesis/run.py list heldout
python experiments/thesis/run.py show s65-heldout-trec-05b-pretrained
python experiments/thesis/run.py show --save-final s65-trec-05b-lozo-s0.0001-lr1e-06
python experiments/thesis/run.py show --model /path/to/final/checkpoint s65-heldout-trec-05b-lozo
```

Use the same options with `local` or `slurm` to run a recipe. `--save-final` retains the last native ZO model checkpoint. `--model` accepts that checkpoint directory from its original run or a Hugging Face model export. Use the final model of the corresponding training case. The evaluation recipes preserve the archived single-GPU settings, including the lighter state allocation used to score 3B HiZOO and SNES. Batch composition and GPU numerics can affect greedy decoding.

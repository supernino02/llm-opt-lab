# §6.3 Subspace Restrictions

[Experiment index](../README.md) · [Run instructions](../README.md#run-a-configuration) · [Recorded runs](../DATASET.md)

| Comparison | Catalogs |
| --- | --- |
| Structured selection and random subsets | [0.5B](6.3-selection-05b.yaml), [3B](6.3-selection-3b.yaml), [14B](6.3-selection-14b.yaml) |
| Low rank perturbations | [MeZO and LOZO](6.3-low-rank.yaml) |
| Low rank adaptation | [Countdown ES](6.3-countdown-es.yaml), [Countdown GRPO](6.3-countdown-grpo.yaml) |

## Commands and results

```bash
python -m experiments.thesis.analysis.subspace_results --reference
```

```bash
python data/prepare_datasets.py --task SUPER_GLUE/trec --task multirc --task countdown
python experiments/thesis/run.py list 6.3
python experiments/thesis/run.py show s63-3b-type-only-mlp-down
python experiments/thesis/run.py slurm s63-countdown-grpo-lr1e-05 --time 08:00:00 --mem 96G
python -m experiments.thesis.analysis.subspace_results
```

The 103 recipes cover the following comparisons. `python -m experiments.thesis.analysis.subspace_results --reference` uses the saved seed-123 curves and timings in `reference/subspace-curves.csv.gz` and `reference/subspace-runs.csv`. The same command without `--reference` reads your runs from `THESIS_OUTPUT`. Pass `--no-plots` for CSVs alone.

| Thesis result | Recipes | Output |
| --- | --- | --- |
| Structured selection and random subsets | 26 arms per model on 0.5B and 3B TREC and 14B MultiRC. Depth and type each have their own baseline. | `6.3-selective.csv`, `selective-methods.png`, `random-support.png` |
| Low-rank perturbations | Nine MeZO, LOZO and n-LOZO arms on 0.5B and 3B TREC, including published LOZO at the lower scale on 0.5B. | `6.3-low-rank.csv`, `low-rank-perturbations.png` |
| Low-rank adaptation | Fifteen Countdown sweep configurations, including the four selected ES and GRPO configurations. | `6.3-countdown.csv`, `countdown-lora.png` |
| Computational cost | 3B TREC selection, MeZO/LOZO, and one ES+LoRA timing run. | `6.3-compute.csv`, `subspace-cost.png` |

**Selection.** The [printed selection table](reference/6.3-selective-table.csv) gives the best-iteration means and standard deviations. The appendix compares MultiRC within the first 10 updates using exact match. Its archived seed-123 depth and random runs have 20 updates, so the recipes retain 20 and the table uses the first 10. Some printed standard deviations in the selective appendix table refer to cells with only one archived seed, including the 14B tensor-type arms and the larger-model random subsets. The released table reports the measured seed-123 values without those standard deviations.

**MeZO and LOZO.** The archived 0.5B n-LOZO run at σ = 0.001 loses accuracy at step 47. Its recorded trajectory and final measurement are included with the collapse marked. The printed endpoint for that arm uses a different seed. The archived LOZO factor initialization seed is retained because it defines the perturbation, while the experiment seed is 123. The archived TREC inputs for these runs match the prepared TREC files from the original pipeline byte for byte.

**Countdown.** The [printed sweep table](reference/6.3-countdown-table.csv) gives final validation accuracy and whole-run time for all 15 configurations. The generated CSVs and plots use the saved seed-123 histories. The ES+LoRA trial at σ = 0.01 and rate 0.005 stops at step 61. The table shows its measured peak and leaves its planned endpoint and last-ten mean empty. The hardware archive contains peak allocation for the four selected configurations using the historical W&B sampler. Fresh reports leave those memory cells empty. ES training time comes from the saved iteration profiles. GRPO training time subtracts monitoring from the Trainer's `train_runtime`, read from the Slurm stdout file or, for local runs, from a log you save to `runs/<case>/trainer.log` under `THESIS_OUTPUT`. The original Countdown jobs used four V100s for ES and four A100s for GRPO.

**Cost.** The [printed compute table](reference/6.3-compute-table.csv) gives the GPU seconds per step, speedups and accuracy changes. The seed-123 3B TREC report multiplies the median optimization wall time by the GPU count after removing training and validation monitoring. Its speedups use the corresponding unrestricted baselines from the thesis. The high-scale 3B MeZO run is the reference for the low-rank comparison. Accuracy differences compare each arm's best seed-123 validation with the reference's best seed-123 validation. Hardware and the selected iteration affect the reported values.

# Reproducing thesis sections 6.1 and 6.2

This branch pairs the release of `llm-opt-lab` with the experiments behind **Objectives and Gradient Estimators** (§6.1) and **Population Size and Update Scaling** (§6.2). There is one training run per distinct configuration: seed **123**. The thesis reports results across repetitions (123, 456, 789); the single-seed tables here have no between-seed standard deviations.

## Start with the measured results

From the repository root, activate the `ES` environment described in the [pipeline README](../../README.md). These commands read the [bundled measurements](reference/) and need no model, GPU, W&B account, or cluster archive:

```bash
conda activate ES
python experiments/thesis/training_results.py 6.1 --reference
python experiments/thesis/training_results.py 6.2 --reference
python experiments/thesis/figures.py 6.1 --reference
python experiments/thesis/figures.py 6.2 --reference
```

The tables go to `artifacts/thesis/reference-tables/` and the plots to `artifacts/thesis/reference-figures/`. For example, the recorded full-batch TREC run reaches **82.13%** at step 100 (best **82.32%**); for GSM8K CE at σ = 0.001 and rate 2, the validation score drops from **42.34** to **17.95**. The plots use the observations at their recorded validation steps. Smoothing, hand editing, layout and three-seed averages in the typeset figures are not part of these plots.

| Thesis result | Experiment IDs | Where to find the numbers |
| --- | --- | --- |
| §6.1 objective planes | `s61-plane-{trec,copa,gsm8k}-{ce,acc}…` | `reference/plane-*.npz`: axes, first 16 prompts and all prompts; `landscapes.png` |
| §6.1 random directions, proxies and ties | `s61-probe-…`; `copa_proxy.py` for the independent COPA directions | `reference/random-directions.csv` (appendix table), `proxy-directions.csv`, `probe-minibatches.csv` and `plane-copa-*-pairs.csv` |
| §6.1 training on CE and minibatch comparisons | `s61-trec-…`, `s61-gsm8k-…` | `6.1-gsm8k-ce.csv`, `6.1-trec-minibatch.csv`, and the per-validation `6.1-curves.csv` |
| §6.2 fixed and scaled learning rates | `s62-{05b,3b}-{ce,acc}-{fixed,sqrt,linear}-p…` | `6.2-population.csv`, `population-sweep.png` and `population-scaling.png` |

`reference/training.csv` has one row per training recipe, including its validation status and planned budget. `last_percent` is the last measurement available; `end_percent` is populated only when a completed run reaches its planned last step. An empty cell is not zero. `reference/curves.csv.gz` holds the underlying validations. The plane arrays and direction summaries are reductions of archived per-prompt measurements; they are small enough to ship without model outputs or checkpoints.

## Run a configuration

Prepare the three datasets with the pipeline's own recipes. §6.2 alone needs only `SUPER_GLUE/trec`.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/trec --task balanced_copa --task gsm8k
python experiments/thesis/run.py list 6.1
python experiments/thesis/run.py list 6.2
python experiments/thesis/run.py show s62-05b-ce-linear-p8
```

`show` prints a native pipeline YAML. The catalogs in this folder store the shared settings once. Each case applies its named presets, then its individual overrides. `job` identifies the archived configuration; it is not needed to launch the run. Paths resolve against this checkout. W&B is disabled.

Run **either** locally on a suitably sized compute node **or** with the repository's Slurm launcher:

```bash
python experiments/thesis/run.py local s62-05b-ce-linear-p8
# Slurm alternative; choose time, memory, partition and account for your cluster.
python experiments/thesis/run.py slurm s62-05b-ce-linear-p8 --time 24:00:00 --mem 64G
```

The scheduler reads the CPU/GPU counts from the case. Its `--no-smoke` option submits without preloading a model on the submit host. Rendered configs are kept under `artifacts/thesis/configs/`, and results under `artifacts/thesis/runs/<case>/`. To keep an independent rerun, set `THESIS_OUTPUT` to another shared directory before launching **and** when reading the outputs.

```bash
python experiments/thesis/training_results.py 6.2
python experiments/thesis/figures.py 6.2
```

For §6.1, run the cases for the desired figure. All chunks of an objective are needed for its probe statistics or plane. The independent COPA proxy uses one GPU; it writes the 16 measured pairs directly to `tables/copa-directions.csv`. The commands below read fresh outputs, independently of `reference/`:

```bash
python experiments/thesis/copa_proxy.py
python experiments/thesis/landscape_results.py probes
python experiments/thesis/landscape_results.py planes
python experiments/thesis/training_results.py 6.1
python experiments/thesis/figures.py 6.1
```

## What the recipes reproduce

**§6.1 — planes and directions.** The planes use Qwen2.5-0.5B-Instruct, coefficients from −0.001 to +0.001 on both axes, and 1,024 TREC, 1,000 Balanced COPA or 256 GSM8K training prompts. The grids have 201 points per side for TREC and 51 for COPA and GSM8K. COPA is split into eight blocks per objective; the reader merges the blocks and counts the centre once. There are 500 independent directions per TREC objective and for GSM8K CE, and 200 for GSM8K accuracy. The correlation uses only directions present under both objectives. Direction IDs, the plane axes `123 456`, and bootstrap draws identify measurements, not training repetitions. The original plane/probe job seed was `123456`; the runnable catalogs use `123`, retaining the archived geometric bases. GPU numerics can also affect individual greedy decisions.

The COPA scatter in the thesis contains 200 hand-edited points. The measured experiment has **16** independently sampled directions: teacher-forced reference log probability versus greedy exact match, including EOS. The COPA minibatch sign and tie statistics come from opposite points of its plane, not from these 16 directions. The released scatter uses the measured pairs only. In `proxy-directions.csv`, positive `delta_log_prob` means the reference became more likely; `delta_accuracy_pp` is a change in percentage points.

**§6.1 — training.** The TREC minibatch arms compare 100 updates on 256 prompts with 400 updates on 64 prompts. The fixed arm draws from a pool of 64; the resampled arm draws from 256. The two TREC MeZO cases are the mirrored-pair controls cited in §6.1. The six GSM8K CE cases use rates 1 and 2 in the isotropic strategy's units. Their table reports the historical score (correctness plus 0.1 for a formatted answer), not strict accuracy.

The GSM8K minibatch panel labels its full-batch curve “all 256”. Its archived source (`s61-gsm8k-all200`) actually uses **200** prompts per step. The figure's two 64-prompt curves were constructed from that curve. The branch includes separate **unmeasured** `all256`, `fixed64` and `resampled64` recipes: 85 × 256 or 340 × 64 prompts per candidate at population 32. Fresh runs measure the fraction of validation prompts receiving reward 1.1, the same criterion used for the archived curve. No constructed points are shipped as results.

The 25 `s61-gsm8k-legacy-…` recipes correspond to the appendix observation about an earlier strict-answer setup. The original configs predate the present data schema and did not record a generation limit. Their ports use the current prepared GSM8K splits, a 1,024-token cap and greedy decoding. The reference table retains the old scorer's recorded values; for a fresh run the reporter reads the generated text and scores the `#### N` answer, since the current `gsm8k_correctness` also accepts a numeric fallback. These ports do not establish numerical identity with that older pipeline.

**§6.2 — population and update scaling.** Each case uses TREC with 256 training and 1,024 validation prompts, σ = 0.0005 and 3,200 candidate evaluations. A population of `p` takes `3200/p` steps. The fixed rate is 0.001; the other schedules multiply it by `sqrt(p/32)` or `p/32`. The 0.5B model uses all three rules, the 3B model uses the fixed rate, and at `p=32` the table reuses the fixed run for all three columns. This gives **52 distinct cases**. The 3B accuracy case at `p=4` is specified by the grid but has no archived seed-123 measurement. The two population figures show the measured 0.5B curves and endpoints; the appendix table also includes 3B.

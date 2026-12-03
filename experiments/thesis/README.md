# Reproducing the thesis experiments

This branch pairs the release of `llm-opt-lab` with the experiments behind **Objectives and Gradient Estimators** (§6.1), **Population Size and Update Scaling** (§6.2), **Subspace Restrictions** (§6.3), **Adaptive and Anisotropic Perturbations** (§6.4), and **Benchmarking the Methods** (§6.5). There is one training run per distinct configuration: seed **123**. The thesis uses seeds 123, 456 and 789 for repeated experiments. Files marked `seed123` contain one seed. The reference directory also contains the printed aggregates for selected tables.

See the [GPU-hours ledger](GPU_HOURS.md) for per-recipe timings and totals with the documented repetitions.

Recipes use the [ZO strategy names](../../README.md#zeroth-order-strategies) from the thesis. Case IDs retain their original spelling so they match the archived curves, Slurm outputs and GPU-hours ledger. For example, `s64-matched-snes-permuted` selects `algorithm.name=p-snes`.

Read the [thesis manuscript](https://github.com/supernino02/llm-opt-lab-thesis) for the experimental motivation and interpretation. The [Zenodo dataset](https://doi.org/10.5281/zenodo.24782247) contains the archived runs and results. The [dataset guide](DATASET.md) explains how to go from a recipe to its recorded runs.

## Start with the measured results

From the repository root, activate the `ES` environment described in the [pipeline README](../../README.md). These commands read the [bundled measurements](reference/) and need no model, GPU, W&B account, or cluster archive:

```bash
conda activate ES
python experiments/thesis/training_results.py 6.1 --reference
python experiments/thesis/training_results.py 6.2 --reference
python experiments/thesis/figures.py 6.1 --reference
python experiments/thesis/figures.py 6.2 --reference
python experiments/thesis/subspace_results.py --reference
python experiments/thesis/anisotropic_results.py --reference
```

The generated tables go to `artifacts/thesis/reference-tables/` and the plots to `artifacts/thesis/reference-figures/`. For example, the recorded full-batch TREC run reaches **82.13%** at step 100 (best **82.32%**); for GSM8K CE at σ = 0.001 and rate 2, the validation score drops from **42.34** to **17.95**. The plots use the observations at their recorded validation steps. Smoothing, hand editing, layout and three-seed averages in the typeset figures are not part of these plots.

| Thesis result | Experiment IDs | Where to find the numbers |
| --- | --- | --- |
| §6.1 objective planes | `s61-plane-{trec,copa,gsm8k}-{ce,acc}…` | `reference/plane-*.npz`: axes, first 16 prompts and all prompts; `landscapes.png` |
| §6.1 random directions, proxies and ties | `s61-probe-…`; `copa_proxy.py` for the independent COPA directions | `reference/random-directions.csv` (appendix table), `proxy-directions.csv`, `probe-minibatches.csv` and `plane-copa-*-pairs.csv` |
| §6.1 training on CE and minibatch comparisons | `s61-trec-…`, `s61-gsm8k-…` | `6.1-gsm8k-ce.csv`, `6.1-trec-minibatch.csv`, and the per-validation `6.1-curves.csv` |
| §6.2 fixed and scaled learning rates | `s62-{05b,3b}-{ce,acc}-{fixed,sqrt,linear}-p…` | `6.2-population.csv`, `population-sweep.png` and `population-scaling.png` |

`reference/training.csv` has one row per training recipe in §§6.1–6.2, including its validation status and planned budget. `last_percent` is the last measurement available; `end_percent` is populated only when a completed run reaches its planned last step. An empty cell is not zero. `reference/curves.csv.gz` holds the underlying validations. The plane arrays and direction summaries are reductions of archived per-prompt measurements; they are small enough to ship without model outputs or checkpoints.

## Numerical precision

The precision sweep in **Additional Experimental Results** compares five combinations of model dtype, buffer dtype and restoration on SST-5 with Qwen2.5-0.5B-Instruct. Each combination has a MeZO recipe (1,000 updates on minibatches of 64), an ES cross-entropy recipe (50 updates on all 256 prompts) and an ES verifiable reward recipe (100 full-batch updates). All recipes use seed 123 and device-agnostic noise. Use a GPU that supports the model dtype.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/sst-5
python experiments/thesis/run.py list precision
python experiments/thesis/run.py show precision-mezo-ce-bf16-bf16-walk
```

The [precision table](reference/precision-table.csv) gives the printed final validation means and standard deviations. The [ES cross-entropy export](reference/precision-es-ce-seed123.csv) gives the five local seed-123 measurements separately.

## Run a configuration

Prepare the datasets with the pipeline's own recipes. §6.2 alone needs only `SUPER_GLUE/trec`. For §6.3, prepare `multirc` and `countdown` as well as TREC.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/trec --task balanced_copa --task gsm8k
python experiments/thesis/run.py list 6.1
python experiments/thesis/run.py list 6.2
python experiments/thesis/run.py list 6.3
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

## §6.3 Subspace Restrictions

```bash
python data/prepare_datasets.py --task SUPER_GLUE/trec --task multirc --task countdown
python experiments/thesis/run.py list 6.3
python experiments/thesis/run.py show s63-3b-type-only-mlp-down
python experiments/thesis/run.py slurm s63-countdown-grpo-lr1e-05 --time 08:00:00 --mem 96G
python experiments/thesis/subspace_results.py
```

The 103 recipes cover the following comparisons. `subspace_results.py --reference` uses the saved seed-123 curves and timings in `reference/subspace-curves.csv.gz` and `reference/subspace-runs.csv`. The same command without `--reference` reads your runs from `THESIS_OUTPUT`. Pass `--no-plots` for CSVs alone.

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

## §6.4 Adaptive and Anisotropic Perturbations

To generate the four figures and the appendix tables from the archived seed-123 measurements, run the following command in `ES` from the repository root. The reporter uses NumPy, pandas and Matplotlib. Add `--no-plots` for the CSVs alone.

```bash
python experiments/thesis/anisotropic_results.py --reference
```

| Comparison | Recipes | Output |
| --- | ---: | --- |
| Rank-weighted SNES, ES, frozen scales and p-SNES on SST-5, including the two controls with an upper bound of 1 | 6 | `snes-vs-es.png`, `6.4-cases.csv` |
| 128-step SST-5 sweep of the learning rate, initial scale and SNES scale update | 123 | `6.4-snes-sweep.csv` |
| z-SNES at four scale learning rates and the selected ES baseline for each documented task and model | 50 | `snes-zscore-rates.png`, `6.4-snes-zscore.csv` |
| HiZOO, s-HiZOO, p-HiZOO, and MeZO on SST-5 and RTE | 20 | `hizoo-diagonal-diffusion.png`, `hizoo-scale-decay.png`, `6.4-hizoo-diffusion.csv`, `6.4-hizoo-large.csv`, `6.4-hizoo-rte.csv` |

To run a case, prepare the datasets it uses. The example below launches frozen SNES on SST-5. The final command reads your runs under `THESIS_OUTPUT` and writes the same tables and figures. See [Run a configuration](#run-a-configuration) for the local launcher and output directories.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/sst-5 --task SUPER_GLUE/SNLI --task SUPER_GLUE/trec --task SUPER_GLUE/RTE --task balanced_copa
python experiments/thesis/run.py list 6.4
python experiments/thesis/run.py show s64-matched-snes-frozen
python experiments/thesis/run.py slurm s64-matched-snes-frozen --time 24:00:00 --mem 64G
python experiments/thesis/anisotropic_results.py
```

**Reading the archive.** `reference/anisotropic-curves.csv.gz` holds seed-123 observations for 186 of the original 199 recipes. The four added RTE controls contribute their archived seed-123 endpoints to the reference report. Each row identifies the case and iteration. The 128-step sweep contributes its exported training and validation endpoints. The selected ES baselines use the saved run histories. The remaining measurements come from the iteration summaries used for the thesis plots. `job` in the catalogs identifies the measured run. `source_job` identifies the configuration used to prepare a recipe where the seed or scale learning rate had to be changed. `6.4-cases.csv` gives the planned budget, last observed step, last validation step and status for every recipe. Empty cells indicate unavailable measurements.

**SNES.** The matched comparison uses a scale learning rate of 0.1 for SNES and 0.0005 for p-SNES. The frozen control sets both scale bounds to the initial scale. Its archived runs used seeds 456 and 789, so its seed-123 curve requires a rerun. The matched SNES recipe explicitly records the scale histogram at every iteration, as the historical job did. Panel (e) compares its measured coordinate standard deviation with the lognormal prediction from the rank weights. The sweep table pairs ES and SNES at the same initial scale and learning rate, and omits SNES rows where the initial scale exceeds its bound.

**z-SNES comparisons.** The two campaign manifests identify ten settings. TREC and COPA at 1.5B appear in the thesis figure but have no matching sweep configuration in those manifests. Four documented task, model and rate combinations lack a seed-123 measurement. SST-5 at 0.5B used seed 159 and recorded cross-entropy only. Its five seed-123 recipes preserve the recorded scorers. The table includes all 40 documented comparisons and reports the accuracy difference in percentage points when both runs have a final accuracy. This gives 32 measured differences across nine settings.

**HiZOO.** The SST-5 figure compares runs through iteration 670. Its three 0.5B MeZO controls have recipes from the original smaller, initial and decaying learning rates, but their archive contains other seeds. The dashed schedule is the configured factor `0.99932523 ** iteration`. A missing curve in a legend identifies a control that needs a seed-123 run. In the large-model table the 3B results are the last recorded validations of partial runs. The thesis excludes the diverged 3B SST-5 seed 123 from its diagonal diffusion table. Its validation results remain in the large-model table. The diffusion table measures the spread at the last recorded histogram and counts any missing curvature updates in the walk estimate. The RTE table also reports the initial model from iteration zero and the final effective step factor.

**RTE control and curvature probe.** The four 0.5B controls use the original HiZOO smoothing `1e-8` and vary the diagonal smoothing over `3e-7` and `1e-6`, with and without permutation. The controls and both 0.5B HiZOO baselines save their final optimizer state. The [printed RTE table](reference/6.4-rte-table.csv) retains the three-seed means and standard deviations. The [seed-123 reference](reference/6.4-rte-curvature-seed123.csv) gives the final measurements and Hessian row norm correlations for the six HiZOO arms.

```bash
python experiments/thesis/run.py show s64-rte-05b-hizoo-rescaled-3e-7
```

Run the following inside a compute allocation to reproduce the curvature analysis. Supply each arm’s final `optimizer.pt` to `correlate` as a separate `--diagonal label=path` option. The default probe uses 128 Rademacher vectors and the prepared RTE training split. Its probe seed is independent of the run seed.

```bash
python experiments/thesis/hutchinson_probe.py estimate --model Qwen/Qwen2.5-0.5B-Instruct --out artifacts/rte-curvature
python experiments/thesis/hutchinson_probe.py correlate --hessian artifacts/rte-curvature/diag_hessian.pt --diagonal hizoo=/path/to/optimizer.pt --out artifacts/rte-curvature/correlations.json
```

## §6.5 Benchmarking the Methods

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

**Held-out test evaluation.** The five test settings are SNLI at 0.5B, 1.5B and 3B and TREC at 0.5B and 3B. Each has a pretrained case and cases for MeZO, HiZOO, s-HiZOO, LOZO, ES and SNES. These cases perform zero training updates. They score all 1,000 SNLI or 500 TREC test prompts in the `training_batch` metrics and the original validation prompts separately. The [seed-123 measurements](reference/6.5-heldout-seed123.csv) use accuracy fractions. The [summary](reference/6.5-heldout-summary.csv) gives medians and median absolute deviations in percentage points with the number of observed seeds in each cell.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/SNLI --task SUPER_GLUE/trec
python experiments/thesis/run.py list heldout
python experiments/thesis/run.py show s65-heldout-trec-05b-pretrained
python experiments/thesis/run.py show --save-final s65-trec-05b-lozo-s0.0001-lr1e-06
python experiments/thesis/run.py show --model /path/to/final/checkpoint s65-heldout-trec-05b-lozo
```

Use the same options with `local` or `slurm` to run a recipe. `--save-final` retains the last native ZO model checkpoint. `--model` accepts that checkpoint directory from its original run or a Hugging Face model export. Use the final model of the corresponding training case. The evaluation recipes preserve the archived single-GPU settings, including the lighter state allocation used to score 3B HiZOO and SNES. Batch composition and GPU numerics can affect greedy decoding.

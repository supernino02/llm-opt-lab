# Reproducing the thesis experiments

This branch pairs the release of `llm-opt-lab` with the experiments behind **Objectives and Gradient Estimators** (§6.1), **Population Size and Update Scaling** (§6.2), **Subspace Restrictions** (§6.3), **Adaptive and Anisotropic Perturbations** (§6.4), and **Benchmarking the Methods** (§6.5). The runnable training recipes use seed **123**. The thesis uses seeds 123, 456 and 789 for repeated experiments. Files marked `seed123` contain one seed. Selected tables also include the printed aggregates.

Recipes use the [ZO strategy names](../../README.md#zeroth-order-strategies) from the thesis. Case IDs retain their original spelling so they match the archived curves, Slurm outputs and GPU-hours ledger. For example, `s64-matched-snes-permuted` selects `algorithm.name=p-snes`.

Read the [thesis manuscript](https://github.com/supernino02/llm-opt-lab-thesis) for the experimental motivation and interpretation. The [Zenodo dataset](https://doi.org/10.5281/zenodo.24782247) contains the archived runs and results. The [dataset guide](DATASET.md) explains how to go from a recipe to its recorded runs.

## Experiment index

| Thesis section | Configurations and reproduction | Recorded results |
| --- | --- | --- |
| §6.1 Objectives and Gradient Estimators | [Objective planes, probes, and training](6.1-objectives/) | [Plane and probe measurements](6.1-objectives/reference/), [training measurements](reference/) |
| §6.2 Population Size and Update Scaling | [Fixed and scaled updates](6.2-population/) | [Training measurements](reference/) |
| §6.3 Subspace Restrictions | [Parameter selection, low rank perturbations, and LoRA](6.3-subspaces/) | [Reference tables and measurements](6.3-subspaces/reference/) |
| §6.4 Adaptive and Anisotropic Perturbations | [SNES, HiZOO, and curvature](6.4-adaptation/) | [Reference tables and measurements](6.4-adaptation/reference/) |
| §6.5 Benchmarking the Methods | [Benchmark grid and held-out evaluation](6.5-benchmark/) | [Benchmark and held-out tables](6.5-benchmark/reference/) |
| Additional Experimental Results | [Numerical precision sweep](numerical-precision/) | [Precision table and seed-123 measurements](numerical-precision/reference/) |

The [GPU-hours ledger](GPU_HOURS.md) lists the cost of each recipe and the totals for the documented repetitions. The [analysis scripts](analysis/) generate tables and figures. The [pinned configuration snapshot](https://github.com/supernino02/llm-opt-lab/tree/07327f4df0a00344600149626dce5e8444045997/experiments/thesis) remains the reference for the Zenodo release.

## Start with the measured results

From the repository root, activate the `ES` environment described in the [pipeline README](../../README.md). These commands read the bundled measurements listed above and need no model, GPU, W&B account, or cluster archive:

```bash
conda activate ES
python -m experiments.thesis.analysis.training_results 6.1 --reference
python -m experiments.thesis.analysis.training_results 6.2 --reference
python -m experiments.thesis.analysis.figures 6.1 --reference
python -m experiments.thesis.analysis.figures 6.2 --reference
python -m experiments.thesis.analysis.subspace_results --reference
python -m experiments.thesis.analysis.anisotropic_results --reference
```

The generated tables go to `artifacts/thesis/reference-tables/` and the plots to `artifacts/thesis/reference-figures/`. For example, the recorded full-batch TREC run reaches **82.13%** at step 100 (best **82.32%**); for GSM8K CE at σ = 0.001 and rate 2, the validation score drops from **42.34** to **17.95**. The plots use the observations at their recorded validation steps. Smoothing, hand editing, layout and three-seed averages in the typeset figures are not part of these plots.

## Run a configuration

Prepare the datasets with the pipeline's own recipes. §6.2 alone needs only `SUPER_GLUE/trec`. For §6.3, prepare `multirc` and `countdown` as well as TREC.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/trec --task balanced_copa --task gsm8k
python experiments/thesis/run.py list 6.1
python experiments/thesis/run.py list 6.2
python experiments/thesis/run.py list 6.3
python experiments/thesis/run.py show s62-05b-ce-linear-p8
```

`show` prints a native pipeline YAML. Each section’s catalogs store shared settings as named presets. Each case applies its named presets, then its individual overrides. `job` identifies the archived configuration; it is not needed to launch the run. Paths resolve against this checkout. W&B is disabled.

Run **either** locally on a suitably sized compute node **or** with the repository's Slurm launcher:

```bash
python experiments/thesis/run.py local s62-05b-ce-linear-p8
# Slurm alternative; choose time, memory, partition and account for your cluster.
python experiments/thesis/run.py slurm s62-05b-ce-linear-p8 --time 24:00:00 --mem 64G
```

The scheduler reads the CPU/GPU counts from the case. Its `--no-smoke` option submits without preloading a model on the submit host. Rendered configs are kept under `artifacts/thesis/configs/`, and results under `artifacts/thesis/runs/<case>/`. To keep an independent rerun, set `THESIS_OUTPUT` to another shared directory before launching **and** when reading the outputs.

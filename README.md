# llm-opt-lab

Run controlled post-training experiments on language models. The zeroth-order
pipeline evaluates parameter perturbations with Ray and vLLM. The first-order
pipeline runs SFT and GRPO with Transformers and TRL. Both use the same prepared
record format, task definitions, and evaluation metrics.

Choose `zo` for zeroth-order optimization or `fo` for first-order optimization.
Browse the [full list of ZO strategies](#zeroth-order-strategies) for their configuration names.

## Thesis experiments

Start with the [thesis reproduction guide](experiments/thesis/README.md) for
the seed-123 recipes, held-out evaluations, and reference tables. The
[GPU-hours ledger](experiments/thesis/GPU_HOURS.md) shows the cost of each
configuration and the totals for the documented repetitions.

- [Thesis manuscript and LaTeX source](https://github.com/supernino02/llm-opt-lab-thesis)
- [Archived runs and results on Zenodo](https://doi.org/10.5281/zenodo.24782247) (see the [dataset guide](experiments/thesis/DATASET.md))

## Prepare the data

Run from the repository root on a Linux compute node with NVIDIA GPUs. The
commands assume a conda environment named `ES` with the dependencies in
[requirements.txt](requirements.txt). To create one, run
`conda create -n ES python=3.10`, activate it, and install the dependencies with
`python -m pip install -r requirements.txt`. For an external VERL trainer that
uses the shared reward adapters, install [requirements-verl.txt](requirements-verl.txt)
in a separate environment.

```bash
conda activate ES
python data/prepare_datasets.py --task SUPER_GLUE/SST-2
```

Both pipelines default to the prepared SST-2 splits from MeZO and LM-BFF.
For another dataset, prepare it with its recipe under `data/` and select the
matching overlay from [`configurations/datasets/`](configurations/datasets/).
Set `evaluation.scorers` to the metrics for that task. Each pipeline takes one
prepared file per split through `data.train.file` and `data.validation.file`.
Conciseness and USPTO-50K require existing prepared Parquet files and manifests.
The Conciseness overlay selects two training samples. For ZO, pass
`algorithm.common.batch_size=2 algorithm.common.mini_batch_size=2`.

## Run training

```bash
scripts/launch.sh zo
scripts/launch.sh fo
scripts/launch.sh fo algorithm.name=sft
```

The [local launcher](scripts/launch.sh) starts `src.pipelines.zeroth_order` or
`src.pipelines.first_order`. The defaults run ES (ZO) and GRPO (FO) on one GPU. For
first-order training the launcher uses `torchrun` to set up the process rank
that colocated GRPO requires, even on a single GPU.
Set `runtime.gpus` to select the GPU count
for ZO. For a local first-order run on two GPUs, use
`accelerate launch --multi_gpu --num_processes 2 --module src.pipelines.first_order runtime.gpus=2`. Append
`--smoke-run` to validate and preload a configuration before training.

### Submit to Slurm

From the repository root, use the [Slurm launcher](scripts/slurm/submit.sh):

```bash
scripts/slurm/submit.sh --pipeline zo --env ES --time 01:00:00 -- \
  --config configurations/datasets/sst2.yaml
```

Pass `--pipeline fo` for first-order training. Add `--partition`, `--account`,
`--qos`, or `--gres-type` as required by your cluster. The launcher uses `jq` on
the submit host and `rsync` on the compute node. It derives GPU and CPU requests
from the resolved YAML, stores the configuration and replay command, and copies
results from scratch to `artifacts/slurm/`. Use `--no-smoke` for configuration
resolution without loading model or data assets before submission. Run the default
preflight from an allocation if your cluster restricts work on login nodes.

Override the shared results directory with `LLM_OPT_SLURM_ROOT` and the Hugging
Face cache with `LLM_OPT_HF_CACHE_ROOT`. Scratch uses `LLM_OPT_SCRATCH_ROOT` if
set, then Slurm's scratch directory or the system temporary directory.
Slurm jobs activate the Conda environment selected with `--env`. Choose a name
or path that is available on both the submit host and the compute nodes.

## Configure a run

The [ZO defaults](configurations/default/zo.yaml) and
[first-order defaults](configurations/default/fo.yaml) show the configuration
fields. Apply YAML overlays with repeated `--config` flags. The files merge from
left to right, followed by any dotted `key=value` overrides. A relative path in
a YAML file resolves from that file's directory.

```bash
scripts/launch.sh zo --config configurations/datasets/sst2.yaml \
  algorithm.name=greedy experiment.seed=123
```

See [`configurations/examples/`](configurations/examples/) for algorithm and
model overlays and [`configurations/schemas/`](configurations/schemas/) for JSON
schemas. Task definitions live in [`src/tasks/`](src/tasks/) and ZO strategies in
[`src/pipelines/zeroth_order/strategies/`](src/pipelines/zeroth_order/strategies/).

The [rescaled HiZOO example](configurations/examples/hizoo_rescaled.yaml) uses a
separate smoothing rate for the spread of the diagonal while matching the
reference HiZOO mean perturbation variance within each execution block. Select
`algorithm.name=hizoo_rescaled_permuted` with the same overlay to shuffle the
updated diagonal within each block.

### Zeroth-order strategies

Set `algorithm.name` to a selector below. Put its settings under the same key in
`algorithm.configs`. For example, `scripts/launch.sh zo --config configurations/examples/s-hizoo.yaml`
selects s-HiZOO with a mirrored pair and an evaluation at the current model.

| Method | `algorithm.name` | Update or control |
| --- | --- | --- |
| MeZO | `mezo` | Estimate a directional derivative from a mirrored pair. |
| MeZO with random support | `mezo_random_support` | Apply MeZO to a sampled subset of coordinates. |
| MeZO with schedule replay | `mezo_replay` | Replay both the effective learning rate and the noise variance from a recorded run. |
| MeZO with learning rate replay | `mezo_replay_lr` | Replay only the effective learning rate. |
| MeZO with noise replay | `mezo_replay_noise` | Replay only the noise variance. |
| AdaMeZO | `adamezo` | Reconstruct truncated Adam moments after an SGD warmup. |
| ZO-SGD | `zo_sgd` | Apply the projected finite-difference gradient. |
| ZO-SGD with momentum | `zo_sgd_mmt` | Accumulate projected gradients with momentum. |
| ZO-SGD with sign updates | `zo_sgd_sign` | Use the sign of the directional derivative. |
| HiZOO | `hizoo` | Adapt a diagonal curvature estimate from a mirrored pair and the current model. |
| s-HiZOO | `s-hizoo` | Use one curvature estimate shared by all coordinates. |
| p-HiZOO | `p-hizoo` | Permute the updated diagonal across coordinates within each execution block. |
| Centered HiZOO | `hizoo_centered` | Use the centered curvature estimator. |
| Traced HiZOO | `hizoo_traced` | Record aggregate learning rates and noise variances for schedule replay. |
| Rescaled HiZOO | `hizoo_rescaled` | Vary the diagonal spread while matching the reference mean noise variance per block. |
| Rescaled p-HiZOO | `hizoo_rescaled_permuted` | Also permute the rescaled diagonal within each block. |
| LOZO | `lozo` | Use low-rank perturbations and periodically refresh the right factor. |
| n-LOZO | `n-lozo` | Normalize perturbation variance and mean update scale at initialization and each factor refresh. |
| EGGROLL | `eggroll` | Weight low-rank Gaussian perturbations by raw fitness. |
| ES with a direct learning rate | `es_yulu` | Weight noise by reward z-scores and apply the configured learning rate directly. |
| ES with a scale-dependent step | `es_isotropic` | Multiply the mean update by the perturbation scale. |
| ES with random support | `es_yulu_random_support` | Apply the direct-rate ES update to a sampled subset of coordinates. |
| SNES | `snes` | Use rank weights for the mean and multiplicative updates to coordinate scales. |
| z-SNES | `z-snes` | Replace rank weights with population z-scores. |
| p-SNES | `p-snes` | Permute rank weights for the scale update and keep the original weights for the mean. |
| Permuted z-SNES | `snes_permuted_zscore` | Permute z-score weights for the scale update. |
| SNES-linear | `snes-linear` | Use rank weights with a linearized scale update. |
| z-SNES-linear | `z-snes-linear` | Use reward z-scores with a linearized scale update. |
| LOREN | `loren` | Model curvature per layer and update the parameters after each candidate. |
| Decoupled LOREN | `loren_decoupled` | Use separate primed rates for the model and covariance updates. |
| HELENE | `helene` | Combine annealed momentum with curvature estimates and layerwise floors. |
| Greedy search | `greedy` | Adopt the best candidate when its reward exceeds the best recorded reward. |

For SNES, `z-` selects reward z-scores and `-linear` selects the scale update.
Given a scale adjustment $g$ for one coordinate, `snes` and `z-snes` multiply
its scale by $\exp(g)$, while `snes-linear` and `z-snes-linear` multiply it by
$1+g$ before applying the scale floor.

Earlier YAML overlays and saved runs can still use `hizoo_scalar`, `hizoo_permuted`,
`lozo_matched`, `snes_zscore`, `snes_permuted`, `snes_linear`, and
`snes_linear_zscore`. New run configurations record the selectors in the table.

## Read the results

Each run saves its resolved `config.yaml`, `manifest.json`, and per-iteration
metrics under `artifacts/runs/<experiment>/<run-id>/` by default with the local
launcher. Slurm runs save them in `artifacts/slurm/<job-name>_<job-id>/run/`.
Checkpoints are saved according to the run configuration. Use
`python scripts/models/export_zo_checkpoint.py --help` to see the options for
exporting a supported ZO checkpoint to Hugging Face format. Archived version-4
checkpoint fields and saved `family: es` configs remain readable.

## Analysis tools

- Use [the landscape evaluator](subplan_landscape/) to score a grid of parameter
  perturbations. Run `python subplan_landscape/run --help` locally, or use
  `subplan_landscape/scripts/submit.sh` on Slurm. To inspect a completed run, use
  `python subplan_landscape/scripts/landscape_runs.py show RUN_DIR`. To plot it,
  use `python subplan_landscape/scripts/plot_landscape.py RUN_DIR`.
- Use [trajectory analysis](trajectory_density/) to evaluate sampled
  neighborhoods along a recorded ZO run. Run `python -m trajectory_density.run
  --help` locally, or use `trajectory_density/scripts/submit.sh` on Slurm.
- Use the optional [configuration browser](scripts/configuration_dashboard.py)
  with `marimo run scripts/configuration_dashboard.py` to inspect and edit YAML. Install
  `marimo` separately to use the browser. With `plotly` installed,
  `marimo run subplan_landscape/scripts/landscape_dashboard.py` opens the landscape viewer.

## Third-party code

See [Third-party notices](THIRD_PARTY_NOTICES.md) for the upstream license of the
vendored MeZO data preparation script.

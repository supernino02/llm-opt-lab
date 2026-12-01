# GPU-hours for the thesis experiments

This ledger covers all 916 recipes in the thesis launcher, plus the standalone COPA and curvature probes. **GPU-hours = allocated GPUs × elapsed job hours.** On four GPUs, a 30-minute job costs 2 GPU-hours. The sums are for estimating compute on hardware comparable to the original runs. They include initialization and monitored evaluation when full job timing is available and exclude time waiting in the queue.

## Totals by section

| Experiment | First runs | First run GPU-hours | Extra runs | Extra GPU-hours | Total GPU-hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Numerical precision | 15 | 16.5 | 20 | 23.8 | 40.3 |
| §6.1 Objectives and gradient estimators | 77 | 415.2 | 9 | 17.8 | 433.0 |
| §6.2 Population size and update scaling | 52 | 153.6 | 28 | 61.2 | 214.9 |
| §6.3 Search space restrictions | 103 | 554.0 | 140 | 389.4 | 943.4 |
| §6.4 Adaptive and anisotropic perturbations | 205 | 704.4 | 56 | 291.7 | 996.1 |
| §6.5 Benchmarking the methods | 432 | 1,180.6 | 192 | 545.2 | 1,725.8 |
| Held-out test evaluation | 35 | 0.9 | 56 | 1.4 | 2.3 |
| **All sections, run independently** | 919 | 3,025.3 | 501 | 1,330.6 | 4,355.8 |

**First runs** budget one execution of each recipe or standalone command. A training recipe uses seed `123`. **Extra runs** use the documented repetition pattern. Some grids and probes use one seed, and the benchmark and Countdown sweeps repeat only the selected configurations. The main HiZOO comparisons and the precision MeZO and ES (VR) cells use three runs. The precision ES (CE) extension uses one. Held-out scoring repeats only for the final models included in the observed test table. The CPU correlation step contributes zero GPU-hours.

Use the first-run column for the repository's seed-123 replay. Use the total column when reproducing the reported seed spread. The grand total budgets sections independently, so a baseline reused across sections can be run once. It includes the three proposed GSM8K minibatch recipes, the configured TREC 3B population-4 replay, and full-budget projections for interrupted recipes. It excludes failed attempts discarded from the experiment and the separate replay of historical checkpoints. For any further seed, budget roughly the first-run cost again. Save the final checkpoints during fresh training to use them for the held-out and curvature stages.

The thesis benchmark cost table reports **1,088.5 GPU-hours** for optimization across its grid and repeats. That table excludes monitoring time. The figures here use completed Slurm job accounting where available, archived elapsed times as a fallback, and similar allocations or the thesis training costs for missing timings. Non-selected trials can vary with the generations and validation cadence. A projected value budgets all configured steps. The number of GPUs reflects the recipe, while a measured timing uses the allocation recorded for its source job.

## Totals by experiment

| Experiment | First runs | First run GPU-hours | Extra runs | Extra GPU-hours | Total GPU-hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Precision · ES (CE) | 5 | 5.2 | 0 | 0.0 | 5.2 |
| Precision · ES (VR) | 5 | 6.4 | 10 | 13.7 | 20.1 |
| Precision · MeZO (CE) | 5 | 4.9 | 10 | 10.1 | 14.9 |
| §6.1 GSM8K cross-entropy sweep | 6 | 61.3 | 0 | 0.0 | 61.3 |
| §6.1 GSM8K earlier strict-answer sweep | 25 | 106.2 | 0 | 0.0 | 106.2 |
| §6.1 GSM8K minibatches | 4 | 148.3 | 0 | 0.0 | 148.3 |
| §6.1 Objective planes | 20 | 61.0 | 0 | 0.0 | 61.0 |
| §6.1 Random direction probes | 16 | 24.6 | 0 | 0.0 | 24.6 |
| §6.1 TREC MeZO controls | 2 | 8.2 | 4 | 10.0 | 18.2 |
| §6.1 TREC minibatches | 3 | 5.3 | 5 | 7.8 | 13.1 |
| §6.1 COPA independent directions | 1 | 0.4 | 0 | 0.0 | 0.4 |
| §6.2 Qwen2.5 0.5B accuracy | 19 | 35.8 | 8 | 7.8 | 43.6 |
| §6.2 Qwen2.5 0.5B cross-entropy | 19 | 45.0 | 8 | 11.5 | 56.5 |
| §6.2 Qwen2.5 3B accuracy | 7 | 29.9 | 4 | 9.1 | 39.0 |
| §6.2 Qwen2.5 3B cross-entropy | 7 | 43.0 | 8 | 32.9 | 75.9 |
| §6.3 Countdown full and LoRA | 15 | 390.7 | 8 | 165.7 | 556.3 |
| §6.3 Low-rank perturbations | 9 | 28.8 | 18 | 57.1 | 85.9 |
| §6.3 Selection by depth | 27 | 46.9 | 54 | 73.3 | 120.2 |
| §6.3 Random subsets | 12 | 24.9 | 8 | 10.3 | 35.2 |
| §6.3 Selection by tensor type | 39 | 59.0 | 52 | 83.0 | 142.1 |
| §6.3 TREC LoRA cost arm | 1 | 3.7 | 0 | 0.0 | 3.7 |
| §6.4 RTE HiZOO and MeZO | 10 | 60.4 | 20 | 119.8 | 180.3 |
| §6.4 SST-5 HiZOO and MeZO | 14 | 62.6 | 28 | 125.1 | 187.7 |
| §6.4 SNES matched controls | 6 | 36.2 | 8 | 46.7 | 83.0 |
| §6.4 SNES 128-step sweep | 123 | 443.4 | 0 | 0.0 | 443.4 |
| §6.4 Z-score SNES sweep | 50 | 100.5 | 0 | 0.0 | 100.5 |
| §6.4 Hessian curvature probe | 2 | 1.2 | 0 | 0.0 | 1.2 |
| §6.5 SNLI 0.5B | 36 | 116.5 | 16 | 54.7 | 171.1 |
| §6.5 SNLI 1.5B | 36 | 102.5 | 16 | 45.6 | 148.1 |
| §6.5 SNLI 3B | 36 | 103.4 | 16 | 47.3 | 150.7 |
| §6.5 SST-5 0.5B | 36 | 84.6 | 16 | 39.9 | 124.5 |
| §6.5 SST-5 1.5B | 36 | 133.3 | 16 | 60.2 | 193.6 |
| §6.5 SST-5 3B | 36 | 123.7 | 16 | 59.3 | 182.9 |
| §6.5 TREC 0.5B | 36 | 99.4 | 16 | 47.9 | 147.3 |
| §6.5 TREC 1.5B | 36 | 68.6 | 16 | 31.3 | 99.9 |
| §6.5 TREC 3B | 36 | 84.0 | 16 | 38.7 | 122.7 |
| §6.5 COPA 0.5B | 36 | 92.9 | 16 | 43.9 | 136.9 |
| §6.5 COPA 1.5B | 36 | 74.0 | 16 | 33.8 | 107.8 |
| §6.5 COPA 3B | 36 | 97.7 | 16 | 42.7 | 140.4 |
| Held-out · SNLI 0.5B | 7 | 0.2 | 12 | 0.3 | 0.4 |
| Held-out · SNLI 1.5B | 7 | 0.2 | 8 | 0.2 | 0.4 |
| Held-out · SNLI 3B | 7 | 0.2 | 12 | 0.4 | 0.6 |
| Held-out · TREC 0.5B | 7 | 0.1 | 12 | 0.3 | 0.4 |
| Held-out · TREC 3B | 7 | 0.2 | 12 | 0.3 | 0.5 |

## Individual configurations

Expand an experiment to see one line per recipe. The benchmark lists separately any two remaining seeds whose selected setting is chosen after the grid. Figures and table scripts that consume existing results have no separate GPU allocation.

<details>
<summary>Precision · ES (CE) · 5.2 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `precision-es-ce-bf16-bf16-walk` | 1 | 0.65 | 1 | 0.00 | 0.65 | Slurm job 496236 |
| `precision-es-ce-bf16-bf16-anchor` | 1 | 0.82 | 1 | 0.00 | 0.82 | Slurm job 496239 |
| `precision-es-ce-fp16-fp32-walk` | 1 | 1.20 | 1 | 0.00 | 1.20 | Slurm job 496250 |
| `precision-es-ce-fp16-fp32-anchor` | 1 | 1.15 | 1 | 0.00 | 1.15 | Slurm job 496261 |
| `precision-es-ce-fp32-fp32-anchor` | 1 | 1.35 | 1 | 0.00 | 1.35 | Slurm job 496291 |

</details>

<details>
<summary>Precision · ES (VR) · 20.1 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `precision-es-vr-bf16-bf16-walk` | 1 | 0.91 | 3 | 1.84 | 2.75 | Slurm job 479996 · 2/2 additional runs timed |
| `precision-es-vr-bf16-bf16-anchor` | 1 | 0.92 | 3 | 1.84 | 2.76 | Slurm job 479998 · 2/2 additional runs timed |
| `precision-es-vr-fp16-fp32-walk` | 1 | 1.52 | 3 | 3.19 | 4.71 | Slurm job 480004 · 2/2 additional runs timed |
| `precision-es-vr-fp16-fp32-anchor` | 1 | 1.55 | 3 | 3.37 | 4.92 | Slurm job 480008 · 2/2 additional runs timed |
| `precision-es-vr-fp32-fp32-anchor` | 1 | 1.54 | 3 | 3.46 | 5.00 | Slurm job 479978 · 2/2 additional runs timed |

</details>

<details>
<summary>Precision · MeZO (CE) · 14.9 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `precision-mezo-ce-bf16-bf16-walk` | 1 | 0.79 | 3 | 1.60 | 2.39 | Slurm job 480000 · 2/2 additional runs timed |
| `precision-mezo-ce-bf16-bf16-anchor` | 1 | 0.80 | 3 | 1.69 | 2.49 | Slurm job 480005 · 2/2 additional runs timed |
| `precision-mezo-ce-fp16-fp32-walk` | 1 | 1.06 | 3 | 2.31 | 3.37 | Slurm job 480009 · 2/2 additional runs timed |
| `precision-mezo-ce-fp16-fp32-anchor` | 1 | 1.04 | 3 | 2.16 | 3.20 | Slurm job 480010 · 2/2 additional runs timed |
| `precision-mezo-ce-fp32-fp32-anchor` | 1 | 1.17 | 3 | 2.32 | 3.49 | Slurm job 479980 · 2/2 additional runs timed |

</details>

<details>
<summary>§6.1 GSM8K cross-entropy sweep · 61.3 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s61-gsm8k-ce-s0.0001-lr1` | 4 | 10.16 | 1 | 0.00 | 10.16 | Slurm job 475421 |
| `s61-gsm8k-ce-s0.0001-lr2` | 4 | 10.22 | 1 | 0.00 | 10.22 | Slurm job 475423 |
| `s61-gsm8k-ce-s0.0005-lr1` | 4 | 10.18 | 1 | 0.00 | 10.18 | Slurm job 475417 |
| `s61-gsm8k-ce-s0.0005-lr2` | 4 | 10.22 | 1 | 0.00 | 10.22 | Slurm job 475419 |
| `s61-gsm8k-ce-s0.001-lr1` | 4 | 10.20 | 1 | 0.00 | 10.20 | Slurm job 475415 |
| `s61-gsm8k-ce-s0.001-lr2` | 4 | 10.34 | 1 | 0.00 | 10.34 | Slurm job 475416 |

</details>

<details>
<summary>§6.1 GSM8K earlier strict-answer sweep · 106.2 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s61-gsm8k-legacy-s0.0005-lr0.0001` | 4 | 3.23 | 1 | 0.00 | 3.23 | Slurm job 420922 |
| `s61-gsm8k-legacy-s0.0005-lr0.00025` | 4 | 3.27 | 1 | 0.00 | 3.27 | Slurm job 420927 |
| `s61-gsm8k-legacy-s0.0005-lr0.0005` | 4 | 4.80 | 1 | 0.00 | 4.80 | Slurm job 420932 |
| `s61-gsm8k-legacy-s0.0005-lr0.00075` | 4 | 4.85 | 1 | 0.00 | 4.85 | Slurm job 421059 |
| `s61-gsm8k-legacy-s0.0005-lr0.001` | 4 | 2.83 | 1 | 0.00 | 2.83 | Slurm job 421195 |
| `s61-gsm8k-legacy-s0.00075-lr0.0001` | 4 | 4.83 | 1 | 0.00 | 4.83 | Slurm job 420923 |
| `s61-gsm8k-legacy-s0.00075-lr0.00025` | 4 | 4.79 | 1 | 0.00 | 4.79 | Slurm job 420928 |
| `s61-gsm8k-legacy-s0.00075-lr0.0005` | 4 | 4.77 | 1 | 0.00 | 4.77 | Slurm job 420966 |
| `s61-gsm8k-legacy-s0.00075-lr0.00075` | 4 | 3.26 | 1 | 0.00 | 3.26 | Slurm job 421131 |
| `s61-gsm8k-legacy-s0.00075-lr0.001` | 4 | 4.83 | 1 | 0.00 | 4.83 | Slurm job 421196 |
| `s61-gsm8k-legacy-s0.001-lr0.0001` | 4 | 4.86 | 1 | 0.00 | 4.86 | Slurm job 420924 |
| `s61-gsm8k-legacy-s0.001-lr0.00025` | 4 | 2.85 | 1 | 0.00 | 2.85 | Slurm job 420929 |
| `s61-gsm8k-legacy-s0.001-lr0.0005` | 4 | 4.79 | 1 | 0.00 | 4.79 | Slurm job 421027 |
| `s61-gsm8k-legacy-s0.001-lr0.00075` | 4 | 4.89 | 1 | 0.00 | 4.89 | Slurm job 421132 |
| `s61-gsm8k-legacy-s0.001-lr0.001` | 4 | 2.86 | 1 | 0.00 | 2.86 | Slurm job 421227 |
| `s61-gsm8k-legacy-s0.0025-lr0.0001` | 4 | 2.84 | 1 | 0.00 | 2.84 | Slurm job 420925 |
| `s61-gsm8k-legacy-s0.0025-lr0.00025` | 4 | 4.80 | 1 | 0.00 | 4.80 | Slurm job 420930 |
| `s61-gsm8k-legacy-s0.0025-lr0.0005` | 4 | 4.86 | 1 | 0.00 | 4.86 | Slurm job 421028 |
| `s61-gsm8k-legacy-s0.0025-lr0.00075` | 4 | 4.83 | 1 | 0.00 | 4.83 | Slurm job 421162 |
| `s61-gsm8k-legacy-s0.0025-lr0.001` | 4 | 4.86 | 1 | 0.00 | 4.86 | Slurm job 421293 |
| `s61-gsm8k-legacy-s0.005-lr0.0001` | 4 | 4.84 | 1 | 0.00 | 4.84 | Slurm job 420926 |
| `s61-gsm8k-legacy-s0.005-lr0.00025` | 4 | 4.87 | 1 | 0.00 | 4.87 | Slurm job 420931 |
| `s61-gsm8k-legacy-s0.005-lr0.0005` | 4 | 4.86 | 1 | 0.00 | 4.86 | Slurm job 421058 |
| `s61-gsm8k-legacy-s0.005-lr0.00075` | 4 | 4.83 | 1 | 0.00 | 4.83 | Slurm job 421163 |
| `s61-gsm8k-legacy-s0.005-lr0.001` | 4 | 2.87 | 1 | 0.00 | 2.87 | Slurm job 421353 |

</details>

<details>
<summary>§6.1 GSM8K minibatches · 148.3 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s61-gsm8k-all200` | 4 | 30.64 | 1 | 0.00 | 30.64 | Slurm job 475418 |
| `s61-gsm8k-all256` | 4 | 39.21 | 1 | 0.00 | 39.21 | Estimated from measured 200-prompt arm and prompt budget · Proposed replay arm |
| `s61-gsm8k-fixed64` | 4 | 39.21 | 1 | 0.00 | 39.21 | Estimated from measured 200-prompt arm and prompt budget · Proposed replay arm |
| `s61-gsm8k-resampled64` | 4 | 39.21 | 1 | 0.00 | 39.21 | Estimated from measured 200-prompt arm and prompt budget · Proposed replay arm |

</details>

<details>
<summary>§6.1 Objective planes · 61.0 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s61-plane-copa-acc-b0` | 1 | 0.86 | 1 | 0.00 | 0.86 | Slurm job 499957 |
| `s61-plane-copa-acc-b1` | 1 | 0.85 | 1 | 0.00 | 0.85 | Slurm job 499967 |
| `s61-plane-copa-acc-b2` | 1 | 0.87 | 1 | 0.00 | 0.87 | Slurm job 499983 |
| `s61-plane-copa-acc-b3` | 1 | 0.87 | 1 | 0.00 | 0.87 | Slurm job 499994 |
| `s61-plane-copa-acc-b4` | 1 | 0.84 | 1 | 0.00 | 0.84 | Slurm job 500003 |
| `s61-plane-copa-acc-b5` | 1 | 0.87 | 1 | 0.00 | 0.87 | Slurm job 500012 |
| `s61-plane-copa-acc-b6` | 1 | 0.87 | 1 | 0.00 | 0.87 | Slurm job 500024 |
| `s61-plane-copa-acc-b7` | 1 | 0.84 | 1 | 0.00 | 0.84 | Slurm job 500031 |
| `s61-plane-copa-ce-b0` | 1 | 1.34 | 1 | 0.00 | 1.34 | Slurm job 499884 |
| `s61-plane-copa-ce-b1` | 1 | 1.30 | 1 | 0.00 | 1.30 | Slurm job 499893 |
| `s61-plane-copa-ce-b2` | 1 | 1.32 | 1 | 0.00 | 1.32 | Slurm job 499902 |
| `s61-plane-copa-ce-b3` | 1 | 1.33 | 1 | 0.00 | 1.33 | Slurm job 499911 |
| `s61-plane-copa-ce-b4` | 1 | 1.37 | 1 | 0.00 | 1.37 | Slurm job 499921 |
| `s61-plane-copa-ce-b5` | 1 | 1.41 | 1 | 0.00 | 1.41 | Slurm job 499928 |
| `s61-plane-copa-ce-b6` | 1 | 1.31 | 1 | 0.00 | 1.31 | Slurm job 499940 |
| `s61-plane-copa-ce-b7` | 1 | 1.32 | 1 | 0.00 | 1.32 | Slurm job 499948 |
| `s61-plane-gsm8k-acc` | 4 | 13.12 | 1 | 0.00 | 13.12 | Slurm job 493720 |
| `s61-plane-gsm8k-ce` | 4 | 1.12 | 1 | 0.00 | 1.12 | Slurm job 493690 |
| `s61-plane-trec-acc` | 4 | 8.73 | 1 | 0.00 | 8.73 | Slurm job 493681 |
| `s61-plane-trec-ce` | 4 | 20.47 | 1 | 0.00 | 20.47 | Slurm job 493678 |

</details>

<details>
<summary>§6.1 Random direction probes · 24.6 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s61-probe-gsm8k-acc-1-50` | 1 | 3.10 | 1 | 0.00 | 3.10 | Slurm job 493846 |
| `s61-probe-gsm8k-acc-101-150` | 1 | 3.08 | 1 | 0.00 | 3.08 | Slurm job 493848 |
| `s61-probe-gsm8k-acc-151-200` | 1 | 3.01 | 1 | 0.00 | 3.01 | Slurm job 493849 |
| `s61-probe-gsm8k-acc-51-100` | 1 | 3.17 | 1 | 0.00 | 3.17 | Slurm job 493847 |
| `s61-probe-gsm8k-ce-1-125` | 1 | 1.02 | 1 | 0.00 | 1.02 | Slurm job 493842 |
| `s61-probe-gsm8k-ce-126-250` | 1 | 1.06 | 1 | 0.00 | 1.06 | Slurm job 493843 |
| `s61-probe-gsm8k-ce-251-375` | 1 | 1.06 | 1 | 0.00 | 1.06 | Slurm job 493844 |
| `s61-probe-gsm8k-ce-376-500` | 1 | 1.05 | 1 | 0.00 | 1.05 | Slurm job 493845 |
| `s61-probe-trec-acc-1-125` | 1 | 0.56 | 1 | 0.00 | 0.56 | Slurm job 493838 |
| `s61-probe-trec-acc-126-250` | 1 | 0.55 | 1 | 0.00 | 0.55 | Slurm job 493839 |
| `s61-probe-trec-acc-251-375` | 1 | 0.55 | 1 | 0.00 | 0.55 | Slurm job 493840 |
| `s61-probe-trec-acc-376-500` | 1 | 0.55 | 1 | 0.00 | 0.55 | Slurm job 493841 |
| `s61-probe-trec-ce-1-125` | 1 | 1.46 | 1 | 0.00 | 1.46 | Slurm job 493834 |
| `s61-probe-trec-ce-126-250` | 1 | 1.44 | 1 | 0.00 | 1.44 | Slurm job 493835 |
| `s61-probe-trec-ce-251-375` | 1 | 1.44 | 1 | 0.00 | 1.44 | Slurm job 493836 |
| `s61-probe-trec-ce-376-500` | 1 | 1.46 | 1 | 0.00 | 1.46 | Slurm job 493837 |

</details>

<details>
<summary>§6.1 TREC MeZO controls · 18.2 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s61-trec-mezo-acc` | 2 | 3.90 | 3 | 4.58 | 8.48 | Slurm job 495861 · 2/2 additional runs timed |
| `s61-trec-mezo-ce` | 2 | 4.26 | 3 | 5.43 | 9.69 | Slurm job 495864 · 2/2 additional runs timed |

</details>

<details>
<summary>§6.1 TREC minibatches · 13.1 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s61-trec-all256` | 1 | 0.85 | 3 | 1.66 | 2.51 | Slurm job 494565 · 2/2 additional runs timed |
| `s61-trec-fixed64` | 4 | 2.63 | 2 | 2.61 | 5.24 | Slurm job 497461 · 1/1 additional runs timed |
| `s61-trec-resampled64` | 2 | 1.79 | 3 | 3.54 | 5.33 | Slurm job 494568 · 2/2 additional runs timed |

</details>

<details>
<summary>§6.1 COPA independent directions · 0.4 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `copa_proxy.py` | 1 | 0.43 | 1 | 0.00 | 0.43 | Rough estimate from COPA plane per-point costs × 32 endpoints, with a 2× allowance for the HF scorer |

</details>

<details>
<summary>§6.2 Qwen2.5 0.5B accuracy · 43.6 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s62-05b-acc-fixed-p128` | 4 | 1.04 | 3 | 2.05 | 3.10 | Slurm job 494183 · 2/2 additional runs timed |
| `s62-05b-acc-fixed-p16` | 1 | 0.91 | 3 | 1.82 | 2.73 | Slurm job 479414 · 2/2 additional runs timed |
| `s62-05b-acc-fixed-p2` | 1 | 2.30 | 1 | 0.00 | 2.30 | Projected from job 479419 (659/1600 steps) |
| `s62-05b-acc-fixed-p32` | 1 | 0.71 | 3 | 1.70 | 2.41 | Slurm job 479413 · 2/2 additional runs timed |
| `s62-05b-acc-fixed-p4` | 1 | 1.65 | 1 | 0.00 | 1.65 | Projected from job 479416 (479/800 steps) |
| `s62-05b-acc-fixed-p64` | 4 | 1.17 | 3 | 2.25 | 3.42 | Slurm job 494179 · 2/2 additional runs timed |
| `s62-05b-acc-fixed-p8` | 1 | 1.13 | 1 | 0.00 | 1.13 | Projected from job 479415 (353/400 steps) |
| `s62-05b-acc-linear-p128` | 4 | 1.05 | 1 | 0.00 | 1.05 | Slurm job 495787 |
| `s62-05b-acc-linear-p16` | 4 | 1.63 | 1 | 0.00 | 1.63 | Slurm job 495979 |
| `s62-05b-acc-linear-p2` | 2 | 3.66 | 1 | 0.00 | 3.66 | Slurm job 495783 |
| `s62-05b-acc-linear-p4` | 4 | 3.39 | 1 | 0.00 | 3.39 | Slurm job 495977 |
| `s62-05b-acc-linear-p64` | 4 | 1.21 | 1 | 0.00 | 1.21 | Slurm job 495981 |
| `s62-05b-acc-linear-p8` | 4 | 2.20 | 1 | 0.00 | 2.20 | Slurm job 495785 |
| `s62-05b-acc-sqrt-p128` | 4 | 1.07 | 1 | 0.00 | 1.07 | Slurm job 495786 |
| `s62-05b-acc-sqrt-p16` | 4 | 1.71 | 1 | 0.00 | 1.71 | Slurm job 495978 |
| `s62-05b-acc-sqrt-p2` | 2 | 3.92 | 1 | 0.00 | 3.92 | Slurm job 495782 |
| `s62-05b-acc-sqrt-p4` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 495976 |
| `s62-05b-acc-sqrt-p64` | 4 | 1.18 | 1 | 0.00 | 1.18 | Slurm job 495980 |
| `s62-05b-acc-sqrt-p8` | 4 | 2.18 | 1 | 0.00 | 2.18 | Slurm job 495784 |

</details>

<details>
<summary>§6.2 Qwen2.5 0.5B cross-entropy · 56.5 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s62-05b-ce-fixed-p128` | 4 | 1.45 | 3 | 2.86 | 4.31 | Slurm job 494190 · 2/2 additional runs timed |
| `s62-05b-ce-fixed-p16` | 4 | 2.05 | 3 | 2.83 | 4.88 | Slurm job 494524 · 2/2 additional runs timed |
| `s62-05b-ce-fixed-p2` | 1 | 2.61 | 1 | 0.00 | 2.61 | Projected from job 479467 (588/1600 steps) |
| `s62-05b-ce-fixed-p32` | 4 | 1.81 | 3 | 2.64 | 4.46 | Slurm job 494525 · 2/2 additional runs timed |
| `s62-05b-ce-fixed-p4` | 1 | 1.90 | 1 | 0.00 | 1.90 | Projected from job 479466 (400/800 steps) |
| `s62-05b-ce-fixed-p64` | 4 | 1.58 | 3 | 3.12 | 4.70 | Slurm job 494189 · 2/2 additional runs timed |
| `s62-05b-ce-fixed-p8` | 1 | 1.64 | 1 | 0.00 | 1.64 | Projected from job 479465 (234/400 steps) |
| `s62-05b-ce-linear-p128` | 4 | 1.46 | 1 | 0.00 | 1.46 | Slurm job 495793 |
| `s62-05b-ce-linear-p16` | 4 | 2.11 | 1 | 0.00 | 2.11 | Slurm job 495985 |
| `s62-05b-ce-linear-p2` | 2 | 4.22 | 1 | 0.00 | 4.22 | Slurm job 495789 |
| `s62-05b-ce-linear-p4` | 4 | 3.97 | 1 | 0.00 | 3.97 | Slurm job 495983 |
| `s62-05b-ce-linear-p64` | 4 | 1.57 | 1 | 0.00 | 1.57 | Slurm job 495987 |
| `s62-05b-ce-linear-p8` | 4 | 2.66 | 1 | 0.00 | 2.66 | Slurm job 495791 |
| `s62-05b-ce-sqrt-p128` | 4 | 1.44 | 1 | 0.00 | 1.44 | Slurm job 495792 |
| `s62-05b-ce-sqrt-p16` | 4 | 2.09 | 1 | 0.00 | 2.09 | Slurm job 495984 |
| `s62-05b-ce-sqrt-p2` | 2 | 4.24 | 1 | 0.00 | 4.24 | Slurm job 495788 |
| `s62-05b-ce-sqrt-p4` | 4 | 3.99 | 1 | 0.00 | 3.99 | Slurm job 495982 |
| `s62-05b-ce-sqrt-p64` | 4 | 1.55 | 1 | 0.00 | 1.55 | Slurm job 495986 |
| `s62-05b-ce-sqrt-p8` | 4 | 2.65 | 1 | 0.00 | 2.65 | Slurm job 495790 |

</details>

<details>
<summary>§6.2 Qwen2.5 3B accuracy · 39.0 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s62-3b-acc-fixed-p128` | 4 | 2.15 | 3 | 4.30 | 6.45 | Slurm job 494086 · 2/2 additional runs timed |
| `s62-3b-acc-fixed-p16` | 4 | 3.23 | 1 | 0.00 | 3.23 | Slurm job 479697 |
| `s62-3b-acc-fixed-p2` | 4 | 10.60 | 1 | 0.00 | 10.60 | Projected from job 479700 (462/1600 steps) |
| `s62-3b-acc-fixed-p32` | 4 | 2.85 | 1 | 0.00 | 2.85 | Slurm job 479696 |
| `s62-3b-acc-fixed-p4` | 4 | 4.35 | 1 | 0.00 | 4.35 | Estimated from `s62-3b-acc-fixed-p8` · Configured replay arm |
| `s62-3b-acc-fixed-p64` | 4 | 2.38 | 3 | 4.76 | 7.15 | Slurm job 494017 · 2/2 additional runs timed |
| `s62-3b-acc-fixed-p8` | 4 | 4.35 | 1 | 0.00 | 4.35 | Slurm job 479698 |

</details>

<details>
<summary>§6.2 Qwen2.5 3B cross-entropy · 75.9 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s62-3b-ce-fixed-p128` | 4 | 3.58 | 3 | 7.19 | 10.76 | Slurm job 494016 · 2/2 additional runs timed |
| `s62-3b-ce-fixed-p16` | 4 | 4.72 | 3 | 9.46 | 14.18 | Slurm job 479543 · 2/2 additional runs timed |
| `s62-3b-ce-fixed-p2` | 4 | 13.43 | 1 | 0.00 | 13.43 | Projected from job 479544 (930/1600 steps) |
| `s62-3b-ce-fixed-p32` | 4 | 4.29 | 3 | 8.61 | 12.90 | Slurm job 479545 · 2/2 additional runs timed |
| `s62-3b-ce-fixed-p4` | 4 | 7.43 | 1 | 0.00 | 7.43 | Slurm job 479547 |
| `s62-3b-ce-fixed-p64` | 4 | 3.83 | 3 | 7.65 | 11.48 | Slurm job 494015 · 2/2 additional runs timed |
| `s62-3b-ce-fixed-p8` | 4 | 5.70 | 1 | 0.00 | 5.70 | Slurm job 479561 |

</details>

<details>
<summary>§6.3 Countdown full and LoRA · 556.3 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s63-countdown-es-lora-s0.001-lr0.001` | 4 | 47.01 | 1 | 0.00 | 47.01 | Slurm job 493441 |
| `s63-countdown-es-lora-s0.0025-lr0.00075` | 4 | 46.79 | 1 | 0.00 | 46.79 | Slurm job 493442 |
| `s63-countdown-es-lora-s0.005-lr0.00075` | 4 | 47.75 | 1 | 0.00 | 47.75 | Slurm job 493443 |
| `s63-countdown-es-lora-s0.01-lr0.005` | 4 | 47.40 | 1 | 0.00 | 47.40 | Projected from job 494240 (61/100 steps) |
| `s63-countdown-es-lora-s0.015-lr0.0075` | 4 | 46.87 | 1 | 0.00 | 46.87 | Slurm job 494242 |
| `s63-countdown-es-lora-s0.02-lr0.01` | 4 | 46.83 | 3 | 93.65 | 140.48 | Slurm job 494243 · 2/2 additional runs timed |
| `s63-countdown-es-s0.001-lr0.0005` | 4 | 21.39 | 1 | 0.00 | 21.39 | Slurm job 494238 |
| `s63-countdown-es-s0.0015-lr0.00075` | 4 | 21.41 | 3 | 43.02 | 64.43 | Slurm job 493438 · 2/2 additional runs timed |
| `s63-countdown-es-s0.002-lr0.00075` | 4 | 21.44 | 1 | 0.00 | 21.44 | Slurm job 493440 |
| `s63-countdown-grpo-lora-lr0.0001` | 4 | 9.15 | 3 | 18.53 | 27.68 | Slurm job 494237 · 2/2 additional runs timed |
| `s63-countdown-grpo-lora-lr1e-05` | 4 | 9.56 | 1 | 0.00 | 9.56 | Slurm job 494235 |
| `s63-countdown-grpo-lora-lr5e-05` | 4 | 9.16 | 1 | 0.00 | 9.16 | Slurm job 494236 |
| `s63-countdown-grpo-lr1e-05` | 4 | 5.28 | 3 | 10.47 | 15.75 | Slurm job 494234 · 2/2 additional runs timed |
| `s63-countdown-grpo-lr1e-06` | 4 | 5.31 | 1 | 0.00 | 5.31 | Slurm job 494231 |
| `s63-countdown-grpo-lr5e-06` | 4 | 5.32 | 1 | 0.00 | 5.32 | Slurm job 494232 |

</details>

<details>
<summary>§6.3 Low-rank perturbations · 85.9 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s63-05b-lozo-matched-high` | 2 | 3.98 | 3 | 7.42 | 11.40 | Slurm job 477736 · 2/2 additional runs timed |
| `s63-05b-lozo-matched-low` | 2 | 3.72 | 3 | 7.27 | 10.99 | Slurm job 477738 · 2/2 additional runs timed |
| `s63-05b-lozo-published-low` | 2 | 3.86 | 3 | 7.71 | 11.57 | Slurm job 508561 · 2/2 additional runs timed |
| `s63-05b-mezo-high` | 2 | 3.62 | 3 | 7.40 | 11.02 | Slurm job 477742 · 2/2 additional runs timed |
| `s63-05b-mezo-low` | 2 | 3.62 | 3 | 7.28 | 10.89 | Slurm job 477744 · 2/2 additional runs timed |
| `s63-3b-lozo-matched-high` | 2 | 2.64 | 3 | 5.17 | 7.81 | Slurm job 477737 · 2/2 additional runs timed |
| `s63-3b-lozo-matched-low` | 2 | 2.59 | 3 | 5.04 | 7.64 | Slurm job 477739 · 2/2 additional runs timed |
| `s63-3b-mezo-high` | 2 | 2.39 | 3 | 4.93 | 7.33 | Slurm job 477743 · 2/2 additional runs timed |
| `s63-3b-mezo-low` | 2 | 2.40 | 3 | 4.85 | 7.26 | Slurm job 477745 · 2/2 additional runs timed |

</details>

<details>
<summary>§6.3 Selection by depth · 120.2 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s63-05b-depth-all-blocks` | 1 | 0.89 | 3 | 1.66 | 2.55 | Slurm job 479342 · 2/2 additional runs timed |
| `s63-05b-depth-freeze-q1` | 1 | 0.82 | 3 | 1.66 | 2.48 | Slurm job 479347 · 2/2 additional runs timed |
| `s63-05b-depth-freeze-q2` | 1 | 0.83 | 3 | 1.71 | 2.53 | Slurm job 479348 · 2/2 additional runs timed |
| `s63-05b-depth-freeze-q3` | 1 | 0.83 | 3 | 1.71 | 2.54 | Slurm job 479349 · 2/2 additional runs timed |
| `s63-05b-depth-freeze-q4` | 1 | 0.84 | 3 | 1.70 | 2.54 | Slurm job 479357 · 2/2 additional runs timed |
| `s63-05b-depth-only-q1` | 1 | 0.82 | 3 | 1.53 | 2.35 | Slurm job 479343 · 2/2 additional runs timed |
| `s63-05b-depth-only-q2` | 1 | 0.74 | 3 | 1.46 | 2.20 | Slurm job 479344 · 2/2 additional runs timed |
| `s63-05b-depth-only-q3` | 1 | 0.79 | 3 | 1.80 | 2.58 | Slurm job 479345 · 2/2 additional runs timed |
| `s63-05b-depth-only-q4` | 1 | 0.81 | 3 | 1.58 | 2.39 | Slurm job 479346 · 2/2 additional runs timed |
| `s63-14b-depth-all-blocks` | 2 | 2.56 | 3 | 2.67 | 5.23 | Slurm job 481072 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-14b-depth-freeze-q1` | 2 | 2.48 | 3 | 2.78 | 5.26 | Slurm job 481074 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-14b-depth-freeze-q2` | 2 | 2.49 | 3 | 2.76 | 5.25 | Slurm job 481076 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-14b-depth-freeze-q3` | 2 | 2.48 | 3 | 2.62 | 5.10 | Slurm job 481093 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-14b-depth-freeze-q4` | 2 | 2.49 | 3 | 2.58 | 5.06 | Slurm job 481095 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-14b-depth-only-q1` | 2 | 2.40 | 3 | 2.51 | 4.91 | Slurm job 481073 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-14b-depth-only-q2` | 2 | 2.41 | 3 | 2.67 | 5.07 | Slurm job 481075 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-14b-depth-only-q3` | 2 | 2.38 | 3 | 2.50 | 4.87 | Slurm job 481092 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-14b-depth-only-q4` | 2 | 2.67 | 3 | 2.72 | 5.39 | Slurm job 481094 · 2/2 additional runs timed · 20/10/10 steps for the three seeds |
| `s63-3b-depth-all-blocks` | 4 | 2.33 | 3 | 4.70 | 7.03 | Slurm job 479537 · 2/2 additional runs timed |
| `s63-3b-depth-freeze-q1` | 4 | 2.08 | 3 | 4.20 | 6.28 | Slurm job 479539 · 2/2 additional runs timed |
| `s63-3b-depth-freeze-q2` | 4 | 2.08 | 3 | 4.24 | 6.32 | Slurm job 479565 · 2/2 additional runs timed |
| `s63-3b-depth-freeze-q3` | 4 | 2.09 | 3 | 4.22 | 6.32 | Slurm job 479570 · 2/2 additional runs timed |
| `s63-3b-depth-freeze-q4` | 4 | 2.07 | 3 | 4.23 | 6.30 | Slurm job 479574 · 2/2 additional runs timed |
| `s63-3b-depth-only-q1` | 4 | 1.63 | 3 | 3.28 | 4.91 | Slurm job 479538 · 2/2 additional runs timed |
| `s63-3b-depth-only-q2` | 4 | 1.63 | 3 | 3.27 | 4.90 | Slurm job 479562 · 2/2 additional runs timed |
| `s63-3b-depth-only-q3` | 4 | 1.64 | 3 | 3.29 | 4.93 | Slurm job 479569 · 2/2 additional runs timed |
| `s63-3b-depth-only-q4` | 4 | 1.62 | 3 | 3.28 | 4.90 | Slurm job 479573 · 2/2 additional runs timed |

</details>

<details>
<summary>§6.3 Random subsets · 35.2 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s63-05b-random-random-p25-k1` | 4 | 1.24 | 3 | 2.54 | 3.78 | Slurm job 495223 · 2/2 additional runs timed |
| `s63-05b-random-random-p25-k100` | 4 | 1.39 | 3 | 2.55 | 3.95 | Slurm job 495228 · 2/2 additional runs timed |
| `s63-05b-random-random-p75-k1` | 4 | 1.31 | 3 | 2.60 | 3.91 | Slurm job 495230 · 2/2 additional runs timed |
| `s63-05b-random-random-p75-k100` | 4 | 1.18 | 3 | 2.61 | 3.79 | Slurm job 495231 · 2/2 additional runs timed |
| `s63-14b-random-random-p25-k1` | 2 | 2.62 | 1 | 0.00 | 2.62 | Slurm job 495568 |
| `s63-14b-random-random-p25-k100` | 2 | 2.59 | 1 | 0.00 | 2.59 | Slurm job 495569 |
| `s63-14b-random-random-p75-k1` | 2 | 2.59 | 1 | 0.00 | 2.59 | Slurm job 495572 |
| `s63-14b-random-random-p75-k100` | 2 | 2.58 | 1 | 0.00 | 2.58 | Slurm job 495576 |
| `s63-3b-random-random-p25-k1` | 4 | 2.36 | 1 | 0.00 | 2.36 | Slurm job 495544 |
| `s63-3b-random-random-p25-k100` | 4 | 2.34 | 1 | 0.00 | 2.34 | Slurm job 495547 |
| `s63-3b-random-random-p75-k1` | 4 | 2.36 | 1 | 0.00 | 2.36 | Slurm job 495563 |
| `s63-3b-random-random-p75-k100` | 4 | 2.36 | 1 | 0.00 | 2.36 | Slurm job 495565 |

</details>

<details>
<summary>§6.3 Selection by tensor type · 142.1 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s63-05b-type-all-tensors` | 4 | 1.22 | 3 | 2.66 | 3.89 | Slurm job 479189 · 2/2 additional runs timed |
| `s63-05b-type-only-attention-out` | 4 | 1.14 | 3 | 2.28 | 3.42 | Slurm job 479192 · 2/2 additional runs timed |
| `s63-05b-type-only-attention-qkv` | 4 | 1.16 | 3 | 2.29 | 3.45 | Slurm job 479191 · 2/2 additional runs timed |
| `s63-05b-type-only-embedding-token` | 4 | 1.17 | 3 | 2.39 | 3.55 | Slurm job 479190 · 2/2 additional runs timed |
| `s63-05b-type-only-mlp-down` | 4 | 1.14 | 3 | 2.35 | 3.49 | Slurm job 479194 · 2/2 additional runs timed |
| `s63-05b-type-only-mlp-gate-up` | 4 | 1.18 | 3 | 2.39 | 3.58 | Slurm job 479193 · 2/2 additional runs timed |
| `s63-05b-type-only-norm` | 4 | 1.21 | 3 | 2.41 | 3.63 | Slurm job 479195 · 2/2 additional runs timed |
| `s63-05b-type-without-attention-out` | 4 | 1.37 | 3 | 2.42 | 3.78 | Slurm job 479179 · 2/2 additional runs timed |
| `s63-05b-type-without-attention-qkv` | 4 | 1.32 | 3 | 2.56 | 3.89 | Slurm job 479178 · 2/2 additional runs timed |
| `s63-05b-type-without-embedding-token` | 4 | 1.34 | 3 | 2.64 | 3.98 | Slurm job 479176 · 2/2 additional runs timed |
| `s63-05b-type-without-mlp-down` | 4 | 1.32 | 3 | 2.43 | 3.75 | Slurm job 479181 · 2/2 additional runs timed |
| `s63-05b-type-without-mlp-gate-up` | 4 | 1.21 | 3 | 2.59 | 3.80 | Slurm job 479180 · 2/2 additional runs timed |
| `s63-05b-type-without-norm` | 4 | 1.33 | 3 | 2.63 | 3.96 | Slurm job 479182 · 2/2 additional runs timed |
| `s63-14b-type-all-tensors` | 2 | 1.36 | 1 | 0.00 | 1.36 | Slurm job 481299 |
| `s63-14b-type-only-attention-out` | 2 | 1.25 | 1 | 0.00 | 1.25 | Slurm job 481313 |
| `s63-14b-type-only-attention-qkv` | 2 | 1.39 | 1 | 0.00 | 1.39 | Slurm job 481309 |
| `s63-14b-type-only-embedding-token` | 2 | 1.26 | 1 | 0.00 | 1.26 | Slurm job 481304 |
| `s63-14b-type-only-mlp-down` | 2 | 1.23 | 1 | 0.00 | 1.23 | Slurm job 481389 |
| `s63-14b-type-only-mlp-gate-up` | 2 | 1.29 | 1 | 0.00 | 1.29 | Slurm job 481376 |
| `s63-14b-type-only-norm` | 2 | 1.40 | 1 | 0.00 | 1.40 | Slurm job 481514 |
| `s63-14b-type-without-attention-out` | 2 | 1.34 | 1 | 0.00 | 1.34 | Slurm job 481310 |
| `s63-14b-type-without-attention-qkv` | 2 | 1.50 | 1 | 0.00 | 1.50 | Slurm job 481305 |
| `s63-14b-type-without-embedding-token` | 2 | 1.49 | 1 | 0.00 | 1.49 | Slurm job 481300 |
| `s63-14b-type-without-mlp-down` | 2 | 1.48 | 1 | 0.00 | 1.48 | Slurm job 481377 |
| `s63-14b-type-without-mlp-gate-up` | 2 | 1.29 | 1 | 0.00 | 1.29 | Slurm job 481314 |
| `s63-14b-type-without-norm` | 2 | 1.33 | 1 | 0.00 | 1.33 | Slurm job 481390 |
| `s63-3b-type-all-tensors` | 4 | 2.48 | 3 | 4.93 | 7.41 | Slurm job 479540 · 2/2 additional runs timed |
| `s63-3b-type-only-attention-out` | 4 | 1.41 | 3 | 2.82 | 4.23 | Slurm job 479575 · 2/2 additional runs timed |
| `s63-3b-type-only-attention-qkv` | 4 | 1.42 | 3 | 2.87 | 4.29 | Slurm job 479571 · 2/2 additional runs timed |
| `s63-3b-type-only-embedding-token` | 4 | 1.46 | 3 | 2.94 | 4.40 | Slurm job 479567 · 2/2 additional runs timed |
| `s63-3b-type-only-mlp-down` | 4 | 1.61 | 3 | 3.28 | 4.89 | Slurm job 479579 · 2/2 additional runs timed |
| `s63-3b-type-only-mlp-gate-up` | 4 | 1.87 | 3 | 3.75 | 5.62 | Slurm job 479577 · 2/2 additional runs timed |
| `s63-3b-type-only-norm` | 4 | 1.40 | 3 | 2.84 | 4.25 | Slurm job 479581 · 2/2 additional runs timed |
| `s63-3b-type-without-attention-out` | 4 | 2.39 | 3 | 4.87 | 7.27 | Slurm job 479572 · 2/2 additional runs timed |
| `s63-3b-type-without-attention-qkv` | 4 | 2.37 | 3 | 4.81 | 7.17 | Slurm job 479568 · 2/2 additional runs timed |
| `s63-3b-type-without-embedding-token` | 4 | 2.32 | 3 | 4.67 | 6.99 | Slurm job 479541 · 2/2 additional runs timed |
| `s63-3b-type-without-mlp-down` | 4 | 2.23 | 3 | 4.42 | 6.65 | Slurm job 479578 · 2/2 additional runs timed |
| `s63-3b-type-without-mlp-gate-up` | 4 | 1.90 | 3 | 3.90 | 5.80 | Slurm job 479576 · 2/2 additional runs timed |
| `s63-3b-type-without-norm` | 4 | 2.45 | 3 | 4.88 | 7.33 | Slurm job 479580 · 2/2 additional runs timed |

</details>

<details>
<summary>§6.3 TREC LoRA cost arm · 3.7 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s63-3b-es-lora` | 4 | 3.69 | 1 | 0.00 | 3.69 | Slurm job 506861 |

</details>

<details>
<summary>§6.4 RTE HiZOO and MeZO · 180.3 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s64-rte-05b-hizoo` | 3 | 7.98 | 3 | 15.40 | 23.38 | Slurm job 477732 · 2/2 additional runs timed |
| `s64-rte-05b-hizoo-permuted` | 3 | 8.03 | 3 | 16.09 | 24.11 | Slurm job 477734 · 2/2 additional runs timed |
| `s64-rte-05b-mezo-constant` | 2 | 4.99 | 3 | 9.90 | 14.89 | Slurm job 477740 · 2/2 additional runs timed |
| `s64-rte-3b-hizoo` | 3 | 6.39 | 3 | 12.70 | 19.08 | Slurm job 477733 · 2/2 additional runs timed |
| `s64-rte-3b-hizoo-permuted` | 3 | 7.30 | 3 | 14.67 | 21.97 | Slurm job 477735 · 2/2 additional runs timed |
| `s64-rte-3b-mezo-constant` | 2 | 3.85 | 3 | 7.46 | 11.31 | Slurm job 477741 · 2/2 additional runs timed |
| `s64-rte-05b-hizoo-rescaled-3e-7` | 1 | 5.44 | 3 | 10.84 | 16.28 | Slurm job 530972 · 2/2 additional runs timed |
| `s64-rte-05b-hizoo-rescaled-1e-6` | 1 | 5.46 | 3 | 10.66 | 16.12 | Slurm job 530974 · 2/2 additional runs timed |
| `s64-rte-05b-hizoo-rescaled-permuted-3e-7` | 1 | 5.49 | 3 | 11.05 | 16.54 | Slurm job 530973 · 2/2 additional runs timed |
| `s64-rte-05b-hizoo-rescaled-permuted-1e-6` | 1 | 5.50 | 3 | 11.08 | 16.58 | Slurm job 530975 · 2/2 additional runs timed |

</details>

<details>
<summary>§6.4 SST-5 HiZOO and MeZO · 187.7 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s64-sst5-05b-hizoo` | 3 | 3.99 | 3 | 8.12 | 12.11 | Projected from job 467231 (719/1000 steps) · 2/2 additional runs timed |
| `s64-sst5-05b-hizoo-scalar` | 3 | 4.11 | 3 | 8.31 | 12.42 | Projected from job 467239 (694/1000 steps) · 2/2 additional runs timed |
| `s64-sst5-05b-mezo-lr1e-6` | 2 | 2.57 | 3 | 5.18 | 7.75 | Projected from job 468005 (747/1000 steps) (matching settings or sibling) · 2/2 additional runs timed · Original seeds 159/268/357 |
| `s64-sst5-05b-mezo-lr5e-6` | 2 | 2.43 | 3 | 4.82 | 7.25 | Projected from job 468126 (781/1000 steps) (matching settings or sibling) · 2/2 additional runs timed · Original seeds 159/268/357 |
| `s64-sst5-05b-mezo-scheduled` | 2 | 2.52 | 3 | 5.06 | 7.58 | Projected from job 468007 (759/1000 steps) (matching settings or sibling) · 2/2 additional runs timed · Original seeds 159/268/357 |
| `s64-sst5-15b-hizoo` | 3 | 7.49 | 3 | 15.02 | 22.51 | Slurm job 470987 · 2/2 additional runs timed |
| `s64-sst5-15b-mezo-lr1e-6` | 2 | 3.39 | 3 | 6.82 | 10.21 | Slurm job 471050 · 2/2 additional runs timed |
| `s64-sst5-15b-mezo-lr5e-6` | 2 | 3.67 | 3 | 6.85 | 10.51 | Slurm job 471110 · 2/2 additional runs timed |
| `s64-sst5-15b-mezo-scheduled` | 2 | 3.45 | 3 | 7.08 | 10.53 | Slurm job 471092 · 2/2 additional runs timed |
| `s64-sst5-3b-hizoo` | 2 | 6.37 | 3 | 12.41 | 18.78 | Projected from job 468798 (616/1000 steps) · 2/2 additional runs timed |
| `s64-sst5-3b-hizoo-scalar` | 2 | 5.69 | 3 | 11.37 | 17.06 | Projected from job 468734 (690/1000 steps) · 2/2 additional runs timed |
| `s64-sst5-3b-mezo-lr1e-6` | 2 | 5.66 | 3 | 11.32 | 16.97 | Projected from job 468741 (689/1000 steps) · 2/2 additional runs timed |
| `s64-sst5-3b-mezo-lr5e-6` | 2 | 5.57 | 3 | 11.13 | 16.69 | Projected from job 468753 (703/1000 steps) · 2/2 additional runs timed |
| `s64-sst5-3b-mezo-scheduled` | 2 | 5.72 | 3 | 11.64 | 17.36 | Projected from job 468749 (683/1000 steps) · 2/2 additional runs timed |

</details>

<details>
<summary>§6.4 SNES matched controls · 83.0 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s64-matched-es` | 4 | 5.82 | 3 | 11.61 | 17.42 | Slurm job 457087 · 2/2 additional runs timed |
| `s64-matched-snes` | 4 | 6.58 | 3 | 11.23 | 17.81 | Slurm job 441872 · 2/2 additional runs timed |
| `s64-matched-snes-frozen` | 4 | 5.98 | 3 | 11.97 | 17.94 | Slurm job 456904 (matching settings or sibling) · 2/2 additional runs timed |
| `s64-matched-snes-permuted` | 4 | 5.91 | 3 | 11.92 | 17.83 | Slurm job 454836 · 2/2 additional runs timed |
| `s64-matched-snes-permuted-unbounded` | 4 | 5.99 | 1 | 0.00 | 5.99 | Slurm job 462284 |
| `s64-matched-snes-unbounded` | 4 | 5.97 | 1 | 0.00 | 5.97 | Slurm job 462283 |

</details>

<details>
<summary>§6.4 SNES 128-step sweep · 443.4 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s64-sweep-es-lr0.25-s0.00025` | 4 | 3.67 | 1 | 0.00 | 3.67 | Slurm job 440207 |
| `s64-sweep-es-lr0.25-s0.0005` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440208 |
| `s64-sweep-es-lr0.25-s0.001` | 4 | 3.66 | 1 | 0.00 | 3.66 | Slurm job 440209 |
| `s64-sweep-es-lr0.25-s0.002` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440210 |
| `s64-sweep-es-lr0.5-s0.00025` | 4 | 3.66 | 1 | 0.00 | 3.66 | Slurm job 440211 |
| `s64-sweep-es-lr0.5-s0.0005` | 4 | 3.66 | 1 | 0.00 | 3.66 | Slurm job 440212 |
| `s64-sweep-es-lr0.5-s0.001` | 4 | 3.69 | 1 | 0.00 | 3.69 | Slurm job 440213 |
| `s64-sweep-es-lr0.5-s0.002` | 4 | 3.68 | 1 | 0.00 | 3.68 | Slurm job 440214 |
| `s64-sweep-es-lr0.75-s0.00025` | 4 | 3.67 | 1 | 0.00 | 3.67 | Slurm job 440215 |
| `s64-sweep-es-lr0.75-s0.0005` | 4 | 3.68 | 1 | 0.00 | 3.68 | Slurm job 440216 |
| `s64-sweep-es-lr0.75-s0.001` | 4 | 3.69 | 1 | 0.00 | 3.69 | Slurm job 440217 |
| `s64-sweep-es-lr0.75-s0.002` | 4 | 3.67 | 1 | 0.00 | 3.67 | Slurm job 440218 |
| `s64-sweep-es-lr1-s0.00025` | 4 | 3.49 | 1 | 0.00 | 3.49 | Slurm job 440219 |
| `s64-sweep-es-lr1-s0.0005` | 4 | 3.48 | 1 | 0.00 | 3.48 | Slurm job 440220 |
| `s64-sweep-es-lr1-s0.001` | 4 | 3.48 | 1 | 0.00 | 3.48 | Slurm job 440221 |
| `s64-sweep-es-lr1-s0.002` | 4 | 3.48 | 1 | 0.00 | 3.48 | Slurm job 440222 |
| `s64-sweep-es-lr1.25-s0.00025` | 4 | 3.53 | 1 | 0.00 | 3.53 | Slurm job 441250 |
| `s64-sweep-es-lr1.25-s0.000375` | 4 | 3.49 | 1 | 0.00 | 3.49 | Slurm job 441251 |
| `s64-sweep-es-lr1.25-s0.0005` | 4 | 3.51 | 1 | 0.00 | 3.51 | Slurm job 441253 |
| `s64-sweep-es-lr1.25-s0.00075` | 4 | 3.57 | 1 | 0.00 | 3.57 | Slurm job 441254 |
| `s64-sweep-es-lr1.5-s0.00025` | 4 | 3.56 | 1 | 0.00 | 3.56 | Slurm job 441255 |
| `s64-sweep-es-lr1.5-s0.000375` | 4 | 3.56 | 1 | 0.00 | 3.56 | Slurm job 441256 |
| `s64-sweep-es-lr1.5-s0.0005` | 4 | 3.50 | 1 | 0.00 | 3.50 | Slurm job 441257 |
| `s64-sweep-es-lr1.5-s0.00075` | 4 | 3.48 | 1 | 0.00 | 3.48 | Slurm job 441258 |
| `s64-sweep-es-lr2-s0.00025` | 4 | 3.49 | 1 | 0.00 | 3.49 | Slurm job 441259 |
| `s64-sweep-es-lr2-s0.000375` | 4 | 3.52 | 1 | 0.00 | 3.52 | Slurm job 441260 |
| `s64-sweep-es-lr2-s0.0005` | 4 | 3.48 | 1 | 0.00 | 3.48 | Slurm job 441261 |
| `s64-sweep-es-lr2-s0.00075` | 4 | 3.48 | 1 | 0.00 | 3.48 | Slurm job 441262 |
| `s64-sweep-es-lr3-s0.00025` | 4 | 3.53 | 1 | 0.00 | 3.53 | Slurm job 441263 |
| `s64-sweep-es-lr3-s0.000375` | 4 | 3.51 | 1 | 0.00 | 3.51 | Slurm job 441264 |
| `s64-sweep-es-lr3-s0.0005` | 4 | 3.47 | 1 | 0.00 | 3.47 | Slurm job 441265 |
| `s64-sweep-es-lr3-s0.00075` | 4 | 3.50 | 1 | 0.00 | 3.50 | Slurm job 441266 |
| `s64-sweep-snes-lr0.25-s0.00025-max0.001-eta0.001` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440324 |
| `s64-sweep-snes-lr0.25-s0.00025-max0.001-eta0.01` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440325 |
| `s64-sweep-snes-lr0.25-s0.00025-max0.001-eta0.05` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440326 |
| `s64-sweep-snes-lr0.25-s0.00025-max0.001-eta0.1` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440327 |
| `s64-sweep-snes-lr0.25-s0.0005-max0.001-eta0.001` | 4 | 3.63 | 1 | 0.00 | 3.63 | Slurm job 440328 |
| `s64-sweep-snes-lr0.25-s0.0005-max0.001-eta0.01` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440329 |
| `s64-sweep-snes-lr0.25-s0.0005-max0.001-eta0.05` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440330 |
| `s64-sweep-snes-lr0.25-s0.0005-max0.001-eta0.1` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440331 |
| `s64-sweep-snes-lr0.25-s0.001-max0.001-eta0.001` | 4 | 3.63 | 1 | 0.00 | 3.63 | Slurm job 440332 |
| `s64-sweep-snes-lr0.25-s0.001-max0.001-eta0.01` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440333 |
| `s64-sweep-snes-lr0.25-s0.001-max0.001-eta0.1` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440335 |
| `s64-sweep-snes-lr0.25-s0.002-max0.001-eta0.001` | 4 | 3.71 | 1 | 0.00 | 3.71 | Slurm job 440359 |
| `s64-sweep-snes-lr0.25-s0.002-max0.001-eta0.01` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440361 |
| `s64-sweep-snes-lr0.25-s0.002-max0.001-eta0.05` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440362 |
| `s64-sweep-snes-lr0.25-s0.002-max0.001-eta0.1` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440363 |
| `s64-sweep-snes-lr0.5-s0.00025-max0.001-eta0.001` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440380 |
| `s64-sweep-snes-lr0.5-s0.00025-max0.001-eta0.01` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440381 |
| `s64-sweep-snes-lr0.5-s0.00025-max0.001-eta0.05` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440394 |
| `s64-sweep-snes-lr0.5-s0.00025-max0.001-eta0.1` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440395 |
| `s64-sweep-snes-lr0.5-s0.0005-max0.001-eta0.001` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440396 |
| `s64-sweep-snes-lr0.5-s0.0005-max0.001-eta0.01` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440397 |
| `s64-sweep-snes-lr0.5-s0.0005-max0.001-eta0.05` | 4 | 3.63 | 1 | 0.00 | 3.63 | Slurm job 440406 |
| `s64-sweep-snes-lr0.5-s0.0005-max0.001-eta0.1` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440412 |
| `s64-sweep-snes-lr0.5-s0.001-max0.001-eta0.001` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440415 |
| `s64-sweep-snes-lr0.5-s0.001-max0.001-eta0.01` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440418 |
| `s64-sweep-snes-lr0.5-s0.001-max0.001-eta0.05` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440420 |
| `s64-sweep-snes-lr0.5-s0.001-max0.001-eta0.1` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440421 |
| `s64-sweep-snes-lr0.5-s0.002-max0.001-eta0.001` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440424 |
| `s64-sweep-snes-lr0.5-s0.002-max0.001-eta0.01` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440425 |
| `s64-sweep-snes-lr0.5-s0.002-max0.001-eta0.05` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440431 |
| `s64-sweep-snes-lr0.5-s0.002-max0.001-eta0.1` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440432 |
| `s64-sweep-snes-lr0.75-s0.00025-max0.001-eta0.001` | 4 | 3.58 | 1 | 0.00 | 3.58 | Slurm job 440436 |
| `s64-sweep-snes-lr0.75-s0.00025-max0.001-eta0.01` | 4 | 3.63 | 1 | 0.00 | 3.63 | Slurm job 440437 |
| `s64-sweep-snes-lr0.75-s0.00025-max0.001-eta0.05` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440438 |
| `s64-sweep-snes-lr0.75-s0.00025-max0.001-eta0.1` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440439 |
| `s64-sweep-snes-lr0.75-s0.0005-max0.001-eta0.001` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440440 |
| `s64-sweep-snes-lr0.75-s0.0005-max0.001-eta0.01` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440441 |
| `s64-sweep-snes-lr0.75-s0.0005-max0.001-eta0.05` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440442 |
| `s64-sweep-snes-lr0.75-s0.0005-max0.001-eta0.1` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440444 |
| `s64-sweep-snes-lr0.75-s0.001-max0.001-eta0.001` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440445 |
| `s64-sweep-snes-lr0.75-s0.001-max0.001-eta0.01` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440446 |
| `s64-sweep-snes-lr0.75-s0.001-max0.001-eta0.05` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440454 |
| `s64-sweep-snes-lr0.75-s0.001-max0.001-eta0.1` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440455 |
| `s64-sweep-snes-lr0.75-s0.002-max0.001-eta0.001` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440458 |
| `s64-sweep-snes-lr0.75-s0.002-max0.001-eta0.01` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440459 |
| `s64-sweep-snes-lr0.75-s0.002-max0.001-eta0.05` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440461 |
| `s64-sweep-snes-lr0.75-s0.002-max0.001-eta0.1` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440462 |
| `s64-sweep-snes-lr1-s0.00025-max0.001-eta0.001` | 4 | 3.58 | 1 | 0.00 | 3.58 | Slurm job 440463 |
| `s64-sweep-snes-lr1-s0.00025-max0.001-eta0.01` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440464 |
| `s64-sweep-snes-lr1-s0.00025-max0.001-eta0.05` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440472 |
| `s64-sweep-snes-lr1-s0.00025-max0.001-eta0.1` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440473 |
| `s64-sweep-snes-lr1-s0.0005-max0.001-eta0.001` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440474 |
| `s64-sweep-snes-lr1-s0.0005-max0.001-eta0.01` | 4 | 3.59 | 1 | 0.00 | 3.59 | Slurm job 440477 |
| `s64-sweep-snes-lr1-s0.0005-max0.001-eta0.05` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440478 |
| `s64-sweep-snes-lr1-s0.0005-max0.001-eta0.1` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440480 |
| `s64-sweep-snes-lr1-s0.0005-max1-eta0.05` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440609 |
| `s64-sweep-snes-lr1-s0.0005-max1-eta0.1` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440610 |
| `s64-sweep-snes-lr1-s0.0005-max1-eta0.5` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440611 |
| `s64-sweep-snes-lr1-s0.001-max0.001-eta0.001` | 4 | 3.63 | 1 | 0.00 | 3.63 | Slurm job 440508 |
| `s64-sweep-snes-lr1-s0.001-max0.001-eta0.01` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440509 |
| `s64-sweep-snes-lr1-s0.001-max0.001-eta0.05` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440510 |
| `s64-sweep-snes-lr1-s0.001-max0.001-eta0.1` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440514 |
| `s64-sweep-snes-lr1-s0.001-max1-eta0.05` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440614 |
| `s64-sweep-snes-lr1-s0.001-max1-eta0.1` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440615 |
| `s64-sweep-snes-lr1-s0.001-max1-eta0.5` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440616 |
| `s64-sweep-snes-lr1-s0.001-max1-eta0.75` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440624 |
| `s64-sweep-snes-lr1-s0.001-max1-eta1` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440636 |
| `s64-sweep-snes-lr1-s0.002-max0.001-eta0.001` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440515 |
| `s64-sweep-snes-lr1-s0.002-max0.001-eta0.01` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440516 |
| `s64-sweep-snes-lr1-s0.002-max0.001-eta0.05` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440520 |
| `s64-sweep-snes-lr1-s0.002-max0.001-eta0.1` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440521 |
| `s64-sweep-snes-lr1.5-s0.0005-max1-eta0.05` | 4 | 3.63 | 1 | 0.00 | 3.63 | Slurm job 440637 |
| `s64-sweep-snes-lr1.5-s0.0005-max1-eta0.1` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440638 |
| `s64-sweep-snes-lr1.5-s0.0005-max1-eta0.5` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440639 |
| `s64-sweep-snes-lr1.5-s0.0005-max1-eta0.75` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440640 |
| `s64-sweep-snes-lr1.5-s0.0005-max1-eta1` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440641 |
| `s64-sweep-snes-lr1.5-s0.001-max1-eta0.05` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440642 |
| `s64-sweep-snes-lr1.5-s0.001-max1-eta0.1` | 4 | 3.63 | 1 | 0.00 | 3.63 | Slurm job 440652 |
| `s64-sweep-snes-lr1.5-s0.001-max1-eta0.5` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440653 |
| `s64-sweep-snes-lr1.5-s0.001-max1-eta0.75` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440654 |
| `s64-sweep-snes-lr1.5-s0.001-max1-eta1` | 4 | 3.66 | 1 | 0.00 | 3.66 | Slurm job 440655 |
| `s64-sweep-snes-lr2-s0.0005-max1-eta0.05` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440677 |
| `s64-sweep-snes-lr2-s0.0005-max1-eta0.1` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440691 |
| `s64-sweep-snes-lr2-s0.0005-max1-eta0.5` | 4 | 3.64 | 1 | 0.00 | 3.64 | Slurm job 440692 |
| `s64-sweep-snes-lr2-s0.0005-max1-eta0.75` | 4 | 3.66 | 1 | 0.00 | 3.66 | Slurm job 440693 |
| `s64-sweep-snes-lr2-s0.0005-max1-eta1` | 4 | 3.67 | 1 | 0.00 | 3.67 | Slurm job 440696 |
| `s64-sweep-snes-lr2-s0.001-max1-eta0.05` | 4 | 3.61 | 1 | 0.00 | 3.61 | Slurm job 440726 |
| `s64-sweep-snes-lr2-s0.001-max1-eta0.1` | 4 | 3.60 | 1 | 0.00 | 3.60 | Slurm job 440769 |
| `s64-sweep-snes-lr2-s0.001-max1-eta0.5` | 4 | 3.62 | 1 | 0.00 | 3.62 | Slurm job 440785 |
| `s64-sweep-snes-lr2-s0.001-max1-eta0.75` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440786 |
| `s64-sweep-snes-lr2-s0.001-max1-eta1` | 4 | 3.65 | 1 | 0.00 | 3.65 | Slurm job 440787 |

</details>

<details>
<summary>§6.4 Z-score SNES sweep · 100.5 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s64-zscore-copa-05b-es` | 4 | 1.61 | 1 | 0.00 | 1.61 | Slurm job 478775 |
| `s64-zscore-copa-05b-eta0.001` | 4 | 1.70 | 1 | 0.00 | 1.70 | Slurm job 479019 |
| `s64-zscore-copa-05b-eta0.01` | 4 | 1.71 | 1 | 0.00 | 1.71 | Slurm job 479047 |
| `s64-zscore-copa-05b-eta0.1` | 4 | 1.71 | 1 | 0.00 | 1.71 | Slurm job 479065 |
| `s64-zscore-copa-05b-eta1` | 4 | 1.70 | 1 | 0.00 | 1.70 | Slurm job 479093 |
| `s64-zscore-copa-3b-es` | 4 | 1.55 | 1 | 0.00 | 1.55 | Slurm job 478743 |
| `s64-zscore-copa-3b-eta0.001` | 4 | 1.76 | 1 | 0.00 | 1.76 | Slurm job 479328 (matching settings or sibling) |
| `s64-zscore-copa-3b-eta0.01` | 4 | 1.76 | 1 | 0.00 | 1.76 | Slurm job 479328 |
| `s64-zscore-copa-3b-eta0.1` | 4 | 1.76 | 1 | 0.00 | 1.76 | Slurm job 479236 |
| `s64-zscore-copa-3b-eta1` | 4 | 1.78 | 1 | 0.00 | 1.78 | Slurm job 479391 |
| `s64-zscore-snli-05b-es` | 4 | 1.87 | 1 | 0.00 | 1.87 | Slurm job 478695 |
| `s64-zscore-snli-05b-eta0.001` | 4 | 1.97 | 1 | 0.00 | 1.97 | Slurm job 479010 |
| `s64-zscore-snli-05b-eta0.01` | 4 | 1.97 | 1 | 0.00 | 1.97 | Slurm job 479010 (matching settings or sibling) |
| `s64-zscore-snli-05b-eta0.1` | 4 | 1.99 | 1 | 0.00 | 1.99 | Slurm job 479056 |
| `s64-zscore-snli-05b-eta1` | 4 | 1.98 | 1 | 0.00 | 1.98 | Slurm job 479057 |
| `s64-zscore-snli-15b-es` | 4 | 1.00 | 1 | 0.00 | 1.00 | Slurm job 478026 |
| `s64-zscore-snli-15b-eta0.001` | 4 | 2.20 | 1 | 0.00 | 2.20 | Slurm job 479266 |
| `s64-zscore-snli-15b-eta0.01` | 4 | 2.21 | 1 | 0.00 | 2.21 | Slurm job 479272 |
| `s64-zscore-snli-15b-eta0.1` | 4 | 2.21 | 1 | 0.00 | 2.21 | Slurm job 479269 |
| `s64-zscore-snli-15b-eta1` | 4 | 1.06 | 1 | 0.00 | 1.06 | Slurm job 479329 |
| `s64-zscore-snli-3b-es` | 4 | 1.78 | 1 | 0.00 | 1.78 | Slurm job 478029 |
| `s64-zscore-snli-3b-eta0.001` | 4 | 1.83 | 1 | 0.00 | 1.83 | Slurm job 479238 (matching settings or sibling) |
| `s64-zscore-snli-3b-eta0.01` | 4 | 1.83 | 1 | 0.00 | 1.83 | Slurm job 479238 |
| `s64-zscore-snli-3b-eta0.1` | 4 | 1.84 | 1 | 0.00 | 1.84 | Slurm job 479218 |
| `s64-zscore-snli-3b-eta1` | 4 | 1.84 | 1 | 0.00 | 1.84 | Slurm job 479370 |
| `s64-zscore-sst5-05b-es` | 4 | 1.77 | 1 | 0.00 | 1.77 | Slurm job 478761 (matching settings or sibling) |
| `s64-zscore-sst5-05b-eta0.001` | 4 | 1.85 | 1 | 0.00 | 1.85 | Slurm job 479014 (matching settings or sibling) |
| `s64-zscore-sst5-05b-eta0.01` | 4 | 1.82 | 1 | 0.00 | 1.82 | Slurm job 479035 (matching settings or sibling) |
| `s64-zscore-sst5-05b-eta0.1` | 4 | 1.82 | 1 | 0.00 | 1.82 | Slurm job 479060 (matching settings or sibling) |
| `s64-zscore-sst5-05b-eta1` | 4 | 1.84 | 1 | 0.00 | 1.84 | Slurm job 479069 (matching settings or sibling) |
| `s64-zscore-sst5-15b-es` | 4 | 1.72 | 1 | 0.00 | 1.72 | Slurm job 478137 |
| `s64-zscore-sst5-15b-eta0.001` | 4 | 2.58 | 1 | 0.00 | 2.58 | Slurm job 479267 |
| `s64-zscore-sst5-15b-eta0.01` | 4 | 2.56 | 1 | 0.00 | 2.56 | Slurm job 479273 |
| `s64-zscore-sst5-15b-eta0.1` | 4 | 2.55 | 1 | 0.00 | 2.55 | Slurm job 479270 |
| `s64-zscore-sst5-15b-eta1` | 4 | 1.86 | 1 | 0.00 | 1.86 | Slurm job 479374 |
| `s64-zscore-sst5-3b-es` | 4 | 3.07 | 1 | 0.00 | 3.07 | Slurm job 478116 |
| `s64-zscore-sst5-3b-eta0.001` | 4 | 5.08 | 1 | 0.00 | 5.08 | Slurm job 479268 |
| `s64-zscore-sst5-3b-eta0.01` | 4 | 3.20 | 1 | 0.00 | 3.20 | Slurm job 479274 |
| `s64-zscore-sst5-3b-eta0.1` | 4 | 5.04 | 1 | 0.00 | 5.04 | Slurm job 479271 |
| `s64-zscore-sst5-3b-eta1` | 4 | 3.22 | 1 | 0.00 | 3.22 | Slurm job 479381 |
| `s64-zscore-trec-05b-es` | 4 | 1.59 | 1 | 0.00 | 1.59 | Slurm job 478038 |
| `s64-zscore-trec-05b-eta0.001` | 4 | 1.68 | 1 | 0.00 | 1.68 | Slurm job 479017 |
| `s64-zscore-trec-05b-eta0.01` | 4 | 1.66 | 1 | 0.00 | 1.66 | Slurm job 479038 |
| `s64-zscore-trec-05b-eta0.1` | 4 | 1.66 | 1 | 0.00 | 1.66 | Slurm job 479063 |
| `s64-zscore-trec-05b-eta1` | 4 | 1.67 | 1 | 0.00 | 1.67 | Slurm job 479091 |
| `s64-zscore-trec-3b-es` | 4 | 1.47 | 1 | 0.00 | 1.47 | Slurm job 478118 |
| `s64-zscore-trec-3b-eta0.001` | 4 | 1.54 | 1 | 0.00 | 1.54 | Slurm job 479313 (matching settings or sibling) |
| `s64-zscore-trec-3b-eta0.01` | 4 | 1.54 | 1 | 0.00 | 1.54 | Slurm job 479313 |
| `s64-zscore-trec-3b-eta0.1` | 4 | 1.54 | 1 | 0.00 | 1.54 | Slurm job 479233 |
| `s64-zscore-trec-3b-eta1` | 4 | 1.54 | 1 | 0.00 | 1.54 | Slurm job 479382 |

</details>

<details>
<summary>§6.4 Hessian curvature probe · 1.2 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `hutchinson_probe.py estimate` | 1 | 1.21 | 1 | 0.00 | 1.21 | Slurm job 531089 · 128 probe vectors |
| `hutchinson_probe.py correlate` | 0 | 0.00 | 1 | 0.00 | 0.00 | CPU stage |

</details>

<details>
<summary>§6.5 SNLI 0.5B · 171.1 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-snli-05b-mezo-lr1e-07` | 2 | 2.81 | 1 | 0.00 | 2.81 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-mezo-lr5e-07` | 2 | 2.93 | 3 | 5.56 | 8.49 | Slurm job 473779 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-05b-mezo-lr1e-06` | 2 | 2.81 | 1 | 0.00 | 2.81 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-mezo-lr5e-06` | 2 | 2.81 | 1 | 0.00 | 2.81 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-mezo-lr1e-05` | 2 | 2.81 | 1 | 0.00 | 2.81 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-hizoo-lr1e-07` | 3 | 5.97 | 1 | 0.00 | 5.97 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-hizoo-lr5e-07` | 3 | 5.97 | 1 | 0.00 | 5.97 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-hizoo-lr1e-06` | 3 | 6.09 | 3 | 11.88 | 17.98 | Slurm job 473924 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-05b-hizoo-lr5e-06` | 3 | 5.97 | 1 | 0.00 | 5.97 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-hizoo-lr1e-05` | 3 | 5.97 | 1 | 0.00 | 5.97 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-hizoo-scalar-lr1e-07` | 3 | 5.54 | 1 | 0.00 | 5.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-hizoo-scalar-lr5e-07` | 3 | 5.54 | 1 | 0.00 | 5.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-hizoo-scalar-lr1e-06` | 3 | 5.56 | 3 | 11.07 | 16.63 | Slurm job 473775 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-05b-hizoo-scalar-lr5e-06` | 3 | 5.54 | 1 | 0.00 | 5.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-hizoo-scalar-lr1e-05` | 3 | 5.54 | 1 | 0.00 | 5.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-lozo-s0.0001-lr1e-07` | 2 | 3.03 | 1 | 0.00 | 3.03 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-snli-05b-lozo-s0.0001-lr1e-06` | 2 | 3.03 | 1 | 0.00 | 3.03 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-snli-05b-lozo-s0.001-lr1e-07` | 2 | 3.03 | 1 | 0.00 | 3.03 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-snli-05b-lozo-s0.001-lr1e-06` | 2 | 3.03 | 1 | 0.00 | 3.03 | Estimated from appendix training time and comparable monitoring overhead |
| Selected lozo setting after sweep | 2 | — | 2 | 6.07 | 6.07 | Two additional seeds priced at the method estimate |
| `s65-snli-05b-es-s0.0005-lr0.0005` | 4 | 1.87 | 3 | 3.75 | 5.62 | Slurm job 478695 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-05b-es-s0.0005-lr0.001` | 4 | 1.87 | 1 | 0.00 | 1.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-es-s0.0005-lr0.002` | 4 | 1.87 | 1 | 0.00 | 1.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-es-s0.001-lr0.0005` | 4 | 1.87 | 1 | 0.00 | 1.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-es-s0.001-lr0.001` | 4 | 1.87 | 1 | 0.00 | 1.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-es-s0.001-lr0.002` | 4 | 1.87 | 1 | 0.00 | 1.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-es-s0.002-lr0.0005` | 4 | 1.87 | 1 | 0.00 | 1.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-es-s0.002-lr0.001` | 4 | 1.87 | 1 | 0.00 | 1.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-es-s0.002-lr0.002` | 4 | 1.87 | 1 | 0.00 | 1.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-snes-eta0.001` | 4 | 1.98 | 1 | 0.00 | 1.98 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-snes-eta0.01` | 4 | 1.98 | 1 | 0.00 | 1.98 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-snes-eta0.1` | 4 | 1.99 | 3 | 3.96 | 5.96 | Slurm job 479056 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-05b-snes-eta1` | 4 | 1.98 | 1 | 0.00 | 1.98 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-greedy` | 4 | 5.57 | 3 | 11.04 | 16.61 | Slurm job 482647 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-05b-sft-lr5e-06` | 4 | 0.71 | 1 | 0.00 | 0.71 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-sft-lr1e-05` | 4 | 0.71 | 1 | 0.00 | 0.71 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-05b-sft-lr2e-05` | 4 | 0.71 | 3 | 1.35 | 2.06 | Slurm job 490320 · selected setting, 2/2 additional allocations or runtimes available |

</details>

<details>
<summary>§6.5 SNLI 1.5B · 148.1 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-snli-15b-mezo-lr1e-07` | 2 | 1.72 | 1 | 0.00 | 1.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-mezo-lr5e-07` | 2 | 1.72 | 1 | 0.00 | 1.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-mezo-lr1e-06` | 2 | 1.72 | 3 | 3.45 | 5.18 | Slurm job 474317 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-15b-mezo-lr5e-06` | 2 | 1.72 | 1 | 0.00 | 1.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-mezo-lr1e-05` | 2 | 1.72 | 1 | 0.00 | 1.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-hizoo-lr1e-07` | 3 | 5.82 | 1 | 0.00 | 5.82 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-hizoo-lr5e-07` | 3 | 5.82 | 1 | 0.00 | 5.82 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-hizoo-lr1e-06` | 3 | 5.82 | 3 | 11.51 | 17.32 | Slurm job 474300 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-15b-hizoo-lr5e-06` | 3 | 5.82 | 1 | 0.00 | 5.82 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-hizoo-lr1e-05` | 3 | 5.82 | 1 | 0.00 | 5.82 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-hizoo-scalar-lr1e-07` | 3 | 6.44 | 1 | 0.00 | 6.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-hizoo-scalar-lr5e-07` | 3 | 6.44 | 3 | 12.92 | 19.36 | Slurm job 474116 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-15b-hizoo-scalar-lr1e-06` | 3 | 6.44 | 1 | 0.00 | 6.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-hizoo-scalar-lr5e-06` | 3 | 6.44 | 1 | 0.00 | 6.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-hizoo-scalar-lr1e-05` | 3 | 6.44 | 1 | 0.00 | 6.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-lozo-s0.0001-lr1e-07` | 2 | 2.44 | 1 | 0.00 | 2.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-lozo-s0.0001-lr1e-06` | 2 | 2.47 | 3 | 4.87 | 7.34 | Slurm job 475855 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-15b-lozo-s0.001-lr1e-07` | 2 | 2.44 | 1 | 0.00 | 2.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-lozo-s0.001-lr1e-06` | 2 | 2.44 | 1 | 0.00 | 2.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-es-s0.0005-lr0.0005` | 4 | 1.01 | 1 | 0.00 | 1.01 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-es-s0.0005-lr0.001` | 4 | 1.00 | 3 | 2.02 | 3.02 | Slurm job 478026 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-15b-es-s0.0005-lr0.002` | 4 | 1.01 | 1 | 0.00 | 1.01 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-es-s0.001-lr0.0005` | 4 | 1.01 | 1 | 0.00 | 1.01 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-es-s0.001-lr0.001` | 4 | 1.01 | 1 | 0.00 | 1.01 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-es-s0.001-lr0.002` | 4 | 1.01 | 1 | 0.00 | 1.01 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-es-s0.002-lr0.0005` | 4 | 1.01 | 1 | 0.00 | 1.01 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-es-s0.002-lr0.001` | 4 | 1.01 | 1 | 0.00 | 1.01 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-es-s0.002-lr0.002` | 4 | 1.01 | 1 | 0.00 | 1.01 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-snes-eta0.001` | 4 | 2.20 | 3 | 4.45 | 6.65 | Slurm job 479266 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-15b-snes-eta0.01` | 4 | 2.21 | 1 | 0.00 | 2.21 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-snes-eta0.1` | 4 | 2.21 | 1 | 0.00 | 2.21 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-snes-eta1` | 4 | 2.21 | 1 | 0.00 | 2.21 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-greedy` | 4 | 2.44 | 3 | 4.88 | 7.33 | Slurm job 482649 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-15b-sft-lr5e-06` | 4 | 0.81 | 1 | 0.00 | 0.81 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-sft-lr1e-05` | 4 | 0.81 | 1 | 0.00 | 0.81 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-15b-sft-lr2e-05` | 4 | 0.84 | 3 | 1.49 | 2.33 | Slurm job 490336 · selected setting, 2/2 additional allocations or runtimes available |

</details>

<details>
<summary>§6.5 SNLI 3B · 150.7 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-snli-3b-mezo-lr1e-07` | 2 | 3.20 | 3 | 5.92 | 9.12 | Slurm job 474326 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-3b-mezo-lr5e-07` | 2 | 2.99 | 1 | 0.00 | 2.99 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-mezo-lr1e-06` | 2 | 2.99 | 1 | 0.00 | 2.99 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-mezo-lr5e-06` | 2 | 2.99 | 1 | 0.00 | 2.99 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-mezo-lr1e-05` | 2 | 2.99 | 1 | 0.00 | 2.99 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-hizoo-lr1e-07` | 3 | 4.94 | 3 | 9.53 | 14.47 | Slurm job 474292 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-3b-hizoo-lr5e-07` | 3 | 4.79 | 1 | 0.00 | 4.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-hizoo-lr1e-06` | 3 | 4.79 | 1 | 0.00 | 4.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-hizoo-lr5e-06` | 3 | 4.79 | 1 | 0.00 | 4.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-hizoo-lr1e-05` | 3 | 4.79 | 1 | 0.00 | 4.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-hizoo-scalar-lr1e-07` | 3 | 4.32 | 3 | 8.52 | 12.83 | Slurm job 474329 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-3b-hizoo-scalar-lr5e-07` | 3 | 4.26 | 1 | 0.00 | 4.26 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-hizoo-scalar-lr1e-06` | 3 | 4.26 | 1 | 0.00 | 4.26 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-hizoo-scalar-lr5e-06` | 3 | 4.26 | 1 | 0.00 | 4.26 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-hizoo-scalar-lr1e-05` | 3 | 4.26 | 1 | 0.00 | 4.26 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-lozo-s0.0001-lr1e-07` | 2 | 3.08 | 1 | 0.00 | 3.08 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-lozo-s0.0001-lr1e-06` | 2 | 3.08 | 1 | 0.00 | 3.08 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-lozo-s0.001-lr1e-07` | 2 | 3.03 | 3 | 6.21 | 9.24 | Slurm job 475831 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-3b-lozo-s0.001-lr1e-06` | 2 | 3.08 | 1 | 0.00 | 3.08 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-es-s0.0005-lr0.0005` | 4 | 1.79 | 1 | 0.00 | 1.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-es-s0.0005-lr0.001` | 4 | 1.78 | 3 | 3.59 | 5.37 | Slurm job 478029 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-3b-es-s0.0005-lr0.002` | 4 | 1.79 | 1 | 0.00 | 1.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-es-s0.001-lr0.0005` | 4 | 1.79 | 1 | 0.00 | 1.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-es-s0.001-lr0.001` | 4 | 1.79 | 1 | 0.00 | 1.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-es-s0.001-lr0.002` | 4 | 1.79 | 1 | 0.00 | 1.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-es-s0.002-lr0.0005` | 4 | 1.79 | 1 | 0.00 | 1.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-es-s0.002-lr0.001` | 4 | 1.79 | 1 | 0.00 | 1.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-es-s0.002-lr0.002` | 4 | 1.79 | 1 | 0.00 | 1.79 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-snes-eta0.001` | 4 | 1.83 | 1 | 0.00 | 1.83 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-snes-eta0.01` | 4 | 1.83 | 3 | 3.67 | 5.50 | Slurm job 479238 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-3b-snes-eta0.1` | 4 | 1.83 | 1 | 0.00 | 1.83 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-snes-eta1` | 4 | 1.83 | 1 | 0.00 | 1.83 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-greedy` | 4 | 3.87 | 3 | 7.86 | 11.73 | Slurm job 482650 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-3b-sft-lr5e-06` | 4 | 1.07 | 3 | 1.99 | 3.06 | Slurm job 490173 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-snli-3b-sft-lr1e-05` | 4 | 1.07 | 1 | 0.00 | 1.07 | Median of 3 matched method allocations or logged runtimes |
| `s65-snli-3b-sft-lr2e-05` | 4 | 1.07 | 1 | 0.00 | 1.07 | Median of 3 matched method allocations or logged runtimes |

</details>

<details>
<summary>§6.5 SST-5 0.5B · 124.5 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-sst5-05b-mezo-lr1e-07` | 2 | 2.01 | 1 | 0.00 | 2.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-mezo-lr5e-07` | 2 | 2.01 | 1 | 0.00 | 2.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-mezo-lr1e-06` | 2 | 2.01 | 1 | 0.00 | 2.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-mezo-lr5e-06` | 2 | 2.01 | 1 | 0.00 | 2.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-mezo-lr1e-05` | 2 | 2.01 | 1 | 0.00 | 2.01 | Estimated from appendix training time and comparable monitoring overhead |
| Selected mezo setting after sweep | 2 | — | 2 | 4.01 | 4.01 | Two additional seeds priced at the method estimate |
| `s65-sst5-05b-hizoo-lr1e-07` | 3 | 4.41 | 1 | 0.00 | 4.41 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-hizoo-lr5e-07` | 3 | 4.41 | 1 | 0.00 | 4.41 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-hizoo-lr1e-06` | 3 | 4.41 | 1 | 0.00 | 4.41 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-hizoo-lr5e-06` | 3 | 4.41 | 1 | 0.00 | 4.41 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-hizoo-lr1e-05` | 3 | 4.41 | 1 | 0.00 | 4.41 | Estimated from appendix training time and comparable monitoring overhead |
| Selected hizoo setting after sweep | 3 | — | 2 | 8.82 | 8.82 | Two additional seeds priced at the method estimate |
| `s65-sst5-05b-hizoo-scalar-lr1e-07` | 3 | 4.08 | 1 | 0.00 | 4.08 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-hizoo-scalar-lr5e-07` | 3 | 4.08 | 1 | 0.00 | 4.08 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-hizoo-scalar-lr1e-06` | 3 | 4.08 | 1 | 0.00 | 4.08 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-hizoo-scalar-lr5e-06` | 3 | 4.08 | 1 | 0.00 | 4.08 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-hizoo-scalar-lr1e-05` | 3 | 4.08 | 1 | 0.00 | 4.08 | Estimated from appendix training time and comparable monitoring overhead |
| Selected hizoo_scalar setting after sweep | 3 | — | 2 | 8.17 | 8.17 | Two additional seeds priced at the method estimate |
| `s65-sst5-05b-lozo-s0.0001-lr1e-07` | 2 | 2.17 | 1 | 0.00 | 2.17 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-lozo-s0.0001-lr1e-06` | 2 | 2.17 | 1 | 0.00 | 2.17 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-lozo-s0.001-lr1e-07` | 2 | 2.17 | 1 | 0.00 | 2.17 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-lozo-s0.001-lr1e-06` | 2 | 2.17 | 1 | 0.00 | 2.17 | Estimated from appendix training time and comparable monitoring overhead |
| Selected lozo setting after sweep | 2 | — | 2 | 4.34 | 4.34 | Two additional seeds priced at the method estimate |
| `s65-sst5-05b-es-s0.0005-lr0.0005` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-es-s0.0005-lr0.001` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-es-s0.0005-lr0.002` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-es-s0.001-lr0.0005` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-es-s0.001-lr0.001` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-es-s0.001-lr0.002` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-es-s0.002-lr0.0005` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-es-s0.002-lr0.001` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-es-s0.002-lr0.002` | 4 | 1.32 | 1 | 0.00 | 1.32 | Estimated from appendix training time and comparable monitoring overhead |
| Selected es_yulu setting after sweep | 4 | — | 2 | 2.65 | 2.65 | Two additional seeds priced at the method estimate |
| `s65-sst5-05b-snes-eta0.001` | 4 | 1.43 | 1 | 0.00 | 1.43 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-snes-eta0.01` | 4 | 1.43 | 1 | 0.00 | 1.43 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-snes-eta0.1` | 4 | 1.43 | 1 | 0.00 | 1.43 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-05b-snes-eta1` | 4 | 1.43 | 1 | 0.00 | 1.43 | Estimated from appendix training time and comparable monitoring overhead |
| Selected snes_zscore setting after sweep | 4 | — | 2 | 2.85 | 2.85 | Two additional seeds priced at the method estimate |
| `s65-sst5-05b-greedy` | 4 | 3.93 | 3 | 7.87 | 11.80 | Estimated from appendix training time and comparable monitoring overhead · selected setting, 0/2 additional allocations or runtimes available |
| `s65-sst5-05b-sft-lr5e-06` | 4 | 0.63 | 3 | 1.24 | 1.87 | Slurm job 490166 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-05b-sft-lr1e-05` | 4 | 0.63 | 1 | 0.00 | 0.63 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-05b-sft-lr2e-05` | 4 | 0.63 | 1 | 0.00 | 0.63 | Median of 3 matched method allocations or logged runtimes |

</details>

<details>
<summary>§6.5 SST-5 1.5B · 193.6 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-sst5-15b-mezo-lr1e-07` | 2 | 3.49 | 1 | 0.00 | 3.49 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-mezo-lr5e-07` | 2 | 3.49 | 1 | 0.00 | 3.49 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-mezo-lr1e-06` | 2 | 3.49 | 1 | 0.00 | 3.49 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-mezo-lr5e-06` | 2 | 3.67 | 3 | 6.85 | 10.51 | Slurm job 471110 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-15b-mezo-lr1e-05` | 2 | 3.49 | 1 | 0.00 | 3.49 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-hizoo-lr1e-07` | 3 | 7.50 | 1 | 0.00 | 7.50 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-hizoo-lr5e-07` | 3 | 7.50 | 1 | 0.00 | 7.50 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-hizoo-lr1e-06` | 3 | 7.50 | 1 | 0.00 | 7.50 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-hizoo-lr5e-06` | 3 | 7.49 | 3 | 15.02 | 22.51 | Slurm job 470987 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-15b-hizoo-lr1e-05` | 3 | 7.50 | 1 | 0.00 | 7.50 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-hizoo-scalar-lr1e-07` | 3 | 6.68 | 1 | 0.00 | 6.68 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-hizoo-scalar-lr5e-07` | 3 | 6.68 | 1 | 0.00 | 6.68 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-hizoo-scalar-lr1e-06` | 3 | 6.68 | 1 | 0.00 | 6.68 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-hizoo-scalar-lr5e-06` | 3 | 6.66 | 3 | 13.61 | 20.27 | Slurm job 471017 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-15b-hizoo-scalar-lr1e-05` | 3 | 6.68 | 1 | 0.00 | 6.68 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-lozo-s0.0001-lr1e-07` | 2 | 3.14 | 1 | 0.00 | 3.14 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-15b-lozo-s0.0001-lr1e-06` | 2 | 3.14 | 1 | 0.00 | 3.14 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-15b-lozo-s0.001-lr1e-07` | 2 | 3.14 | 1 | 0.00 | 3.14 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-15b-lozo-s0.001-lr1e-06` | 2 | 3.14 | 1 | 0.00 | 3.14 | Estimated from appendix training time and comparable monitoring overhead |
| Selected lozo setting after sweep | 2 | — | 2 | 6.27 | 6.27 | Two additional seeds priced at the method estimate |
| `s65-sst5-15b-es-s0.0005-lr0.0005` | 4 | 1.72 | 1 | 0.00 | 1.72 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-es-s0.0005-lr0.001` | 4 | 1.72 | 1 | 0.00 | 1.72 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-es-s0.0005-lr0.002` | 4 | 1.72 | 3 | 3.44 | 5.16 | Slurm job 478137 · selected setting, 0/2 additional allocations or runtimes available |
| `s65-sst5-15b-es-s0.001-lr0.0005` | 4 | 1.72 | 1 | 0.00 | 1.72 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-es-s0.001-lr0.001` | 4 | 1.72 | 1 | 0.00 | 1.72 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-es-s0.001-lr0.002` | 4 | 1.72 | 1 | 0.00 | 1.72 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-es-s0.002-lr0.0005` | 4 | 1.72 | 1 | 0.00 | 1.72 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-es-s0.002-lr0.001` | 4 | 1.72 | 1 | 0.00 | 1.72 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-es-s0.002-lr0.002` | 4 | 1.72 | 1 | 0.00 | 1.72 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-snes-eta0.001` | 4 | 2.58 | 3 | 5.17 | 7.75 | Slurm job 479267 · selected setting, 0/2 additional allocations or runtimes available |
| `s65-sst5-15b-snes-eta0.01` | 4 | 2.58 | 1 | 0.00 | 2.58 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-snes-eta0.1` | 4 | 2.58 | 1 | 0.00 | 2.58 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-snes-eta1` | 4 | 2.58 | 1 | 0.00 | 2.58 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-15b-greedy` | 4 | 4.28 | 3 | 8.57 | 12.85 | Estimated from appendix training time and comparable monitoring overhead · selected setting, 0/2 additional allocations or runtimes available |
| `s65-sst5-15b-sft-lr5e-06` | 4 | 0.72 | 1 | 0.00 | 0.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-15b-sft-lr1e-05` | 4 | 0.74 | 3 | 1.32 | 2.06 | Slurm job 490279 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-15b-sft-lr2e-05` | 4 | 0.72 | 1 | 0.00 | 0.72 | Median of 3 matched method allocations or logged runtimes |

</details>

<details>
<summary>§6.5 SST-5 3B · 182.9 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-sst5-3b-mezo-lr1e-07` | 2 | 3.88 | 1 | 0.00 | 3.88 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-mezo-lr5e-07` | 2 | 3.88 | 1 | 0.00 | 3.88 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-mezo-lr1e-06` | 2 | 3.88 | 3 | 7.76 | 11.64 | Archived runtime, job 468741 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-3b-mezo-lr5e-06` | 2 | 3.88 | 1 | 0.00 | 3.88 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-mezo-lr1e-05` | 2 | 3.88 | 1 | 0.00 | 3.88 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-hizoo-lr1e-07` | 2 | 3.85 | 1 | 0.00 | 3.85 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-hizoo-lr5e-07` | 2 | 3.85 | 1 | 0.00 | 3.85 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-hizoo-lr1e-06` | 2 | 3.85 | 1 | 0.00 | 3.85 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-hizoo-lr5e-06` | 2 | 3.85 | 3 | 7.74 | 11.59 | Archived runtime, job 468798 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-3b-hizoo-lr1e-05` | 2 | 3.85 | 1 | 0.00 | 3.85 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-hizoo-scalar-lr1e-07` | 2 | 3.88 | 1 | 0.00 | 3.88 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-hizoo-scalar-lr5e-07` | 2 | 3.88 | 1 | 0.00 | 3.88 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-hizoo-scalar-lr1e-06` | 2 | 3.88 | 1 | 0.00 | 3.88 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-hizoo-scalar-lr5e-06` | 2 | 3.86 | 3 | 7.76 | 11.62 | Archived runtime, job 468734 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-3b-hizoo-scalar-lr1e-05` | 2 | 3.88 | 1 | 0.00 | 3.88 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-lozo-s0.0001-lr1e-07` | 2 | 3.86 | 1 | 0.00 | 3.86 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-3b-lozo-s0.0001-lr1e-06` | 2 | 3.86 | 1 | 0.00 | 3.86 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-3b-lozo-s0.001-lr1e-07` | 2 | 3.86 | 1 | 0.00 | 3.86 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-sst5-3b-lozo-s0.001-lr1e-06` | 2 | 3.86 | 1 | 0.00 | 3.86 | Estimated from appendix training time and comparable monitoring overhead |
| Selected lozo setting after sweep | 2 | — | 2 | 7.73 | 7.73 | Two additional seeds priced at the method estimate |
| `s65-sst5-3b-es-s0.0005-lr0.0005` | 4 | 3.07 | 1 | 0.00 | 3.07 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-es-s0.0005-lr0.001` | 4 | 3.07 | 1 | 0.00 | 3.07 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-es-s0.0005-lr0.002` | 4 | 3.07 | 1 | 0.00 | 3.07 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-es-s0.001-lr0.0005` | 4 | 3.07 | 1 | 0.00 | 3.07 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-es-s0.001-lr0.001` | 4 | 3.07 | 1 | 0.00 | 3.07 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-es-s0.001-lr0.002` | 4 | 3.07 | 3 | 6.14 | 9.20 | Slurm job 478116 · selected setting, 0/2 additional allocations or runtimes available |
| `s65-sst5-3b-es-s0.002-lr0.0005` | 4 | 3.07 | 1 | 0.00 | 3.07 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-es-s0.002-lr0.001` | 4 | 3.07 | 1 | 0.00 | 3.07 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-es-s0.002-lr0.002` | 4 | 3.07 | 1 | 0.00 | 3.07 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-snes-eta0.001` | 4 | 3.20 | 1 | 0.00 | 3.20 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-snes-eta0.01` | 4 | 3.20 | 3 | 6.39 | 9.59 | Slurm job 479274 · selected setting, 0/2 additional allocations or runtimes available |
| `s65-sst5-3b-snes-eta0.1` | 4 | 3.20 | 1 | 0.00 | 3.20 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-snes-eta1` | 4 | 3.20 | 1 | 0.00 | 3.20 | Median of 1 matched method allocations or logged runtimes |
| `s65-sst5-3b-greedy` | 4 | 6.93 | 3 | 13.86 | 20.80 | Estimated from appendix training time and comparable monitoring overhead · selected setting, 0/2 additional allocations or runtimes available |
| `s65-sst5-3b-sft-lr5e-06` | 4 | 0.95 | 1 | 0.00 | 0.95 | Median of 3 matched method allocations or logged runtimes |
| `s65-sst5-3b-sft-lr1e-05` | 4 | 0.95 | 3 | 1.88 | 2.83 | Slurm job 490304 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-sst5-3b-sft-lr2e-05` | 4 | 0.95 | 1 | 0.00 | 0.95 | Median of 3 matched method allocations or logged runtimes |

</details>

<details>
<summary>§6.5 TREC 0.5B · 147.3 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-trec-05b-mezo-lr1e-07` | 2 | 2.51 | 1 | 0.00 | 2.51 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-mezo-lr5e-07` | 2 | 2.51 | 1 | 0.00 | 2.51 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-mezo-lr1e-06` | 2 | 2.58 | 3 | 4.98 | 7.55 | Slurm job 474558 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-05b-mezo-lr5e-06` | 2 | 2.51 | 1 | 0.00 | 2.51 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-mezo-lr1e-05` | 2 | 2.51 | 1 | 0.00 | 2.51 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-hizoo-lr1e-07` | 3 | 5.10 | 1 | 0.00 | 5.10 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-hizoo-lr5e-07` | 3 | 5.10 | 1 | 0.00 | 5.10 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-hizoo-lr1e-06` | 3 | 5.10 | 3 | 10.33 | 15.43 | Slurm job 474443 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-05b-hizoo-lr5e-06` | 3 | 5.10 | 1 | 0.00 | 5.10 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-hizoo-lr1e-05` | 3 | 5.10 | 1 | 0.00 | 5.10 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-hizoo-scalar-lr1e-07` | 3 | 4.64 | 1 | 0.00 | 4.64 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-hizoo-scalar-lr5e-07` | 3 | 4.64 | 1 | 0.00 | 4.64 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-hizoo-scalar-lr1e-06` | 3 | 4.57 | 3 | 9.36 | 13.93 | Slurm job 474460 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-05b-hizoo-scalar-lr5e-06` | 3 | 4.64 | 1 | 0.00 | 4.64 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-hizoo-scalar-lr1e-05` | 3 | 4.64 | 1 | 0.00 | 4.64 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-lozo-s0.0001-lr1e-07` | 2 | 2.62 | 1 | 0.00 | 2.62 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-lozo-s0.0001-lr1e-06` | 2 | 2.68 | 3 | 5.19 | 7.87 | Slurm job 475845 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-05b-lozo-s0.001-lr1e-07` | 2 | 2.62 | 1 | 0.00 | 2.62 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-lozo-s0.001-lr1e-06` | 2 | 2.62 | 1 | 0.00 | 2.62 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-es-s0.0005-lr0.0005` | 4 | 1.59 | 1 | 0.00 | 1.59 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-es-s0.0005-lr0.001` | 4 | 1.59 | 3 | 3.18 | 4.77 | Slurm job 478038 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-05b-es-s0.0005-lr0.002` | 4 | 1.59 | 1 | 0.00 | 1.59 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-es-s0.001-lr0.0005` | 4 | 1.59 | 1 | 0.00 | 1.59 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-es-s0.001-lr0.001` | 4 | 1.59 | 1 | 0.00 | 1.59 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-es-s0.001-lr0.002` | 4 | 1.59 | 1 | 0.00 | 1.59 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-es-s0.002-lr0.0005` | 4 | 1.59 | 1 | 0.00 | 1.59 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-es-s0.002-lr0.001` | 4 | 1.59 | 1 | 0.00 | 1.59 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-es-s0.002-lr0.002` | 4 | 1.59 | 1 | 0.00 | 1.59 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-snes-eta0.001` | 4 | 1.70 | 1 | 0.00 | 1.70 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-snes-eta0.01` | 4 | 1.66 | 3 | 3.42 | 5.08 | Slurm job 479038 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-05b-snes-eta0.1` | 4 | 1.70 | 1 | 0.00 | 1.70 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-snes-eta1` | 4 | 1.70 | 1 | 0.00 | 1.70 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-greedy` | 4 | 4.92 | 3 | 10.39 | 15.31 | Slurm job 482651 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-05b-sft-lr5e-06` | 4 | 0.54 | 1 | 0.00 | 0.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-sft-lr1e-05` | 4 | 0.54 | 1 | 0.00 | 0.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-05b-sft-lr2e-05` | 4 | 0.54 | 3 | 1.02 | 1.56 | Slurm job 490331 · selected setting, 2/2 additional allocations or runtimes available |

</details>

<details>
<summary>§6.5 TREC 1.5B · 99.9 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-trec-15b-mezo-lr1e-07` | 2 | 1.52 | 1 | 0.00 | 1.52 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-mezo-lr5e-07` | 2 | 1.52 | 1 | 0.00 | 1.52 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-mezo-lr1e-06` | 2 | 1.52 | 1 | 0.00 | 1.52 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-mezo-lr5e-06` | 2 | 1.52 | 1 | 0.00 | 1.52 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-mezo-lr1e-05` | 2 | 1.52 | 1 | 0.00 | 1.52 | Estimated from appendix training time and comparable monitoring overhead |
| Selected mezo setting after sweep | 2 | — | 2 | 3.04 | 3.04 | Two additional seeds priced at the method estimate |
| `s65-trec-15b-hizoo-lr1e-07` | 3 | 3.77 | 1 | 0.00 | 3.77 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-hizoo-lr5e-07` | 3 | 3.77 | 1 | 0.00 | 3.77 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-hizoo-lr1e-06` | 3 | 3.77 | 1 | 0.00 | 3.77 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-hizoo-lr5e-06` | 3 | 3.77 | 1 | 0.00 | 3.77 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-hizoo-lr1e-05` | 3 | 3.77 | 1 | 0.00 | 3.77 | Estimated from appendix training time and comparable monitoring overhead |
| Selected hizoo setting after sweep | 3 | — | 2 | 7.53 | 7.53 | Two additional seeds priced at the method estimate |
| `s65-trec-15b-hizoo-scalar-lr1e-07` | 3 | 3.66 | 1 | 0.00 | 3.66 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-hizoo-scalar-lr5e-07` | 3 | 3.66 | 1 | 0.00 | 3.66 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-hizoo-scalar-lr1e-06` | 3 | 3.66 | 1 | 0.00 | 3.66 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-hizoo-scalar-lr5e-06` | 3 | 3.66 | 1 | 0.00 | 3.66 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-hizoo-scalar-lr1e-05` | 3 | 3.66 | 1 | 0.00 | 3.66 | Estimated from appendix training time and comparable monitoring overhead |
| Selected hizoo_scalar setting after sweep | 3 | — | 2 | 7.32 | 7.32 | Two additional seeds priced at the method estimate |
| `s65-trec-15b-lozo-s0.0001-lr1e-07` | 2 | 1.49 | 1 | 0.00 | 1.49 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-lozo-s0.0001-lr1e-06` | 2 | 1.49 | 1 | 0.00 | 1.49 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-lozo-s0.001-lr1e-07` | 2 | 1.49 | 1 | 0.00 | 1.49 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-lozo-s0.001-lr1e-06` | 2 | 1.49 | 1 | 0.00 | 1.49 | Estimated from appendix training time and comparable monitoring overhead |
| Selected lozo setting after sweep | 2 | — | 2 | 2.98 | 2.98 | Two additional seeds priced at the method estimate |
| `s65-trec-15b-es-s0.0005-lr0.0005` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-es-s0.0005-lr0.001` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-es-s0.0005-lr0.002` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-es-s0.001-lr0.0005` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-es-s0.001-lr0.001` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-es-s0.001-lr0.002` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-es-s0.002-lr0.0005` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-es-s0.002-lr0.001` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-es-s0.002-lr0.002` | 4 | 1.01 | 1 | 0.00 | 1.01 | Estimated from appendix training time and comparable monitoring overhead |
| Selected es_yulu setting after sweep | 4 | — | 2 | 2.02 | 2.02 | Two additional seeds priced at the method estimate |
| `s65-trec-15b-snes-eta0.001` | 4 | 1.07 | 1 | 0.00 | 1.07 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-snes-eta0.01` | 4 | 1.07 | 1 | 0.00 | 1.07 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-snes-eta0.1` | 4 | 1.07 | 1 | 0.00 | 1.07 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-snes-eta1` | 4 | 1.07 | 1 | 0.00 | 1.07 | Estimated from appendix training time and comparable monitoring overhead |
| Selected snes_zscore setting after sweep | 4 | — | 2 | 2.15 | 2.15 | Two additional seeds priced at the method estimate |
| `s65-trec-15b-greedy` | 4 | 2.39 | 3 | 4.79 | 7.18 | Estimated from appendix training time and comparable monitoring overhead · selected setting, 0/2 additional allocations or runtimes available |
| `s65-trec-15b-sft-lr5e-06` | 4 | 0.73 | 1 | 0.00 | 0.73 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-sft-lr1e-05` | 4 | 0.73 | 1 | 0.00 | 0.73 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-trec-15b-sft-lr2e-05` | 4 | 0.73 | 1 | 0.00 | 0.73 | Estimated from appendix training time and comparable monitoring overhead |
| Selected sft setting after sweep | 4 | — | 2 | 1.46 | 1.46 | Two additional seeds priced at the method estimate |

</details>

<details>
<summary>§6.5 TREC 3B · 122.7 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-trec-3b-mezo-lr1e-07` | 2 | 2.36 | 1 | 0.00 | 2.36 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-mezo-lr5e-07` | 2 | 2.36 | 1 | 0.00 | 2.36 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-mezo-lr1e-06` | 2 | 2.36 | 3 | 4.83 | 7.19 | Slurm job 474560 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-3b-mezo-lr5e-06` | 2 | 2.36 | 1 | 0.00 | 2.36 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-mezo-lr1e-05` | 2 | 2.36 | 1 | 0.00 | 2.36 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-hizoo-lr1e-07` | 3 | 4.06 | 1 | 0.00 | 4.06 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-hizoo-lr5e-07` | 3 | 4.06 | 1 | 0.00 | 4.06 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-hizoo-lr1e-06` | 3 | 4.06 | 3 | 8.00 | 12.06 | Slurm job 474448 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-3b-hizoo-lr5e-06` | 3 | 4.06 | 1 | 0.00 | 4.06 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-hizoo-lr1e-05` | 3 | 4.06 | 1 | 0.00 | 4.06 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-hizoo-scalar-lr1e-07` | 3 | 3.44 | 1 | 0.00 | 3.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-hizoo-scalar-lr5e-07` | 3 | 3.44 | 1 | 0.00 | 3.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-hizoo-scalar-lr1e-06` | 3 | 3.36 | 3 | 6.98 | 10.34 | Slurm job 474510 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-3b-hizoo-scalar-lr5e-06` | 3 | 3.44 | 1 | 0.00 | 3.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-hizoo-scalar-lr1e-05` | 3 | 3.44 | 1 | 0.00 | 3.44 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-lozo-s0.0001-lr1e-07` | 2 | 2.52 | 1 | 0.00 | 2.52 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-lozo-s0.0001-lr1e-06` | 2 | 2.53 | 3 | 5.03 | 7.56 | Slurm job 475834 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-3b-lozo-s0.001-lr1e-07` | 2 | 2.52 | 1 | 0.00 | 2.52 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-lozo-s0.001-lr1e-06` | 2 | 2.52 | 1 | 0.00 | 2.52 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-es-s0.0005-lr0.0005` | 4 | 1.45 | 1 | 0.00 | 1.45 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-es-s0.0005-lr0.001` | 4 | 1.45 | 1 | 0.00 | 1.45 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-es-s0.0005-lr0.002` | 4 | 1.45 | 1 | 0.00 | 1.45 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-es-s0.001-lr0.0005` | 4 | 1.45 | 1 | 0.00 | 1.45 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-es-s0.001-lr0.001` | 4 | 1.45 | 1 | 0.00 | 1.45 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-es-s0.001-lr0.002` | 4 | 1.47 | 3 | 2.89 | 4.36 | Slurm job 478118 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-3b-es-s0.002-lr0.0005` | 4 | 1.45 | 1 | 0.00 | 1.45 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-es-s0.002-lr0.001` | 4 | 1.45 | 1 | 0.00 | 1.45 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-es-s0.002-lr0.002` | 4 | 1.45 | 1 | 0.00 | 1.45 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-snes-eta0.001` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-snes-eta0.01` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-snes-eta0.1` | 4 | 1.54 | 3 | 3.07 | 4.61 | Slurm job 479233 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-3b-snes-eta1` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-greedy` | 4 | 3.16 | 3 | 6.32 | 9.47 | Slurm job 482652 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-3b-sft-lr5e-06` | 4 | 0.77 | 1 | 0.00 | 0.77 | Median of 3 matched method allocations or logged runtimes |
| `s65-trec-3b-sft-lr1e-05` | 4 | 0.77 | 3 | 1.55 | 2.33 | Slurm job 490309 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-trec-3b-sft-lr2e-05` | 4 | 0.77 | 1 | 0.00 | 0.77 | Median of 3 matched method allocations or logged runtimes |

</details>

<details>
<summary>§6.5 COPA 0.5B · 136.9 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-copa-05b-mezo-lr1e-07` | 2 | 2.51 | 1 | 0.00 | 2.51 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-mezo-lr5e-07` | 2 | 2.51 | 1 | 0.00 | 2.51 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-mezo-lr1e-06` | 2 | 2.51 | 1 | 0.00 | 2.51 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-mezo-lr5e-06` | 2 | 2.51 | 1 | 0.00 | 2.51 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-mezo-lr1e-05` | 2 | 2.75 | 3 | 4.93 | 7.68 | Slurm job 474958 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-05b-hizoo-lr1e-07` | 3 | 4.29 | 1 | 0.00 | 4.29 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-hizoo-lr5e-07` | 3 | 4.29 | 1 | 0.00 | 4.29 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-hizoo-lr1e-06` | 3 | 4.29 | 1 | 0.00 | 4.29 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-hizoo-lr5e-06` | 3 | 4.29 | 1 | 0.00 | 4.29 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-hizoo-lr1e-05` | 3 | 4.34 | 3 | 8.51 | 12.85 | Slurm job 474849 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-05b-hizoo-scalar-lr1e-07` | 3 | 3.72 | 1 | 0.00 | 3.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-hizoo-scalar-lr5e-07` | 3 | 3.72 | 1 | 0.00 | 3.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-hizoo-scalar-lr1e-06` | 3 | 3.72 | 1 | 0.00 | 3.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-hizoo-scalar-lr5e-06` | 3 | 3.72 | 1 | 0.00 | 3.72 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-hizoo-scalar-lr1e-05` | 3 | 3.84 | 3 | 7.37 | 11.21 | Slurm job 474880 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-05b-lozo-s0.0001-lr1e-07` | 2 | 2.58 | 1 | 0.00 | 2.58 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-lozo-s0.0001-lr1e-06` | 2 | 2.66 | 3 | 5.07 | 7.73 | Slurm job 475844 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-05b-lozo-s0.001-lr1e-07` | 2 | 2.58 | 1 | 0.00 | 2.58 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-lozo-s0.001-lr1e-06` | 2 | 2.58 | 1 | 0.00 | 2.58 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-es-s0.0005-lr0.0005` | 4 | 1.61 | 3 | 3.20 | 4.81 | Slurm job 478775 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-05b-es-s0.0005-lr0.001` | 4 | 1.60 | 1 | 0.00 | 1.60 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-es-s0.0005-lr0.002` | 4 | 1.60 | 1 | 0.00 | 1.60 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-es-s0.001-lr0.0005` | 4 | 1.60 | 1 | 0.00 | 1.60 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-es-s0.001-lr0.001` | 4 | 1.60 | 1 | 0.00 | 1.60 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-es-s0.001-lr0.002` | 4 | 1.60 | 1 | 0.00 | 1.60 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-es-s0.002-lr0.0005` | 4 | 1.60 | 1 | 0.00 | 1.60 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-es-s0.002-lr0.001` | 4 | 1.60 | 1 | 0.00 | 1.60 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-es-s0.002-lr0.002` | 4 | 1.60 | 1 | 0.00 | 1.60 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-snes-eta0.001` | 4 | 1.71 | 1 | 0.00 | 1.71 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-snes-eta0.01` | 4 | 1.71 | 1 | 0.00 | 1.71 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-snes-eta0.1` | 4 | 1.71 | 3 | 3.43 | 5.14 | Slurm job 479065 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-05b-snes-eta1` | 4 | 1.71 | 1 | 0.00 | 1.71 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-greedy` | 4 | 5.70 | 3 | 9.75 | 15.45 | Slurm job 482653 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-05b-sft-lr5e-06` | 4 | 0.87 | 1 | 0.00 | 0.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-sft-lr1e-05` | 4 | 0.87 | 1 | 0.00 | 0.87 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-05b-sft-lr2e-05` | 4 | 0.87 | 3 | 1.65 | 2.52 | Slurm job 490176 · selected setting, 2/2 additional allocations or runtimes available |

</details>

<details>
<summary>§6.5 COPA 1.5B · 107.8 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-copa-15b-mezo-lr1e-07` | 2 | 1.67 | 1 | 0.00 | 1.67 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-mezo-lr5e-07` | 2 | 1.67 | 1 | 0.00 | 1.67 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-mezo-lr1e-06` | 2 | 1.67 | 1 | 0.00 | 1.67 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-mezo-lr5e-06` | 2 | 1.67 | 1 | 0.00 | 1.67 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-mezo-lr1e-05` | 2 | 1.67 | 1 | 0.00 | 1.67 | Estimated from appendix training time and comparable monitoring overhead |
| Selected mezo setting after sweep | 2 | — | 2 | 3.34 | 3.34 | Two additional seeds priced at the method estimate |
| `s65-copa-15b-hizoo-lr1e-07` | 3 | 4.00 | 1 | 0.00 | 4.00 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-hizoo-lr5e-07` | 3 | 4.00 | 1 | 0.00 | 4.00 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-hizoo-lr1e-06` | 3 | 4.00 | 1 | 0.00 | 4.00 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-hizoo-lr5e-06` | 3 | 4.00 | 1 | 0.00 | 4.00 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-hizoo-lr1e-05` | 3 | 4.00 | 1 | 0.00 | 4.00 | Estimated from appendix training time and comparable monitoring overhead |
| Selected hizoo setting after sweep | 3 | — | 2 | 7.99 | 7.99 | Two additional seeds priced at the method estimate |
| `s65-copa-15b-hizoo-scalar-lr1e-07` | 3 | 3.89 | 1 | 0.00 | 3.89 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-hizoo-scalar-lr5e-07` | 3 | 3.89 | 1 | 0.00 | 3.89 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-hizoo-scalar-lr1e-06` | 3 | 3.89 | 1 | 0.00 | 3.89 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-hizoo-scalar-lr5e-06` | 3 | 3.89 | 1 | 0.00 | 3.89 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-hizoo-scalar-lr1e-05` | 3 | 3.89 | 1 | 0.00 | 3.89 | Estimated from appendix training time and comparable monitoring overhead |
| Selected hizoo_scalar setting after sweep | 3 | — | 2 | 7.79 | 7.79 | Two additional seeds priced at the method estimate |
| `s65-copa-15b-lozo-s0.0001-lr1e-07` | 2 | 1.62 | 1 | 0.00 | 1.62 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-lozo-s0.0001-lr1e-06` | 2 | 1.62 | 1 | 0.00 | 1.62 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-lozo-s0.001-lr1e-07` | 2 | 1.62 | 1 | 0.00 | 1.62 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-lozo-s0.001-lr1e-06` | 2 | 1.62 | 1 | 0.00 | 1.62 | Estimated from appendix training time and comparable monitoring overhead |
| Selected lozo setting after sweep | 2 | — | 2 | 3.24 | 3.24 | Two additional seeds priced at the method estimate |
| `s65-copa-15b-es-s0.0005-lr0.0005` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-es-s0.0005-lr0.001` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-es-s0.0005-lr0.002` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-es-s0.001-lr0.0005` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-es-s0.001-lr0.001` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-es-s0.001-lr0.002` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-es-s0.002-lr0.0005` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-es-s0.002-lr0.001` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-es-s0.002-lr0.002` | 4 | 1.12 | 1 | 0.00 | 1.12 | Estimated from appendix training time and comparable monitoring overhead |
| Selected es_yulu setting after sweep | 4 | — | 2 | 2.24 | 2.24 | Two additional seeds priced at the method estimate |
| `s65-copa-15b-snes-eta0.001` | 4 | 1.17 | 1 | 0.00 | 1.17 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-snes-eta0.01` | 4 | 1.17 | 1 | 0.00 | 1.17 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-snes-eta0.1` | 4 | 1.17 | 1 | 0.00 | 1.17 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-snes-eta1` | 4 | 1.17 | 1 | 0.00 | 1.17 | Estimated from appendix training time and comparable monitoring overhead |
| Selected snes_zscore setting after sweep | 4 | — | 2 | 2.35 | 2.35 | Two additional seeds priced at the method estimate |
| `s65-copa-15b-greedy` | 4 | 2.65 | 3 | 5.29 | 7.94 | Estimated from appendix training time and comparable monitoring overhead · selected setting, 0/2 additional allocations or runtimes available |
| `s65-copa-15b-sft-lr5e-06` | 4 | 0.77 | 1 | 0.00 | 0.77 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-sft-lr1e-05` | 4 | 0.77 | 1 | 0.00 | 0.77 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-15b-sft-lr2e-05` | 4 | 0.77 | 1 | 0.00 | 0.77 | Estimated from appendix training time and comparable monitoring overhead |
| Selected sft setting after sweep | 4 | — | 2 | 1.54 | 1.54 | Two additional seeds priced at the method estimate |

</details>

<details>
<summary>§6.5 COPA 3B · 140.4 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-copa-3b-mezo-lr1e-07` | 2 | 2.61 | 1 | 0.00 | 2.61 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-mezo-lr5e-07` | 2 | 2.61 | 1 | 0.00 | 2.61 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-mezo-lr1e-06` | 2 | 2.61 | 1 | 0.00 | 2.61 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-mezo-lr5e-06` | 2 | 2.66 | 3 | 5.18 | 7.84 | Slurm job 474957 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-3b-mezo-lr1e-05` | 2 | 2.61 | 1 | 0.00 | 2.61 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-hizoo-lr1e-07` | 3 | 4.38 | 1 | 0.00 | 4.38 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-3b-hizoo-lr5e-07` | 3 | 4.38 | 1 | 0.00 | 4.38 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-3b-hizoo-lr1e-06` | 3 | 4.38 | 1 | 0.00 | 4.38 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-3b-hizoo-lr5e-06` | 3 | 4.38 | 1 | 0.00 | 4.38 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-3b-hizoo-lr1e-05` | 3 | 4.38 | 1 | 0.00 | 4.38 | Estimated from appendix training time and comparable monitoring overhead |
| Selected hizoo setting after sweep | 3 | — | 2 | 8.76 | 8.76 | Two additional seeds priced at the method estimate |
| `s65-copa-3b-hizoo-scalar-lr1e-07` | 3 | 3.74 | 1 | 0.00 | 3.74 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-hizoo-scalar-lr5e-07` | 3 | 3.74 | 1 | 0.00 | 3.74 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-hizoo-scalar-lr1e-06` | 3 | 3.74 | 1 | 0.00 | 3.74 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-hizoo-scalar-lr5e-06` | 3 | 3.74 | 3 | 7.56 | 11.30 | Slurm job 474852 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-3b-hizoo-scalar-lr1e-05` | 3 | 3.74 | 1 | 0.00 | 3.74 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-lozo-s0.0001-lr1e-07` | 2 | 2.83 | 1 | 0.00 | 2.83 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-3b-lozo-s0.0001-lr1e-06` | 2 | 2.83 | 1 | 0.00 | 2.83 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-3b-lozo-s0.001-lr1e-07` | 2 | 2.83 | 1 | 0.00 | 2.83 | Estimated from appendix training time and comparable monitoring overhead |
| `s65-copa-3b-lozo-s0.001-lr1e-06` | 2 | 2.83 | 1 | 0.00 | 2.83 | Estimated from appendix training time and comparable monitoring overhead |
| Selected lozo setting after sweep | 2 | — | 2 | 5.65 | 5.65 | Two additional seeds priced at the method estimate |
| `s65-copa-3b-es-s0.0005-lr0.0005` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-es-s0.0005-lr0.001` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-es-s0.0005-lr0.002` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-es-s0.001-lr0.0005` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-es-s0.001-lr0.001` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-es-s0.001-lr0.002` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-es-s0.002-lr0.0005` | 4 | 1.55 | 3 | 3.08 | 4.63 | Slurm job 478743 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-3b-es-s0.002-lr0.001` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-es-s0.002-lr0.002` | 4 | 1.54 | 1 | 0.00 | 1.54 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-snes-eta0.001` | 4 | 1.76 | 1 | 0.00 | 1.76 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-snes-eta0.01` | 4 | 1.76 | 1 | 0.00 | 1.76 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-snes-eta0.1` | 4 | 1.76 | 3 | 3.51 | 5.27 | Slurm job 479236 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-3b-snes-eta1` | 4 | 1.76 | 1 | 0.00 | 1.76 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-greedy` | 4 | 7.77 | 3 | 6.28 | 14.05 | Archived runtime, job 482654 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-3b-sft-lr5e-06` | 4 | 1.35 | 3 | 2.68 | 4.02 | Slurm job 490172 · selected setting, 2/2 additional allocations or runtimes available |
| `s65-copa-3b-sft-lr1e-05` | 4 | 1.35 | 1 | 0.00 | 1.35 | Median of 3 matched method allocations or logged runtimes |
| `s65-copa-3b-sft-lr2e-05` | 4 | 1.35 | 1 | 0.00 | 1.35 | Median of 3 matched method allocations or logged runtimes |

</details>

<details>
<summary>Held-out · SNLI 0.5B · 0.4 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-heldout-snli-05b-mezo` | 1 | 0.02 | 3 | 0.05 | 0.07 | Slurm job 530918 · 2/2 additional runs timed |
| `s65-heldout-snli-05b-hizoo` | 1 | 0.02 | 3 | 0.05 | 0.07 | Slurm job 530921 · 2/2 additional runs timed |
| `s65-heldout-snli-05b-hizoo-scalar` | 1 | 0.03 | 3 | 0.05 | 0.07 | Slurm job 530952 · 2/2 additional runs timed |
| `s65-heldout-snli-05b-lozo` | 1 | 0.02 | 3 | 0.05 | 0.07 | Slurm job 530970 · 2/2 additional runs timed |
| `s65-heldout-snli-05b-es-yulu` | 1 | 0.02 | 3 | 0.04 | 0.07 | Slurm job 531000 · 2/2 additional runs timed |
| `s65-heldout-snli-05b-snes-zscore` | 1 | 0.02 | 3 | 0.04 | 0.07 | Slurm job 531015 · 2/2 additional runs timed |
| `s65-heldout-snli-05b-pretrained` | 1 | 0.02 | 1 | 0.00 | 0.02 | Slurm job 531078 |

</details>

<details>
<summary>Held-out · SNLI 1.5B · 0.4 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-heldout-snli-15b-mezo` | 1 | 0.02 | 3 | 0.05 | 0.07 | Slurm job 531084 · 2/2 additional runs timed |
| `s65-heldout-snli-15b-hizoo` | 1 | 0.03 | 1 | 0.00 | 0.03 | Slurm job 531293 |
| `s65-heldout-snli-15b-hizoo-scalar` | 1 | 0.03 | 3 | 0.05 | 0.08 | Slurm job 531295 · 2/2 additional runs timed |
| `s65-heldout-snli-15b-lozo` | 1 | 0.03 | 3 | 0.05 | 0.08 | Slurm job 531306 · 2/2 additional runs timed |
| `s65-heldout-snli-15b-es-yulu` | 1 | 0.02 | 3 | 0.05 | 0.07 | Slurm job 531310 · 2/2 additional runs timed |
| `s65-heldout-snli-15b-snes-zscore` | 1 | 0.03 | 1 | 0.00 | 0.03 | Slurm job 531319 |
| `s65-heldout-snli-15b-pretrained` | 1 | 0.03 | 1 | 0.00 | 0.03 | Slurm job 531320 |

</details>

<details>
<summary>Held-out · SNLI 3B · 0.6 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-heldout-snli-3b-mezo` | 1 | 0.03 | 3 | 0.06 | 0.09 | Slurm job 531321 · 2/2 additional runs timed |
| `s65-heldout-snli-3b-hizoo` | 1 | 0.03 | 3 | 0.06 | 0.09 | Slurm job 531530 · 2/2 additional runs timed |
| `s65-heldout-snli-3b-hizoo-scalar` | 1 | 0.03 | 3 | 0.06 | 0.09 | Slurm job 531338 · 2/2 additional runs timed |
| `s65-heldout-snli-3b-lozo` | 1 | 0.03 | 3 | 0.06 | 0.09 | Slurm job 531376 · 2/2 additional runs timed |
| `s65-heldout-snli-3b-es-yulu` | 1 | 0.03 | 3 | 0.06 | 0.09 | Slurm job 531380 · 2/2 additional runs timed |
| `s65-heldout-snli-3b-snes-zscore` | 1 | 0.03 | 3 | 0.06 | 0.09 | Slurm job 531556 · 2/2 additional runs timed |
| `s65-heldout-snli-3b-pretrained` | 1 | 0.03 | 1 | 0.00 | 0.03 | Slurm job 531510 |

</details>

<details>
<summary>Held-out · TREC 0.5B · 0.4 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-heldout-trec-05b-mezo` | 1 | 0.02 | 3 | 0.04 | 0.06 | Slurm job 530611 · 2/2 additional runs timed |
| `s65-heldout-trec-05b-hizoo` | 1 | 0.02 | 3 | 0.04 | 0.07 | Slurm job 531513 · 2/2 additional runs timed |
| `s65-heldout-trec-05b-hizoo-scalar` | 1 | 0.02 | 3 | 0.04 | 0.07 | Slurm job 531516 · 2/2 additional runs timed |
| `s65-heldout-trec-05b-lozo` | 1 | 0.02 | 3 | 0.04 | 0.06 | Slurm job 531519 · 2/2 additional runs timed |
| `s65-heldout-trec-05b-es-yulu` | 1 | 0.02 | 3 | 0.04 | 0.06 | Slurm job 531523 · 2/2 additional runs timed |
| `s65-heldout-trec-05b-snes-zscore` | 1 | 0.02 | 3 | 0.04 | 0.06 | Slurm job 531527 · 2/2 additional runs timed |
| `s65-heldout-trec-05b-pretrained` | 1 | 0.02 | 1 | 0.00 | 0.02 | Slurm job 531562 |

</details>

<details>
<summary>Held-out · TREC 3B · 0.5 GPU-hours</summary>

| Recipe | GPUs | First GPU-hours | Runs | Extra GPU-hours | Total GPU-hours | Timing basis |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `s65-heldout-trec-3b-mezo` | 1 | 0.02 | 3 | 0.05 | 0.08 | Slurm job 531563 · 2/2 additional runs timed |
| `s65-heldout-trec-3b-hizoo` | 1 | 0.03 | 3 | 0.05 | 0.08 | Slurm job 531580 · 2/2 additional runs timed |
| `s65-heldout-trec-3b-hizoo-scalar` | 1 | 0.03 | 3 | 0.05 | 0.08 | Slurm job 531600 · 2/2 additional runs timed |
| `s65-heldout-trec-3b-lozo` | 1 | 0.03 | 3 | 0.05 | 0.08 | Slurm job 531623 · 2/2 additional runs timed |
| `s65-heldout-trec-3b-es-yulu` | 1 | 0.02 | 3 | 0.05 | 0.08 | Slurm job 531649 · 2/2 additional runs timed |
| `s65-heldout-trec-3b-snes-zscore` | 1 | 0.03 | 3 | 0.05 | 0.08 | Slurm job 531667 · 2/2 additional runs timed |
| `s65-heldout-trec-3b-pretrained` | 1 | 0.03 | 1 | 0.00 | 0.03 | Slurm job 531692 |

</details>

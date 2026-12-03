# §6.1 Objectives and Gradient Estimators

[Experiment index](../README.md) · [Run instructions](../README.md#run-a-configuration) · [Recorded runs](../DATASET.md)

| Comparison | Recipe IDs and configurations | Recorded results |
| --- | --- | --- |
| Objective planes | `s61-plane-…` · [planes](6.1-planes.yaml) | [Plane arrays](reference/) with axes, first 16 prompts, and all prompts |
| Random directions, proxies, and ties | `s61-probe-…` · [probes](6.1-probes.yaml) | [Random directions](reference/random-directions.csv), [proxy pairs](reference/proxy-directions.csv), [minibatch statistics](reference/probe-minibatches.csv), and [COPA plane pairs](reference/) |
| TREC MeZO and minibatch training | `s61-trec-…` · [MeZO](6.1-trec-mezo.yaml), [minibatch](6.1-trec-minibatch.yaml) | [Training measurements](../reference/) |
| GSM8K cross-entropy, minibatches, and historical runs | `s61-gsm8k-…` · [cross-entropy](6.1-gsm8k-ce.yaml), [minibatch](6.1-gsm8k-minibatch.yaml), [historical](6.1-gsm8k-historical.yaml) | [Training measurements](../reference/) |

## Commands

Run from the repository root in `ES`.

```bash
python experiments/thesis/run.py list 6.1
python -m experiments.thesis.analysis.training_results 6.1 --reference
python -m experiments.thesis.analysis.figures 6.1 --reference
```

The reports write `6.1-gsm8k-ce.csv`, `6.1-trec-minibatch.csv`, the validation curves, and the figures. To collect fresh probe and landscape results, run the cases for the desired figure. All chunks of an objective are needed for its probe statistics or plane. The independent COPA proxy uses one GPU and writes its 16 measured pairs to `tables/copa-directions.csv`. These commands use the new outputs under `THESIS_OUTPUT`:

```bash
python -m experiments.thesis.analysis.copa_proxy
python -m experiments.thesis.analysis.landscape_results probes
python -m experiments.thesis.analysis.landscape_results planes
python -m experiments.thesis.analysis.training_results 6.1
python -m experiments.thesis.analysis.figures 6.1
```

### Planes and directions

The planes use Qwen2.5-0.5B-Instruct, coefficients from −0.001 to +0.001 on both axes, and 1,024 TREC, 1,000 Balanced COPA or 256 GSM8K training prompts. The grids have 201 points per side for TREC and 51 for COPA and GSM8K. COPA is split into eight blocks per objective; the reader merges the blocks and counts the centre once. There are 500 independent directions per TREC objective and for GSM8K CE, and 200 for GSM8K accuracy. The correlation uses only directions present under both objectives. Direction IDs, the plane axes `123 456`, and bootstrap draws identify measurements, not training repetitions. The original plane/probe job seed was `123456`; the runnable catalogs use `123`, retaining the archived geometric bases. GPU numerics can also affect individual greedy decisions.

The COPA scatter in the thesis contains 200 hand-edited points. The measured experiment has **16** independently sampled directions: teacher-forced reference log probability versus greedy exact match, including EOS. The COPA minibatch sign and tie statistics come from opposite points of its plane, not from these 16 directions. The released scatter uses the measured pairs only. In `proxy-directions.csv`, positive `delta_log_prob` means the reference became more likely; `delta_accuracy_pp` is a change in percentage points.

### Training and minibatch comparisons

The TREC minibatch arms compare 100 updates on 256 prompts with 400 updates on 64 prompts. The fixed arm draws from a pool of 64; the resampled arm draws from 256. The two TREC MeZO cases are the mirrored-pair controls cited in §6.1. The six GSM8K CE cases use rates 1 and 2 in the isotropic strategy's units. Their table reports the historical score (correctness plus 0.1 for a formatted answer), not strict accuracy.

The GSM8K minibatch panel labels its full-batch curve “all 256”. Its archived source (`s61-gsm8k-all200`) actually uses **200** prompts per step. The figure's two 64-prompt curves were constructed from that curve. The branch includes separate **unmeasured** `all256`, `fixed64` and `resampled64` recipes: 85 × 256 or 340 × 64 prompts per candidate at population 32. Fresh runs measure the fraction of validation prompts receiving reward 1.1, the same criterion used for the archived curve. No constructed points are shipped as results.

The 25 `s61-gsm8k-legacy-…` recipes correspond to the appendix observation about an earlier strict-answer setup. The original configs predate the present data schema and did not record a generation limit. Their ports use the current prepared GSM8K splits, a 1,024-token cap and greedy decoding. The reference table retains the old scorer's recorded values; for a fresh run the reporter reads the generated text and scores the `#### N` answer, since the current `gsm8k_correctness` also accepts a numeric fallback. These ports do not establish numerical identity with that older pipeline.

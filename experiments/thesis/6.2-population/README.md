# §6.2 Population Size and Update Scaling

[Experiment index](../README.md) · [Run instructions](../README.md#run-a-configuration) · [Recorded runs](../DATASET.md)

| Comparison | Recipe IDs and configurations | Recorded results |
| --- | --- | --- |
| Fixed, square root, and linear update scaling on 0.5B | `s62-05b-{ce,acc}-{fixed,sqrt,linear}-p…` · [0.5B catalog](6.2-population-05b.yaml) | [Training measurements](../reference/) |
| Fixed update scaling on 3B | `s62-3b-{ce,acc}-fixed-p…` · [3B catalog](6.2-population-3b.yaml) | [Training measurements](../reference/) |

## Commands

```bash
python experiments/thesis/run.py list 6.2
python experiments/thesis/run.py show s62-05b-ce-linear-p8
python -m experiments.thesis.analysis.training_results 6.2 --reference
python -m experiments.thesis.analysis.figures 6.2 --reference
```

These reports produce `6.2-population.csv`, `population-sweep.png`, and `population-scaling.png`. For a rerun, prepare `SUPER_GLUE/trec`, launch the desired recipes, then omit `--reference` to read fresh outputs.

## Comparison design

Each case uses TREC with 256 training and 1,024 validation prompts, σ = 0.0005 and 3,200 candidate evaluations. A population of `p` takes `3200/p` steps. The fixed rate is 0.001; the other schedules multiply it by `sqrt(p/32)` or `p/32`. The 0.5B model uses all three rules, the 3B model uses the fixed rate, and at `p=32` the table reuses the fixed run for all three columns. This gives **52 distinct cases**. The 3B accuracy case at `p=4` is specified by the grid but has no archived seed-123 measurement. The two population figures show the measured 0.5B curves and endpoints; the appendix table also includes 3B.

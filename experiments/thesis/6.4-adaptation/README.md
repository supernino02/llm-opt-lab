# §6.4 Adaptive and Anisotropic Perturbations

[Experiment index](../README.md) · [Run instructions](../README.md#run-a-configuration) · [Recorded runs](../DATASET.md)

| Comparison | Catalogs |
| --- | --- |
| Matched SNES and ES; learning rate and scale sweep; z-SNES | [Matched](6.4-snes-matched.yaml), [sweep](6.4-snes-sweep.yaml), [z-SNES](6.4-snes-zscore.yaml) |
| HiZOO and MeZO controls | [SST-5](6.4-hizoo-sst5.yaml), [RTE](6.4-hizoo-rte.yaml) |

## Commands and results

To generate the four figures and the appendix tables from the archived seed-123 measurements, run the following command in `ES` from the repository root. The reporter uses NumPy, pandas and Matplotlib. Add `--no-plots` for the CSVs alone.

```bash
python -m experiments.thesis.analysis.anisotropic_results --reference
```

| Comparison | Recipes | Output |
| --- | ---: | --- |
| Rank-weighted SNES, ES, frozen scales and p-SNES on SST-5, including the two controls with an upper bound of 1 | 6 | `snes-vs-es.png`, `6.4-cases.csv` |
| 128-step SST-5 sweep of the learning rate, initial scale and SNES scale update | 123 | `6.4-snes-sweep.csv` |
| z-SNES at four scale learning rates and the selected ES baseline for each documented task and model | 50 | `snes-zscore-rates.png`, `6.4-snes-zscore.csv` |
| HiZOO, s-HiZOO, p-HiZOO, and MeZO on SST-5 and RTE | 20 | `hizoo-diagonal-diffusion.png`, `hizoo-scale-decay.png`, `6.4-hizoo-diffusion.csv`, `6.4-hizoo-large.csv`, `6.4-hizoo-rte.csv` |

To run a case, prepare the datasets it uses. The example below launches frozen SNES on SST-5. The final command reads your runs under `THESIS_OUTPUT` and writes the same tables and figures. See [Run a configuration](../README.md#run-a-configuration) for the local launcher and output directories.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/sst-5 --task SUPER_GLUE/SNLI --task SUPER_GLUE/trec --task SUPER_GLUE/RTE --task balanced_copa
python experiments/thesis/run.py list 6.4
python experiments/thesis/run.py show s64-matched-snes-frozen
python experiments/thesis/run.py slurm s64-matched-snes-frozen --time 24:00:00 --mem 64G
python -m experiments.thesis.analysis.anisotropic_results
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
python -m experiments.thesis.analysis.hutchinson_probe estimate --model Qwen/Qwen2.5-0.5B-Instruct --out artifacts/rte-curvature
python -m experiments.thesis.analysis.hutchinson_probe correlate --hessian artifacts/rte-curvature/diag_hessian.pt --diagonal hizoo=/path/to/optimizer.pt --out artifacts/rte-curvature/correlations.json
```

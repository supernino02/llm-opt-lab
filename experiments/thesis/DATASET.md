# Thesis run dataset

**Experimental Runs for On Zeroth-Order Methods for Large Language Model Post-Training** is the companion dataset for Luca Ninivaggi’s thesis. It covers Sections 6.1–6.5, held-out scoring, and the numerical precision appendix. The archive records observed runs, including repetitions, interrupted runs and failed attempts with usable measurements. Its coverage table also records recipes for which no local run was located.

## Access

The full dataset is in preparation for a versioned research data deposit. Its DOI and download link will appear here once the dataset is published. The [bundled reference measurements](reference/) are available now. The [experiment guide](README.md#start-with-the-measured-results) explains how to analyze them without training a model.

## Find the data for a recipe

1. Take the case ID from a recipe on this branch, for example `s62-05b-acc-fixed-p32`.
2. Look it up in the dataset’s `recipes.csv`. That table records the historical coverage for the case. A configuration source may describe another seed or setting, and a candidate run can differ from the documented recipe.
3. Join the case ID against `recipe-artifacts.csv`, then use `artifact-index.csv` to look up each artifact. Cases can have several artifacts, and an original run shared by two analyses has one artifact ID. Run seeds and held-out evaluation seeds have separate fields where both apply.

The deposit groups the numerical results and figure inputs in a small analysis download. Run bundles contain additional telemetry where available. Model weights and optimizer state are excluded.

## Cite and reproduce

Cite the published dataset version and its assigned DOI for the historical observations. Use [the experiment guide](README.md) for reproduction. The release configurations are pinned at [`07327f4`](https://github.com/supernino02/llm-opt-lab/tree/07327f4df0a00344600149626dce5e8444045997/experiments/thesis), with reusable software at [`69e75c2`](https://github.com/supernino02/llm-opt-lab/tree/69e75c2dc6d24c5cbf9375771149317d49a588de). These references identify the reproduction files. The original jobs used historical versions of the experimental pipeline.

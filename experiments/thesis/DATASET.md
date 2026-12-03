# Thesis run dataset

**Experimental Runs for On Zeroth-Order Methods for Large Language Model Post-Training** is the companion dataset for Luca Ninivaggi’s [thesis](https://github.com/supernino02/llm-opt-lab-thesis). It covers Sections 6.1–6.5, held-out scoring, and the numerical precision appendix. The archive records observed runs, including repetitions, interrupted runs and failed attempts with usable measurements. Its coverage table also records recipes for which no local run was located.

## Access

Download the archive from [Zenodo (version 1.0.0, DOI `10.5281/zenodo.24782247`)](https://doi.org/10.5281/zenodo.24782247). Start with `archive-README.md` and `results.zip`. The [bundled reference measurements](README.md#experiment-index) can also be analyzed without training a model; see the [experiment guide](README.md#start-with-the-measured-results).

## Find the data for a recipe

1. Take the case ID from a recipe on this branch, for example `s62-05b-acc-fixed-p32`.
2. Look it up in the dataset’s `recipes.csv`. That table records the historical coverage for the case. A configuration source may describe another seed or setting, and a candidate run can differ from the documented recipe.
3. In `results.zip`, join the case ID against `recipe-artifacts.csv`, then use `artifact-index.csv` to look up each artifact. Cases can have several artifacts, and an original run shared by two analyses has one artifact ID. Run seeds and held-out evaluation seeds have separate fields where both apply.
4. Look up the artifact ID in `archive-artifact-index.csv` on Zenodo. It lists the ZIP to download, the run archive inside it, its checksum, and any separate measurement files.

The deposit groups the numerical results and figure inputs in a small analysis download. Run bundles contain additional telemetry where available. Model weights and optimizer state are excluded.

## Cite and reproduce

Cite Luca Ninivaggi (2026), *Experimental Runs for On Zeroth-Order Methods for Large Language Model Post-Training*, version 1.0.0, Zenodo, [DOI `10.5281/zenodo.24782247`](https://doi.org/10.5281/zenodo.24782247). Use [the experiment guide](README.md) for reproduction. The release configurations are pinned at [`07327f4`](https://github.com/supernino02/llm-opt-lab/tree/07327f4df0a00344600149626dce5e8444045997/experiments/thesis), with reusable software at [`69e75c2`](https://github.com/supernino02/llm-opt-lab/tree/69e75c2dc6d24c5cbf9375771149317d49a588de). These references identify the reproduction files. The original jobs used historical versions of the experimental pipeline.

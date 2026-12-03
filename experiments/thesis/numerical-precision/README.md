# Numerical precision

[Experiment index](../README.md) · [Run instructions](../README.md#run-a-configuration) · [Recorded runs](../DATASET.md)

The catalogs cover [MeZO cross-entropy](precision-mezo-ce.yaml), [ES cross-entropy](precision-es-ce.yaml), and [ES verifiable rewards](precision-es-vr.yaml).

The precision sweep in **Additional Experimental Results** compares five combinations of model dtype, buffer dtype and restoration on SST-5 with Qwen2.5-0.5B-Instruct. Each combination has a MeZO recipe (1,000 updates on minibatches of 64), an ES cross-entropy recipe (50 updates on all 256 prompts) and an ES verifiable reward recipe (100 full-batch updates). All recipes use seed 123 and device-agnostic noise. Use a GPU that supports the model dtype.

```bash
python data/prepare_datasets.py --task SUPER_GLUE/sst-5
python experiments/thesis/run.py list precision
python experiments/thesis/run.py show precision-mezo-ce-bf16-bf16-walk
```

The [precision table](reference/precision-table.csv) gives the printed final validation means and standard deviations. The [ES cross-entropy export](reference/precision-es-ce-seed123.csv) gives the five local seed-123 measurements separately.

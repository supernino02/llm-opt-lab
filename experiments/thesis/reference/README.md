# Shared training measurements for §§6.1–6.2

[`training.csv`](training.csv) records the cases, validation status, and planned budgets. `last_percent` is the last available measurement. `end_percent` is present only where a completed run reached its planned last step. An empty cell is not zero. [`curves.csv.gz`](curves.csv.gz) contains the validation histories. Both files include §§6.1 and 6.2, so the two sections share these inputs.

See the [objectives](../6.1-objectives/) and [population scaling](../6.2-population/) guides for the commands that use them.

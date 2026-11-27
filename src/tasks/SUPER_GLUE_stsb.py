"""STS-B intentionally has no registered per-entry scorer.

MeZO reports Pearson and Spearman correlation over an entire prediction set.
Those correlations have no faithful independent per-entry reward. The canonical
STS-B regression data remains available, but no accuracy/error proxy, format
reward, or composite evaluator is registered, as requested.
"""

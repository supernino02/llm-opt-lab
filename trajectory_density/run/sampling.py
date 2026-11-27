"""Stable independent directions within each anchor, paired across anchors if requested."""
import hashlib
import random
from src.core.seeding import MAX_SEED_VALUE


def seed_for(seed, domain, anchor=0, sample=0):
    text = f"trajectory-collection-v1:{seed}:{domain}:{anchor}:{sample}"
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big") % (MAX_SEED_VALUE + 1)


def noise_seeds(config, anchor):
    group = 0 if config.sampling.seed_policy == "shared" else anchor
    rng = random.Random(seed_for(config.experiment.seed, "noise", group))
    return tuple(rng.sample(range(MAX_SEED_VALUE + 1), config.sampling.points))

"""Evolution-strategy and first-order training pipelines over a shared core."""

import os

# The CUDA caching allocator parses this once, when it first initializes, so it has to be
# in the environment before any CUDA allocation; importing anything under src runs this
# module first. GRPO's objective cycles multi-GiB logits tensors through the allocator on
# every optimizer step, which fragments the default fixed-size segments badly enough to
# raise out-of-memory with free capacity still on the card. setdefault leaves an explicit
# environment setting in charge.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

"""Two-pass statistics over ephemeral model directions, without retaining them."""

from bisect import bisect_right
import math

import torch

from src.pipelines.zeroth_order.state_statistics import STATE_HISTOGRAM_BINS


# Bound temporary storage independently of whole-tensor strategies. Larger
# tiles amortize kernel launches without materializing owner-sized temporaries.
REDUCTION_ENTRIES = 65536


class _Statistics:
    def __init__(self, device):
        self.minimum = torch.full((), math.inf, dtype=torch.float64, device=device)
        self.maximum = torch.full((), -math.inf, dtype=torch.float64, device=device)
        self.total = torch.zeros((), dtype=torch.float64, device=device)
        self.count = 0
        self.histogram_count = 0

    def observe_range(self, values, count):
        self.count += count
        if values is None:
            if count:
                self.minimum.clamp_max_(0)
                self.maximum.clamp_min_(0)
            return
        finite = torch.isfinite(values)
        self.minimum.copy_(torch.minimum(
            self.minimum, torch.where(finite, values, math.inf).amin()))
        self.maximum.copy_(torch.maximum(
            self.maximum, torch.where(finite, values, -math.inf).amax()))
        self.total.add_(torch.where(finite, values, 0.).sum(dtype=torch.float64))

    def freeze(self):
        self.host_min, self.host_max, self.host_sum = torch.stack(
            (self.minimum, self.maximum, self.total)).cpu().tolist()
        lower, upper = self.host_min, self.host_max
        if lower == upper:
            padding = abs(lower) * .01 if lower else .5
            lower, upper = lower - padding, upper + padding
        elif lower > upper:
            lower, upper = 0., 1.
        # Preserve float64 directions while keeping distinct plotting edges for
        # ranges narrower than 128 double-precision representable numbers.
        spacing = max(math.ulp(lower), math.ulp(upper)) * STATE_HISTOGRAM_BINS
        if upper - lower < spacing:
            lower, upper = lower - spacing, upper + spacing
        self.lower, self.upper = lower, upper
        self.edges = torch.linspace(lower, upper, STATE_HISTOGRAM_BINS + 1,
                                    device=self.minimum.device, dtype=torch.float64)
        self.host_edges = self.edges.cpu().tolist()
        self.counts = torch.zeros(STATE_HISTOGRAM_BINS + 3, dtype=torch.int64,
                                  device=self.minimum.device)

    def observe_histogram(self, values, count, ones=None):
        self.histogram_count += count
        if values is None:
            index = (0 if 0 < self.lower else STATE_HISTOGRAM_BINS + 1
                     if 0 > self.upper else bisect_right(self.host_edges[1:-1], 0.) + 1)
            self.counts[index].add_(count)
            return
        finite = torch.isfinite(values)
        indices = torch.bucketize(values, self.edges[1:-1], right=True)
        indices.add_(1)
        indices.masked_fill_(finite & (values < self.lower), 0)
        indices.masked_fill_(finite & (values > self.upper), STATE_HISTOGRAM_BINS + 1)
        indices.masked_fill_(~finite, STATE_HISTOGRAM_BINS + 2)
        # bincount computes the output size on the host even with minlength,
        # synchronizing CUDA for every tile. The histogram size is fixed here.
        self.counts.scatter_add_(0, indices, ones[:count])

    def report(self):
        if self.count != self.histogram_count:
            raise RuntimeError("Preview and committed step coordinate counts differ")
        counts = self.counts.cpu().tolist()
        finite = self.count - counts[-1]
        return {
            "min": self.host_min if finite else None,
            "mean": self.host_sum / finite if finite else None,
            "max": self.host_max if finite else None,
            "count": self.count,
            "finite_count": finite,
            "nonfinite_count": counts[-1],
            "below_range": counts[0],
            "above_range": counts[-2],
            "distribution": {"counts": counts[1:-2], "bin_edges": self.host_edges},
        }


class StepStatistics:
    """Consume each physical model direction globally and by canonical family."""

    def __init__(self, device, families):
        self.families = {family: _Statistics(device) for family in dict.fromkeys(families)}
        self.all = (next(iter(self.families.values())) if len(self.families) == 1
                    else _Statistics(device))
        self.ones = None
        self.cuda = None
        if torch.device(device).type == "cuda":
            from src.pipelines.zeroth_order import _step_statistics_cuda
            self.cuda = _step_statistics_cuda

    def _observe(self, method, family, values, count):
        collector = self.families[family]
        collectors = ((collector,) if method == "observe_range" or collector is self.all
                      else (self.all, collector))
        if values is None:
            for collector in collectors:
                getattr(collector, method)(None, count)
            return
        if values.numel() != count:
            raise ValueError("Step statistics require one value per physical coordinate")
        flat = values.detach().view(-1)
        if self.cuda is not None and count:
            if method == "observe_range":
                collector.count += count
                self.cuda.observe_range(flat, collector)
            else:
                for entry in collectors:
                    entry.histogram_count += count
                self.cuda.observe_histogram(flat, collector, self.all)
            return
        for start in range(0, count, REDUCTION_ENTRIES):
            part = flat[start:start + REDUCTION_ENTRIES]
            # Never narrow LOREN's float64 delta to float32.
            if part.dtype not in (torch.float32, torch.float64):
                part = part.float()
            for collector in collectors:
                if method == "observe_histogram":
                    if self.ones is None:
                        self.ones = torch.ones(min(REDUCTION_ENTRIES, count), device=part.device, dtype=torch.int64)
                    elif self.ones.numel() < part.numel():
                        self.ones = torch.ones(part.numel(), device=part.device, dtype=torch.int64)
                    collector.observe_histogram(part, part.numel(), self.ones)
                else:
                    collector.observe_range(part, part.numel())

    def observe_range(self, family, values, count):
        self._observe("observe_range", family, values, count)

    def freeze(self):
        if len(self.families) != 1:
            for collector in self.families.values():
                self.all.count += collector.count
                self.all.minimum.copy_(torch.minimum(self.all.minimum, collector.minimum))
                self.all.maximum.copy_(torch.maximum(self.all.maximum, collector.maximum))
                self.all.total.add_(collector.total)
        for collector in dict.fromkeys((self.all, *self.families.values())):
            collector.freeze()

    def observe_histogram(self, family, values, count):
        self._observe("observe_histogram", family, values, count)

    def report(self):
        return {**self.all.report(),
                "families": {name: collector.report() for name, collector in self.families.items()}}

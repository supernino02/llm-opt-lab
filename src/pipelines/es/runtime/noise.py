"""Seeded perturbation-noise backends for ES workers."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import triton
import triton.language as tl


NOISE_GENERATION_MODES = ("cpu", "device", "device_agnostic")


@triton.jit
def _device_agnostic_noise_kernel(
    output,
    seed,
    base_offset,
    num_elements,
    BLOCK_SIZE: tl.constexpr,
):
    """Generate a fixed, counter-indexed standard-normal approximation.

    Philox supplies twelve uniformly distributed bytes per output element.
    Their centered sum, scaled by 2**-8, has mean zero, variance
    65535 / 65536, and a bounded near-Gaussian Irwin-Hall distribution.
    The computation uses only deterministic integer operations followed by
    exactly representable integer-to-float conversion and power-of-two scaling.
    """
    pid = tl.program_id(0).to(tl.int64)
    local_offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = local_offsets < num_elements

    global_offsets = base_offset + local_offsets
    word0, word1, word2, _ = tl.randint4x(seed, global_offsets)

    byte_sum = (
        (word0 & 0xFF)
        + ((word0 >> 8) & 0xFF)
        + ((word0 >> 16) & 0xFF)
        + ((word0 >> 24) & 0xFF)
        + (word1 & 0xFF)
        + ((word1 >> 8) & 0xFF)
        + ((word1 >> 16) & 0xFF)
        + ((word1 >> 24) & 0xFF)
        + (word2 & 0xFF)
        + ((word2 >> 8) & 0xFF)
        + ((word2 >> 16) & 0xFF)
        + ((word2 >> 24) & 0xFF)
    )

    noise = (byte_sum.to(tl.int32) - 1530).to(tl.float32) * 0.00390625
    tl.store(output + local_offsets, noise.to(output.dtype.element_ty), mask=mask)


class DeviceNoiseSource:
    """Fast seeded Gaussian stream implemented by the worker device."""

    def __init__(self, device: torch.device, dtype: torch.dtype):
        self.device = torch.device(device)
        self.dtype = dtype

    def generator(self, seed: int) -> torch.Generator:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        return generator

    def chunk(self, target: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        return torch.randn(
            target.shape,
            dtype=self.dtype,
            device=target.device,
            generator=generator,
        )


class CpuNoiseSource:
    """GPU-model-independent seeded Gaussian stream copied from host memory."""

    def __init__(self, dtype: torch.dtype):
        self.dtype = dtype

    def generator(self, seed: int) -> torch.Generator:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed))
        return generator

    def chunk(self, target: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
        noise = torch.randn(
            target.shape,
            dtype=self.dtype,
            device="cpu",
            generator=generator,
        )
        return noise.to(device=target.device)


@dataclass
class DeviceAgnosticGenerator:
    """One counter-indexed device stream for a perturbation basis seed."""

    seed: int
    offset: int = 0


class DeviceAgnosticNoiseSource:
    """Hardware- and chunk-independent perturbation noise generated on CUDA."""

    def __init__(self, device: torch.device, dtype: torch.dtype):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("device_agnostic noise generation requires a CUDA device")
        self.dtype = dtype

    def generator(self, seed: int) -> DeviceAgnosticGenerator:
        return DeviceAgnosticGenerator(seed=int(seed))

    def chunk(
        self,
        target: torch.Tensor,
        generator: DeviceAgnosticGenerator,
    ) -> torch.Tensor:
        output = torch.empty(
            target.shape,
            dtype=self.dtype,
            device=target.device,
        )
        num_elements = target.numel()
        if num_elements:
            block_size = 256
            grid = (triton.cdiv(num_elements, block_size),)
            _device_agnostic_noise_kernel[grid](
                output,
                generator.seed,
                generator.offset,
                num_elements,
                BLOCK_SIZE=block_size,
            )
            generator.offset += num_elements
        return output


def build_noise_source(
    device: torch.device,
    mode: str,
    dtype: torch.dtype = torch.float32,
):
    """Build the configured perturbation RNG implementation."""
    if mode == "cpu":
        return CpuNoiseSource(dtype)
    if mode == "device":
        return DeviceNoiseSource(device, dtype)
    if mode == "device_agnostic":
        return DeviceAgnosticNoiseSource(device, dtype)
    raise ValueError(
        f"Unsupported noise generation mode {mode!r}; "
        f"expected one of {', '.join(NOISE_GENERATION_MODES)}."
    )

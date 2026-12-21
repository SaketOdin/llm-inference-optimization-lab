"""Weight-only int8 quantization for CPU (per-output-channel symmetric int8 weights, fp32 activations).

Separates the two error sources of dynamic W8A8: weights are stored as int8 + one fp32 scale per
output row, activations are left in fp32. The matmul dequantizes on the fly, so in pure PyTorch this
saves memory but not time; its purpose here is to measure the *quality* cost of 8-bit weights alone
(the same idea as llama.cpp's Q8_0 blocks, at per-row granularity).
"""

from __future__ import annotations

from typing import Any


def _torch() -> Any:
    import torch

    return torch


def make_woq_linear(linear: Any) -> Any:
    torch = _torch()

    class WeightOnlyInt8Linear(torch.nn.Module):  # type: ignore[name-defined]
        def __init__(self, src: Any) -> None:
            super().__init__()
            w = src.weight.detach().float()
            scale = w.abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / 127.0
            self.register_buffer("qweight", torch.round(w / scale).clamp(-127, 127).to(torch.int8))
            self.register_buffer("scale", scale)
            self.bias = (
                None
                if src.bias is None
                else torch.nn.Parameter(src.bias.detach().clone(), requires_grad=False)
            )

        def forward(self, x: Any) -> Any:
            w = self.qweight.to(x.dtype) * self.scale.to(x.dtype)
            return torch.nn.functional.linear(x, w, self.bias)

    return WeightOnlyInt8Linear(linear)


def quantize_weight_only_int8(model: Any, skip: tuple[str, ...] = ("lm_head",)) -> Any:
    """Replace every ``nn.Linear`` (except names ending in ``skip``) with a weight-only int8 module."""
    torch = _torch()
    targets = [
        (n, m) for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and not n.endswith(skip)
    ]
    for name, mod in targets:
        parent_name, _, child = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child, make_woq_linear(mod))
    return model

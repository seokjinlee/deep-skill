"""DeltaProduct comparator, adapted to a shared sequence interface.

References
----------
Siems et al. (2025), https://arxiv.org/abs/2502.10297, Sections 4 and 5.2
https://github.com/automl/DeltaProduct/tree/main/state_tracking
https://github.com/fla-org/flash-linear-attention/blob/main/fla/layers/gated_deltaproduct.py

DeltaBlock is an independent PyTorch implementation. It follows the multi-update
delta recurrence and the ungated, no-convolution state-tracking configuration
with negative eigenvalues enabled. Each token uses its own queries, normalized
keys, values and step sizes. The explicit affine scan and small SiLU FFN differ
from the authors' Triton kernels and full language-model block. Input embeddings,
BOS, readouts, schedules, batch sizes and training budgets belong to the caller.
This local comparator uses the recurrence without reproducing the published training recipe.
"""
import torch
from torch import nn
import torch.nn.functional as F


def affine_prefix(a, b):
    """Return states H_t=A_t H_(t-1)+B_t from H_init=0, time on axis 0.

    A reduction by adjacent pairs computes every second state. Recover all
    other states in parallel from their left neighbors. This binary scan uses
    O(T) matrix products and O(log T) parallel stages. For head dimension d
    it costs O(T d^3) per head with O(T d^2) activations, trading extra
    arithmetic for parallelism compared to a serial O(T R d^2) delta loop.
    """
    t = a.shape[0]
    if t == 1:
        return b
    # Products are ordered with the later matrix on the left.
    right = a[1::2]
    left = slice(0, t - 1, 2)
    odds = affine_prefix(right @ a[left], right @ b[left] + b[1::2])
    if t == 2:
        return torch.cat((b[:1], odds), 0)
    evens = a[2::2] @ odds[:(t - 1)//2] + b[2::2]
    pairs = torch.stack((odds[:len(evens)], evens), 1).flatten(0, 1)
    return torch.cat((b[:1], pairs, odds[len(evens):]), 0)


def delta_read(q, k, v, beta):
    """q [B,T,H,d], k and v [B,T,R,H,d], beta [B,T,R,H].

    q and k are already L2-normalized. Each generalized reflection has
    eigenvalue 1-beta along k and 1 orthogonal to k. Keep the long matrix
    products in FP32 even when the user requests mixed precision.
    """
    batch, length, steps, heads, d = k.shape
    dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    with torch.autocast(device_type=q.device.type, enabled=False):
        q = q.to(dtype)
        k, v, beta = k.to(dtype), v.to(dtype), beta.to(dtype)
        # Combine the substeps for each token into a single affine map.
        eye = torch.eye(d, dtype=dtype, device=q.device)
        for j in range(steps):
            key = k[:, :, j, :, :, None]
            eta_key = beta[:, :, j, :, None, None] * key
            val_t = v[:, :, j, :, None, :]
            key_t = key.transpose(-1, -2)
            if j == 0:
                a = eye - eta_key * key_t
                b = eta_key * val_t
            else:
                a = a - eta_key * (key_t @ a)
                b = b + eta_key * (val_t - key_t @ b)
        # Flatten heads and batch, preserving the temporal order.
        shape = (length, batch * heads, d, d)
        states = affine_prefix(a.transpose(0, 1).reshape(shape).contiguous(),
                               b.transpose(0, 1).reshape(shape).contiguous())
        states = states.view(length, batch, heads, d, d).transpose(0, 1)
        y = (q.unsqueeze(-2) @ states).squeeze(-2) * (d ** -0.5)
    return y


class _DeltaBase(nn.Module):
    def __init__(self, width, heads, steps):
        super().__init__()
        if min(width, heads, steps) < 1 or width % heads:
            raise ValueError("Positive width divisible by heads and positive steps required")
        self.width, self.heads, self.steps, self.d = width, heads, steps, width // heads
        self.pre = nn.RMSNorm(width, eps=1e-5)
        self.ff = nn.Sequential(nn.RMSNorm(width, eps=1e-5),
                                nn.Linear(width, 2 * width, bias=False),
                                nn.SiLU(), nn.Linear(2 * width, width, bias=False))

    def forward(self, x):
        if x.ndim != 3 or x.shape[-1] != self.width or not x.shape[1]:
            raise ValueError("Need a nonempty [batch, time, width] tensor")
        hidden = x + self.mix(self.pre(x)).to(x.dtype)
        return hidden + self.ff(hidden)


class DeltaBlock(_DeltaBase):
    """Causal native comparator. Right padding cannot affect earlier outputs."""
    def __init__(self, width=32, heads=4, steps=2):
        super().__init__(width, heads, steps)
        self.proj = nn.Linear(width, width * (1 + 2*steps) + heads*steps, bias=False)
        self.post = nn.RMSNorm(self.d, eps=1e-5)
        self.out = nn.Linear(width, width, bias=False)

    def mix(self, x):
        b, t, w = x.shape
        r, h, d = self.steps, self.heads, self.d
        q, k, v, eta = self.proj(x).split((w, r*w, r*w, r*h), dim=-1)
        # Normalize even very small vectors safely under mixed precision.
        dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
        q = F.normalize(F.silu(q.to(dtype)).reshape(b, t, h, d), dim=-1)
        k = F.normalize(F.silu(k.to(dtype)).reshape(b, t, r, h, d), dim=-1)
        v = F.silu(v.to(dtype)).reshape(b, t, r, h, d)
        beta = 2.0 * eta.to(dtype).sigmoid().reshape(b, t, r, h)
        result = delta_read(q, k, v, beta)
        return self.out(self.post(result).reshape(b, t, w).to(x.dtype))



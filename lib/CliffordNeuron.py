"""Clifford (CGA) neuron layer for G3C, PyTorch autograd-compatible.

Representation:
    Multivectors live in 5D conformal geometric algebra G(4,1), so each
    multivector is a length-32 vector of blade coefficients in the order
    used by ``clifford.g3c.layout``.

Core primitive:
    The geometric product is bilinear and can be written as a single
    rank-3 Cayley tensor ``C[i, j, k]`` satisfying
        (a * b)[k] = sum_{i, j} C[i, j, k] a[i] b[j].
    We extract ``C`` once from ``clifford.g3c.layout.gmt`` (a SciPy sparse
    tensor) and register it as a frozen buffer on the torch module.

    A Clifford "linear" layer with ``in_channels`` input multivectors and
    ``out_channels`` output multivectors has learnable weight multivectors
    ``W[out, in, 32]`` and computes, per output channel ``o``,

        y[o] = sum_i  W[o, i] * x[i]         (+ bias multivector)

    where ``*`` is the geometric product. Implemented as a single einsum.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Cayley tensor for G3C
# ---------------------------------------------------------------------------

def build_g3c_cayley() -> np.ndarray:
    """Return the (32, 32, 32) Cayley tensor for the geometric product in G3C.

    Convention:  (a * b)[k] = sum_{i, j} C[i, j, k] a[i] b[j].

    Built explicitly by multiplying every pair of basis blades and reading
    the resulting coefficients — avoids depending on the internal axis
    ordering of ``clifford.g3c.layout.gmt``.
    """
    from clifford.g3c import layout

    n = layout.gaDims  # 32 for G3C
    basis = layout.blades_list  # length-32 list of basis blade multivectors
    C = np.zeros((n, n, n), dtype=np.float32)
    for i in range(n):
        for j in range(n):
            prod = basis[i] * basis[j]
            C[i, j, :] = np.asarray(prod.value, dtype=np.float32)
    assert C.shape == (n, n, n)
    return C


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

class CliffordLinear(nn.Module):
    """Clifford-valued linear layer.

    Input:  (B, in_channels, 32)
    Output: (B, out_channels, 32)
    """

    def __init__(self, in_channels: int, out_channels: int,
                 cayley: torch.Tensor, bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels

        # Frozen Cayley tensor shared across layers.
        self.register_buffer("C", cayley, persistent=False)

        # Weight multivectors W[out, in, 32]. Small init.
        w = torch.randn(out_channels, in_channels, 32) * (1.0 / np.sqrt(in_channels * 32))
        self.W = nn.Parameter(w)
        if bias:
            self.b = nn.Parameter(torch.zeros(out_channels, 32))
        else:
            self.register_parameter("b", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, in, 32),  W: (out, in, 32),  C: (32, 32, 32)
        # Goal: y[b, o, k] = sum_i sum_{p,q} C[p, q, k] W[o, i, p] x[b, i, q]
        #
        # Strategy: first contract C with W to get a per-output-channel
        # weight matrix M[o, i, q, k] = sum_p C[p, q, k] W[o, i, p],
        # which is a standard matmul. Then contract with x.
        # This is much more GPU-friendly than a 5-index einsum.
        M = torch.einsum("pqk,oip->oiqk", self.C, self.W)  # (out, in, 32, 32)
        # y[b, o, k] = sum_{i,q} M[o, i, q, k] x[b, i, q]
        y = torch.einsum("oiqk,biq->bok", M, x)
        if self.b is not None:
            y = y + self.b
        return y


class CliffordGatedNonlin(nn.Module):
    """Multivector nonlinearity: y' = tanh(||y||) * y / (||y|| + eps).

    Preserves the multivector direction; only rescales magnitude. Applied
    per channel.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, 32)
        norm = x.norm(dim=-1, keepdim=True)
        gate = torch.tanh(norm)
        return gate * x / (norm + self.eps)


class CliffordMeanPool(nn.Module):
    """Permutation-invariant pool over the channel axis of a multivector tensor."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, 32) -> (B, 32)
        return x.mean(dim=1)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

class CliffordOrganClassifier(nn.Module):
    """Stack of CliffordLinear layers + pooling + linear classifier.

    Input:  (B, N, 32) — N conformal-point multivectors per organ.
    Output: (B, num_classes) — class logits.
    """

    def __init__(self, num_classes: int, hidden: tuple[int, ...] = (16, 32, 32),
                 in_channels: int | None = None):
        super().__init__()
        C = torch.from_numpy(build_g3c_cayley())
        self.register_buffer("C", C, persistent=False)

        # Point-wise Clifford "1x1" layers: map each point multivector
        # independently through a small Clifford MLP so we stay permutation
        # invariant. Each layer has in_channels=prev_out, out_channels=next.
        dims = [1] + list(hidden)
        self.pointwise = nn.ModuleList()
        self.acts = nn.ModuleList()
        for a, b in zip(dims[:-1], dims[1:]):
            self.pointwise.append(CliffordLinear(a, b, C))
            self.acts.append(CliffordGatedNonlin())

        self.pool = CliffordMeanPool()

        # Final readout: take the multivector norm per output channel
        # and feed into a standard linear classifier.
        self.classifier = nn.Linear(hidden[-1] * 32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, 32) -> treat as (B*N, 1, 32) for point-wise Clifford MLP
        B, N, D = x.shape
        h = x.reshape(B * N, 1, D)
        for layer, act in zip(self.pointwise, self.acts):
            h = act(layer(h))
        # h: (B*N, hidden[-1], 32) -> (B, N, hidden[-1], 32) -> pool over N
        h = h.reshape(B, N, -1, D).mean(dim=1)  # (B, hidden[-1], 32)
        logits = self.classifier(h.reshape(B, -1))
        return logits

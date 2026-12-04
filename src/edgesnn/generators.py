"""Weight generators for the frozen spiking reservoir (thesis v2).

A generator has two layers:

    engine  produces raw numbers, uniform on [0, 1)
    recipe  turns them into weights of the wanted distribution

For each condition, ONE engine, seeded once, produces all three generated
parts of a reservoir, in this fixed order:

    1. mask    which K = round(p_c * N^2) of the N^2 recurrent connections exist
    2. W_in    (N, 1) input weights
    3. W_res   (N, N) recurrent weights; only the K existing connections get a
               value, every other entry is exactly 0

Drawing the mask FIRST means two conditions that share an engine and a seed
(Gaussian and Uniform (library)) get the identical mask, so Step 1 compares
weight values on the same wiring.

Variance matching: every condition has mean 0 and the same standard deviation,

    W_res: sigma = 1 / sqrt(p_c * N)     (p_c * N = recurrent inputs per neuron,
                                          so the summed recurrent input has
                                          variance ~1 at every N)
    W_in:  sigma = 1                     (one input channel, fan-in 1)

A uniform on [-a, a] has std a / sqrt(3), so the uniform recipe uses
a = sqrt(3) * sigma.

Conditions implemented so far:
    "gaussian"  library engine (PyTorch CPU Mersenne Twister), Gaussian recipe
    "uniform"   library engine, uniform recipe
The cheap engines (LCG, LFSR, Philox, Squares, Sobol, Halton) follow.
"""

import math
from dataclasses import dataclass

import torch

LIBRARY_METHODS = ("gaussian", "uniform")


@dataclass
class Reservoir:
    """The three generated parts of one reservoir, plus how they were made."""

    w_in: torch.Tensor   # (N, 1)
    mask: torch.Tensor   # (N, N), 0/1; mask[i, j] = 1 means j -> i exists
    w_res: torch.Tensor  # (N, N), zero wherever mask is 0
    method: str
    seed: int
    p_c: float

    @property
    def n(self):
        return self.w_res.shape[0]

    @property
    def num_connections(self):
        return int(self.mask.sum().item())


def recurrent_std(n, p_c):
    """Target std of the recurrent weights: 1 / sqrt(p_c * N)."""
    return 1.0 / math.sqrt(p_c * n)


def num_connections(n, p_c):
    """Exact number of recurrent connections K = round(p_c * N^2)."""
    return max(1, int(round(p_c * n * n)))


def _library_values(generator, count, std, method):
    """`count` weights with mean 0 and standard deviation `std`.

    Gaussian recipe: torch.randn (Box-Muller inside PyTorch), scaled by std.
    Uniform recipe:  a * (2u - 1) with u ~ U[0, 1) and a = sqrt(3) * std.
    """
    if method == "gaussian":
        return torch.randn(count, generator=generator) * std
    if method == "uniform":
        limit = math.sqrt(3.0) * std
        u = torch.rand(count, generator=generator)
        return limit * (2.0 * u - 1.0)
    raise ValueError(f"not a library method: {method!r}")


def generate_reservoir(n, method, seed, p_c=0.1):
    """Generate mask, W_in and W_res for one reservoir of N neurons.

    One engine, seeded once with `seed`, makes all three parts in the order
    mask -> W_in -> W_res, so the same (method, seed, N, p_c) always gives the
    bit-identical reservoir.

    The mask has EXACTLY K = round(p_c * N^2) connections (a random choice of K
    distinct positions, self-connections allowed), so every condition and seed
    has the same number of synapses. W_res values are drawn for those K
    positions only.
    """
    if method not in LIBRARY_METHODS:
        raise ValueError(f"unknown method {method!r}; implemented: {LIBRARY_METHODS}")

    engine = torch.Generator().manual_seed(int(seed))
    k = num_connections(n, p_c)

    # 1. mask: K distinct positions out of N*N
    positions = torch.randperm(n * n, generator=engine)[:k]
    mask = torch.zeros(n * n, dtype=torch.float32)
    mask[positions] = 1.0

    # 2. W_in: one weight per neuron, std 1
    w_in = _library_values(engine, n, 1.0, method).view(n, 1)

    # 3. W_res: one weight per existing connection
    w_res = torch.zeros(n * n, dtype=torch.float32)
    w_res[positions] = _library_values(engine, k, recurrent_std(n, p_c), method)

    return Reservoir(w_in=w_in, mask=mask.view(n, n), w_res=w_res.view(n, n),
                     method=method, seed=int(seed), p_c=p_c)

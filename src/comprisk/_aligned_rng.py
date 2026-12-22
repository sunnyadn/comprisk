"""Random numbers of ``rng_mode="rfsrc_aligned"``.

Two things live here. :func:`derive_per_tree_seeds` turns the user's seed into
one seed per tree. The numba functions below it are the stream of uniform
deviates that a tree uses to draw features and cuts. Both follow the seed
protocols of randomForestSRC, see docs/equivalence-vs-rfsrc.md.

The stream is the Park-Miller minimal standard generator with a Bays-Durham
shuffle (Press et al., Numerical Recipes, 2nd ed., section 7.1). Its state is
a plain int64 array owned by the caller, so trees can grow in parallel.
"""

from __future__ import annotations

import numpy as np
from numba import njit

_M = 2**31 - 1
_TABLE = 32  # entries of the shuffle table
_X, _Y = _TABLE, _TABLE + 1  # places of the two registers, after the table


def derive_per_tree_seeds(user_seed: int, ntree: int, rng_version: str = "3.10.0") -> np.ndarray:
    """Return the ``ntree`` negative tree seeds that belong to ``user_seed``.

    ``rng_version`` is ``"3.10.0"`` (the default of randomForestSRC since that
    release) or ``"3.2.3"`` (earlier releases).
    """
    if rng_version == "3.10.0":
        z = abs(int(user_seed)) % _M or 1

        def step(z):
            return 48271 * z % _M

    elif rng_version == "3.2.3":
        z = abs(int(user_seed)) % 714025

        def step(z):
            z = _congruential(_congruential(z))
            while z == 0:
                z = _congruential(z)
            return z

    else:
        raise ValueError(f"rng_version must be '3.10.0' or '3.2.3'; got {rng_version!r}")

    seeds = np.empty(ntree, dtype=np.int64)
    for _ in range(ntree):  # the first ntree states are not used
        z = step(z)
    for b in range(ntree):
        z = step(z)
        seeds[b] = -z
    return seeds


def _congruential(z: int) -> int:
    return (1366 * z + 150889) % 714025


@njit(cache=True, nogil=True)
def start_stream(seed):
    """Return the state of a new stream: the shuffle table, then x and y."""
    state = np.empty(_TABLE + 2, dtype=np.int64)
    x = max(1, abs(seed))
    for _ in range(8):
        x = 16807 * x % _M
    for j in range(_TABLE - 1, -1, -1):
        x = 16807 * x % _M
        state[j] = x
    state[_X] = x
    # Numerical Recipes starts y from entry 0. randomForestSRC does not.
    state[_Y] = state[1]
    return state


@njit(cache=True, nogil=True)
def next_uniform(state):
    """Advance the stream and return a deviate in (0, 1).

    It is rounded to single precision, as in randomForestSRC. With thousands
    of items in a pool this decides now and then which one is drawn.
    """
    x = 16807 * state[_X] % _M
    j = state[_Y] // 67108864  # 1 + (M - 1) // 32, so j is in 0..31
    y = state[j]
    state[j] = x
    state[_X] = x
    state[_Y] = y
    return np.float64(np.float32(min(y * (1.0 / _M), 1.0 - 1.2e-7)))


@njit(cache=True, nogil=True)
def draw_from_pool(state, pool, size):
    """Draw one of the first ``size`` items of ``pool`` and remove it.

    The last item takes the place of the drawn one. The caller goes on with
    ``size - 1`` items.
    """
    k = int(np.ceil(next_uniform(state) * size))
    k = min(max(k, 1), size) - 1
    item = pool[k]
    pool[k] = pool[size - 1]
    return item

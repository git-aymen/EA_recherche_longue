"""Toy parameter tables: invented numbers to run the engine before any calibration.

Used by notebooks 03 to 08 to exercise each block of qr_engine. Nothing here
is estimated from data; the shapes follow what Noble, Rosenbaum, Souilmi
(2026) describe (s2.3, s2.4, s3.1).
"""

from __future__ import annotations

from math import lgamma

import numpy as np

from qr_engine import DEPTH, EVENTS, MAX_SIZE, N_EVENTS, N_IMB_BINS, Kind, QRParams



def _geometric_pmf(mean: float, n: int = MAX_SIZE) -> np.ndarray:
    """Distribution on 1..n with geometrically decaying weights."""
    weights = (1 - 1 / mean) ** np.arange(n)
    return weights / weights.sum()


def _poisson_pmf(mean: float, n: int) -> np.ndarray:
    """Poisson distribution truncated to 0..n-1."""
    k = np.arange(n)
    weights = np.exp(k * np.log(mean) - mean - np.array([lgamma(v + 1) for v in k]))
    return weights / weights.sum()


def toy_params(n_spread_states: int = 2) -> QRParams:
    """Plausible but invented parameters, symmetric between bid and ask.

    Spread of one tick: adds and cancels dominate, and trades hit the smaller
    of the two best queues more often. Wider spread: only Create events, as in
    s2.4. These numbers are placeholders for calibrated ones.
    """
    S = n_spread_states
    x = (np.arange(N_IMB_BINS) - 10) / 10          # bin labels -1.0 .. 1.0

    weights = np.zeros((N_IMB_BINS, S, N_EVENTS))
    size_pmf = np.zeros((N_IMB_BINS, S, N_EVENTS, MAX_SIZE))
    mean_size = {Kind.ADD: 2.0, Kind.CANCEL: 2.0, Kind.TRADE: 3.0, Kind.CREATE: 4.0}

    for i, e in enumerate(EVENTS):
        own = -e.side * x      # imbalance seen from the event's side: > 0 if its best queue is the larger
        if e.kind == Kind.ADD:
            weights[:, 0, i] = 0.22 * (1 - 0.3 * own) if e.level == 1 else 0.24
        elif e.kind == Kind.CANCEL:
            weights[:, 0, i] = 0.23 * (1 + 0.3 * own) if e.level == 1 else 0.25
        elif e.kind == Kind.TRADE:
            weights[:, 0, i] = 0.02 * np.exp(-2 * own)
        else:
            weights[:, 1:, i] = (1 + 0.5 * own)[:, None]
        size_pmf[:, :, i, :] = _geometric_pmf(mean_size[e.kind])

    event_probs = weights / weights.sum(axis=-1, keepdims=True)

    total_rate = np.empty((N_IMB_BINS, S))
    total_rate[:, 0] = 20 * (1 + 2 * np.abs(x))    # busier when the book is lopsided
    total_rate[:, 1:] = 200                        # a wide spread closes quickly

    # Newly revealed queues: 1 + Poisson(7); levels 2..4 are also empty 10% of the time.
    n_sizes = 41
    filled = np.concatenate([[0.0], _poisson_pmf(7.0, n_sizes - 1)])
    empty = np.zeros(n_sizes)
    empty[0] = 1.0
    deep_pmf = np.vstack([filled] + [0.1 * empty + 0.9 * filled] * (DEPTH - 1))

    params = QRParams(event_probs, total_rate, size_pmf, deep_pmf, mes=np.ones(DEPTH))
    params.validate()
    return params


def toy_mixture(n_spread_states: int = 2) -> tuple:
    """Invented 5-component mixture with the shape described in s3.1.

    A sharp peak at the round-trip latency (10^4.47 ns, about 29 microseconds),
    a cluster of even faster events just below it, and three slow components.
    Lopsided books get more weight on the fast components.
    """
    means = np.array([3.9, 4.47, 6.0, 7.8, 9.0])
    sigmas = np.array([0.35, 0.08, 0.7, 0.6, 0.5])
    x = np.abs((np.arange(N_IMB_BINS) - 10) / 10)
    fast = 0.10 + 0.10 * x                                  # weight of each fast component
    weights = np.stack([fast, fast, 0.5 * (1 - 2 * fast), 0.3 * (1 - 2 * fast),
                        0.2 * (1 - 2 * fast)], axis=-1)     # (21, 5)
    shape = (N_IMB_BINS, n_spread_states, N_EVENTS, len(means))
    weights = np.broadcast_to(weights[:, None, None, :], shape).copy()
    return weights, np.broadcast_to(means, shape).copy(), np.broadcast_to(sigmas, shape).copy()

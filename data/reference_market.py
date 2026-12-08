"""The synthetic reference market: it plays the role of the empirical data.

Noble, Rosenbaum, Souilmi (2026) estimate their model on two years of
Databento MBP-10 data, which this project does not have. Notebooks 09 and 10
therefore follow the paper's recipe on this synthetic market instead:

    reference market  ->  "empirical" trading days (reference_day)
                      ->  estimate the QR model from them (paper_repro, s2.7)
                      ->  simulate the estimated model and compare (s2.8)

The market is built from the engine itself, but deliberately richer than the
model estimated from it, in the ways the paper says real data is richer:
    - waiting times follow a multi-modal mixture with a sharp mode at the
      exchange round-trip latency (s3.1), and racing is more intense when the
      book is lopsided (Figure 13);
    - market activity changes from day to day and hour to hour, and drifts
      slowly over the sample (Figures 9c, 9d, 20);
    - past trades bias future trades through an impact kernel (s4) that is
      deliberately not the theoretical kernel used in s4 (Figure 26b);
    - some activity happens while the spread is wider than one tick (Figure 6).
Its event probabilities follow the shapes the paper publishes for PFE
(Figures 5 and 19). All of this is invented; none of it is market data.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import log10

import numpy as np
from scipy import stats

from paper_repro import DAY, X, DaySummary, summarize_day
from qr_engine import (ASK, BID, CREATE_ASK, CREATE_BID, DEPTH, EVENTS, EVENT_INDEX, MAX_QUEUE, MAX_SIZE,
                       N_EVENTS, N_IMB_BINS, Event, Impact, Kind, MixtureClock, QRParams, Simulator)



@dataclass(frozen=True)
class TickerSpec:
    """Knobs of one synthetic stock. The defaults are the PFE-like market."""
    name: str
    activity: float = 1.0          # speed of the slow part of the clock (1 = PFE-like)
    trade_scale: float = 1.0       # multiplies trade probabilities
    queue_mean: float = 9.0        # mean size of a newly revealed queue (units)
    add_size: float = 1.9          # mean requested sizes (units of MES)
    cancel_size: float = 1.9
    trade_size: float = 2.6
    create_size: float = 2.4
    impact_m: float = 0.03         # the market's own impact feedback ...
    impact_tau: float = 120.0      # ... with a kernel (1 + t/tau)^-beta that decays
    impact_beta: float = 1.3       # more slowly than the theoretical one of s4
    day_sigma: float = 0.30        # log-activity: day-to-day dispersion
    hour_sigma: float = 0.20       # log-activity: hour-to-hour dispersion
    drift: float = 0.30            # log-activity falls by this much across the sample
    seed: int = 1


TICKERS = {
    "PFE": TickerSpec("PFE", activity=0.7, seed=11),
    "INTC": TickerSpec("INTC", activity=1.1, trade_scale=1.3, queue_mean=7.0, trade_size=3.2, seed=12),
    "VZ": TickerSpec("VZ", activity=0.8, queue_mean=10.0, seed=13),
    "T": TickerSpec("T", activity=0.6, trade_scale=0.8, queue_mean=13.0, trade_size=2.3, seed=14),
}

# Event probabilities at the best bid q-1 with a one-tick spread, against the
# imbalance: the shapes of Figures 5 (right) and 19 of the paper (PFE).
_ANCHORS = [-1.0, -0.9, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0]
_ADD_BEST = [0.08, 0.13, 0.15, 0.165, 0.175, 0.185, 0.20, 0.205, 0.215, 0.235, 0.265, 0.305, 0.32]
_CANCEL_BEST = [0.03, 0.06, 0.10, 0.15, 0.175, 0.19, 0.20, 0.215, 0.23, 0.245, 0.27, 0.31, 0.42]
_TRADE_BEST = [0.09, 0.05, 0.03, 0.012, 0.006, 0.004, 0.003, 0.002, 0.0015, 0.001, 0.001, 0.001, 0.001]

# Waiting-time mixture, log10(ns): sub-latency noise, the round-trip latency
# mode (29 microseconds), fast reactions, slow and very slow activity (s3.1).
MIX_MEANS = np.array([3.9, 4.47, 5.6, 7.3, 8.4])
MIX_SIGMAS = np.array([0.35, 0.07, 0.45, 0.50, 0.45])
SLOW = np.array([False, False, True, True, True])   # the components that market activity speeds up


def _geometric(mean: float) -> np.ndarray:
    weights = (1 - 1 / mean) ** np.arange(MAX_SIZE)
    return weights / weights.sum()


def _queue_pmf(mean: float, p_empty: float, best: bool) -> np.ndarray:
    """Overdispersed queue sizes 0..MAX_QUEUE; a best queue is never empty."""
    k = np.arange(MAX_QUEUE + 1)
    if best:
        pmf = np.where(k >= 1, stats.nbinom.pmf(np.maximum(k - 1, 0), 3, 3 / (3 + mean - 1)), 0.0)
    else:
        pmf = (1 - p_empty) * stats.nbinom.pmf(k, 3, 3 / (3 + mean))
        pmf[0] += p_empty
    return pmf / pmf.sum()


def mixture_mean(weights, means, sigmas) -> np.ndarray:
    """Mean waiting time (s) of log10-normal mixtures, along the last axis."""
    return (weights * 10.0 ** (means + 0.5 * np.log(10) * sigmas ** 2 - 9)).sum(axis=-1)


@lru_cache(maxsize=None)
def reference_mixture(spec: TickerSpec) -> tuple:
    """Mixture tables (21, 2, 12, 5) of the reference market at activity 1."""
    a = np.abs(X)
    weights = np.zeros((N_IMB_BINS, 2, N_EVENTS, 5))
    fast = 0.30 + 0.30 * a ** 2                          # lopsided books: more racing
    for j, e in enumerate(EVENTS):
        f = np.minimum(0.85, fast * (1 + 1.2 * a ** 2)) if e.kind == Kind.TRADE else fast
        g = 0.35 + 0.5 * a                               # share of "slow" among the slow part
        weights[:, 0, j] = np.stack([0.4 * f, 0.4 * f, 0.2 * f, (1 - f) * g, (1 - f) * (1 - g)], axis=-1)
        f2 = np.full_like(a, 0.5)                        # a wide spread is closed quickly
        weights[:, 1, j] = np.stack([0.3 * f2, 0.4 * f2, 0.3 * f2, 0.8 * (1 - f2), 0.2 * (1 - f2)], axis=-1)
    shape = weights.shape
    means = np.broadcast_to(MIX_MEANS - SLOW * log10(spec.activity), shape).copy()
    sigmas = np.broadcast_to(MIX_SIGMAS, shape).copy()
    return weights, means, sigmas


def shifted_mixture(tables: tuple, activity: float) -> tuple:
    """The same mixture with the slow components sped up by `activity` (the latency mode stays)."""
    weights, means, sigmas = tables
    return weights, means - SLOW * log10(activity), sigmas


@lru_cache(maxsize=None)
def reference_params(spec: TickerSpec) -> QRParams:
    """Event, size and queue tables of the reference market (its 'true' dynamics)."""
    add_b = np.interp(X, _ANCHORS, _ADD_BEST)
    cancel_b = np.interp(X, _ANCHORS, _CANCEL_BEST)
    trade_b = np.interp(X, _ANCHORS, _TRADE_BEST) * spec.trade_scale
    probs = np.zeros((N_IMB_BINS, 2, N_EVENTS))

    # one-tick spread: the best bid follows the curves, the best ask is their mirror image,
    # and what is left goes to the second levels, with a little more cancelling than adding
    # so that the queues stay of a moderate size
    best = {(Kind.ADD, BID): add_b, (Kind.CANCEL, BID): cancel_b, (Kind.TRADE, BID): trade_b,
            (Kind.ADD, ASK): add_b[::-1], (Kind.CANCEL, ASK): cancel_b[::-1], (Kind.TRADE, ASK): trade_b[::-1]}
    rest = 1 - sum(best.values())
    for j, e in enumerate(EVENTS):
        if e.kind == Kind.CREATE:
            continue
        probs[:, 0, j] = best[(e.kind, e.side)] if e.level == 1 else rest * (0.225 if e.kind == Kind.ADD else 0.275)

    # wider spread: mostly Create events, with some activity at the best queues (Figure 6)
    wide = np.zeros((N_IMB_BINS, N_EVENTS))
    wide[:, CREATE_BID] = 0.39 * (1 - 0.4 * X)          # the smaller side tends to step in
    wide[:, CREATE_ASK] = 0.39 * (1 + 0.4 * X)
    for side in (BID, ASK):
        wide[:, EVENT_INDEX[Event(Kind.ADD, side, 1)]] = 0.04
        wide[:, EVENT_INDEX[Event(Kind.CANCEL, side, 1)]] = 0.01
        wide[:, EVENT_INDEX[Event(Kind.TRADE, side, 1)]] = 0.025 * spec.trade_scale
    probs[:, 1] = wide / wide.sum(axis=1, keepdims=True)

    sizes = np.zeros((N_IMB_BINS, 2, N_EVENTS, MAX_SIZE))
    mean_size = {Kind.ADD: spec.add_size, Kind.CANCEL: spec.cancel_size,
                 Kind.TRADE: spec.trade_size, Kind.CREATE: spec.create_size}
    for j, e in enumerate(EVENTS):
        sizes[:, :, j] = _geometric(mean_size[e.kind])

    deep = np.vstack([_queue_pmf(spec.queue_mean, 0.0, best=True)]
                     + [_queue_pmf(spec.queue_mean * 1.2, 0.06, best=False)] * (DEPTH - 1))
    mean_wait = (probs * mixture_mean(*reference_mixture(spec))).sum(axis=-1)   # (21, 2), seconds
    params = QRParams(probs, 1.0 / mean_wait, sizes, deep, mes=np.ones(DEPTH))
    params.validate()
    return params


def day_activity(spec: TickerSpec, day: int, n_days: int) -> np.ndarray:
    """Activity factor of each hour of a trading day (the last one is a half hour)."""
    rng = np.random.default_rng([spec.seed, day, 7])
    trend = spec.drift * (0.5 - day / max(n_days - 1, 1))
    level = trend + spec.day_sigma * rng.standard_normal()
    n_hours = int(np.ceil(DAY / 3600))
    return np.exp(level + spec.hour_sigma * rng.standard_normal(n_hours))


def reference_day(task) -> DaySummary:
    """One trading day of the reference market. task = (ticker, day, n_days, keep_events)."""
    ticker, day, n_days, keep_events = task
    spec = TICKERS[ticker]
    params = reference_params(spec)
    tables = reference_mixture(spec)
    activity = day_activity(spec, day, n_days)
    sim = Simulator(params, seed=[spec.seed, day, 1],
                    impact=Impact(spec.impact_m, spec.impact_tau, spec.impact_beta))
    for h, a in enumerate(activity):
        sim.clock = MixtureClock(*shifted_mixture(tables, a), seed=[spec.seed, day, 2, h])
        end = min((h + 1) * 3600.0, DAY)
        if sim.t < end:
            sim.run(duration=end - sim.t)
    return summarize_day(sim.recording(), keep_events, activity)

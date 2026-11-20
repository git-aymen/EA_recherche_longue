"""Support code for 09_paper_figures.ipynb: reproducing the figures of
Noble, Rosenbaum, Souilmi (2026) with qr_engine.

The paper calibrates on two years of Databento MBP-10 data, which this project
does not have. The notebook therefore follows the paper's recipe end to end on
a synthetic *reference market* that plays the role of the empirical data:

    reference market  ->  "empirical" recordings, one per trading day
                      ->  estimate the QR model from them (s2.7, app. F)
                      ->  simulate the estimated model and compare (s2.8)

The reference market is built from the engine itself, but it is deliberately
richer than the model that gets estimated from it, in the ways the paper says
real data is richer:
    - waiting times follow a multi-modal mixture with a sharp mode at the
      exchange round-trip latency (s3.1), and racing is more intense when the
      book is lopsided (Figure 13);
    - market activity changes from day to day and hour to hour, and drifts
      slowly over the sample (Figures 9c, 9d, 20);
    - past trades bias future trades through an impact kernel (s4) that is
      deliberately not the theoretical kernel used in s4 (Figure 26b);
    - some activity happens while the spread is wider than one tick (Figure 6).
Its event probabilities follow the shapes the paper publishes for PFE
(Figures 5 and 19). All of this is invented to look like the paper's data;
none of it is market data.

Everything heavy runs in worker functions so it can be spread over processes.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass, field
from functools import lru_cache
from math import exp, log10
from types import SimpleNamespace
from typing import Optional

import numpy as np
from scipy import stats

from qr_engine import (ASK, BID, CREATE_ASK, CREATE_BID, DEPTH, EVENTS, EVENT_INDEX, MAX_QUEUE, MAX_SIZE,
                       N_EVENTS, N_IMB_BINS, TRADE_ASK, TRADE_BID, Event, Impact, ImbalanceTaker, Kind,
                       MixtureClock, QRParams, SignalTaker, Simulator, TWAP, Tally,
                       hourly_volume, last_trade_prices, market_trades, mid_at)

TICK = 0.01                       # dollars per tick
DAY = 5.5 * 3600                  # 10:00 to 15:30, as in the paper (s2.7)
FIVE_MIN = 300.0
BINS_PER_DAY = int(DAY // FIVE_MIN)            # T = 66 (s2.8)
X = (np.arange(N_IMB_BINS) - 10) / 10          # imbalance bin labels
LEVEL_MAX = 400                                # total best volume l = q-1 + q1 is clipped here

ADD_BID_1 = EVENT_INDEX[Event(Kind.ADD, BID, 1)]
CANCEL_BID_1 = EVENT_INDEX[Event(Kind.CANCEL, BID, 1)]
ADD_ASK_1 = EVENT_INDEX[Event(Kind.ADD, ASK, 1)]
CANCEL_ASK_1 = EVENT_INDEX[Event(Kind.CANCEL, ASK, 1)]


# ---------------------------------------------------------------------------
# The synthetic reference market
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# What we keep from one simulated day
# ---------------------------------------------------------------------------

@dataclass
class DaySummary:
    """Statistics of one trading day, enough for every figure of the paper.

    tally         counts for estimation (s2.7) and the clock fit (app. F)
    hourly        volume traded by the market in each complete hour
    prices        last trade price in each 5-minute window (66 per day)
    mids          mid-price at the start and at the end of each 5-minute window (67)
    spread_trades number of market trades at spread 1, 2, 3, 4, 5+
    by_level      (n = 1 only) counts by total best volume l = q-1 + q1 and
                  imbalance: "count" (L, 21), "best_bid" and "best_ask" (L, 21, 3)
                  for Add, Cancel and Trade at q-1 and at q1, "dt" (L, 21)
                  summed waiting times
    events        optional per-event arrays (for the impact likelihood)
    activity      the hourly activity factors (reference market only)
    """
    tally: Tally
    hourly: np.ndarray
    prices: np.ndarray
    mids: np.ndarray
    spread_trades: np.ndarray
    by_level: dict
    n_events: int
    events: Optional[SimpleNamespace] = None
    activity: Optional[np.ndarray] = None


def summarize_day(rec, keep_events: bool = False, activity=None) -> DaySummary:
    tally = Tally(2).add(rec)
    trades = market_trades(rec)

    spread = np.minimum(rec.before("spread")[trades], 5)
    spread_trades = np.bincount(spread, minlength=6)[1:]

    grid = np.arange(0.0, DAY + 1e-9, FIVE_MIN)
    mids = mid_at(rec, grid)
    prices = last_trade_prices(rec, every=FIVE_MIN, n_bins=BINS_PER_DAY)

    market = (rec.own == 0) & (rec.spr == 0) & (rec.dt > 0)
    level = np.minimum(rec.before("bid1") + rec.before("ask1"), LEVEL_MAX)[market]
    imb, ev, dt = rec.imb[market], rec.event[market], rec.dt[market]
    count = np.zeros((LEVEL_MAX + 1, N_IMB_BINS))
    np.add.at(count, (level, imb), 1)
    dts = np.zeros((LEVEL_MAX + 1, N_IMB_BINS))
    np.add.at(dts, (level, imb), dt)
    best = {}
    for name, events in (("best_bid", (ADD_BID_1, CANCEL_BID_1, TRADE_BID)),
                         ("best_ask", (ADD_ASK_1, CANCEL_ASK_1, TRADE_ASK))):
        best[name] = np.zeros((LEVEL_MAX + 1, N_IMB_BINS, 3))
        for k, j in enumerate(events):
            sel = ev == j
            np.add.at(best[name][:, :, k], (level[sel], imb[sel]), 1)

    events = None
    if keep_events:
        events = SimpleNamespace(own=rec.own.astype(np.int8), time=rec.time, event=rec.event.astype(np.int8),
                                 size=rec.size.astype(np.int32), imb=rec.imb.astype(np.int8),
                                 spr=rec.spr.astype(np.int8))
    return DaySummary(tally, hourly_volume(rec), prices, mids, spread_trades,
                      {"count": count, "dt": dts, **best}, int((rec.own == 0).sum()),
                      events, activity)


# ---------------------------------------------------------------------------
# Workers (module level so that they can run in other processes)
# ---------------------------------------------------------------------------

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


def model_day(task) -> DaySummary:
    """One trading day of an estimated QR model.

    task = (params, seed, clock_tables or None, impact (m, tau, beta) or None)
    """
    params, seed, tables, impact = task
    clock = None if tables is None else MixtureClock(*tables, seed=[seed, 2])
    sim = Simulator(params, seed=[seed, 1], clock=clock,
                    impact=None if impact is None else Impact(*impact))
    sim.run(duration=DAY)
    return summarize_day(sim.recording())


def metaorder_path(task) -> tuple:
    """Average-path ingredients of one metaorder (s4).

    task = (params, seed, impact (m, tau, beta) or None, total, child, execution, horizon, step)
    Returns (mid change on the grid, executed volume on the grid).
    """
    params, seed, impact, total, child, execution, horizon, step = task
    buyer = TWAP(side=+1, total=total, child_size=child, start=0.0, duration=execution)
    sim = Simulator(params, seed=seed, impact=None if impact is None else Impact(*impact),
                    strategy=buyer, record=False)
    start = sim.book.mid
    grid = np.arange(0.0, horizon + 1e-9, step)
    move, volume = np.empty(len(grid)), np.empty(len(grid))
    for k, t in enumerate(grid):
        if sim.t < t:
            sim.run(duration=t - sim.t)
        move[k] = sim.book.mid - start
        volume[k] = buyer.volume
    return move, volume


class GridOUSignal:
    """The OU alpha of s5.1, drawn once on a grid of `step` seconds and held in between.

    Same interface as qr_engine.OUSignal (value(t) and scale). Because the
    whole path is drawn up front from its own seed, every run with that seed
    sees the same alpha path, whatever the market and the strategy do: runs
    that differ only by a strategy parameter can then be compared directly.
    """

    def __init__(self, kappa: float, sigma: float, scale: float, hours: float, seed, step: float = 1.0):
        from scipy.signal import lfilter
        n = int(hours * 3600 / step) + 2
        z = np.random.default_rng(seed).standard_normal(n)
        decay = exp(-kappa * step)
        x = sigma * np.sqrt((1 - decay ** 2) / (2 * kappa)) * z
        x[0] = sigma / np.sqrt(2 * kappa) * z[0]                     # start from the stationary law
        self._alpha = lfilter([1.0], [1.0, -decay], x).tolist()
        self.kappa, self.sigma, self.scale, self.step = kappa, sigma, scale, step

    def value(self, t: float) -> float:
        return self._alpha[int(t / self.step)]


def signal_run(task) -> tuple:
    """Minute bars of a market driven by an OU alpha signal (Figure 16).

    task = (params, seed, impact (m, tau, beta) or None, (kappa, sigma, scale), hours)
    Returns (alpha at each minute, mid at each minute).
    """
    params, seed, impact, ou, hours = task
    signal = GridOUSignal(*ou, hours=hours, seed=[seed, 3])
    sim = Simulator(params, seed=seed, impact=None if impact is None else Impact(*impact),
                    signal=signal, record=False)
    alphas, mids = [], []
    for minute in range(int(hours * 60) + 1):
        if sim.t < minute * 60.0:
            sim.run(duration=minute * 60.0 - sim.t)
        alphas.append(signal.value(sim.t))
        mids.append(sim.book.mid)
    return np.array(alphas), np.array(mids)


def mf_run(task) -> dict:
    """The mid-frequency strategy of s5.1 over `hours` of trading.

    task = (params, seed, impact (m, tau, beta) or None, (kappa, sigma, scale),
            threshold, max_inventory, q_max, hours)
    """
    params, seed, impact, ou, threshold, max_inventory, q_max, hours = task
    signal = GridOUSignal(*ou, hours=hours, seed=[seed, 3])
    trader = SignalTaker(signal, threshold, max_inventory, q_max)
    sim = Simulator(params, seed=seed, impact=None if impact is None else Impact(*impact),
                    signal=signal, strategy=trader, record=False)
    sim.run(duration=hours * 3600.0)
    return dict(realized=trader.realized_pnl, marked=trader.pnl(sim.book.mid),
                fills=trader.n_fills, volume=trader.volume)


def hft_run(task) -> dict:
    """The high-frequency imbalance strategy of s5.2 over `hours` of trading.

    task = (params, clock_tables, seed, impact (m, tau, beta), self_impact,
            threshold, max_inventory, q_max, latency (mu, sigma, low, high), hours)
    """
    (params, tables, seed, impact, self_impact, threshold, max_inventory, q_max,
     latency, hours) = task
    mu, sd, low, high = latency
    taker = ImbalanceTaker(threshold, max_inventory, q_max, latency_log10_ns=(mu, sd),
                           latency_bounds=(low, high), seed=[seed, 4])
    sim = Simulator(params, seed=seed, clock=MixtureClock(*tables, seed=[seed, 2]),
                    impact=Impact(*impact), strategy=taker, self_impact=self_impact, record=False)
    sim.run(duration=hours * 3600.0)
    return dict(realized=taker.realized_pnl, marked=taker.pnl(sim.book.mid), fills=taker.n_fills,
                missed=taker.n_missed, volume=taker.volume)


# ---------------------------------------------------------------------------
# Running many tasks
# ---------------------------------------------------------------------------

def n_workers() -> int:
    return max(1, (os.cpu_count() or 2))


def parallel_map(func, tasks, processes: Optional[int] = None):
    """func over tasks in worker processes, results in task order (a generator)."""
    tasks = list(tasks)
    processes = min(processes or n_workers(), len(tasks)) if tasks else 1
    if processes <= 1:
        yield from map(func, tasks)
        return
    methods = mp.get_all_start_methods()
    ctx = mp.get_context("fork" if "fork" in methods else methods[0])
    with ctx.Pool(processes) as pool:
        yield from pool.imap(func, tasks)


@dataclass
class Dataset:
    """Day summaries of one market, reduced as they arrive."""
    days: list = field(default_factory=list)          # DaySummary without its tally
    tally: Tally = field(default_factory=lambda: Tally(2))
    windows: list = field(default_factory=list)       # tallies of consecutive groups of days
    events: list = field(default_factory=list)        # per-event arrays of the days that kept them

    @classmethod
    def collect(cls, summaries, n_windows: int = 1, n_days: Optional[int] = None) -> "Dataset":
        data = cls()
        data.windows = [Tally(2) for _ in range(n_windows)]
        summaries = list(summaries) if n_days is None else summaries
        total = n_days if n_days is not None else len(summaries)
        for d, summary in enumerate(summaries):
            data.tally += summary.tally
            data.windows[min(d * n_windows // max(total, 1), n_windows - 1)] += summary.tally
            if summary.events is not None:
                data.events.append(summary.events)
            summary.tally = None
            summary.events = None
            data.days.append(summary)
        return data

    @property
    def hourly(self) -> np.ndarray:
        return np.concatenate([d.hourly for d in self.days])

    @property
    def volatility(self) -> np.ndarray:
        """sigma_day of s2.8 for each day, in dollars."""
        out = []
        for d in self.days:
            p = d.prices[~np.isnan(d.prices)] * TICK
            out.append(np.sqrt(np.sum(np.diff(p) ** 2) / (len(p) - 1)))
        return np.array(out)

    @property
    def returns(self) -> np.ndarray:
        """Five-minute mid-to-mid returns within each day, in ticks."""
        return np.concatenate([np.diff(d.mids) for d in self.days])

    @property
    def spread_trades(self) -> np.ndarray:
        return sum(d.spread_trades for d in self.days)

    def by_level(self, name: str) -> np.ndarray:
        return sum(d.by_level[name] for d in self.days)


# ---------------------------------------------------------------------------
# Small analysis helpers shared by several figures
# ---------------------------------------------------------------------------

EVENT_TYPES = ("Add", "Cancel", "Create_Ask", "Create_Bid", "Trade")     # the categories of Figure 9a


def event_type_shares(tally: Tally) -> np.ndarray:
    """Share of each category of Figure 9a among all events (residual rows folded into trades)."""
    counts = tally.events.sum(axis=(0, 1))
    kinds = np.array([e.kind for e in EVENTS])
    return np.array([counts[kinds == Kind.ADD].sum(), counts[kinds == Kind.CANCEL].sum(),
                     counts[CREATE_ASK], counts[CREATE_BID],
                     counts[kinds == Kind.TRADE].sum()]) / counts.sum()


def coarse_log_dt(tally: Tally, edges: np.ndarray) -> np.ndarray:
    """Histogram of log10(waiting time in ns) over all events, re-binned on `edges` (a density)."""
    from qr_engine import LOG_DT_CENTRES
    fine = tally.log_dt.sum(axis=(0, 1, 2))
    counts, _ = np.histogram(LOG_DT_CENTRES, bins=edges, weights=fine)
    return counts / counts.sum() / np.diff(edges)


def mode_region(density: np.ndarray, centres: np.ndarray, drop: float = 0.7) -> tuple:
    """(mode, left, right): the highest bin and where the density first falls below
    drop * peak on each side of it (the band of Figure 11, right)."""
    k = int(np.argmax(density))
    level = drop * density[k]
    left = next((centres[i] for i in range(k, -1, -1) if density[i] < level), centres[0])
    right = next((centres[i] for i in range(k, len(density)) if density[i] < level), centres[-1])
    return centres[k], left, right


def trades_by_imbalance(tally: Tally, low: float = -np.inf, high: float = np.inf) -> np.ndarray:
    """Number of trades per imbalance bin whose waiting time (log10 ns) lies in [low, high]."""
    from qr_engine import LOG_DT_CENTRES
    window = (LOG_DT_CENTRES >= low) & (LOG_DT_CENTRES <= high)
    return tally.log_dt[:, :, [TRADE_BID, TRADE_ASK]][..., window].sum(axis=(1, 2, 3))


def mean_wait_by_imbalance(tally: Tally) -> np.ndarray:
    """E[dt | Imb, n = 1] in ns for the bins 0, 0.1, ..., 1, pooling +x with -x (s2.7)."""
    dt = tally.dt_sum[:, 0].sum(axis=-1)
    n = tally.timed[:, 0].sum(axis=-1)
    pooled_dt, pooled_n = dt + dt[::-1], n + n[::-1]
    return (pooled_dt / pooled_n)[10:] * 1e9


def best_bid_probs(params: QRParams) -> np.ndarray:
    """(21, 3) probabilities of Add, Cancel and Trade at the best bid, spread 1 (Figure 5, right)."""
    return params.event_probs[:, 0, [ADD_BID_1, CANCEL_BID_1, TRADE_BID]]

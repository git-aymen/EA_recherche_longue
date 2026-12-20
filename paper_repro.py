"""Support code for 09_paper_figures.ipynb: reproducing the figures of
Noble, Rosenbaum, Souilmi (2026) with qr_engine.

The paper calibrates on two years of Databento MBP-10 data, which this project
does not have. The data side lives in data/reference_market.py (a synthetic
market that plays the role of the empirical data); this module holds what is
done with a trading day once it exists, whatever its source:

    one trading day   ->  DaySummary (summarize_day)
    many days         ->  Dataset (estimation counts, volumes, returns, ...)
    estimated model   ->  simulated days (model_day), metaorders, strategies

Everything heavy runs in worker functions so it can be spread over processes.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass, field
from math import exp
from types import SimpleNamespace
from typing import Optional

import numpy as np

from qr_engine import (ASK, BID, CREATE_ASK, CREATE_BID, EVENTS, EVENT_INDEX,
                       N_IMB_BINS,TRADE_ASK, TRADE_BID, Event, Impact, ImbalanceTaker, Kind,
                       MixtureClock, QRParams, SignalTaker, Simulator, TWAP, Tally,
                       hourly_volume, last_trade_prices, load_compiled_loop, market_trades, mid_at)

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
    load_compiled_loop()                      # once here rather than in every worker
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

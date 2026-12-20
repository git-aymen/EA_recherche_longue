"""Support code for 10_optimal_thresholds.ipynb: Monte Carlo evaluation of the
mid-frequency alpha strategy of Noble, Rosenbaum, Souilmi (2026), s5.1.

The unit of the Monte Carlo is one trading day (10:00 to 15:30, as in s2.7):
    - the market starts from a fresh book, an empty impact memory (phi = 0) and
      an alpha drawn from its stationary law;
    - the strategy trades on alpha until the close, then closes its position
      with market orders through the same simulated book;
    - its P&L for the day is the cash it ends with, flat. The cost of closing
      the position, impact included, is therefore part of the P&L.

Common random numbers: a day is identified by a seed (stream, day). Every
configuration run with the same seed sees the same alpha path and starts from
the same market randomness, so differences between configurations are not
blurred by different luck.

Everything heavy runs in worker processes. The model (estimated tables, clock,
signal) is handed to each worker once, through the pool initializer, rather
than with every job.
"""

from __future__ import annotations

import multiprocessing as mp
import os
from dataclasses import dataclass
from typing import NamedTuple, Optional

import numpy as np
import pandas as pd

from qr_engine import Impact, MixtureClock, Order, QRParams, Simulator, Strategy, _Stream, load_compiled_loop
from paper_repro import DAY, GridOUSignal


# ---------------------------------------------------------------------------
# What is simulated
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Model:
    """The market tables and the alpha signal, shared by every run."""
    params: QRParams      # estimated QR model (s2.7)
    clock: tuple          # (weights, means, sigmas) of the mixture clock (s3, app. F)
    ou: tuple             # alpha: (kappa, sigma, scale lambda), as for GridOUSignal (s5.1)


@dataclass(frozen=True)
class Market:
    """Which mechanisms are switched on.

    impact        (m, tau, beta) of the memory of s4, or None for the baseline QR model
    self_impact   whether the strategy's own trades feed that memory (s5.2)
    mixture_clock multi-modal waiting times instead of the exponential clock (s3.2)
    latency       (mu, sd, low, high) of log10(order delay in ns), truncated normal;
                  an order whose delay is longer than the next market event's
                  waiting time loses the race and is not executed (s3.3, s5.2).
                  None: orders reach the book instantly.
    """
    name: str
    impact: Optional[tuple] = None
    self_impact: bool = True
    mixture_clock: bool = False
    latency: Optional[tuple] = None


class Config(NamedTuple):
    """The strategy's parameters.

    theta          alpha threshold
    max_inventory  the position stays within +/- max_inventory units
    order_size     q_max: largest order, further capped by the best queue (s5.1)
    direction      +1 follows alpha (buy when alpha > theta), -1 fades it
    """
    theta: float
    max_inventory: int
    order_size: int
    direction: int = 1


# ---------------------------------------------------------------------------
# The strategy
# ---------------------------------------------------------------------------

class AlphaTrader(Strategy):
    """The mid-frequency strategy of s5.1, over one trading day that ends flat.

    Until `close`: buy at the ask while direction * alpha > threshold, sell at
    the bid while direction * alpha < -threshold, in orders of at most
    order_size, as long as the position stays within +/- max_inventory. Like
    SignalTaker, it only trades when the spread is one tick, and the simulator
    asks it at most once per market event (the cooldown of s5.1).

    From `close` on it opens nothing and closes its position, in orders of at
    most order_size, against whatever the book offers.

    latency is (mu, sd, low, high) of log10(delay in ns), or None for no delay.
    inventory_time accumulates |inventory| x time, for the average position.
    """

    def __init__(self, signal, threshold: float, max_inventory: int, order_size: int, close: float,
                 direction: int = 1, latency: Optional[tuple] = None, seed=None):
        super().__init__()
        if direction not in (1, -1):
            raise ValueError("direction is +1 (follow alpha) or -1 (fade it)")
        if max_inventory < 1 or order_size < 1:
            raise ValueError("max_inventory and order_size must be at least 1")
        self.signal, self.threshold, self.direction = signal, threshold, direction
        self.max_inventory, self.order_size, self.close = max_inventory, order_size, close
        self.latency = latency
        self._z = _Stream(np.random.default_rng(seed).standard_normal) if latency is not None else None
        self.inventory_time = 0.0
        self._t = 0.0

    def delay(self) -> float:
        """Latency of the next order, in seconds."""
        if self.latency is None:
            return 0.0
        mu, sd, low, high = self.latency
        while True:
            x = mu + sd * self._z()
            if low <= x <= high:
                return 10.0 ** (x - 9.0)

    def on_event(self, sim):
        t = sim.t
        self.inventory_time += abs(self.inventory) * (t - self._t)
        self._t = t
        if sim.book.spread != 1:
            return None
        if t >= self.close:
            if self.inventory == 0:
                return None
            side = -1 if self.inventory > 0 else 1
            return Order(side, min(self.order_size, abs(self.inventory)), self.delay())
        a = self.direction * self.signal.value(t)
        side = 1 if a > self.threshold else -1 if a < -self.threshold else 0
        room = self.max_inventory - side * self.inventory
        if side == 0 or room <= 0:
            return None
        return Order(side, min(self.order_size, room), self.delay())


# ---------------------------------------------------------------------------
# One trading day
# ---------------------------------------------------------------------------

UNWIND_LIMIT = 1800.0     # seconds allowed after the close to get flat (it takes a few seconds)

_MODEL: Optional[Model] = None


def use(model: Model) -> None:
    """Set the model that run_day and evaluate work with (also run in each worker)."""
    global _MODEL
    _MODEL = model


def _build(market: Market, config: Config, seed, day: float):
    """Simulator, strategy and signal of one day, seeded from (stream, day)."""
    if _MODEL is None:
        raise RuntimeError("call strategy_mc.use(model) first")
    seed = list(seed)
    signal = GridOUSignal(*_MODEL.ou, hours=(day + UNWIND_LIMIT) / 3600 + 0.5, seed=seed + [3])
    trader = AlphaTrader(signal, config.theta, config.max_inventory, config.order_size, close=day,
                         direction=config.direction, latency=market.latency, seed=seed + [4])
    clock = MixtureClock(*_MODEL.clock, seed=seed + [2]) if market.mixture_clock else None
    impact = Impact(*market.impact) if market.impact is not None else None
    sim = Simulator(_MODEL.params, seed=seed + [1], clock=clock, impact=impact, signal=signal,
                    strategy=trader, self_impact=market.self_impact, record=False)
    return sim, trader, signal


def _unwind(sim, trader, day: float) -> None:
    while trader.inventory != 0 and sim.t < day + UNWIND_LIMIT:
        sim.step()


def run_day(market: Market, config: Config, seed, day: float = DAY) -> dict:
    """Trade one day and close the position; P&L and activity of the day.

    pnl        cash at the end of the day, flat (ticks x units): the objective
    marked     cash + inventory x mid at the close, before closing the position
    realized   the paper's "realized P&L": cash the last time the position was flat
    volume     units traded during the day, closing trades included
    fills      strategy orders executed; missed: orders that lost a latency race
    avg_inventory   time-average of |inventory| over the day
    inventory_close position held at the close, which the unwind then closes
    """
    sim, trader, _ = _build(market, config, seed, day)
    sim.run(duration=day)
    marked, realized, held = trader.pnl(sim.book.mid), trader.realized_pnl, trader.inventory
    _unwind(sim, trader, day)
    flat = trader.inventory == 0
    return dict(pnl=trader.cash if flat else trader.pnl(sim.book.mid), marked=marked, realized=realized,
                volume=trader.volume, fills=trader.n_fills, missed=trader.n_missed,
                avg_inventory=trader.inventory_time / day, inventory_close=held, flat=flat,
                events=sim.n_events)


def trace_day(market: Market, config: Config, seed, every: float = 10.0, day: float = DAY):
    """One day sampled every `every` seconds, for pictures.

    Returns (frame, pnl): the frame has time, alpha, inventory, mid, the
    P&L marked at the mid, and the two parts of the trade bias of s5.1,
    m * phi (memory) and -lambda * alpha (signal). pnl is the final, flat P&L.
    """
    sim, trader, signal = _build(market, config, seed, day)
    rows = []
    for t in np.arange(every, day + every / 2, every):
        if sim.t < t:
            sim.run(duration=t - sim.t)
        memory = sim.impact.m * sim.impact.phi(sim.t) if sim.impact is not None else 0.0
        alpha = signal.value(sim.t)
        rows.append((sim.t, alpha, trader.inventory, sim.book.mid, trader.pnl(sim.book.mid),
                     memory, -signal.scale * alpha))
    _unwind(sim, trader, day)
    frame = pd.DataFrame(rows, columns=["time", "alpha", "inventory", "mid", "pnl", "memory_bias", "signal_bias"])
    return frame, trader.cash


# ---------------------------------------------------------------------------
# Many days, in parallel
# ---------------------------------------------------------------------------

def _job(job) -> dict:
    market, config, seed = job
    row = dict(market=market.name, theta=config.theta, max_inventory=config.max_inventory,
               order_size=config.order_size, direction=config.direction, stream=seed[0], day=seed[1])
    row.update(run_day(market, config, seed))
    return row


def evaluate(jobs, processes: Optional[int] = None) -> pd.DataFrame:
    """Run (market, config, (stream, day)) jobs; one row per simulated day, in job order."""
    jobs = list(jobs)
    if not jobs:
        return pd.DataFrame()
    processes = min(processes or os.cpu_count() or 1, len(jobs))
    if processes <= 1:
        rows = [_job(job) for job in jobs]
    else:
        methods = mp.get_all_start_methods()
        ctx = mp.get_context("fork" if "fork" in methods else methods[0])
        load_compiled_loop()                  # once here rather than in every worker
        with ctx.Pool(processes, initializer=use, initargs=(_MODEL,)) as pool:
            rows = list(pool.imap(_job, jobs, chunksize=1))
    return pd.DataFrame(rows)


def grid_jobs(market: Market, configs, stream: int, days) -> list:
    """Every config on every day of `stream`: the same days for all (common random numbers)."""
    return [(market, config, (stream, d)) for config in configs for d in days]


def _key(market: Market, config: Config, seed) -> tuple:
    return (market.name, *config, *seed)


class Runs:
    """Every day simulated so far. Asking again for a day already simulated reuses it.

    runs(jobs) returns the rows of those jobs, in job order, simulating only the
    new ones. Markets are told apart by name, so give different markets
    different names.
    """

    def __init__(self, processes: Optional[int] = None):
        self.frame = pd.DataFrame()
        self.processes = processes
        self._row = {}

    def __call__(self, jobs) -> pd.DataFrame:
        jobs = list(jobs)
        keys = [_key(*job) for job in jobs]
        todo = list({k: job for k, job in zip(keys, jobs) if k not in self._row}.items())
        if todo:
            start = len(self.frame)
            new = evaluate([job for _, job in todo], self.processes)
            self.frame = pd.concat([self.frame, new], ignore_index=True)
            self._row.update({k: start + i for i, (k, _) in enumerate(todo)})
        return self.frame.iloc[[self._row[k] for k in keys]].reset_index(drop=True)


# ---------------------------------------------------------------------------
# Reading the results
# ---------------------------------------------------------------------------

KEYS = ["market", "theta", "max_inventory", "order_size", "direction"]


def summarize(frame: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    """Mean daily P&L per configuration, with its standard error and the mean activity."""
    out = frame.groupby(keys, sort=True).agg(
        days=("pnl", "size"), pnl=("pnl", "mean"), sd=("pnl", "std"), volume=("volume", "mean"),
        fills=("fills", "mean"), missed=("missed", "mean"), avg_inventory=("avg_inventory", "mean"),
        marked=("marked", "mean"), realized=("realized", "mean"))
    out["se"] = out["sd"] / np.sqrt(out["days"])
    out["sharpe"] = out["pnl"] / out["sd"] * np.sqrt(252)          # annualised, 252 trading days
    return out.reset_index()


def paired(frame: pd.DataFrame, keys=KEYS) -> pd.DataFrame:
    """P&L as a (configuration x day) table, keeping only the days every configuration has."""
    table = frame.pivot_table(index=keys, columns=["stream", "day"], values="pnl")
    return table.dropna(axis=1)


def prob_best(table: pd.DataFrame, rng: np.random.Generator, n_boot: int = 4000) -> pd.Series:
    """Share of bootstrap resamples of the days in which each configuration has the highest mean.

    Days are resampled jointly for all configurations, which keeps the pairing
    of common random numbers.
    """
    values = table.to_numpy()
    picks = rng.integers(0, values.shape[1], (n_boot, values.shape[1]))
    best = np.argmax(values[:, picks].mean(axis=2), axis=0)
    return pd.Series(np.bincount(best, minlength=len(values)) / n_boot, index=table.index)


def paired_difference(table: pd.DataFrame, a, b) -> tuple:
    """Mean of P&L(a) - P&L(b) over the shared days, and its standard error."""
    d = table.loc[a].to_numpy() - table.loc[b].to_numpy()
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))

"""Queue-reactive order book engine.

Based on Noble, Rosenbaum, Souilmi (2026), "Bridging the Reality Gap in Limit
Order Book Simulation". Section numbers in the comments refer to that paper.

Contents
    Block 1  OrderBook                    the book state and read-only views   (s2.2)
    Block 2  OrderBook.apply              how each event changes the book      (s2.2, s2.4, s2.5)
    Block 3  imbalance_bin, EVENTS, QRParams, toy_params                       (s2.3, s2.4)
    Block 4  Simulator, Recording         the simulation loop                  (s2.6)
    Block 5  estimate_*, mid_at, returns  reading a recording back             (s2.7, s2.8)
    Block 6  ExponentialClock, MixtureClock                                    (s3.2, app. F)
    Block 7  fit_kernel, Impact           market impact feedback               (s4, app. D)
    Block 8  Order, Strategy and examples, OUSignal                            (s3.3, s5)

Conventions
    side      BID = -1, ASK = +1
    level     1 is the best queue, 2 is one tick behind it, and so on
    queue     q_{side * level}: q-1 is the best bid, q1 the best ask
    prices    integers, in ticks
    sizes     integers, in units of the median event size (MES) of the level
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from enum import IntEnum
from math import exp, lgamma, sqrt
from typing import Callable, NamedTuple, Optional

import numpy as np
from scipy.optimize import nnls

BID, ASK = -1, +1

DEPTH = 4          # queues tracked on each side (q1..q4)
EVENT_DEPTH = 2    # Add / Cancel can target levels 1..EVENT_DEPTH only
MAX_SIZE = 50      # order sizes are capped at 50 units (s2.5)
N_IMB_BINS = 21    # imbalance bins -1.0, -0.9, ..., 0, ..., 0.9, 1.0


# ---------------------------------------------------------------------------
# Events (s2.4)
# ---------------------------------------------------------------------------

class Kind(IntEnum):
    ADD = 0      # limit order joining an existing queue
    CANCEL = 1   # cancellation from a queue
    TRADE = 2    # market order consuming the best queue
    CREATE = 3   # limit order placed one tick inside the spread


class Event(NamedTuple):
    """An event e = (kind, side, level); the target queue is q_{side * level}.

    TRADE names the queue that is consumed, so Event(TRADE, ASK, 1) is a buy
    and Event(TRADE, BID, 1) is a sell. CREATE has level 0 by convention:
    Event(CREATE, BID, 0) is the paper's CreateBid.
    """
    kind: Kind
    side: int
    level: int

    @property
    def name(self) -> str:
        side = "bid" if self.side == BID else "ask"
        label = f"{self.kind.name.capitalize()}_{side}"
        return label if self.kind in (Kind.TRADE, Kind.CREATE) else f"{label}_{self.level}"


def _all_events() -> tuple:
    events = []
    for kind in (Kind.ADD, Kind.CANCEL):
        for level in range(1, EVENT_DEPTH + 1):
            for side in (BID, ASK):
                events.append(Event(kind, side, level))
    events += [Event(Kind.TRADE, BID, 1), Event(Kind.TRADE, ASK, 1)]
    events += [Event(Kind.CREATE, BID, 0), Event(Kind.CREATE, ASK, 0)]
    return tuple(events)


EVENTS = _all_events()                                   # the 12 possible events
N_EVENTS = len(EVENTS)
EVENT_INDEX = {e: i for i, e in enumerate(EVENTS)}       # Event -> column in the tables
# MIRROR[i] is the index of event i with bid and ask swapped (used for symmetry).
MIRROR = np.array([EVENT_INDEX[Event(e.kind, -e.side, e.level)] for e in EVENTS])


# ---------------------------------------------------------------------------
# Order book (s2.2)
# ---------------------------------------------------------------------------

class OrderBook:
    """Queues indexed relative to the current best bid and ask.

    bid[0] is q-1 (best bid), bid[1] is q-2 (one tick below), ... bid[3] is q-4.
    ask[0] is q1  (best ask), ask[1] is q2  (one tick above), ... ask[3] is q4.
    The best queues are never empty; deeper queues may be.

    refill(level) -> int  gives the size of a queue newly revealed at `level`
                          after a price move. Only needed once a best queue
                          gets emptied.
    mes[level - 1]        is the median event size of that level. A queue that
                          changes level is re-expressed in the new level's
                          units (s2.5). The default (all ones) makes this a no-op.
    """

    def __init__(self, bid, ask, best_bid: int, spread: int = 1,
                 refill: Optional[Callable[[int], int]] = None, mes=None):
        self.bid = np.array(bid, dtype=np.int64)
        self.ask = np.array(ask, dtype=np.int64)
        self.best_bid = int(best_bid)
        self.spread = int(spread)
        self.refill = refill
        self.mes = np.ones(DEPTH) if mes is None else np.array(mes, dtype=float)
        self.check()

    # ----- Block 1: read-only views ---------------------------------------

    @property
    def best_ask(self) -> int:
        return self.best_bid + self.spread

    @property
    def mid(self) -> float:
        return self.best_bid + self.spread / 2

    @property
    def imbalance(self) -> float:
        """(q-1 - q1) / (q-1 + q1), in (-1, 1). Positive when the bid is larger."""
        qb, qa = int(self.bid[0]), int(self.ask[0])
        return (qb - qa) / (qb + qa)

    @property
    def imbalance_bin(self) -> int:
        return imbalance_bin(self.bid[0], self.ask[0])

    def queue(self, k: int) -> int:
        """Size of q_k for k in -DEPTH..-1 (bid) or 1..DEPTH (ask)."""
        return int(self._side(-1 if k < 0 else 1)[abs(k) - 1])

    def price(self, k: int) -> int:
        """Price in ticks of q_k."""
        return self.best_bid - (-k - 1) if k < 0 else self.best_ask + (k - 1)

    def check(self) -> None:
        """Raise if the book breaks one of its invariants."""
        if self.bid.shape != (DEPTH,) or self.ask.shape != (DEPTH,):
            raise ValueError(f"each side needs exactly {DEPTH} queues")
        if (self.bid < 0).any() or (self.ask < 0).any():
            raise ValueError("queue sizes cannot be negative")
        if self.bid[0] == 0 or self.ask[0] == 0:
            raise ValueError("the best queues cannot be empty")
        if self.spread < 1:
            raise ValueError("the spread must be at least one tick")

    def copy(self) -> "OrderBook":
        return OrderBook(self.bid, self.ask, self.best_bid, self.spread, self.refill, self.mes)

    def __repr__(self) -> str:
        bids = " ".join(f"{v:>3}" for v in self.bid[::-1])
        asks = " ".join(f"{v:>3}" for v in self.ask)
        return (f"bid {bids} | {asks} ask    "
                f"best bid {self.best_bid}, best ask {self.best_ask}, n={self.spread}")

    # ----- Block 2: applying events ---------------------------------------

    def is_possible(self, event: Event) -> bool:
        """Can this event physically happen on the current book?"""
        if event.kind == Kind.CREATE:
            return self.spread >= 2                      # needs a free tick inside the spread
        if event.kind == Kind.CANCEL:
            return self._side(event.side)[event.level - 1] > 0
        return True

    def apply(self, event: Event, size: int) -> int:
        """Apply `event` with the requested `size`; return the size actually done.

        Cancels and trades are clipped to what the queue holds, so the returned
        size can be smaller than the one asked for.
        """
        size = int(size)
        if size < 1:
            raise ValueError("size must be at least 1")
        if not self.is_possible(event):
            raise ValueError(f"{event.name} is not possible on this book: {self}")

        q = self._side(event.side)

        if event.kind == Kind.ADD:
            q[event.level - 1] += size
            return size

        if event.kind == Kind.CREATE:
            self._create(event.side, size)
            return size

        # CANCEL or TRADE: remove volume, then repair the book if the best queue is gone.
        i = event.level - 1
        done = min(size, int(q[i]))
        q[i] -= done
        if q[0] == 0:
            self._replace_best(event.side)
        return done

    def _side(self, side: int) -> np.ndarray:
        return self.bid if side == BID else self.ask

    def _rescale(self, units, from_levels, to_levels):
        """Re-express queue sizes when they move from one level to another (s2.5)."""
        ratio = self.mes[np.asarray(from_levels) - 1] / self.mes[np.asarray(to_levels) - 1]
        return np.ceil(units * ratio - 1e-9).astype(np.int64)

    def _create(self, side: int, size: int) -> None:
        """New best queue one tick inside the spread (Figure 3).

        Every queue on that side moves one level deeper and the old deepest
        queue drops out of view. The spread narrows by one tick.
        """
        q = self._side(side)
        levels = np.arange(1, DEPTH)
        q[1:] = self._rescale(q[:-1], levels, levels + 1)
        q[0] = size
        self.spread -= 1
        if side == BID:
            self.best_bid += 1

    def _replace_best(self, side: int) -> None:
        """The best queue on `side` is empty: promote the next non-empty one (Figure 2).

        If the first non-empty queue is j levels behind, every queue moves j
        levels up, the spread widens by j ticks, and the j newly revealed deep
        queues are drawn with `refill`. If all tracked queues are empty, all of
        them are redrawn; the loop repeats in the unlikely case the new best
        is drawn empty.
        """
        if self.refill is None:
            raise RuntimeError("a best queue was emptied but the book has no refill function")
        q = self._side(side)
        while q[0] == 0:
            filled = np.flatnonzero(q)
            j = int(filled[0]) if filled.size else DEPTH
            keep = DEPTH - j
            levels = np.arange(1, keep + 1)
            q[:keep] = self._rescale(q[j:], levels + j, levels)
            for i in range(keep, DEPTH):
                q[i] = self.refill(i + 1)
            self.spread += j
            if side == BID:
                self.best_bid -= j


# ---------------------------------------------------------------------------
# State projection (s2.3)
# ---------------------------------------------------------------------------

def imbalance_bin(q_bid: int, q_ask: int) -> int:
    """Imbalance bin as an integer in -10..10; the bin label is that integer / 10.

    Negative imbalances round down:  -0.47 -> -5  (bin -0.5 = [-0.5, -0.4))
    Positive imbalances round up:     0.13 ->  2  (bin  0.2 = (0.1, 0.2])
    Bin 0 holds exact balance only.

    Computed from the two queue sizes with integer arithmetic, so values that
    sit exactly on a bin edge are never misplaced by floating-point error.
    """
    q_bid, q_ask = int(q_bid), int(q_ask)
    diff, total = q_bid - q_ask, q_bid + q_ask
    if diff > 0:
        return -((-10 * diff) // total)   # ceiling
    return (10 * diff) // total           # floor (and 0 when diff == 0)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

@dataclass
class QRParams:
    """Everything the simulator needs to know about the market.

    The state is (imbalance bin, spread). Axis 0 of each table is the imbalance
    bin (index = bin + 10). Axis 1 is the spread: index 0 is n = 1, index 1 is
    n = 2, ..., and the last index pools every wider spread.

    event_probs  (21, S, 12)      probability of each event in EVENTS
    total_rate   (21, S)          total event rate Lambda, in events per second
    size_pmf     (21, S, 12, 50)  distribution of the order size 1..50
    deep_pmf     (DEPTH, M + 1)   size 0..M of a queue newly revealed at each level
    mes          (DEPTH,)         median event size per level
    """
    event_probs: np.ndarray
    total_rate: np.ndarray
    size_pmf: np.ndarray
    deep_pmf: np.ndarray
    mes: np.ndarray

    @property
    def n_spread_states(self) -> int:
        return self.event_probs.shape[1]

    def state(self, book: OrderBook) -> tuple:
        """Indices (imbalance, spread) of the book's state in the tables."""
        return book.imbalance_bin + 10, min(book.spread, self.n_spread_states) - 1

    def sample_queue(self, level: int, rng: np.random.Generator) -> int:
        """Draw the size of a queue newly revealed at `level`."""
        pmf = self.deep_pmf[level - 1]
        return int(rng.choice(len(pmf), p=pmf))

    def refill(self, rng: np.random.Generator) -> Callable[[int], int]:
        """The refill function to hand to an OrderBook."""
        return lambda level: self.sample_queue(level, rng)

    def validate(self) -> None:
        """Raise if the tables are malformed."""
        S = self.n_spread_states
        if self.event_probs.shape != (N_IMB_BINS, S, N_EVENTS):
            raise ValueError("event_probs has the wrong shape")
        if self.total_rate.shape != (N_IMB_BINS, S):
            raise ValueError("total_rate has the wrong shape")
        if self.size_pmf.shape != (N_IMB_BINS, S, N_EVENTS, MAX_SIZE):
            raise ValueError("size_pmf has the wrong shape")
        if self.deep_pmf.shape[0] != DEPTH or self.mes.shape != (DEPTH,):
            raise ValueError("deep_pmf and mes need one row per level")
        for name in ("event_probs", "size_pmf", "deep_pmf"):
            table = getattr(self, name)
            if (table < 0).any() or not np.allclose(table.sum(axis=-1), 1.0):
                raise ValueError(f"{name}: each distribution must be non-negative and sum to 1")
        if (self.total_rate <= 0).any() or (self.mes <= 0).any():
            raise ValueError("rates and median event sizes must be positive")
        creates = [i for i, e in enumerate(EVENTS) if e.kind == Kind.CREATE]
        if self.event_probs[:, 0, creates].any():
            raise ValueError("Create events are impossible when the spread is one tick")
        if self.deep_pmf[0, 0] != 0:
            raise ValueError("a new best queue (level 1) cannot be drawn empty")

    def is_symmetric(self) -> bool:
        """True if swapping bid and ask leaves the model unchanged (s2.7).

        A bid event at imbalance +x must behave like the ask event at -x.
        """
        return (np.allclose(self.event_probs, self.event_probs[::-1][:, :, MIRROR])
                and np.allclose(self.size_pmf, self.size_pmf[::-1][:, :, MIRROR])
                and np.allclose(self.total_rate, self.total_rate[::-1]))


# ---------------------------------------------------------------------------
# Toy parameters: hand-made numbers to run the engine before any calibration
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Random number helper
# ---------------------------------------------------------------------------

class _Stream:
    """Hands out random numbers one at a time from pre-drawn chunks.

    Asking numpy for one number at a time is slow; drawing a few thousand at
    once and serving them from a list is many times faster and gives exactly
    the same sequence for a given generator.
    """

    def __init__(self, draw: Callable[[int], np.ndarray], chunk: int = 4096):
        self._draw, self._chunk = draw, chunk
        self._buf, self._k = [], 0

    def __call__(self) -> float:
        if self._k == len(self._buf):
            self._buf, self._k = self._draw(self._chunk).tolist(), 0
        value = self._buf[self._k]
        self._k += 1
        return value


def _cdf(pmf: np.ndarray) -> list:
    """Cumulative distribution along the last axis, as nested lists ending at exactly 1."""
    c = np.cumsum(pmf, axis=-1)
    return (c / c[..., -1:]).tolist()


# ---------------------------------------------------------------------------
# Block 6: clocks -- how long until the next event (s2.6, s3.2, appendix F)
# ---------------------------------------------------------------------------

class ExponentialClock:
    """The baseline clock: waiting time ~ Exp(Lambda(state)), whatever the event."""

    def __init__(self, params: QRParams, seed=None):
        self._mean = (1.0 / params.total_rate).tolist()
        self._exp = _Stream(np.random.default_rng(seed).standard_exponential)

    def sample(self, i: int, s: int, j: int) -> float:
        """Waiting time in seconds, given the state (i, s) and the event index j."""
        return self._mean[i][s] * self._exp()


class MixtureClock:
    """log10(waiting time in nanoseconds) ~ Gaussian mixture, per (state, event) cell.

    weights, means, sigmas all have shape (21, S, 12, k) for k components.
    """

    def __init__(self, weights: np.ndarray, means: np.ndarray, sigmas: np.ndarray, seed=None):
        if not (weights.shape == means.shape == sigmas.shape):
            raise ValueError("weights, means and sigmas must have the same shape")
        if (weights < 0).any() or not np.allclose(weights.sum(axis=-1), 1.0):
            raise ValueError("mixture weights must be non-negative and sum to 1")
        self._cdf = _cdf(weights)
        self._means, self._sigmas = means.tolist(), sigmas.tolist()
        rng = np.random.default_rng(seed)
        self._u = _Stream(rng.random)
        self._z = _Stream(rng.standard_normal)

    def sample(self, i: int, s: int, j: int) -> float:
        c = bisect_right(self._cdf[i][s][j], self._u())
        log10_ns = self._means[i][s][j][c] + self._sigmas[i][s][j][c] * self._z()
        return 10.0 ** (log10_ns - 9.0)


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


# ---------------------------------------------------------------------------
# Block 7: market impact (s4, appendix D)
# ---------------------------------------------------------------------------

def kernel(t, tau: float = 50.0, beta: float = 1.5):
    """The decay kernel G(t) = (1 + t / tau)^(-beta)."""
    return (1.0 + np.asarray(t) / tau) ** (-beta)


def fit_kernel(tau: float = 50.0, beta: float = 1.5, n_exp: int = 12,
               half_life_min: float = 0.01, half_life_max: float = 1000.0,
               grid: tuple = (1.0, 1000.0, 500)) -> tuple:
    """Approximate G by a sum of exponentials: G(t) ~ sum_i w_i exp(-rate_i t).

    Half-lives are spaced geometrically; the weights come from non-negative
    least squares on a geometric time grid (start, stop, number of points).
    Returns (weights, rates).
    """
    rates = np.log(2) / np.geomspace(half_life_min, half_life_max, n_exp)
    t = np.geomspace(*grid)
    weights, _ = nnls(np.exp(-np.outer(t, rates)), kernel(t, tau, beta))
    return weights, rates


class Impact:
    """Memory of past signed trade flow, equation (1):

        phi_t = sum over past trades k of  G(t - t_k) * sign_k * sqrt(V_k)

    With G written as a sum of exponentials, each exponential keeps one running
    number that is decayed and incremented, so the cost per event does not
    depend on how many trades happened before.

    m scales phi into the bias applied to trade probabilities, equation (2).
    """

    def __init__(self, m: float, tau: float = 50.0, beta: float = 1.5, **fit_options):
        self.m = m
        weights, rates = fit_kernel(tau, beta, **fit_options)
        self.weights, self.rates = weights[weights > 0], rates[weights > 0]
        self.reset()

    def reset(self) -> None:
        self._parts = np.zeros(len(self.weights))
        self._t = 0.0
        self._empty = True

    def _decay_to(self, t: float) -> None:
        if t > self._t:
            if not self._empty:
                self._parts *= np.exp(-self.rates * (t - self._t))
            self._t = t

    def phi(self, t: float) -> float:
        if self._empty:
            return 0.0
        self._decay_to(t)
        return float(self._parts.sum())

    def add_trade(self, t: float, sign: int, volume: float) -> None:
        """Register a trade: sign +1 for a buy (ask consumed), -1 for a sell."""
        self._decay_to(t)
        self._parts += self.weights * (sign * sqrt(volume))
        self._empty = False


class OUSignal:
    """Ornstein-Uhlenbeck alpha signal, d(alpha) = -kappa alpha dt + sigma dW (s5.1).

    A positive alpha forecasts a price rise. It enters the trade probabilities
    through the bias  b = m * phi - scale * alpha.
    """

    def __init__(self, kappa: float, sigma: float, scale: float, seed=None):
        self.kappa, self.sigma, self.scale = kappa, sigma, scale
        self._z = _Stream(np.random.default_rng(seed).standard_normal)
        self.alpha = sigma / sqrt(2 * kappa) * self._z()     # start from the stationary law
        self._t = 0.0

    def value(self, t: float) -> float:
        """Alpha at time t (exact simulation; t must not go backwards)."""
        dt = t - self._t
        if dt > 0:
            decay = exp(-self.kappa * dt)
            std = self.sigma * sqrt((1 - decay * decay) / (2 * self.kappa))
            self.alpha = self.alpha * decay + std * self._z()
            self._t = t
        return self.alpha


# ---------------------------------------------------------------------------
# Block 8: the user's own orders (s3.3, s5)
# ---------------------------------------------------------------------------

class Order(NamedTuple):
    """A market order from a strategy: side +1 buys at the ask, -1 sells at the bid.

    latency is the delay in seconds before it reaches the book. If the next
    market event arrives sooner than that, the order has lost the race and is
    not executed (s3.3, s5.2).
    """
    side: int
    size: int
    latency: float = 0.0


class Strategy:
    """Base class. Override on_event to trade; the bookkeeping is done here."""

    def __init__(self):
        self.inventory = 0       # units held (negative = short)
        self.cash = 0.0          # in ticks
        self.n_fills = 0
        self.n_missed = 0

    def on_event(self, sim: "Simulator") -> Optional[Order]:
        """Called after every market event. Return an Order, or None to do nothing."""
        return None

    def on_fill(self, side: int, size: int, price: int, t: float) -> None:
        self.inventory += side * size
        self.cash -= side * size * price
        self.n_fills += 1

    def on_miss(self, order: Order, t: float) -> None:
        self.n_missed += 1

    def pnl(self, mid: float) -> float:
        """Cash plus inventory valued at the mid, in ticks."""
        return self.cash + self.inventory * mid


class TWAP(Strategy):
    """Metaorder: `total` units split into child orders sent at a constant pace."""

    def __init__(self, side: int, total: int, child_size: int, start: float, duration: float):
        super().__init__()
        self.side, self.child_size = side, child_size
        n_children = -(-total // child_size)
        self._times = (start + duration * np.arange(n_children) / n_children).tolist()
        self._next = 0
        self.remaining = total

    def on_event(self, sim):
        if self._next < len(self._times) and sim.t >= self._times[self._next]:
            self._next += 1
            size = min(self.child_size, self.remaining)
            self.remaining -= size
            return Order(self.side, size)
        return None


class SignalTaker(Strategy):
    """Mid-frequency strategy of s5.1: buy when alpha > threshold, sell when alpha < -threshold."""

    def __init__(self, signal: OUSignal, threshold: float, max_inventory: int, order_size: int):
        super().__init__()
        self.signal, self.threshold = signal, threshold
        self.max_inventory, self.order_size = max_inventory, order_size

    def on_event(self, sim):
        alpha = self.signal.value(sim.t)
        side = 1 if alpha > self.threshold else -1 if alpha < -self.threshold else 0
        room = self.max_inventory - side * self.inventory
        if side == 0 or room <= 0:
            return None
        return Order(side, min(self.order_size, room))


class ImbalanceTaker(Strategy):
    """High-frequency strategy of s5.2: trade in the direction of a lopsided book.

    Buys when the imbalance exceeds the threshold (bid much larger than ask),
    sells when it is below minus the threshold. Each order takes a random
    round-trip latency, log10(latency in ns) ~ Normal(latency_log10_ns).
    """

    def __init__(self, threshold: float = 0.85, max_inventory: int = 10, order_size: int = 5,
                 latency_log10_ns: tuple = (4.47, 0.1), seed=None):
        super().__init__()
        self.threshold, self.max_inventory, self.order_size = threshold, max_inventory, order_size
        self._mu, self._sd = latency_log10_ns
        self._z = _Stream(np.random.default_rng(seed).standard_normal)

    def on_event(self, sim):
        imb = sim.book.imbalance
        side = 1 if imb > self.threshold else -1 if imb < -self.threshold else 0
        room = self.max_inventory - side * self.inventory
        if side == 0 or room <= 0:
            return None
        latency = 10.0 ** (self._mu + self._sd * self._z() - 9.0)
        return Order(side, min(self.order_size, room), latency)


# ---------------------------------------------------------------------------
# Block 4: the simulation loop (s2.6, Algorithm 1)
# ---------------------------------------------------------------------------

def initial_book(params: QRParams, rng: np.random.Generator, best_bid: int = 3000) -> OrderBook:
    """A starting book with a one-tick spread and queues drawn from deep_pmf."""
    bid = [params.sample_queue(level, rng) for level in range(1, DEPTH + 1)]
    ask = [params.sample_queue(level, rng) for level in range(1, DEPTH + 1)]
    return OrderBook(bid, ask, best_bid, spread=1, mes=params.mes)


_COLUMNS = ("time", "dt", "event", "size", "own", "imb", "spr",
            "best_bid", "spread", "bid1", "bid2", "ask1", "ask2")


@dataclass
class Recording:
    """One row per executed event, as numpy arrays.

    time, dt          time of the event (s) and time since the previous one
    event, size       index in EVENTS and size actually executed
    own               1 if the event is a strategy's order, 0 for the market
    imb, spr          state indices just BEFORE the event (as in QRParams.state)
    best_bid, spread, bid1, bid2, ask1, ask2    the book just AFTER the event
    """
    time: np.ndarray
    dt: np.ndarray
    event: np.ndarray
    size: np.ndarray
    own: np.ndarray
    imb: np.ndarray
    spr: np.ndarray
    best_bid: np.ndarray
    spread: np.ndarray
    bid1: np.ndarray
    bid2: np.ndarray
    ask1: np.ndarray
    ask2: np.ndarray
    initial_mid: float

    def __len__(self) -> int:
        return len(self.time)

    @property
    def mid(self) -> np.ndarray:
        """Mid-price after each event, in ticks."""
        return self.best_bid + self.spread / 2

    def frame(self):
        """The recording as a pandas DataFrame, with event names."""
        import pandas as pd
        df = pd.DataFrame({name: getattr(self, name) for name in _COLUMNS})
        df["name"] = np.array([e.name for e in EVENTS])[self.event]
        df["mid"] = self.mid
        return df


class Simulator:
    """Runs Algorithm 1 and, optionally, the extensions of sections 3 to 5.

    params        the model tables
    book          starting book (drawn from params if omitted)
    seed          seed of the market's randomness (events, sizes, refills)
    clock         waiting-time sampler; exponential by default
    impact        Impact object, or None for the memoryless baseline
    signal        OUSignal object, or None
    strategy      Strategy object, or None
    self_impact   whether the strategy's own trades feed the impact memory

    The clock has its own random stream, so changing the clock does not change
    which events are drawn (as long as nothing else depends on time).
    """

    def __init__(self, params: QRParams, book: Optional[OrderBook] = None, seed=None,
                 clock=None, impact: Optional[Impact] = None, signal: Optional[OUSignal] = None,
                 strategy: Optional[Strategy] = None, self_impact: bool = True):
        main_seed, clock_seed = np.random.SeedSequence(seed).spawn(2)
        rng = np.random.default_rng(main_seed)

        self.params = params
        self.book = initial_book(params, rng) if book is None else book
        self.clock = ExponentialClock(params, clock_seed) if clock is None else clock
        self.impact, self.signal = impact, signal
        self.strategy, self.self_impact = strategy, self_impact

        self.t = 0.0
        self.n_events = 0
        self._u = _Stream(rng.random)
        self._event_cdf = _cdf(params.event_probs)
        self._size_cdf = _cdf(params.size_pmf)
        self._deep_cdf = _cdf(params.deep_pmf)
        self._n_spread = params.n_spread_states
        self._trade_bid = EVENT_INDEX[Event(Kind.TRADE, BID, 1)]
        self._trade_ask = EVENT_INDEX[Event(Kind.TRADE, ASK, 1)]
        self._p_trade_bid = params.event_probs[:, :, self._trade_bid].tolist()
        self._p_trade_ask = params.event_probs[:, :, self._trade_ask].tolist()
        self._biased = impact is not None or signal is not None
        self._pending: Optional[Order] = None
        self._rows: list = []
        self._initial_mid = self.book.mid
        self.book.refill = lambda level: bisect_right(self._deep_cdf[level - 1], self._u())

    # ----- pieces of one step ---------------------------------------------

    def bias(self) -> float:
        """b = m * phi - scale * alpha at the current time (s4.1, s5.1)."""
        b = 0.0
        if self.impact is not None:
            b += self.impact.m * self.impact.phi(self.t)
        if self.signal is not None:
            b -= self.signal.scale * self.signal.value(self.t)
        return b

    def _draw_event(self, i: int, s: int) -> int:
        """Index of the next event, from the state's probabilities.

        Equation (2): with bias b > 0 the bid-trade (sell) probability is
        multiplied by e^b, with b < 0 the ask-trade (buy) probability by e^-b,
        then everything is renormalised. That is the baseline distribution plus
        some extra probability mass on one trade event, which is how it is
        sampled here.

        An event that cannot happen on the current book (cancelling from an
        empty queue) is redrawn, which amounts to removing it and renormalising.
        """
        cdf = self._event_cdf[i][s]
        boosted, extra = -1, 0.0
        if self._biased:
            b = self.bias()
            if b > 0:
                boosted, extra = self._trade_bid, self._p_trade_bid[i][s] * (exp(b) - 1)
            elif b < 0:
                boosted, extra = self._trade_ask, self._p_trade_ask[i][s] * (exp(-b) - 1)
        book = self.book
        while True:
            v = self._u() * (1.0 + extra)
            j = boosted if v < extra else bisect_right(cdf, v - extra)
            if book.is_possible(EVENTS[j]):
                return j

    def _record(self, dt, j, size, own, i, s) -> None:
        book = self.book
        b1, b2 = book.bid[:2].tolist()
        a1, a2 = book.ask[:2].tolist()
        self._rows.append((self.t, dt, j, size, own, i, s, book.best_bid, book.spread, b1, b2, a1, a2))

    def _fill(self, order: Order, i: int, s: int) -> None:
        """Execute a strategy's market order against the best opposite queue."""
        book = self.book
        self.t += order.latency
        j = self._trade_ask if order.side > 0 else self._trade_bid
        price = book.best_ask if order.side > 0 else book.best_bid
        done = book.apply(EVENTS[j], order.size)          # capped at the size of the best queue
        if self.impact is not None and self.self_impact:
            self.impact.add_trade(self.t, order.side, done)
        self.strategy.on_fill(order.side, done, price, self.t)
        self._record(order.latency, j, done, 1, i, s)

    def step(self) -> None:
        """One pass of Algorithm 1."""
        book = self.book
        i = book.imbalance_bin + 10
        s = min(book.spread, self._n_spread) - 1

        j = self._draw_event(i, s)
        dt = self.clock.sample(i, s, j)

        order = self._pending
        if order is not None:
            self._pending = None
            if dt < order.latency:
                self.strategy.on_miss(order, self.t + order.latency)   # the market got there first
            else:
                self._fill(order, i, s)
                return            # the book has changed: draw the next market event afresh

        size = bisect_right(self._size_cdf[i][s][j], self._u()) + 1
        event = EVENTS[j]
        done = book.apply(event, size)
        self.t += dt
        self.n_events += 1
        if self.impact is not None and event.kind == Kind.TRADE:
            self.impact.add_trade(self.t, event.side, done)
        self._record(dt, j, done, 0, i, s)
        if self.strategy is not None:
            self._pending = self.strategy.on_event(self)

    # ----- running --------------------------------------------------------

    def run(self, duration: Optional[float] = None, n_events: Optional[int] = None) -> Recording:
        """Simulate `duration` more seconds and/or `n_events` more market events.

        Returns the recording of everything simulated so far.
        """
        if duration is None and n_events is None:
            raise ValueError("give a duration, a number of events, or both")
        t_end = float("inf") if duration is None else self.t + duration
        n_end = float("inf") if n_events is None else self.n_events + n_events
        while self.t < t_end and self.n_events < n_end:
            self.step()
        return self.recording()

    def recording(self) -> Recording:
        columns = list(zip(*self._rows)) if self._rows else [()] * len(_COLUMNS)
        arrays = {name: np.array(col, dtype=float if name in ("time", "dt") else np.int64)
                  for name, col in zip(_COLUMNS, columns)}
        return Recording(**arrays, initial_mid=self._initial_mid)


# ---------------------------------------------------------------------------
# Block 5: diagnostics -- reading a recording back (s2.7, s2.8)
# ---------------------------------------------------------------------------

def estimate_event_probs(rec: Recording, n_spread_states: int = 2, where=None) -> tuple:
    """Event frequencies per state, as in s2.7. Returns (probabilities, counts per state).

    Only market events are used. `where` is an optional boolean mask over the
    rows. States never visited get NaN.
    """
    keep = rec.own == 0 if where is None else (rec.own == 0) & where
    counts = np.zeros((N_IMB_BINS, n_spread_states, N_EVENTS))
    np.add.at(counts, (rec.imb[keep], rec.spr[keep], rec.event[keep]), 1)
    n = counts.sum(axis=-1)
    with np.errstate(invalid="ignore"):
        return counts / n[..., None], n


def estimate_total_rate(rec: Recording, n_spread_states: int = 2) -> np.ndarray:
    """Lambda per state = 1 / mean waiting time, as in s2.7 (NaN for unvisited states)."""
    keep = rec.own == 0
    total = np.zeros((N_IMB_BINS, n_spread_states))
    n = np.zeros((N_IMB_BINS, n_spread_states))
    np.add.at(total, (rec.imb[keep], rec.spr[keep]), rec.dt[keep])
    np.add.at(n, (rec.imb[keep], rec.spr[keep]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return n / total


def mid_at(rec: Recording, times) -> np.ndarray:
    """Mid-price in force at each of the given times (the last one set at or before it)."""
    k = np.searchsorted(rec.time, np.asarray(times), side="right") - 1
    return np.where(k >= 0, rec.mid[np.maximum(k, 0)], rec.initial_mid)


def returns(rec: Recording, horizon: float = 300.0) -> np.ndarray:
    """Mid-to-mid price changes over consecutive windows of `horizon` seconds, in ticks."""
    grid = np.arange(0.0, rec.time[-1], horizon)
    return np.diff(mid_at(rec, grid))


def event_mix(rec: Recording) -> dict:
    """Share of each event kind among market events (Figure 9a)."""
    kinds = np.array([e.kind for e in EVENTS])[rec.event[rec.own == 0]]
    return {kind.name: float(np.mean(kinds == kind)) for kind in Kind}


def imbalance_before_trades(rec: Recording) -> np.ndarray:
    """Distribution of the signed imbalance bin just before each market trade (Figure 9b).

    The imbalance is signed from the point of view of the queue that gets hit:
    negative means the trade hit the smaller of the two best queues.
    """
    is_trade = (np.array([e.kind for e in EVENTS]) == Kind.TRADE)[rec.event] & (rec.own == 0)
    side = np.array([e.side for e in EVENTS])[rec.event[is_trade]]
    own_bin = -side * (rec.imb[is_trade] - 10)
    counts = np.bincount(own_bin + 10, minlength=N_IMB_BINS)
    return counts / counts.sum()

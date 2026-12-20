"""Queue-reactive order book engine.

Based on Noble, Rosenbaum, Souilmi (2026), "Bridging the Reality Gap in Limit
Order Book Simulation". Section numbers in the comments refer to that paper.
Where the paper leaves a detail open, the engine follows the authors' public
implementation (github.com/SaadSouilmi/Queue-Reactive), and the comment says so.

Contents
    Block 1  OrderBook                    the book state and read-only views     (s2.2)
    Block 2  OrderBook.apply              how each event changes the book        (s2.2, s2.4, s2.5)
    Block 3  imbalance_bin, EVENTS, QRParams                                     (s2.3, s2.4)
    Block 4  Simulator, Recording         the simulation loop                    (s2.6)
    Block 5  estimate_*, mid_at, ...      reading a recording back               (s2.7, s2.8)
    Block 6  ExponentialClock, MixtureClock, fit_mixture                         (s3.2, app. F)
    Block 7  kernel, Impact, ImpactLikelihood   market impact feedback           (s4, app. D, app. E)
    Block 8  Order, Strategy and examples, OUSignal                              (s3.3, s5)
    Block 9  Tally, aggregate_messages    estimating the model from data         (s2.5, s2.7, app. F)

Conventions
    side      BID = -1, ASK = +1
    level     1 is the best queue, 2 is one tick behind it, and so on
    queue     q_{side * level}: q-1 is the best bid, q1 the best ask
    prices    integers, in ticks
    sizes     integers, in units of the median event size (MES) of the level
    times     seconds
"""

from __future__ import annotations

import warnings
from bisect import bisect_right
from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property, lru_cache
from math import ceil, exp, log, pi, sqrt
from typing import Callable, NamedTuple, Optional

import numpy as np
from scipy.optimize import nnls

BID, ASK = -1, +1

DEPTH = 4          # queues tracked on each side (q1..q4)
EVENT_DEPTH = 2    # Add / Cancel can target levels 1..EVENT_DEPTH only
MAX_SIZE = 50      # order sizes are capped at 50 units (s2.5)
MAX_QUEUE = 100    # largest queue size kept when estimating queue distributions
N_IMB_BINS = 21    # imbalance bins -1.0, -0.9, ..., 0, ..., 0.9, 1.0


# ---------------------------------------------------------------------------
# Events (s2.4)
# ---------------------------------------------------------------------------

class Kind(IntEnum):
    ADD = 0      # limit order joining an existing queue
    CANCEL = 1   # cancellation from a queue
    TRADE = 2    # marketable order consuming the best queue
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
TRADE_BID = EVENT_INDEX[Event(Kind.TRADE, BID, 1)]       # a sell
TRADE_ASK = EVENT_INDEX[Event(Kind.TRADE, ASK, 1)]       # a buy
CREATE_BID = EVENT_INDEX[Event(Kind.CREATE, BID, 0)]
CREATE_ASK = EVENT_INDEX[Event(Kind.CREATE, ASK, 0)]
EVENT_KIND = np.array([int(e.kind) for e in EVENTS])     # per-event arrays, handy for masks
EVENT_SIDE = np.array([e.side for e in EVENTS])

# Plain lists of the same, for the simulation loop (faster than numpy scalars).
_KIND = [int(e.kind) for e in EVENTS]
_SIDE = [e.side for e in EVENTS]
_LEVEL = [e.level for e in EVENTS]
_ADD, _CANCEL, _TRADE, _CREATE = int(Kind.ADD), int(Kind.CANCEL), int(Kind.TRADE), int(Kind.CREATE)


# ---------------------------------------------------------------------------
# Order book (s2.2)
# ---------------------------------------------------------------------------

class OrderBook:
    """Queues indexed relative to the current best bid and ask.

    bid[0] is q-1 (best bid), bid[1] is q-2 (one tick below), ... bid[3] is q-4.
    ask[0] is q1  (best ask), ask[1] is q2  (one tick above), ... ask[3] is q4.
    The best queues are never empty; deeper queues may be. Both sides are
    plain lists of integers.

    refill(level) -> int  gives the size of a queue newly revealed at `level`
                          after a price move. Only needed once a best queue
                          gets emptied.
    mes[level - 1]        is the median event size of that level. A queue that
                          changes level is re-expressed in the new level's
                          units (s2.5). The default (all ones) makes this a no-op.
    """

    def __init__(self, bid, ask, best_bid: int, spread: int = 1,
                 refill: Optional[Callable[[int], int]] = None, mes=None):
        self.bid = [int(v) for v in bid]
        self.ask = [int(v) for v in ask]
        self.best_bid = int(best_bid)
        self.spread = int(spread)
        self.refill = refill
        self.mes = [1.0] * DEPTH if mes is None else [float(v) for v in mes]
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
        qb, qa = self.bid[0], self.ask[0]
        return (qb - qa) / (qb + qa)

    @property
    def imbalance_bin(self) -> int:
        return imbalance_bin(self.bid[0], self.ask[0])

    def queue(self, k: int) -> int:
        """Size of q_k for k in -DEPTH..-1 (bid) or 1..DEPTH (ask)."""
        return self._side(-1 if k < 0 else 1)[abs(k) - 1]

    def price(self, k: int) -> int:
        """Price in ticks of q_k."""
        return self.best_bid - (-k - 1) if k < 0 else self.best_ask + (k - 1)

    def check(self) -> None:
        """Raise if the book breaks one of its invariants."""
        if len(self.bid) != DEPTH or len(self.ask) != DEPTH:
            raise ValueError(f"each side needs exactly {DEPTH} queues")
        if min(self.bid) < 0 or min(self.ask) < 0:
            raise ValueError("queue sizes cannot be negative")
        if self.bid[0] == 0 or self.ask[0] == 0:
            raise ValueError("the best queues cannot be empty")
        if self.spread < 1:
            raise ValueError("the spread must be at least one tick")
        if len(self.mes) != DEPTH or min(self.mes) <= 0:
            raise ValueError(f"mes needs {DEPTH} positive median event sizes")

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

    def apply(self, event: Event, size: int, post_residual: bool = True) -> int:
        """Apply `event` with the requested `size`; return the size actually done.

        Add and Create always do their full size. A Cancel is clipped to what
        the queue holds. A Trade is a marketable limit order priced at the best
        opposite quote (s2.5): it executes at most the best queue, and if it is
        larger, the rest is posted as a limit order at that same price on the
        other side of the book, where it becomes the new best quote. With
        post_residual=False the rest is dropped instead; strategies use this,
        since their orders are capped at the available quantity (s5.1).
        For a Trade the returned size is the executed volume.
        """
        size = int(size)
        if size < 1:
            raise ValueError("size must be at least 1")
        if not self.is_possible(event):
            raise ValueError(f"{event.name} is not possible on this book: {self}")
        return self._apply(int(event.kind), event.side, event.level, size, post_residual)

    def _apply(self, kind: int, side: int, level: int, size: int, post_residual: bool = True) -> int:
        """apply() without the checks, for the simulation loop (which only draws possible events)."""
        q = self.bid if side == BID else self.ask

        if kind == 0:                       # ADD
            q[level - 1] += size
            return size

        if kind == 3:                       # CREATE
            self._insert(side, 1, size)
            return size

        # CANCEL or TRADE: remove volume, then repair the book if the best queue is gone.
        held = q[level - 1]
        done = size if size < held else held
        q[level - 1] = held - done
        if q[0] == 0:
            price = self.best_bid if side == BID else self.best_bid + self.spread
            self._replace_best(side)
            if kind == 2 and post_residual and size > done:     # TRADE: the rest of the order rests
                self._post(-side, price, size - done)
        return done

    def _side(self, side: int) -> list:
        return self.bid if side == BID else self.ask

    def _moved(self, units: int, old_level: int, new_level: int) -> int:
        """A queue moving from one level to another, in the new level's units (s2.5)."""
        if units == 0 or self.mes[old_level - 1] == self.mes[new_level - 1]:
            return units
        return ceil(units * self.mes[old_level - 1] / self.mes[new_level - 1] - 1e-9)

    def _insert(self, side: int, d: int, size: int) -> None:
        """A new best queue of `size`, d ticks inside the spread on `side`.

        Every queue on that side moves d levels deeper, the deepest ones drop
        out of view, and the d - 1 levels in between are empty. The spread
        narrows by d ticks. A Create is d = 1 (Figure 3).
        """
        q = self._side(side)
        moved = [self._moved(q[k], k + 1, k + 1 + d) for k in range(max(DEPTH - d, 0))]
        q[:] = ([size] + [0] * (d - 1) + moved)[:DEPTH]
        self.spread -= d
        if side == BID:
            self.best_bid += d

    def _post(self, side: int, price: int, size: int) -> None:
        """Rest a limit order of `size` at `price` on `side`, strictly inside the spread."""
        d = price - self.best_bid if side == BID else self.best_ask - price
        if not 1 <= d < self.spread:
            raise ValueError("a posted order must sit strictly inside the spread")
        self._insert(side, d, size)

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
            j = next((k for k in range(1, DEPTH) if q[k] > 0), DEPTH)
            keep = DEPTH - j
            q[:] = ([self._moved(q[k + j], k + j + 1, k + 1) for k in range(keep)]
                    + [self.refill(level) for level in range(keep + 1, DEPTH + 1)])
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


def imbalance_bins(q_bid, q_ask) -> np.ndarray:
    """imbalance_bin for whole arrays of queue sizes."""
    q_bid, q_ask = np.asarray(q_bid, dtype=np.int64), np.asarray(q_ask, dtype=np.int64)
    diff, total = q_bid - q_ask, q_bid + q_ask
    return np.where(diff > 0, -((-10 * diff) // total), (10 * diff) // total)


# ---------------------------------------------------------------------------
# Parameters
# ---------------------------------------------------------------------------

_PARAM_FIELDS = ("event_probs", "total_rate", "size_pmf", "deep_pmf", "mes")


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
        if self.event_probs[:, 0, [CREATE_BID, CREATE_ASK]].any():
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

    def save(self, path) -> None:
        """Write the tables to a .npz file."""
        np.savez_compressed(path, **{name: getattr(self, name) for name in _PARAM_FIELDS})

    @classmethod
    def load(cls, path) -> "QRParams":
        with np.load(path) as data:
            return cls(**{name: data[name] for name in _PARAM_FIELDS})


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
        self._block, self._k = np.empty(0), 0    # numbers drawn so far and how many are used
        self._buf = []                           # the block as a list, made when first needed

    def __call__(self) -> float:
        if self._k >= len(self._buf):
            if self._k == len(self._block):
                self._block, self._k = self._draw(self._chunk), 0
            self._buf = self._block.tolist()
        value = self._buf[self._k]
        self._k += 1
        return value

    def reserve(self, n: int, chunk: int = 0) -> np.ndarray:
        """The current block, with at least n unused numbers from position _k on (for qr_engine_compiled)."""
        left = len(self._block) - self._k
        if left < n:
            fresh = self._draw(max(n - left, chunk, self._chunk))
            self._block = np.concatenate([self._block[self._k:], fresh]) if left else fresh
            self._buf, self._k = [], 0
        return self._block


def _cdf(pmf: np.ndarray) -> np.ndarray:
    """Cumulative distribution along the last axis, ending at exactly 1."""
    c = np.cumsum(pmf, axis=-1)
    return c / c[..., -1:]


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
        self.weights, self.means, self.sigmas = weights, means, sigmas
        self._cdf = _cdf(weights).tolist()
        self._means, self._sigmas = means.tolist(), sigmas.tolist()
        rng = np.random.default_rng(seed)
        self._u = _Stream(rng.random)
        self._z = _Stream(rng.standard_normal)

    def sample(self, i: int, s: int, j: int) -> float:
        c = bisect_right(self._cdf[i][s][j], self._u())
        log10_ns = self._means[i][s][j][c] + self._sigmas[i][s][j][c] * self._z()
        return 10.0 ** (log10_ns - 9.0)


_HALF_LOG_2PI = 0.5 * log(2 * pi)


def fit_mixture(x, counts, k: int = 5, n_init: int = 2, max_iter: int = 300,
                tol: float = 1e-7, min_sigma: float = 0.02, seed: int = 0) -> tuple:
    """Gaussian mixture fitted by EM to a one-dimensional histogram (appendix F).

    x       bin centres (log10 of the waiting time in ns, for the clocks)
    counts  number of observations in each bin
    Each observation is treated as sitting at its bin centre, which is exact
    enough when the bins are narrow next to the components. The best of
    n_init starts is kept (the first start puts the means at evenly spaced
    quantiles, the others at random quantiles).

    Returns (weights, means, sigmas, log_likelihood), components sorted by mean.
    """
    x, c = np.asarray(x, dtype=float), np.asarray(counts, dtype=float)
    keep = c > 0
    x, c = x[keep], c[keep]
    n = c.sum()
    if n <= 0:
        raise ValueError("no observations to fit")
    rng = np.random.default_rng(seed)
    cdf = np.cumsum(c) / n
    centre = (c * x).sum() / n
    spread = sqrt(max((c * (x - centre) ** 2).sum() / n, min_sigma ** 2))

    def e_step(w, mu, sig):
        logp = np.log(w) - np.log(sig) - _HALF_LOG_2PI - 0.5 * ((x[:, None] - mu) / sig) ** 2
        top = logp.max(axis=1, keepdims=True)
        dens = np.exp(logp - top)
        total = dens.sum(axis=1, keepdims=True)
        return float((c * (top[:, 0] + np.log(total[:, 0]))).sum()), dens / total

    best = None
    for attempt in range(n_init):
        q = (np.arange(k) + 0.5) / k if attempt == 0 else np.sort(rng.uniform(0.02, 0.98, k))
        mu = x[np.minimum(np.searchsorted(cdf, q), len(x) - 1)].astype(float)
        sig = np.full(k, max(spread / k, min_sigma))
        w = np.full(k, 1.0 / k)
        ll, resp = e_step(w, mu, sig)
        for _ in range(max_iter):
            r = resp * c[:, None]
            nk = r.sum(axis=0) + 1e-300
            w = np.maximum(nk / n, 1e-12)
            w /= w.sum()
            mu = (r * x[:, None]).sum(axis=0) / nk
            sig = np.maximum(np.sqrt((r * (x[:, None] - mu) ** 2).sum(axis=0) / nk), min_sigma)
            previous = ll
            ll, resp = e_step(w, mu, sig)
            if ll - previous < tol * n:
                break
        if best is None or ll > best[3]:
            best = (w, mu, sig, ll)
    w, mu, sig, ll = best
    order = np.argsort(mu)
    return w[order], mu[order], sig[order], ll


def mixture_bic(log_likelihood: float, k: int, n: float) -> float:
    """Bayesian information criterion of a k-component 1-d mixture fitted to n points."""
    return -2.0 * log_likelihood + (3 * k - 1) * log(n)


# ---------------------------------------------------------------------------
# Block 7: market impact (s4, appendices D and E)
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
        self.m, self.tau, self.beta = m, tau, beta
        weights, rates = fit_kernel(tau, beta, **fit_options)
        self.weights, self.rates = weights[weights > 0], rates[weights > 0]
        self._w, self._r = self.weights.tolist(), self.rates.tolist()
        self.reset()

    def reset(self) -> None:
        self._parts = [0.0] * len(self._w)
        self._t = 0.0
        self._empty = True

    def _decay_to(self, t: float) -> None:
        if t > self._t:
            if not self._empty:
                dt = t - self._t
                self._parts = [p * exp(-r * dt) for p, r in zip(self._parts, self._r)]
            self._t = t

    def phi(self, t: float) -> float:
        if self._empty:
            return 0.0
        self._decay_to(t)
        return sum(self._parts)

    def add_trade(self, t: float, sign: int, volume: float) -> None:
        """Register a trade: sign +1 for a buy (ask consumed), -1 for a sell."""
        self._decay_to(t)
        x = sign * sqrt(volume)
        self._parts = [p + w * x for p, w in zip(self._parts, self._w)]
        self._empty = False


class ImpactLikelihood:
    """Reduced log-likelihood of the impact bias on observed events (appendix E).

    days    recordings, one per trading day; phi starts from zero each day
    params  baseline QRParams, giving the probability p0 of each trade per state

    With bias b = m phi, the probability of event n becomes p0 f(b) / Z(b),
    where f(b) = e^b for a bid trade (a sell) when b > 0, e^-b for an ask
    trade when b < 0, and 1 otherwise, and
        Z(b) = 1 + P_bid (e^[b]+ - 1) + P_ask (e^[-b]+ - 1).
    Since p0 does not depend on (tau, beta, m), the reduced log-likelihood is
        L*(tau, beta, m) = sum_n  log f(b_n) - log Z(b_n).
    Only events in one-tick-spread states enter the sum.

    The kernel uses fixed half-lives (fit_kernel), so the 12 running sums of
    signed sqrt-volumes do not depend on (tau, beta) and are computed once;
    each (tau, beta) only changes the weights. phi for an event is taken at
    the time of the previous event, that event included, which is when the
    simulator evaluates it.
    """

    def __init__(self, days, params: QRParams, n_exp: int = 12, half_life_min: float = 0.01,
                 half_life_max: float = 1000.0, grid: tuple = (1.0, 1000.0, 500)):
        self.fit_options = dict(n_exp=n_exp, half_life_min=half_life_min,
                                half_life_max=half_life_max, grid=grid)
        rates = np.log(2) / np.geomspace(half_life_min, half_life_max, n_exp)
        parts = {"X": [], "p_bid": [], "p_ask": [], "hit_bid": [], "hit_ask": []}
        for rec in days:
            keep = rec.own == 0
            t, ev, size = rec.time[keep], rec.event[keep], rec.size[keep]
            imb, spr = rec.imb[keep], rec.spr[keep]
            trades = np.flatnonzero((ev == TRADE_BID) | (ev == TRADE_ASK))
            sums = np.zeros((len(trades), n_exp))
            x = np.zeros(n_exp)
            for k, row in enumerate(trades):
                if k:
                    x *= np.exp(-rates * (t[row] - t[trades[k - 1]]))
                x += (1.0 if ev[row] == TRADE_ASK else -1.0) * sqrt(size[row])
                sums[k] = x
            # last trade among rows 0..n-1, decayed to the time of row n-1
            last = np.searchsorted(trades, np.arange(len(t)) - 1, side="right") - 1
            X = np.zeros((len(t), n_exp))
            rows = np.flatnonzero(last >= 0)
            lag = t[rows - 1] - t[trades[last[rows]]]
            X[rows] = sums[last[rows]] * np.exp(-np.outer(lag, rates))
            sel = spr == 0
            parts["X"].append(X[sel].astype(np.float32))
            parts["p_bid"].append(params.event_probs[imb[sel], 0, TRADE_BID])
            parts["p_ask"].append(params.event_probs[imb[sel], 0, TRADE_ASK])
            parts["hit_bid"].append(ev[sel] == TRADE_BID)
            parts["hit_ask"].append(ev[sel] == TRADE_ASK)
        for name, chunks in parts.items():
            setattr(self, name, np.concatenate(chunks))
        self.n_events = len(self.p_bid)

    def phi(self, tau: float, beta: float) -> np.ndarray:
        weights, _ = fit_kernel(tau, beta, **self.fit_options)
        return self.X @ weights.astype(np.float32)

    def _terms(self, phi):
        c = np.abs(phi).astype(float)
        pos = phi > 0
        p = np.where(pos, self.p_bid, self.p_ask)
        hit = np.where(pos, self.hit_bid, self.hit_ask) & (phi != 0)
        return c, p, hit

    @staticmethod
    def _log_z(m, c, p):
        """log Z = log(1 - p + p e^{m c}), computed without overflow."""
        with np.errstate(divide="ignore"):
            return np.logaddexp(np.log1p(-p), np.log(p) + m * c)

    def log_likelihood(self, tau: float, beta: float, m: float) -> float:
        c, p, hit = self._terms(self.phi(tau, beta))
        return float(m * c[hit].sum() - self._log_z(m, c, p).sum())

    def profile(self, tau: float, beta: float, tol: float = 1e-7, m_max: float = 50.0) -> tuple:
        """Best m for this kernel and the log-likelihood there: (m, L*).

        L* is concave in m, so its derivative is driven to zero by safeguarded
        Newton steps inside a bracket that is found by doubling (up to m_max).
        """
        c, p, hit = self._terms(self.phi(tau, beta))
        hit_sum = c[hit].sum()

        def slope(m):
            r = np.exp(np.log(np.maximum(p, 1e-300)) + m * c - self._log_z(m, c, p))   # p e^{mc} / Z
            return hit_sum - (c * r).sum(), -(c * c * r * (1.0 - r)).sum()

        g, _ = slope(0.0)
        if g <= 0:
            return 0.0, 0.0
        lo, hi = 0.0, 0.01
        while slope(hi)[0] > 0 and hi < m_max:
            lo, hi = hi, 2 * hi
        m = 0.5 * (lo + hi)
        for _ in range(100):
            g, h = slope(m)
            if g > 0:
                lo = m
            else:
                hi = m
            step = m - g / h if h < 0 else 0.5 * (lo + hi)
            m_new = step if lo < step < hi else 0.5 * (lo + hi)
            if abs(m_new - m) < tol * max(1.0, m):
                m = m_new
                break
            m = m_new
        return m, float(m * hit_sum - self._log_z(m, c, p).sum())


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
    """Base class. Override on_event to trade; the bookkeeping is done here.

    pnl(mid) marks the inventory at the mid. realized_pnl is the cash the last
    time the inventory was flat, the "realized P&L" of Figures 17 and 18 (as
    in the authors' implementation). A fill that takes the inventory across
    zero counts as flat at the moment the position closes: its closing part
    is realized at the fill price, the rest opens the new position.
    """

    def __init__(self):
        self.inventory = 0       # units held (negative = short)
        self.cash = 0.0          # in ticks
        self.realized_pnl = 0.0  # cash when the inventory was last back to zero
        self.volume = 0          # units traded
        self.n_fills = 0
        self.n_missed = 0

    def on_event(self, sim: "Simulator") -> Optional[Order]:
        """Called after every market event. Return an Order, or None to do nothing."""
        return None

    def on_fill(self, side: int, size: int, price: int, t: float) -> None:
        before, cash_before = self.inventory, self.cash
        self.inventory += side * size
        self.cash -= side * size * price
        self.volume += size
        self.n_fills += 1
        if before != 0 and (self.inventory == 0 or (self.inventory > 0) != (before > 0)):
            self.realized_pnl = cash_before + before * price      # cash once the old position is closed

    def on_miss(self, order: Order, t: float) -> None:
        self.n_missed += 1

    def pnl(self, mid: float) -> float:
        """Cash plus inventory valued at the mid, in ticks."""
        return self.cash + self.inventory * mid


class TWAP(Strategy):
    """Metaorder: `total` units split into child orders sent at a constant pace,
    the first at `start` and the last at `start + duration` (as in the authors'
    implementation). A child goes out with the first market event at or after
    its scheduled time."""

    def __init__(self, side: int, total: int, child_size: int, start: float, duration: float):
        super().__init__()
        self.side, self.child_size = side, child_size
        n_children = -(-total // child_size)
        self._times = np.linspace(start, start + duration, n_children).tolist()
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
    """Mid-frequency strategy of s5.1: buy when alpha > threshold, sell when alpha < -threshold.

    Like the authors' implementation, it only trades when the spread is one tick.
    """

    def __init__(self, signal: OUSignal, threshold: float, max_inventory: int, order_size: int):
        super().__init__()
        self.signal, self.threshold = signal, threshold
        self.max_inventory, self.order_size = max_inventory, order_size

    def on_event(self, sim):
        if sim.book.spread != 1:
            return None
        alpha = self.signal.value(sim.t)
        side = 1 if alpha > self.threshold else -1 if alpha < -self.threshold else 0
        room = self.max_inventory - side * self.inventory
        if side == 0 or room <= 0:
            return None
        return Order(side, min(self.order_size, room))


class ImbalanceTaker(Strategy):
    """High-frequency strategy of s5.2: trade in the direction of a lopsided book.

    Buys when the imbalance exceeds the threshold (bid much larger than ask),
    sells when it is below minus the threshold, and only when the spread is
    one tick. Each order takes a random round-trip latency delta:
    log10(delta in ns) ~ Normal(latency_log10_ns) truncated to latency_bounds,
    by default the region around the 29 microsecond mode (s3.1).
    """

    def __init__(self, threshold: float = 0.85, max_inventory: int = 10, order_size: int = 5,
                 latency_log10_ns: tuple = (4.47, 0.1), latency_bounds: Optional[tuple] = (4.3, 4.7),
                 seed=None):
        super().__init__()
        self.threshold, self.max_inventory, self.order_size = threshold, max_inventory, order_size
        self._mu, self._sd = latency_log10_ns
        self._lo, self._hi = latency_bounds if latency_bounds is not None else (-np.inf, np.inf)
        self._z = _Stream(np.random.default_rng(seed).standard_normal)

    def latency(self) -> float:
        while True:
            x = self._mu + self._sd * self._z()
            if self._lo <= x <= self._hi:
                return 10.0 ** (x - 9.0)

    def on_event(self, sim):
        book = sim.book
        if book.spread != 1:
            return None
        imb = book.imbalance
        side = 1 if imb > self.threshold else -1 if imb < -self.threshold else 0
        room = self.max_inventory - side * self.inventory
        if side == 0 or room <= 0:
            return None
        return Order(side, min(self.order_size, room), self.latency())


# ---------------------------------------------------------------------------
# Block 4: the simulation loop (s2.6, Algorithm 1)
# ---------------------------------------------------------------------------

def initial_book(params: QRParams, rng: np.random.Generator, best_bid: int = 3000) -> OrderBook:
    """A starting book with a one-tick spread and queues drawn from deep_pmf."""
    bid = [params.sample_queue(level, rng) for level in range(1, DEPTH + 1)]
    ask = [params.sample_queue(level, rng) for level in range(1, DEPTH + 1)]
    return OrderBook(bid, ask, best_bid, spread=1, mes=params.mes)


_BOOK_COLUMNS = (("best_bid", "spread") + tuple(f"bid{k}" for k in range(1, DEPTH + 1))
                 + tuple(f"ask{k}" for k in range(1, DEPTH + 1)))
_COLUMNS = ("time", "dt", "event", "size", "own", "imb", "spr", "price") + _BOOK_COLUMNS


@dataclass
class Recording:
    """One row per executed event, as numpy arrays.

    time, dt          time of the event (s) and time since the previous row
    event, size       index in EVENTS and size actually executed. When a market
                      trade is larger than the queue it hits, the trade row holds
                      the executed volume and the rest of the order follows as a
                      Create row on the other side, with dt = 0 (s2.5)
    own               1 if the event is a strategy's order, 0 for the market
    imb, spr          state indices just BEFORE the event (as in QRParams.state)
    price             price (ticks) of the queue the event hit; for a Create,
                      of the queue it created
    best_bid, spread, bid1..bid4, ask1..ask4    the book just AFTER the event
    initial           the book columns just before the first row
    """
    time: np.ndarray
    dt: np.ndarray
    event: np.ndarray
    size: np.ndarray
    own: np.ndarray
    imb: np.ndarray
    spr: np.ndarray
    price: np.ndarray
    best_bid: np.ndarray
    spread: np.ndarray
    bid1: np.ndarray
    bid2: np.ndarray
    bid3: np.ndarray
    bid4: np.ndarray
    ask1: np.ndarray
    ask2: np.ndarray
    ask3: np.ndarray
    ask4: np.ndarray
    initial: dict

    def __len__(self) -> int:
        return len(self.time)

    @property
    def initial_mid(self) -> float:
        return self.initial["best_bid"] + self.initial["spread"] / 2

    @property
    def mid(self) -> np.ndarray:
        """Mid-price after each event, in ticks."""
        return self.best_bid + self.spread / 2

    def before(self, name: str) -> np.ndarray:
        """Book column `name` just BEFORE each event (the previous row, or the initial book)."""
        column = getattr(self, name)
        out = np.empty_like(column)
        if len(column):
            out[0] = self.initial[name]
            out[1:] = column[:-1]
        return out

    def frame(self):
        """The recording as a pandas DataFrame, with event names."""
        import pandas as pd
        df = pd.DataFrame({name: getattr(self, name) for name in _COLUMNS})
        df["name"] = np.array([e.name for e in EVENTS])[self.event]
        df["mid"] = self.mid
        return df


class _Log:
    """Recorded rows as arrays, in blocks: where the compiled loop of qr_engine_compiled writes."""

    def __init__(self):
        self.blocks = []             # [times and dts (2, capacity), other columns (16, capacity), rows used]

    def space(self) -> tuple:
        """The block to write to, with room for at least one step."""
        if not self.blocks or self.blocks[-1][0].shape[1] - self.blocks[-1][2] < 3:
            capacity = min(4096 << 2 * len(self.blocks), 2 ** 20)
            self.blocks.append([np.empty((2, capacity)),
                                np.empty((len(_COLUMNS) - 2, capacity), dtype=np.int64), 0])
        return tuple(self.blocks[-1])

    def filled(self, n: int) -> None:
        self.blocks[-1][2] = n

    def add(self, rows: list) -> None:
        """Append rows recorded by the Python loop as a full block."""
        columns = list(zip(*rows))
        self.blocks.append([np.array(columns[:2], dtype=float), np.array(columns[2:], dtype=np.int64), len(rows)])

    def column(self, c: int) -> np.ndarray:
        part, c = (0, c) if c < 2 else (1, c - 2)
        return np.concatenate([block[part][c, :block[2]] for block in self.blocks])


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
    race_fill     optional p_fill(dt, order) of s3.3: the probability that an
                  order which lost the race (next market event sooner than
                  its latency) still fills, right after that event. None
                  means it never fills, the simple rule of s5.2.
    record        False to keep no recording (faster, for experiments that
                  only look at the book or the strategy along the way)

    The clock has its own random stream, so changing the clock does not change
    which events are drawn (as long as nothing else depends on time).

    The strategy is asked for an order after every market event. An order is
    raced against the next market event, drawn from the state at decision
    time: if the order arrives first it fills, and that market event still
    happens at its own time, on the book the fill left (as in the authors'
    implementation); it is dropped if it is no longer possible there.

    step() below is the definition of the model. run() goes through a compiled
    copy of it (qr_engine_compiled.py, needs numba) that gives the same numbers many times
    faster, when it knows every object involved; otherwise it calls step() in a
    loop. Simulator.compiled = False always uses step().
    """

    compiled = True

    def __init__(self, params: QRParams, book: Optional[OrderBook] = None, seed=None,
                 clock=None, impact: Optional[Impact] = None, signal: Optional[OUSignal] = None,
                 strategy: Optional[Strategy] = None, self_impact: bool = True,
                 race_fill: Optional[Callable[[float, Order], float]] = None, record: bool = True):
        main_seed, clock_seed, race_seed = np.random.SeedSequence(seed).spawn(3)
        self._keep = record
        if not record:
            self._record = lambda *row: None
        rng = np.random.default_rng(main_seed)

        self.params = params
        self.book = initial_book(params, rng) if book is None else book
        self.clock = ExponentialClock(params, clock_seed) if clock is None else clock
        self.impact, self.signal = impact, signal
        self.strategy, self.self_impact = strategy, self_impact
        self.race_fill = race_fill

        self.t = 0.0
        self.n_events = 0
        self._u = _Stream(rng.random)
        self._race_u = _Stream(np.random.default_rng(race_seed).random)
        self._cdfs = {"event": _cdf(params.event_probs), "size": _cdf(params.size_pmf), "deep": _cdf(params.deep_pmf)}
        self._n_spread = params.n_spread_states
        self._trade_bid, self._trade_ask = TRADE_BID, TRADE_ASK
        self._p_trade = params.event_probs[:, :, [TRADE_BID, TRADE_ASK]].astype(float, order="C")
        self._p_trade_bid, self._p_trade_ask = self._p_trade[..., 0].tolist(), self._p_trade[..., 1].tolist()
        self._biased = impact is not None or signal is not None
        self._pending: Optional[Order] = None
        self._rows: list = []
        self._log, self._setup = _Log(), None            # for qr_engine_compiled
        self._refill = lambda level: bisect_right(self._deep_cdf[level - 1], self._u())
        self.book.refill = self._refill
        self._initial = self._snapshot()

    # The tables as nested lists, for step(); made when first needed.
    _event_cdf = cached_property(lambda self: self._cdfs["event"].tolist())
    _size_cdf = cached_property(lambda self: self._cdfs["size"].tolist())
    _deep_cdf = cached_property(lambda self: self._cdfs["deep"].tolist())

    # ----- pieces of one step ---------------------------------------------

    def _state(self) -> tuple:
        """(imbalance index, spread index) of the current book."""
        book = self.book
        qb, qa = book.bid[0], book.ask[0]
        diff = qb - qa
        i = (-((-10 * diff) // (qb + qa)) if diff > 0 else (10 * diff) // (qb + qa)) + 10
        n = book.spread
        return i, (n if n < self._n_spread else self._n_spread) - 1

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
            kind = _KIND[j]
            if kind == _CANCEL:
                if (book.bid if _SIDE[j] == BID else book.ask)[_LEVEL[j] - 1] > 0:
                    return j
            elif kind != _CREATE or book.spread >= 2:
                return j

    def _snapshot(self) -> dict:
        book = self.book
        return dict(zip(_BOOK_COLUMNS, (book.best_bid, book.spread, *book.bid, *book.ask)))

    def _record(self, dt, j, size, own, i, s, price) -> None:
        book = self.book
        self._rows.append((self.t, dt, j, size, own, i, s, price, book.best_bid, book.spread,
                           *book.bid, *book.ask))

    def _fill(self, order: Order, i: int, s: int, delay: Optional[float] = None) -> None:
        """Execute a strategy's market order against the best opposite queue.

        The order is capped at the size of that queue (s5.1); nothing rests.
        It reaches the book `delay` seconds from now (its latency by default).
        """
        book = self.book
        delay = order.latency if delay is None else delay
        self.t += delay
        side = order.side
        j = self._trade_ask if side > 0 else self._trade_bid
        price = book.best_bid + book.spread if side > 0 else book.best_bid
        done = book._apply(_TRADE, -1 if side < 0 else 1, 1, int(order.size), post_residual=False)
        if self.impact is not None and self.self_impact:
            self.impact.add_trade(self.t, side, done)
        self.strategy.on_fill(side, done, price, self.t)
        self._record(delay, j, done, 1, i, s, price)

    def step(self) -> None:
        """One pass of Algorithm 1, with any pending strategy order raced against it."""
        i, s = self._state()
        j = self._draw_event(i, s)
        dt = self.clock.sample(i, s, j)
        size = bisect_right(self._size_cdf[i][s][j], self._u()) + 1

        order, late = self._pending, None
        if order is not None:
            self._pending = None
            if dt >= order.latency:                 # the order gets there first and fills;
                self._fill(order, i, s)             # the market event still comes at its time
                dt -= order.latency
                i, s = self._state()
            elif self.race_fill is not None and self._race_u() < self.race_fill(dt, order):
                late = order                        # lost the race but fills after the event
            else:
                self.strategy.on_miss(order, self.t + order.latency)   # the market got there first

        self.t += dt
        book = self.book
        if late is None and order is not None and not book.is_possible(EVENTS[j]):
            return                                  # the fill removed what this event needed

        kind, side, level = _KIND[j], _SIDE[j], _LEVEL[j]
        if kind == _CREATE:
            price = book.best_bid + 1 if side == BID else book.best_bid + book.spread - 1
        elif side == BID:
            price = book.best_bid - (level - 1)
        else:
            price = book.best_bid + book.spread + (level - 1)
        done = book._apply(kind, side, level, size, post_residual=False)
        self.n_events += 1
        if self.impact is not None and kind == _TRADE:
            self.impact.add_trade(self.t, side, done)
        self._record(dt, j, done, 0, i, s, price)
        if kind == _TRADE and size > done:
            # The rest of the marketable order rests at the price it emptied (s2.5). In a
            # data feed it appears as a separate message at the same time, a limit order
            # inside the new spread, so it is recorded as its own Create row with dt = 0.
            i2, s2 = self._state()
            book._post(-side, price, size - done)
            self._record(0.0, CREATE_ASK if side == BID else CREATE_BID, size - done, 0, i2, s2, price)

        if late is not None:
            self._fill(late, *self._state(), delay=late.latency - dt)
        elif self.strategy is not None:
            self._pending = self.strategy.on_event(self)

    # ----- running --------------------------------------------------------

    def run(self, duration: Optional[float] = None, n_events: Optional[int] = None) -> Recording:
        """Simulate `duration` more seconds and/or `n_events` more market events.

        Returns the recording of everything simulated so far (since the last flush).
        """
        if duration is None and n_events is None:
            raise ValueError("give a duration, a number of events, or both")
        t_end = float("inf") if duration is None else self.t + duration
        n_end = float("inf") if n_events is None else self.n_events + n_events
        fast = load_compiled_loop() if self.compiled else None
        if fast is not None and fast.run(self, t_end, n_end):
            return self.recording()
        step = self.step
        while self.t < t_end and self.n_events < n_end:
            step()
        return self.recording()

    def _close_rows(self) -> None:
        """Move the rows recorded by step() to the log, to keep rows in order."""
        if self._rows:
            self._log.add(self._rows)
            self._rows = []

    def recording(self) -> Recording:
        if self._log.blocks:
            self._close_rows()
            return Recording(**{name: self._log.column(c) for c, name in enumerate(_COLUMNS)},
                             initial=dict(self._initial))
        columns = list(zip(*self._rows)) if self._rows else [()] * len(_COLUMNS)
        arrays = {name: np.array(col, dtype=float if name in ("time", "dt") else np.int64)
                  for name, col in zip(_COLUMNS, columns)}
        return Recording(**arrays, initial=dict(self._initial))

    def flush(self) -> Recording:
        """The recording since the last flush; then forget it, to keep long runs light."""
        rec = self.recording()
        self._rows, self._log = [], _Log()
        self._initial = self._snapshot()
        return rec


@lru_cache(maxsize=None)
def load_compiled_loop():
    """The qr_engine_compiled module, or None if it cannot be loaded (numba missing, for instance)."""
    try:
        import qr_engine_compiled
    except Exception as error:          # the numbers are the same without it, only slower to get
        warnings.warn(f"qr_engine_compiled is not available, simulations use the slower Python loop ({error})")
        return None
    return qr_engine_compiled


# ---------------------------------------------------------------------------
# Block 5: diagnostics -- reading a recording back (s2.7, s2.8)
# ---------------------------------------------------------------------------

def estimate_event_probs(rec: Recording, n_spread_states: int = 2, where=None) -> tuple:
    """Event frequencies per state, as in s2.7. Returns (probabilities, counts per state).

    Only market events are used. `where` is an optional boolean mask over the
    rows. States never visited get NaN. Tally does the same over many
    recordings, with the symmetrisation of s2.7.
    """
    keep = rec.own == 0 if where is None else (rec.own == 0) & where
    counts = np.zeros((N_IMB_BINS, n_spread_states, N_EVENTS))
    np.add.at(counts, (rec.imb[keep], rec.spr[keep], rec.event[keep]), 1)
    n = counts.sum(axis=-1)
    with np.errstate(invalid="ignore"):
        return counts / n[..., None], n


def estimate_total_rate(rec: Recording, n_spread_states: int = 2) -> np.ndarray:
    """Lambda per state = 1 / mean waiting time, as in s2.7 (NaN for unvisited states).

    Rows with no waiting time (the rest of a trade) are left out.
    """
    keep = (rec.own == 0) & (rec.dt > 0)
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
    kinds = EVENT_KIND[rec.event[rec.own == 0]]
    return {kind.name: float(np.mean(kinds == kind)) for kind in Kind}


def market_trades(rec: Recording) -> np.ndarray:
    """Boolean mask of the market's trades (strategy fills excluded)."""
    return (EVENT_KIND[rec.event] == Kind.TRADE) & (rec.own == 0)


def imbalance_before_trades(rec: Recording) -> np.ndarray:
    """Distribution of the imbalance bin just before each market trade (Figure 9b).

    The imbalance is the book's, (q-1 - q1) / (q-1 + q1), so sells (which hit
    the bid) mostly sit on the left and buys on the right: a U shape.
    """
    is_trade = market_trades(rec)
    counts = np.bincount(rec.imb[is_trade], minlength=N_IMB_BINS)
    return counts / counts.sum()


def residual_rows(rec: Recording) -> np.ndarray:
    """Rows that are the resting rest of the market trade just before them (s2.5):
    a Create at the same instant and at the price the trade emptied."""
    out = np.zeros(len(rec), dtype=bool)
    if len(rec) > 1:
        prev = np.arange(len(rec) - 1)
        out[1:] = ((EVENT_KIND[rec.event[1:]] == Kind.CREATE) & (rec.dt[1:] == 0) & (rec.own[1:] == 0)
                   & market_trades(rec)[prev] & (rec.price[1:] == rec.price[prev]))
    return out


def spread_at_trades(rec: Recording, largest: int = 5) -> np.ndarray:
    """Share of market trades that happen at spread 1, 2, ..., `largest` or more (Figure 6)."""
    spread = np.minimum(rec.before("spread")[market_trades(rec)], largest)
    counts = np.bincount(spread, minlength=largest + 1)[1:]
    return counts / counts.sum()


def hourly_volume(rec: Recording, hour: float = 3600.0, start: float = 0.0) -> np.ndarray:
    """Volume traded by the market in each complete hour after `start` (Figure 9c)."""
    is_trade = market_trades(rec)
    n_hours = int((rec.time[-1] - start) // hour) if len(rec) else 0
    k = ((rec.time[is_trade] - start) // hour).astype(int)
    keep = (k >= 0) & (k < n_hours)
    return np.bincount(k[keep], weights=rec.size[is_trade][keep], minlength=n_hours)


def last_trade_prices(rec: Recording, every: float = 300.0, n_bins: Optional[int] = None,
                      start: float = 0.0) -> np.ndarray:
    """Last market-trade price in each window of `every` seconds (carried forward when a
    window has no trade; NaN before the first trade)."""
    is_trade = market_trades(rec)
    if n_bins is None:
        n_bins = int(np.ceil((rec.time[-1] - start) / every))
    times, prices = rec.time[is_trade], rec.price[is_trade].astype(float)
    ends = start + every * np.arange(1, n_bins + 1)
    last = np.searchsorted(times, ends, side="left") - 1      # last trade before each window ends
    return np.where(last >= 0, prices[np.maximum(last, 0)], np.nan)


def realized_volatility(prices, tick: float = 0.01) -> float:
    """sigma_day of s2.8: sqrt(sum of squared changes / (T - 1)), in currency units."""
    p = np.asarray(prices, dtype=float)
    p = p[~np.isnan(p)]
    return float(np.sqrt(np.sum(np.diff(p * tick) ** 2) / (len(p) - 1)))


# ---------------------------------------------------------------------------
# Block 9: estimating the model from data (s2.5, s2.7, appendix F)
# ---------------------------------------------------------------------------

LOG_DT_EDGES = np.linspace(0.0, 12.0, 601)                # log10(waiting time in ns), bins of 0.02
LOG_DT_CENTRES = 0.5 * (LOG_DT_EDGES[:-1] + LOG_DT_EDGES[1:])


class Tally:
    """Counts behind the estimators of s2.7, accumulated over any number of recordings.

    events  (21, S, 12)        number of market events per state and event
    open    (21, S, 12)        the same, counting only rows where every event was
                               possible (both second-level queues non-empty)
    timed   (21, S, 12)        how many events come after a positive waiting time
    dt_sum  (21, S, 12)        total waiting time before those events (s)
    sizes   (21, S, 12, 50)    their sizes 1..50 (larger ones count as 50), except...
    censored (21, S, 12, 50)   ...cancels that emptied their queue: the cancel was at
                               least that large, counted at the queue size
    log_dt  (21, S, 12, 600)   histogram of log10(waiting time in ns), for appendix F
    queues  (DEPTH, 101)       sizes 0..100 of the queues at each level, both sides
                               pooled: the stationary distribution of s2.2

    A trade is a marketable limit order (s2.5): when it was larger than the
    queue, its rest shows up right after it as a limit order at the same
    price on the other side, at the same instant (a Create row with dt = 0).
    With merge_residuals (the default) that row is folded back into the trade:
    the trade counts with its full size, and the rest is not counted as a
    Create, since the simulator posts it again by itself. Other rows with a
    zero waiting time count as events but not in the waiting-time statistics.

    Tallies add up (t1 += t2), so a long dataset can be read one day at a time.
    """

    def __init__(self, n_spread_states: int = 2):
        S = self.n_spread_states = n_spread_states
        self.events = np.zeros((N_IMB_BINS, S, N_EVENTS))
        self.open = np.zeros((N_IMB_BINS, S, N_EVENTS))
        self.timed = np.zeros((N_IMB_BINS, S, N_EVENTS))
        self.dt_sum = np.zeros((N_IMB_BINS, S, N_EVENTS))
        self.sizes = np.zeros((N_IMB_BINS, S, N_EVENTS, MAX_SIZE))
        self.censored = np.zeros((N_IMB_BINS, S, N_EVENTS, MAX_SIZE))
        self.log_dt = np.zeros((N_IMB_BINS, S, N_EVENTS, len(LOG_DT_CENTRES)))
        self.queues = np.zeros((DEPTH, MAX_QUEUE + 1))

    def add(self, rec: Recording, where=None, merge_residuals: bool = True) -> "Tally":
        """Count the market events of a recording (optionally only the rows in `where`)."""
        keep = rec.own == 0 if where is None else (rec.own == 0) & where
        size = rec.size.copy()
        if merge_residuals and len(rec) > 1:
            residual = residual_rows(rec)
            size[np.flatnonzero(residual) - 1] += rec.size[residual]
            keep &= ~residual

        # the queue each event targeted, just before it (0 for a Create)
        target = np.zeros(len(rec), dtype=np.int64)
        for k, e in enumerate(EVENTS):
            if e.kind != Kind.CREATE:
                rows = rec.event == k
                target[rows] = rec.before(f"{'bid' if e.side == BID else 'ask'}{e.level}")[rows]
        emptied = (EVENT_KIND[rec.event] == Kind.CANCEL) & (rec.size == target)
        is_open = (rec.before("bid2") > 0) & (rec.before("ask2") > 0)

        i = rec.imb[keep]
        s = np.minimum(rec.spr[keep], self.n_spread_states - 1)
        j = rec.event[keep]
        dt = rec.dt[keep]
        cut = emptied[keep]
        b = np.clip(size[keep], 1, MAX_SIZE) - 1
        np.add.at(self.events, (i, s, j), 1)
        np.add.at(self.open, (i[is_open[keep]], s[is_open[keep]], j[is_open[keep]]), 1)
        np.add.at(self.sizes, (i[~cut], s[~cut], j[~cut], b[~cut]), 1)
        np.add.at(self.censored, (i[cut], s[cut], j[cut], b[cut]), 1)
        timed = dt > 0
        i, s, j, dt = i[timed], s[timed], j[timed], dt[timed]
        np.add.at(self.timed, (i, s, j), 1)
        np.add.at(self.dt_sum, (i, s, j), dt)
        b = np.floor((np.log10(dt * 1e9) - LOG_DT_EDGES[0]) / (LOG_DT_EDGES[1] - LOG_DT_EDGES[0])).astype(int)
        np.add.at(self.log_dt, (i, s, j, np.clip(b, 0, len(LOG_DT_CENTRES) - 1)), 1)
        rows = np.flatnonzero(where) if where is not None else slice(None)
        for level in range(1, DEPTH + 1):
            for side in ("bid", "ask"):
                q = np.minimum(getattr(rec, f"{side}{level}")[rows], MAX_QUEUE)
                self.queues[level - 1] += np.bincount(q, minlength=MAX_QUEUE + 1)
        return self

    def __iadd__(self, other: "Tally") -> "Tally":
        for name in ("events", "open", "timed", "dt_sum", "sizes", "censored", "log_dt", "queues"):
            getattr(self, name)[...] += getattr(other, name)
        return self

    def _prepared(self, table: np.ndarray, symmetric: bool, wide_creates_only: bool) -> np.ndarray:
        """Copy of a (21, S, 12, ...) table, restricted and symmetrised as in s2.4 and s2.7."""
        table = table.copy()
        if wide_creates_only:
            # at a spread of two ticks or more only Create events are kept (s2.4)
            others = [k for k in range(N_EVENTS) if k not in (CREATE_BID, CREATE_ASK)]
            table[:, 1:, others] = 0
        if symmetric:
            # pool each bid event at +x with the ask event at -x (s2.7)
            table = table + table[::-1][:, :, MIRROR]
        return table

    def params(self, symmetric: bool = True, wide_creates_only: bool = True,
               consistent: bool = True, min_count: int = 30) -> QRParams:
        """The maximum-likelihood estimates of s2.7, as a QRParams.

        event_probs  share of each event among the events of the state
        total_rate   1 / mean waiting time in the state
        size_pmf     distribution of sizes per (state, event)
        deep_pmf     stationary distribution of the queue sizes at each level

        consistent=False gives the paper's formulas as written: plain
        frequencies and plain size histograms. They are biased for this
        simulator, which redraws impossible events (a Cancel on an empty
        queue) and clips cancels at the queue size: in data, Cancels at the
        second level look rarer and smaller than the simulator must draw them,
        so a re-simulated book grows larger queues and moves less. With
        consistent=True (the default) the probabilities are counted only on
        rows where every event was possible, and the cancel sizes treat "the
        whole queue was cancelled" as "at least that much" (a Kaplan-Meier
        estimate). Both reduce to the paper's formulas when nothing is
        impossible or clipped.

        A state with fewer than min_count events borrows the pooled estimate of
        its spread state; a (state, event) with no sizes borrows the pooled
        size distribution of the event.
        """
        counts = self._prepared(self.events, symmetric, wide_creates_only)
        if consistent:
            # one-tick spread: use the rows where every event was possible, if there are enough
            opened = self._prepared(self.open, symmetric, wide_creates_only)
            enough = opened.sum(axis=-1) >= min_count
            enough[:, 1:] = False
            counts = np.where(enough[..., None], opened, counts)
        timed = self._prepared(self.timed, symmetric, wide_creates_only).sum(axis=-1)
        dts = self._prepared(self.dt_sum, symmetric, wide_creates_only).sum(axis=-1)
        exact = self._prepared(self.sizes, symmetric, wide_creates_only)
        cut = self._prepared(self.censored, symmetric, wide_creates_only)
        sizes = _kaplan_meier(exact, cut) * (exact + cut).sum(axis=-1, keepdims=True) if consistent else exact + cut

        n_state = counts.sum(axis=-1)
        pooled_counts = counts.sum(axis=0, keepdims=True)
        rich = (n_state >= min_count) & (timed > 0)
        with np.errstate(invalid="ignore", divide="ignore"):
            event_probs = np.where(rich[..., None], counts / n_state[..., None],
                                   pooled_counts / pooled_counts.sum(axis=-1, keepdims=True))
            total_rate = np.where(rich, timed / dts, timed.sum(axis=0) / dts.sum(axis=0))

        size_n = sizes.sum(axis=-1, keepdims=True)
        pooled_sizes = sizes.sum(axis=0, keepdims=True)
        pooled_n = pooled_sizes.sum(axis=-1, keepdims=True)
        unit = np.zeros(MAX_SIZE)
        unit[0] = 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            size_pmf = np.where(size_n > 0, sizes / size_n,
                                np.where(pooled_n > 0, pooled_sizes / pooled_n, unit))

        deep_pmf = self.queues / self.queues.sum(axis=1, keepdims=True)
        params = QRParams(event_probs, total_rate, size_pmf, deep_pmf, mes=np.ones(DEPTH))
        params.validate()
        return params

    def log_dt_cells(self, symmetric: bool = True, wide_creates_only: bool = True) -> np.ndarray:
        """The (21, S, 12, 600) histograms of log10(waiting time in ns), prepared as for estimation."""
        return self._prepared(self.log_dt, symmetric, wide_creates_only)

    def mixture(self, k: int = 5, symmetric: bool = True, wide_creates_only: bool = True,
                min_count: int = 300, mapper=map, **fit_options) -> tuple:
        """Per-(state, event) Gaussian mixtures for log10 of the waiting time (appendix F).

        Returns (weights, means, sigmas) of shape (21, S, 12, k), ready for
        MixtureClock. A cell with fewer than min_count observations uses the
        mixture fitted to its event pooled over imbalances (or over everything).
        `mapper(function, jobs)` runs the fits; pass a parallel map to spread them
        over processes.
        """
        hist = self.log_dt_cells(symmetric, wide_creates_only)
        S = self.n_spread_states
        keys, jobs = ["overall"], [hist.sum(axis=(0, 1, 2))]
        for s in range(S):
            for j in range(N_EVENTS):
                if hist[:, s, j].sum() >= min_count:
                    keys.append(("pooled", s, j))
                    jobs.append(hist[:, s, j].sum(axis=0))
                for i in range(10 if symmetric else 0, N_IMB_BINS):
                    if hist[i, s, j].sum() >= min_count:
                        keys.append((i, s, j))
                        jobs.append(hist[i, s, j])
        fits = dict(zip(keys, mapper(_fit_job, [(LOG_DT_CENTRES, h, k, fit_options) for h in jobs])))
        out = np.zeros((3, N_IMB_BINS, S, N_EVENTS, k))
        for s in range(S):
            for j in range(N_EVENTS):
                pooled = fits.get(("pooled", s, j), fits["overall"])
                for i in range(10 if symmetric else 0, N_IMB_BINS):
                    out[:, i, s, j] = fits.get((i, s, j), pooled)[:3]
        if symmetric:
            for i in range(10):
                out[:, i] = out[:, 20 - i][:, :, MIRROR]   # bid event at -x = ask event at +x
        return out[0], out[1], out[2]


def _fit_job(job) -> tuple:
    """fit_mixture on one (x, counts, k, options) job; module level so processes can run it."""
    x, counts, k, options = job
    return fit_mixture(x, counts, k, **options)


def _kaplan_meier(exact: np.ndarray, censored: np.ndarray) -> np.ndarray:
    """Size distributions on 1..n from exact sizes and sizes known only to be >= a value.

    exact[..., k-1] counts sizes equal to k; censored[..., c-1] counts sizes
    known to be at least c. A censored size is "at risk" up to c - 1 and then
    leaves the count. Mass left over beyond the last exact size (when larger
    sizes were only seen censored) goes to the largest censored size, the
    smallest value consistent with them. Cells without data come back as zeros.
    """
    n = exact.shape[-1]
    at_least = exact[..., ::-1].cumsum(axis=-1)[..., ::-1]                   # exact sizes >= k
    cens_after = np.zeros_like(censored)
    cens_after[..., :-1] = censored[..., ::-1].cumsum(axis=-1)[..., ::-1][..., 1:]  # censored at c > k
    risk = at_least + cens_after
    with np.errstate(invalid="ignore", divide="ignore"):
        hazard = np.where(risk > 0, exact / np.maximum(risk, 1e-300), 0.0)
    survival = np.concatenate([np.ones(exact.shape[:-1] + (1,)), np.cumprod(1 - hazard, axis=-1)[..., :-1]],
                              axis=-1)                                       # P(size >= k)
    pmf = survival * hazard
    seen = (exact + censored) > 0
    last = n - 1 - np.argmax(seen[..., ::-1], axis=-1)                       # largest size observed
    left = np.maximum(1.0 - pmf.sum(axis=-1), 0.0)
    np.put_along_axis(pmf, last[..., None], np.take_along_axis(pmf, last[..., None], axis=-1) + left[..., None],
                      axis=-1)
    return np.where(seen.any(axis=-1, keepdims=True), pmf, 0.0)


class Message(NamedTuple):
    """One raw message of a market data feed (prices in ticks, sizes in shares or units).

    action is "add", "cancel", "trade" or "create" (an add strictly inside the
    spread); side is the side of the book the message touches.
    """
    time: float
    action: str
    side: int
    price: int
    size: int


def aggregate_messages(messages) -> list:
    """Volume preprocessing of s2.5 (Figures 7 and 8), on a list of Messages.

    - Consecutive trades with the same timestamp and side are one aggressive
      order, possibly walking several levels: one trade with the total size.
    - A Create followed directly by adds at the same price is one level
      creation: the adds are absorbed into it.
    Any other message ends the aggregation in progress.
    """
    out = []
    for msg in messages:
        if out:
            last = out[-1]
            same_order = (msg.action == "trade" and last.action == "trade"
                          and msg.time == last.time and msg.side == last.side)
            joins_create = (msg.action == "add" and last.action == "create"
                            and msg.side == last.side and msg.price == last.price)
            if same_order or joins_create:
                out[-1] = last._replace(size=last.size + msg.size)
                continue
        out.append(msg)
    return out

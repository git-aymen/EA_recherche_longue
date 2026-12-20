"""Compiled version of the simulation loop of qr_engine (numba).

This file adds no modelling. `advance` is Simulator.step, written so that it can
be compiled, and it is meant to give exactly the same numbers: same seeds, same
events, same waiting times, same P&L, to the last bit (check_compiled_loop.py compares
the two loops).

To change the model: change qr_engine first. The Python code copied here has a
fingerprint (MIRRORS below), so from then on this file refuses to load and the
simulations use the Python loop, with a warning. Then make the same change here,
update the fingerprint, and run check_compiled_loop.py.

Simulator.run calls `run` below, which does the work and returns True when it
knows every piece of the simulation:
    clock      ExponentialClock, MixtureClock
    signal     OUSignal, paper_repro.GridOUSignal
    strategy   Strategy (does nothing), TWAP, SignalTaker, ImbalanceTaker,
               strategy_mc.AlphaTrader
Anything else (a strategy of your own, a subclass, race_fill, a book with its own
refill function) makes it return False, and Simulator.run uses the Python loop.
Nothing to do on the caller's side, either way.

How the two loops stay identical:
    - the random numbers still come from the numpy generators of the Python
      objects, through the same _Stream buffers. The compiled loop only reads
      those buffers, and stops to ask for more when one runs out;
    - every floating-point operation is done in the order Python does it, the
      compensated summation of sum() included (Python 3.12 and later);
    - the state is read from the Python objects when a run starts and written
      back when it ends, so run(), step() and changes by hand can be mixed.
"""

from __future__ import annotations

import hashlib
import inspect
import io
import sys
import textwrap
import tokenize
import warnings
from functools import lru_cache, reduce
from math import ceil, exp, sqrt

import numpy as np
from numba import njit, types

import qr_engine as qe

# The Python code this file copies, module by module: its fingerprint and the functions it covers.
MIRRORS = {
    "qr_engine": (
        "4e8664ca78d4",
        "OrderBook._apply OrderBook._side OrderBook._moved OrderBook._insert OrderBook._post OrderBook._replace_best "
        "_Stream.__call__ _cdf ExponentialClock.sample MixtureClock.sample Impact._decay_to Impact.phi Impact.add_trade "
        "OUSignal.value Strategy.on_fill Strategy.on_miss TWAP.on_event SignalTaker.on_event ImbalanceTaker.latency "
        "ImbalanceTaker.on_event Simulator._state Simulator.bias Simulator._draw_event Simulator._record "
        "Simulator._fill Simulator.step",
    ),
    "paper_repro": ("fc72418b3ac3", "GridOUSignal.value"),
    "strategy_mc": ("8238bf16faae", "AlphaTrader.delay AlphaTrader.on_event"),
}


def fingerprint(module: str) -> str:
    """Hash of the functions listed in MIRRORS for this module, comments and layout aside."""
    layout = {tokenize.NEWLINE: ";", tokenize.INDENT: "{", tokenize.DEDENT: "}"}
    words = []
    for name in MIRRORS[module][1].split():
        source = textwrap.dedent(inspect.getsource(reduce(getattr, name.split("."), sys.modules[module])))
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type not in (tokenize.COMMENT, tokenize.NL):
                words.append(layout.get(token.type, token.string))
    return hashlib.sha256(" ".join(words).encode()).hexdigest()[:12]


def _changed(module: str) -> str:
    """Empty if the module's code is still the code copied here, else what to do about it."""
    now, copied = fingerprint(module), MIRRORS[module][0]
    if now == copied:
        return ""
    return (
        f"{module} has changed since qr_engine_compiled copied it: make the same change in qr_engine_compiled, "
        f"set its fingerprint in MIRRORS to {now}, then run check_compiled_loop.py"
    )


if _changed("qr_engine"):
    raise ImportError(_changed("qr_engine"))

# Positions in the float state `x` and the integer state `k` shared with the compiled loop.
(T, PHI_T, ALPHA, ALPHA_T, CASH, REALIZED, LATENCY, INV_TIME, INV_T) = range(9)
(
    N,
    BEST_BID,
    SPREAD,
    EMPTY,
    PENDING,
    ORDER_SIDE,
    ORDER_SIZE,
    INVENTORY,
    VOLUME,
    FILLS,
    MISSED,
    NEXT,
    REMAINING,
    K_U,
    K_CLOCK,
    K_SIGNAL,
    K_STRATEGY,
    ROWS,
    PHASE,
) = range(19)

# Positions in the settings: floats `c`, integers `o`.
(M, SCALE, KAPPA, SIGMA, STEP, THRESHOLD, CLOSE, LAT_MU, LAT_SD, LAT_LOW, LAT_HIGH, TEN) = range(12)
(IMPACT, SELF_IMPACT, SIGNAL, TILT, STRATEGY, MIXTURE, RECORD, CHILD, MAX_INVENTORY, DIRECTION, DELAYED) = range(
    11
)

NO_SIGNAL, OU, GRID = range(3)
NO_STRATEGY, TWAP, SIGNAL_TAKER, IMBALANCE_TAKER, ALPHA_TRADER = range(5)

# Why the compiled loop came back.
(DONE, NEED_U, MORE_U, NEED_CLOCK, NEED_SIGNAL, MORE_STRATEGY, NEED_ROWS, GRID_END, NO_EVENT) = range(9)

BID, ASK, DEPTH = qe.BID, qe.ASK, qe.DEPTH
ADD, CANCEL, TRADE, CREATE = range(4)
KIND = qe.EVENT_KIND.astype(np.int64)
SIDE = qe.EVENT_SIDE.astype(np.int64)
LEVEL = np.array([e.level for e in qe.EVENTS], dtype=np.int64)
N_EVENTS = qe.N_EVENTS
TRADE_BID, TRADE_ASK, CREATE_BID, CREATE_ASK = (qe.TRADE_BID, qe.TRADE_ASK, qe.CREATE_BID, qe.CREATE_ASK)

U_BLOCK = 16384  # uniforms drawn at a time for events, sizes and refills
U_STEP = 16  # enough for the sizes and refills of one step
COMPENSATED_SUM = sys.version_info >= (3, 12)  # what the built-in sum() does with floats

_jit = njit(cache=True, error_model="numpy")


# ---------------------------------------------------------------------------
# The book: OrderBook._moved, _insert, _replace_best and _apply
# ---------------------------------------------------------------------------


@_jit
def _draw(cdf, u):
    """bisect_right(cdf, u)."""
    i = 0
    while i < len(cdf) and cdf[i] <= u:
        i += 1
    return i


@_jit
def _moved(units, old, new, mes):
    """OrderBook._moved, with levels counted from 0."""
    if units == 0 or mes[old] == mes[new]:
        return units
    return ceil(units * mes[old] / mes[new] - 1e-9)


@_jit
def _insert(q, d, size, mes):
    for level in range(DEPTH - 1, d - 1, -1):
        q[level] = _moved(q[level - d], level - d, level, mes)
    q[0] = size
    for level in range(1, min(d, DEPTH)):
        q[level] = 0


@_jit
def _replace_best(q, mes, deep_cdf, u, ku):
    """Returns (ticks the best price moved by, next position in u)."""
    ticks = 0
    while q[0] == 0:
        j = 1
        while j < DEPTH and q[j] == 0:
            j += 1
        keep = DEPTH - j
        for level in range(keep):
            q[level] = _moved(q[level + j], level + j, level, mes)
        for level in range(keep, DEPTH):
            if ku >= len(u):
                raise RuntimeError("refill: the best queue keeps being drawn empty")
            q[level] = _draw(deep_cdf[level], u[ku])
            ku += 1
        ticks += j
    return ticks, ku


# ---------------------------------------------------------------------------
# The impact memory: Impact._decay_to and the sum of Impact.phi
# ---------------------------------------------------------------------------


@_jit
def _decay(parts, rates, dt):
    for i in range(len(parts)):
        parts[i] = parts[i] * exp(-rates[i] * dt)


@_jit
def _sum(parts):
    """The built-in sum() of a list of floats."""
    if len(parts) == 0:
        return 0.0
    total, c = 0.0 + parts[0], 0.0
    for i in range(1, len(parts)):
        p = parts[i]
        new = total + p
        if COMPENSATED_SUM:
            if abs(total) >= abs(p):
                c += (total - new) + p
            else:
                c += (p - new) + total
        total = new
    if c != 0.0 and np.isfinite(c):
        return total + c
    return total


@_jit
def _add_trade(x, k, parts, weights, rates, t, sign, volume):
    """Impact.add_trade."""
    if t > x[PHI_T]:
        if not k[EMPTY]:
            _decay(parts, rates, t - x[PHI_T])
        x[PHI_T] = t
    v = sign * sqrt(volume)
    for i in range(len(parts)):
        parts[i] = parts[i] + weights[i] * v
    k[EMPTY] = 0


# ---------------------------------------------------------------------------
# The signal, the strategy's account and the recording
# ---------------------------------------------------------------------------


@_jit
def _ou_step(x, k, c, t, z):
    """OUSignal.value."""
    dt = t - x[ALPHA_T]
    if dt > 0:
        decay = exp(-c[KAPPA] * dt)
        std = c[SIGMA] * sqrt((1 - decay * decay) / (2 * c[KAPPA]))
        x[ALPHA] = x[ALPHA] * decay + std * z[k[K_SIGNAL]]
        k[K_SIGNAL] += 1
        x[ALPHA_T] = t


@_jit
def _on_fill(x, k, side, size, price):
    """Strategy.on_fill."""
    before, cash_before = k[INVENTORY], x[CASH]
    after = before + side * size
    k[INVENTORY] = after
    x[CASH] -= side * size * price
    k[VOLUME] += size
    k[FILLS] += 1
    if before != 0 and (after == 0 or (after > 0) != (before > 0)):
        x[REALIZED] = cash_before + before * price


@_jit
def _write(rows_f, rows_i, row, t, dt, j, size, own, i, s, price, best_bid, spread, book):
    """One row of the recording, columns in the order of qr_engine._COLUMNS."""
    rows_f[0, row], rows_f[1, row] = t, dt
    rows_i[0, row], rows_i[1, row], rows_i[2, row] = j, size, own
    rows_i[3, row], rows_i[4, row], rows_i[5, row] = i, s, price
    rows_i[6, row], rows_i[7, row] = best_bid, spread
    for level in range(DEPTH):
        rows_i[8 + level, row] = book[0, level]
        rows_i[8 + DEPTH + level, row] = book[1, level]
    return row + 1


# ---------------------------------------------------------------------------
# The loop: Simulator.step, and the on_event of the known strategies
# ---------------------------------------------------------------------------


# Types of the arguments, in order. Giving them compiles the loop when this file is imported (a few
# seconds the first time, then read from __pycache__), not in the middle of the first simulation.
_F1, _F2, _F3, _F4 = (types.Array(types.float64, d, "C") for d in (1, 2, 3, 4))
_I1, _I2 = (types.Array(types.int64, d, "C") for d in (1, 2))
_ADVANCE = types.int64(
    *(types.float64, types.int64, types.int64),  # t_end, n_end, need_u
    *(_F1, _I1, _F1, _I2, _F1, _I1),  # x, k, parts, book, c, o
    *(_F1, _F1, _F1),  # weights, rates, mes
    *(_F3, _F4, _F2, _F3),  # event_cdf, size_cdf, deep_cdf, p_trade
    *(_F2, _F4, _F4, _F4),  # mean_wait, mix_cdf, mix_means, mix_sigmas
    *(_F1, _F1, _F1, _F1, _F1, _F1),  # u, clock_u, clock_z, signal_z, strategy_z, times
    *(_F2, _I2),  # rows_f, rows_i
)


@njit(_ADVANCE, cache=True, error_model="numpy")
def advance(
    t_end,
    n_end,
    need_u,
    x,
    k,
    parts,
    book,
    c,
    o,
    weights,
    rates,
    mes,
    event_cdf,
    size_cdf,
    deep_cdf,
    p_trade,
    mean_wait,
    mix_cdf,
    mix_means,
    mix_sigmas,
    u,
    clock_u,
    clock_z,
    signal_z,
    strategy_z,
    times,
    rows_f,
    rows_i,
):
    """Simulate until t_end or n_end, or until something is missing. Returns the reason."""
    t, n, best_bid, spread, ku, kc = (x[T], k[N], k[BEST_BID], k[SPREAD], k[K_U], k[K_CLOCK])
    rows, phase = k[ROWS], k[PHASE]
    bid, ask = book[0], book[1]
    impact, signal, strategy, record = o[IMPACT], o[SIGNAL], o[STRATEGY], o[RECORD]
    biased = impact or o[TILT]
    n_spread = event_cdf.shape[1]
    reason = DONE

    while True:
        if phase == 0:
            if not (t < t_end and n < n_end):
                break
            if len(u) - ku < need_u:
                reason = NEED_U
                break
            if kc >= len(clock_z) or (o[MIXTURE] and kc >= len(clock_u)):
                reason = NEED_CLOCK
                break
            if signal == OU and len(signal_z) - k[K_SIGNAL] < 4:
                reason = NEED_SIGNAL
                break
            if record and rows_f.shape[1] - rows < 3:
                reason = NEED_ROWS
                break

            # ----- _state
            diff, total = bid[0] - ask[0], bid[0] + ask[0]
            i = 10 + (-((-10 * diff) // total) if diff > 0 else (10 * diff) // total)
            s = min(spread, n_spread) - 1

            # ----- bias and _draw_event
            boosted, extra = -1, 0.0
            if biased:
                b = 0.0
                if impact:
                    phi = 0.0
                    if not k[EMPTY]:
                        if t > x[PHI_T]:
                            _decay(parts, rates, t - x[PHI_T])
                            x[PHI_T] = t
                        phi = _sum(parts)
                    b += c[M] * phi
                if o[TILT]:
                    if signal == OU:
                        _ou_step(x, k, c, t, signal_z)
                    else:
                        g = int(t / c[STEP])
                        if g >= len(signal_z):
                            reason = GRID_END
                            break
                        x[ALPHA] = signal_z[g]
                    b -= c[SCALE] * x[ALPHA]
                if b > 0:
                    boosted, extra = TRADE_BID, p_trade[i, s, 0] * (exp(b) - 1)
                elif b < 0:
                    boosted, extra = TRADE_ASK, p_trade[i, s, 1] * (exp(-b) - 1)
            cdf = event_cdf[i, s]
            start = ku
            while True:
                if len(u) - ku <= U_STEP:
                    reason = MORE_U  # redrawn many times: start the step again with more numbers
                    break
                v = u[ku] * (1.0 + extra)
                ku += 1
                j = boosted if v < extra else _draw(cdf, v - extra)
                if j >= N_EVENTS:
                    reason = NO_EVENT
                    break
                kind = KIND[j]
                if kind == CANCEL:
                    if book[0 if SIDE[j] == BID else 1, LEVEL[j] - 1] > 0:
                        break
                elif kind != CREATE or spread >= 2:
                    break
            if reason != DONE:
                ku = start
                break

            # ----- waiting time and size
            if o[MIXTURE]:
                g = _draw(mix_cdf[i, s, j], clock_u[kc])
                log10_ns = mix_means[i, s, j, g] + mix_sigmas[i, s, j, g] * clock_z[kc]
                dt = c[TEN] ** (log10_ns - 9.0)
            else:
                dt = mean_wait[i, s] * clock_z[kc]
            kc += 1
            size = _draw(size_cdf[i, s, j], u[ku]) + 1
            ku += 1

            # ----- the race with the strategy's order, and _fill
            raced = k[PENDING] != 0
            if raced:
                k[PENDING] = 0
                if dt >= x[LATENCY]:
                    t += x[LATENCY]
                    side = k[ORDER_SIDE]
                    q = ask if side > 0 else bid
                    price = best_bid + spread if side > 0 else best_bid
                    done = min(k[ORDER_SIZE], q[0])
                    q[0] -= done
                    if q[0] == 0:
                        ticks, ku = _replace_best(q, mes, deep_cdf, u, ku)
                        spread += ticks
                        if side < 0:
                            best_bid -= ticks
                    if impact and o[SELF_IMPACT]:
                        _add_trade(x, k, parts, weights, rates, t, side, done)
                    _on_fill(x, k, side, done, price)
                    if record:
                        rows = _write(
                            rows_f,
                            rows_i,
                            rows,
                            t,
                            x[LATENCY],
                            TRADE_ASK if side > 0 else TRADE_BID,
                            done,
                            1,
                            i,
                            s,
                            price,
                            best_bid,
                            spread,
                            book,
                        )
                    dt -= x[LATENCY]
                    diff, total = bid[0] - ask[0], bid[0] + ask[0]
                    i = 10 + (-((-10 * diff) // total) if diff > 0 else (10 * diff) // total)
                    s = min(spread, n_spread) - 1
                else:
                    k[MISSED] += 1

            t += dt
            side, level = SIDE[j], LEVEL[j]
            q = bid if side == BID else ask
            if raced and ((kind == CREATE and spread < 2) or (kind == CANCEL and q[level - 1] == 0)):
                continue  # the fill removed what this event needed

            # ----- the market event
            if kind == CREATE:
                price = best_bid + 1 if side == BID else best_bid + spread - 1
                _insert(q, 1, size, mes)
                spread -= 1
                if side == BID:
                    best_bid += 1
                done = size
            else:
                price = best_bid - (level - 1) if side == BID else best_bid + spread + (level - 1)
                if kind == ADD:
                    q[level - 1] += size
                    done = size
                else:
                    done = min(size, q[level - 1])
                    q[level - 1] -= done
                    if q[0] == 0:
                        ticks, ku = _replace_best(q, mes, deep_cdf, u, ku)
                        spread += ticks
                        if side == BID:
                            best_bid -= ticks
            n += 1
            if impact and kind == TRADE:
                _add_trade(x, k, parts, weights, rates, t, side, done)
            if record:
                rows = _write(rows_f, rows_i, rows, t, dt, j, done, 0, i, s, price, best_bid, spread, book)
            if kind == TRADE and size > done:  # the rest of the order rests at the price it emptied
                diff, total = bid[0] - ask[0], bid[0] + ask[0]
                i = 10 + (-((-10 * diff) // total) if diff > 0 else (10 * diff) // total)
                s = min(spread, n_spread) - 1
                if side == ASK:  # a buy: rests on the bid side
                    d = price - best_bid
                    _insert(bid, d, size - done, mes)
                    best_bid += d
                else:
                    d = best_bid + spread - price
                    _insert(ask, d, size - done, mes)
                spread -= d
                if record:
                    rows = _write(
                        rows_f,
                        rows_i,
                        rows,
                        t,
                        0.0,
                        CREATE_ASK if side == BID else CREATE_BID,
                        size - done,
                        0,
                        i,
                        s,
                        price,
                        best_bid,
                        spread,
                        book,
                    )

        # ----- strategy.on_event; phase 1 asks for this part again, with more random numbers
        if strategy == NO_STRATEGY:
            continue
        phase = 0
        side = size = 0
        if strategy == TWAP:
            if k[NEXT] < len(times) and t >= times[k[NEXT]]:
                k[NEXT] += 1
                side, size = o[DIRECTION], min(o[CHILD], k[REMAINING])
                k[REMAINING] -= size
        else:
            inventory = k[INVENTORY]
            closing = False
            if strategy == ALPHA_TRADER:
                x[INV_TIME] += abs(inventory) * (t - x[INV_T])
                x[INV_T] = t
                closing = t >= c[CLOSE]
            if spread != 1:
                continue
            if closing:
                if inventory != 0:
                    side = -1 if inventory > 0 else 1
                    size = min(o[CHILD], abs(inventory))
            else:
                if strategy == IMBALANCE_TAKER:
                    a = (bid[0] - ask[0]) / (bid[0] + ask[0])
                else:
                    if signal == OU:
                        _ou_step(x, k, c, t, signal_z)
                    else:
                        g = int(t / c[STEP])
                        if g >= len(signal_z):
                            reason, phase = GRID_END, 1
                            break
                        x[ALPHA] = signal_z[g]
                    a = o[DIRECTION] * x[ALPHA]
                side = 1 if a > c[THRESHOLD] else -1 if a < -c[THRESHOLD] else 0
                room = o[MAX_INVENTORY] - side * inventory
                if room <= 0:
                    side = 0
                size = min(o[CHILD], room)
        if side != 0:
            latency = 0.0
            if o[DELAYED]:
                kz = k[K_STRATEGY]
                while True:
                    if kz >= len(strategy_z):
                        reason, phase = MORE_STRATEGY, 1
                        break
                    draw = c[LAT_MU] + c[LAT_SD] * strategy_z[kz]
                    kz += 1
                    if c[LAT_LOW] <= draw <= c[LAT_HIGH]:
                        latency = c[TEN] ** (draw - 9.0)
                        break
                if phase == 1:
                    break
                k[K_STRATEGY] = kz
            k[PENDING], k[ORDER_SIDE], k[ORDER_SIZE], x[LATENCY] = (1, side, size, latency)

    x[T], k[N], k[BEST_BID], k[SPREAD], k[K_U], k[K_CLOCK] = (t, n, best_bid, spread, ku, kc)
    k[ROWS], k[PHASE] = rows, phase
    return reason


# ---------------------------------------------------------------------------
# The Python side: reading the objects, and writing them back
# ---------------------------------------------------------------------------

_NO_FLOATS = np.zeros(0)
_NO_ROWS = np.zeros((2, 0)), np.zeros((16, 0), dtype=np.int64)
_NO_MIXTURE = np.zeros((1, 1, 1, 1))
_STEP_METHODS = frozenset(("step", "bias", "_state", "_draw_event", "_fill"))


@lru_cache(maxsize=None)
def _up_to_date(module: str) -> bool:
    message = _changed(module)
    if message:
        warnings.warn(message)
    return not message


def _is(obj, module: str, name: str) -> bool:
    """Is obj exactly an instance of module.name, as copied here? (The module need not be loaded.)"""
    cls = getattr(sys.modules.get(module), name, None)
    return cls is not None and type(obj) is cls and _up_to_date(module)


def _integers(*values) -> bool:
    return all(isinstance(v, (int, np.integer)) for v in values)


class _Setup:
    """What the compiled loop needs to know about one combination of objects."""

    def __init__(self, sim):
        self.parts = sim.clock, sim.impact, sim.signal, sim.strategy, sim.self_impact
        self.own_signal = getattr(sim.strategy, "signal", None)
        self.ok = self._read(sim)

    def matches(self, sim) -> bool:
        clock, impact, signal, strategy, self_impact = self.parts
        return (
            sim.clock is clock
            and sim.impact is impact
            and sim.signal is signal
            and sim.strategy is strategy
            and sim.self_impact is self_impact
            and getattr(strategy, "signal", None) is self.own_signal
        )

    def _read(self, sim) -> bool:
        clock, impact, signal, strategy, _ = self.parts
        self.c, self.o = np.zeros(12), np.zeros(11, dtype=np.int64)
        self.c[TEN] = 10.0  # a variable for the compiler, which might turn 10 ** y into exp10(y)
        self.x, self.k = np.zeros(9), np.zeros(19, dtype=np.int64)
        self.book = np.zeros((2, DEPTH), dtype=np.int64)
        o = self.o

        self.tables = (sim._cdfs["event"], sim._cdfs["size"], sim._cdfs["deep"], sim._p_trade)
        if sim._cdfs["deep"][0, 0] != 0:
            return False  # a new best queue could be drawn empty

        if type(clock) is qe.ExponentialClock:
            self.clock_u, self.clock_z = None, clock._exp
            self.clock_tables = (np.array(clock._mean), _NO_MIXTURE, _NO_MIXTURE, _NO_MIXTURE)
        elif type(clock) is qe.MixtureClock:
            self.clock_u, self.clock_z = clock._u, clock._z
            self.clock_tables = (
                np.zeros((1, 1)),
                np.array(clock._cdf, dtype=float),
                np.array(clock._means, dtype=float),
                np.array(clock._sigmas, dtype=float),
            )
            o[MIXTURE] = 1
            if self.clock_u._k - len(self.clock_u._block) != self.clock_z._k - len(self.clock_z._block):
                return False  # not used in step with each other
        else:
            return False

        states = self.tables[0].shape[:2]
        clock_states = self.clock_tables[1 if o[MIXTURE] else 0].shape[:2]
        if states[0] != clock_states[0] or states[1] > clock_states[1]:
            return False  # tables of different sizes

        if impact is not None and type(impact) is not qe.Impact:
            return False
        o[IMPACT], o[SELF_IMPACT] = impact is not None, bool(sim.self_impact)

        self.strategy_z, self.times = None, _NO_FLOATS
        kind, own_signal = NO_STRATEGY, None
        if strategy is not None:
            cls = type(strategy)
            if any(callable(getattr(cls, name, None)) for name in vars(strategy)):
                return False  # a method replaced on this very object
            if cls is qe.Strategy:
                pass
            elif cls is qe.TWAP:
                kind, self.times = TWAP, np.array(strategy._times, dtype=float)
                sizes = strategy.child_size, strategy.remaining, strategy.side
            elif cls is qe.SignalTaker:
                kind, own_signal = SIGNAL_TAKER, strategy.signal
                sizes = strategy.order_size, strategy.max_inventory
            elif cls is qe.ImbalanceTaker:
                kind, self.strategy_z = IMBALANCE_TAKER, strategy._z
                sizes = strategy.order_size, strategy.max_inventory
            elif _is(strategy, "strategy_mc", "AlphaTrader"):
                kind, own_signal, self.strategy_z = (ALPHA_TRADER, strategy.signal, strategy._z)
                sizes = strategy.order_size, strategy.max_inventory, strategy.direction
            else:
                return False
            if kind != NO_STRATEGY and not _integers(*sizes):
                return False
        o[STRATEGY], o[DELAYED] = kind, self.strategy_z is not None

        if signal is not None and own_signal is not None and own_signal is not signal:
            return False  # two different signals
        self.signal = signal if signal is not None else own_signal
        self.signal_z, self.grid = None, _NO_FLOATS
        if self.signal is not None:
            if type(self.signal) is qe.OUSignal:
                o[SIGNAL], self.signal_z = OU, self.signal._z
            elif _is(self.signal, "paper_repro", "GridOUSignal"):
                o[SIGNAL], self.grid = GRID, np.array(self.signal._alpha)
            else:
                return False
        o[TILT] = signal is not None

        # each generator must serve one stream only (the two of a MixtureClock aside, which are read in order)
        streams = [s for s in (sim._u, self.clock_z, self.signal_z, self.strategy_z) if s is not None]
        return len({id(getattr(s._draw, "__self__", s)) for s in streams}) == len(streams)

    # ----- state in ---------------------------------------------------------

    def load(self, sim) -> None:
        x, k, c, o, book = self.x, self.k, self.c, self.o, sim.book
        order, impact, signal, strategy = (sim._pending, sim.impact, self.signal, sim.strategy)
        x[T] = sim.t
        k[N], k[BEST_BID], k[SPREAD], k[PHASE] = (sim.n_events, book.best_bid, book.spread, 0)
        self.book[0], self.book[1] = book.bid, book.ask
        self.mes = np.array(book.mes)
        k[PENDING] = order is not None
        if order is not None:
            k[ORDER_SIDE], k[ORDER_SIZE], x[LATENCY] = order
        if impact is not None:
            c[M], x[PHI_T], k[EMPTY] = impact.m, impact._t, impact._empty
            self.phi = np.array(impact._parts, dtype=float)
            self.weights, self.rates = np.array(impact._w), np.array(impact._r)
        else:
            self.phi = self.weights = self.rates = _NO_FLOATS
        if o[SIGNAL]:
            c[SCALE] = signal.scale
            if o[SIGNAL] == OU:
                c[KAPPA], c[SIGMA], x[ALPHA], x[ALPHA_T] = (signal.kappa, signal.sigma, signal.alpha, signal._t)
            else:
                c[STEP] = signal.step
        kind = o[STRATEGY]
        if kind:
            k[INVENTORY], k[VOLUME], k[FILLS], k[MISSED] = (
                strategy.inventory,
                strategy.volume,
                strategy.n_fills,
                strategy.n_missed,
            )
            x[CASH], x[REALIZED] = strategy.cash, strategy.realized_pnl
            if kind == TWAP:
                o[DIRECTION], o[CHILD] = strategy.side, strategy.child_size
                k[NEXT], k[REMAINING] = strategy._next, strategy.remaining
            else:
                o[CHILD], o[MAX_INVENTORY], o[DIRECTION] = (strategy.order_size, strategy.max_inventory, 1)
                c[THRESHOLD] = strategy.threshold
                if kind == IMBALANCE_TAKER:
                    c[LAT_MU], c[LAT_SD], c[LAT_LOW], c[LAT_HIGH] = (
                        strategy._mu,
                        strategy._sd,
                        strategy._lo,
                        strategy._hi,
                    )
                elif kind == ALPHA_TRADER:
                    o[DIRECTION], c[CLOSE] = strategy.direction, strategy.close
                    x[INV_TIME], x[INV_T] = strategy.inventory_time, strategy._t
                    o[DELAYED] = strategy.latency is not None and strategy._z is not None
                    if o[DELAYED]:
                        c[LAT_MU], c[LAT_SD], c[LAT_LOW], c[LAT_HIGH] = strategy.latency

    # ----- state out --------------------------------------------------------

    def store(self, sim) -> None:
        x, k, book, impact, signal, strategy = (
            self.x.tolist(),
            self.k.tolist(),
            sim.book,
            sim.impact,
            self.signal,
            sim.strategy,
        )
        sim.t, sim.n_events = x[T], k[N]
        book.best_bid, book.spread = k[BEST_BID], k[SPREAD]
        book.bid[:], book.ask[:] = self.book.tolist()
        sim._pending = qe.Order(k[ORDER_SIDE], k[ORDER_SIZE], x[LATENCY]) if k[PENDING] else None
        if impact is not None:
            impact._parts, impact._t, impact._empty = (self.phi.tolist(), x[PHI_T], bool(k[EMPTY]))
        if self.o[SIGNAL] == OU:
            signal.alpha, signal._t = x[ALPHA], x[ALPHA_T]
        kind = self.o[STRATEGY]
        if kind:
            strategy.inventory, strategy.volume = k[INVENTORY], k[VOLUME]
            strategy.n_fills, strategy.n_missed = k[FILLS], k[MISSED]
            strategy.cash, strategy.realized_pnl = x[CASH], x[REALIZED]
            if kind == TWAP:
                strategy._next, strategy.remaining = k[NEXT], k[REMAINING]
            elif kind == ALPHA_TRADER:
                strategy.inventory_time, strategy._t = x[INV_TIME], x[INV_T]

    # ----- running ----------------------------------------------------------

    def run(self, sim, t_end: float, n_end: float) -> None:
        k, o, log = self.k, self.o, sim._log
        self.load(sim)
        o[RECORD] = sim._keep
        if sim._keep:
            sim._close_rows()
        main, clock_u, clock_z, signal_z, strategy_z = (
            sim._u,
            self.clock_u,
            self.clock_z,
            self.signal_z,
            self.strategy_z,
        )
        need_u = 4 * U_STEP
        n_end = int(n_end) if n_end < 2**62 else 2**62
        while True:
            u = main.reserve(need_u, U_BLOCK)
            cu = clock_u.reserve(1) if clock_u is not None else _NO_FLOATS  # this order: they share
            cz = clock_z.reserve(1)  # one generator
            sz = signal_z.reserve(4) if signal_z is not None else self.grid
            yz = strategy_z.reserve(1) if strategy_z is not None else _NO_FLOATS
            rows_f, rows_i, k[ROWS] = log.space() if sim._keep else (*_NO_ROWS, 0)
            k[K_U], k[K_CLOCK] = main._k, clock_z._k
            if signal_z is not None:
                k[K_SIGNAL] = signal_z._k
            if strategy_z is not None:
                k[K_STRATEGY] = strategy_z._k
            reason = advance(
                t_end,
                n_end,
                need_u,
                self.x,
                k,
                self.phi,
                self.book,
                self.c,
                o,
                self.weights,
                self.rates,
                self.mes,
                *self.tables,
                *self.clock_tables,
                u,
                cu,
                cz,
                sz,
                yz,
                self.times,
                rows_f,
                rows_i,
            )
            main._k, clock_z._k = int(k[K_U]), int(k[K_CLOCK])
            if clock_u is not None:
                clock_u._k = clock_z._k
            if signal_z is not None:
                signal_z._k = int(k[K_SIGNAL])
            if strategy_z is not None:
                strategy_z._k = int(k[K_STRATEGY])
            if sim._keep:
                log.filled(int(k[ROWS]))
            if reason == DONE:
                break
            if reason == MORE_U:
                need_u *= 2
                if need_u > 2**22:
                    self.store(sim)
                    raise RuntimeError("no possible event can be drawn in this state")
            elif reason == MORE_STRATEGY:
                strategy_z.reserve(len(strategy_z._block) - strategy_z._k + 1)
            elif reason == GRID_END:
                self.store(sim)
                self.signal.value(sim.t)  # raises IndexError, as in the Python loop
                raise RuntimeError("the signal's grid is shorter than the simulation")
            elif reason == NO_EVENT:
                self.store(sim)
                raise IndexError("the event probabilities of this state do not sum to one")
        self.store(sim)


def run(sim, t_end: float, n_end: float) -> bool:
    """Run `sim` until t_end or n_end in the compiled loop. False if it cannot: nothing was done."""
    if (
        type(sim) is not qe.Simulator
        or sim.race_fill is not None
        or type(sim.book) is not qe.OrderBook
        or sim.book.refill is not sim._refill
        or not _STEP_METHODS.isdisjoint(vars(sim))
    ):
        return False
    setup = sim._setup
    if setup is None or not setup.matches(sim):
        setup = sim._setup = _Setup(sim)
    if not setup.ok:
        return False
    setup.run(sim, t_end, n_end)
    return True

"""Check that the compiled loop (qr_engine_compiled.py) gives exactly the numbers of Simulator.step.

    python check_compiled_loop.py       less than a minute
    python check_compiled_loop.py 50    the same with 50 seeds per case

Run it after any change to the simulator or to qr_engine_compiled.py. Each case is simulated twice
with the same seeds, once by each loop, and everything is compared to the last bit: every
column of the recording, the book, the impact memory, the strategy's cash and counters,
and the position in the random streams.
"""

import sys
import time

sys.path.insert(0, "data")

import numpy as np

import qr_engine as qe
import qr_engine_compiled                       # stops here, with the reason, if it is out of date
from paper_repro import GridOUSignal
from qr_engine import Impact, ImbalanceTaker, MixtureClock, OUSignal, QRParams, SignalTaker, Simulator, TWAP
from strategy_mc import AlphaTrader
from toy import toy_mixture, toy_params

OU = (1 / 360, 0.5 * (2 / 360) ** 0.5, 2.0)
LATENCY = (4.44, 0.1, 4.31, 4.56)
toy = toy_params()
MARKETS = {
    "toy": (toy, toy_mixture()),
    "toy, unequal MES": (QRParams(toy.event_probs, toy.total_rate, toy.size_pmf, toy.deep_pmf,
                                  np.array([1.0, 1.7, 2.9, 2.3])), toy_mixture()),
    "toy, 4 spread states": (toy_params(4), toy_mixture(4)),
}


def signal_taker(seed):
    signal = OUSignal(*OU, seed=seed + 100)
    return dict(signal=signal, strategy=SignalTaker(signal, 0.3, 20, 5))


def alpha_trader(seed, latency, direction=1):
    signal = GridOUSignal(*OU, hours=1.5, seed=[seed, 3])
    return dict(signal=signal, strategy=AlphaTrader(signal, 0.4, 60, 30, close=3000.0, direction=direction,
                                                    latency=latency, seed=[seed, 4]))


CASES = {
    "market alone": lambda seed, clock: {},
    "mixture clock": lambda seed, clock: dict(clock=clock),
    "impact memory": lambda seed, clock: dict(impact=Impact(0.08)),
    "TWAP": lambda seed, clock: dict(impact=Impact(0.08), strategy=TWAP(1, 89, 2, 100.0, 600.0)),
    "SignalTaker": lambda seed, clock: dict(impact=Impact(0.05), **signal_taker(seed)),
    "ImbalanceTaker": lambda seed, clock: dict(impact=Impact(0.05), clock=clock, self_impact=False,
                                               strategy=ImbalanceTaker(0.5, 10, 5, seed=[seed, 4])),
    "AlphaTrader": lambda seed, clock: dict(impact=Impact(0.08), **alpha_trader(seed, None)),
    "AlphaTrader, all on": lambda seed, clock: dict(impact=Impact(0.08), clock=clock, **alpha_trader(seed, LATENCY)),
    "AlphaTrader, slow orders": lambda seed, clock: dict(clock=clock, **alpha_trader(seed, (7.5, 1.0, 7.9, 8.4), -1)),
}


def everything(sim) -> dict:
    """All that can be observed, as bytes; the last entries also show where the random streams stand."""
    rec = sim.recording()
    numbers = {name: getattr(rec, name) for name in qe._COLUMNS}
    numbers["book"] = [sim.t, sim.n_events, sim.book.best_bid, sim.book.spread, *sim.book.bid, *sim.book.ask]
    if sim.impact is not None:
        numbers["memory"] = [sim.impact._t, *sim.impact._parts]
    if sim.strategy is not None:
        numbers["strategy"] = [v for v in vars(sim.strategy).values() if isinstance(v, (int, float))]
    numbers["next draws"] = [sim._u(), sim.clock.sample(10, 0, 0)]
    return {name: np.asarray(values).tobytes() for name, values in numbers.items()}


def simulate(compiled: bool, params, tables, case, seed) -> tuple:
    Simulator.compiled = compiled
    sim = Simulator(params, seed=seed, **case(seed, MixtureClock(*tables, seed=[seed, 2])))
    start = time.perf_counter()
    for _ in range(4):                          # in several runs, with single steps in between
        sim.run(duration=900.0)
        sim.step()
    return everything(sim), sim.n_events, time.perf_counter() - start


def main(n_seeds: int) -> int:
    calls = []
    run = qr_engine_compiled.run
    qr_engine_compiled.run = lambda *args: calls.append(run(*args)) or calls[-1]   # was the compiled loop really used?
    wrong = events = 0
    seconds = [0.0, 0.0]
    for market, (params, tables) in MARKETS.items():
        for name, case in CASES.items():
            simulate(True, params, tables, case, 0)                        # compile before timing
            calls.clear()
            bad = set()
            for seed in range(1, n_seeds + 1):
                python, n, slow = simulate(False, params, tables, case, seed)
                fast, _, quick = simulate(True, params, tables, case, seed)
                bad |= {key for key in python if python[key] != fast[key]}
                events, seconds = events + n, [seconds[0] + slow, seconds[1] + quick]
            status = f"DIFFERENT {sorted(bad)}" if bad else "identical" if all(calls) else "NOT COMPILED"
            wrong += status != "identical"
            print(f"{market:22s} {name:26s} {status}")
    print(f"{events:,} events; Python loop {seconds[0]:.1f} s, compiled {seconds[1]:.2f} s "
          f"({seconds[0] / seconds[1]:.0f} times faster); {wrong} case(s) wrong")
    return int(wrong > 0)


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 3))

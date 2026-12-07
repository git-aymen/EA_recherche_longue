"""Figures of the mid-term report (rapport/main.tex), with French labels.

Everything is recomputed with the seeds of notebooks 09 and 10, so the numbers
behind the figures are those printed in the notebooks. The simulations are
cached in figures/resultats.pkl; the figures are then drawn from the cache.

    .venv/bin/python rapport/make_figures.py            # simulate (about 25 min on 8 threads), then draw
    .venv/bin/python rapport/make_figures.py --plot     # draw from the cache only
"""

from __future__ import annotations

import argparse
import logging
import pickle
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "figures"
CACHE = OUT / "resultats.pkl"
logging.getLogger("fontTools").setLevel(logging.ERROR)  # Latin Modern OTF headers carry odd timestamps

EDGES = np.linspace(1.5, 11.5, 81)                 # log10(waiting time in ns), the histogram of notebook 09
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])
M_STAR = 0.080                                     # impact multiplier calibrated in notebook 09, s4
THETAS = [0.30, 0.45, 0.60, 0.75, 0.90, 1.05, 1.20]
INVS = [15, 30, 45, 60, 90, 120, 180, 240]
Q_STAR = 80                                        # order size kept in notebook 10, s5
FINALISTS = [(0.90, 120), (0.60, 90), (0.75, 120)]  # racing finalists of notebook 10, s6
CHOSEN = (0.60, 90)                                # final choice of notebook 10, s7


@contextmanager
def timer(label):
    start = time.perf_counter()
    yield
    print(f"[{label}: {time.perf_counter() - start:.0f} s]", flush=True)


# ---------------------------------------------------------------------------
# Simulations
# ---------------------------------------------------------------------------

def compute() -> dict:
    from scipy import stats

    import paper_repro as pr
    import strategy_mc as smc
    from paper_repro import Dataset, parallel_map
    from qr_engine import TRADE_ASK, TRADE_BID
    from strategy_mc import Config, Market, Model

    pmap = lambda f, jobs: parallel_map(f, jobs)
    R = {}

    # --- reference market and estimated model (notebook 09, s2) ----------
    n_days = 40
    with timer("reference market"):
        ref = Dataset.collect(pmap(pr.reference_day, [("PFE", d, n_days, False) for d in range(n_days)]))
    qr = ref.tally.params()
    qr_plain = ref.tally.params(consistent=False)
    with timer("estimated QR model"):
        sim = Dataset.collect(pmap(pr.model_day, [(qr, 10_000 + d, None, None) for d in range(n_days)]))
        sim_plain = Dataset.collect(pmap(pr.model_day, [(qr_plain, 11_000 + d, None, None)
                                                        for d in range(max(4, n_days // 3))]))

    def summary(data):
        q = data.tally.queues[0]
        trades = data.tally.events[:, :, [TRADE_BID, TRADE_ASK]].sum(axis=(1, 2))
        return dict(shares=pr.event_type_shares(data.tally), trade_imb=trades / trades.sum(),
                    hourly=data.hourly, vol=data.volatility, returns=data.returns,
                    mean_queue=float((q * np.arange(len(q))).sum() / q.sum()),
                    log_dt=pr.coarse_log_dt(data.tally, EDGES), n_events=sum(d.n_events for d in data.days))

    R["ref"], R["qr"], R["qr_plain"] = summary(ref), summary(sim), summary(sim_plain)
    R["best_bid_probs"] = pr.best_bid_probs(qr)

    # --- waiting times (notebook 09, s3) -----------------------------------
    with timer("Gaussian mixtures"):
        clock_tables = ref.tally.mixture(k=5, mapper=pmap)
    w, mu, sd = clock_tables
    fine = np.linspace(1.5, 11.5, 801)
    cell_pdf = (w[..., None] * stats.norm.pdf(fine, mu[..., None], sd[..., None])).sum(axis=-2)
    timed = ref.tally.timed
    R["mix_fit"] = (fine, np.tensordot(timed, cell_pdf, axes=3) / timed.sum())
    mode, left, right = pr.mode_region(R["ref"]["log_dt"], CENTRES, drop=0.7)
    R["mode"] = (mode, left, right)
    R["fast"] = pr.trades_by_imbalance(ref.tally, left, right)
    R["control"] = pr.trades_by_imbalance(ref.tally, right, np.inf)

    # --- metaorders (notebook 09, s2 and s4) -------------------------------
    with timer("metaorders and calibration of m"):
        R["meta"] = metaorders(qr, int(round(0.1 * ref.hourly.mean())), pmap)

    # --- the alpha strategy (notebook 10) ----------------------------------
    latency = (mode, 0.1, left, right)
    impact = (M_STAR, 50.0, 1.5)
    kappa, alpha_sd, lam = 1 / 360, 0.5, 2.0
    smc.use(Model(qr, clock_tables, (kappa, alpha_sd * np.sqrt(2 * kappa), lam)))
    markets = {
        "no memory": Market("no memory"),
        "market memory": Market("market memory", impact=impact, self_impact=False),
        "own memory": Market("own memory", impact=impact, self_impact=True),
        "full": Market("full", impact=impact, self_impact=True, mixture_clock=True, latency=latency),
    }
    full = markets["full"]

    R["trace"] = smc.trace_day(full, Config(0.6, 30, 5), seed=(0, 0), every=10.0)

    with timer("ablation: 4 markets x 8 position limits x 24 days"):
        R["ablation"] = smc.summarize(smc.evaluate(
            [(m, Config(0.6, inv, 5), (1, d)) for m in markets.values()
             for inv in [5, 10, 20, 30, 45, 60, 90, 120] for d in range(24)]))

    candidates = [Config(t, i, Q_STAR) for t in THETAS for i in INVS]
    with timer("no-memory landscape"):
        R["land_naive"] = smc.summarize(smc.evaluate(smc.grid_jobs(markets["no memory"], candidates, 3, range(8))))
    with timer("full landscape"):
        R["land_full"] = smc.summarize(smc.evaluate(smc.grid_jobs(full, candidates, 4, range(16))))

    m_values = [0.036, 0.055, M_STAR, 0.090]
    m_markets = [Market(f"full, m = {m}", impact=(m, 50.0, 1.5), self_impact=True, mixture_clock=True,
                        latency=latency) for m in m_values]
    with timer("sensitivity to m"):
        sens = smc.summarize(smc.evaluate([(mk, Config(CHOSEN[0], inv, Q_STAR), (6, d))
                                           for mk in m_markets for inv in INVS for d in range(16)]))
    R["sens"] = (m_values, [mk.name for mk in m_markets], sens)

    with timer("confirmation days"):
        R["confirm"] = smc.evaluate(smc.grid_jobs(full, [Config(*CHOSEN, Q_STAR)], 7, range(160)))
    return R


def metaorders(qr, total, pmap) -> dict:
    """Buy metaorders without and with the impact memory, as in notebook 09.

    m is recalibrated exactly as in notebook 09 (4 x 400 paths, same seeds), and
    the figure uses that unrounded value, so it reproduces the notebook's
    numbers; the strategy studies use the rounded M_STAR, as notebook 10 does.
    """
    import paper_repro as pr

    t_exec, horizon, step = 600.0, 3600.0, 15.0
    grid_t = np.arange(0.0, horizon + 1e-9, step)
    peak = int(np.searchsorted(grid_t, t_exec))
    u = grid_t / t_exec
    target = np.where(u <= 1, np.sqrt(u), np.sqrt(u) - np.sqrt(np.maximum(u - 1, 0)))
    tail = grid_t > t_exec

    def paths(impact, n, seed0):
        out = list(pmap(pr.metaorder_path, [(qr, seed0 + k, impact, total, 2, t_exec, horizon, step)
                                            for k in range(n)]))
        return np.array([o[0] for o in out]), np.array([o[1] for o in out])

    def summary(moves, volume):
        return dict(mean=moves.mean(axis=0), se=moves.std(axis=0, ddof=1) / np.sqrt(len(moves)),
                    volume=volume.mean(axis=0))

    none = paths(None, 2000, 20_000)
    runs = {0.0: none[0]}
    for m in (0.03, 0.05, 0.07, 0.09):
        runs[m] = paths((m, 50.0, 1.5), 400, 30_000)[0]           # same seeds for every m
    m_values = np.array(sorted(runs))
    sizes = np.array([len(runs[m]) for m in m_values])
    fp = np.polyfit(m_values, [runs[m][:, peak].mean() for m in m_values], 2, w=np.sqrt(sizes))
    ft = np.polyfit(m_values, [runs[m][:, tail].mean() for m in m_values], 2, w=np.sqrt(sizes))
    grid = np.linspace(0, m_values[-1], 2001)
    gap = np.polyval(ft, grid) - target[tail].mean() * np.polyval(fp, grid)
    cross = np.flatnonzero(np.diff(np.sign(gap)) != 0)
    m_cal = grid[cross[0]] if len(cross) else grid[np.argmin(np.abs(gap))]
    return dict(t=grid_t, t_exec=t_exec, total=total, n=len(none[0]), m=float(m_cal),
                none=summary(*none), impact=summary(*paths((m_cal, 50.0, 1.5), 2000, 20_000)))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"     # categorical slots 1-3 (validated all-pairs)
INK, INK2, MUTED, GRID = "#191919", "#666666", "#9c9c9c", "#e6e6e6"
M_RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]   # one blue, light to dark: weak to strong impact
PNL_COLORS = ["#7d1a1b", "#b52f30", "#ec4647", "#f5b8b8", "#efefef",   # losses red, zero gray, gains blue
              "#9dc8f7", "#338ced", "#1b64be", "#0e3d7e"]
WIDTH = 6.3                                               # inches, the text width of the report


def _style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    lm = Path("/usr/share/texmf/fonts/opentype/public/lm")
    fonts = [lm / f"lmroman10-{s}.otf" for s in ("regular", "italic", "bold")]
    serif = "DejaVu Serif"
    if all(f.exists() for f in fonts):
        for f in fonts:
            font_manager.fontManager.addfont(str(f))
        serif = "Latin Modern Roman"
    plt.rcParams.update({
        "font.family": "serif", "font.serif": [serif], "mathtext.fontset": "cm",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "axes.titlelocation": "left",
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
        "axes.edgecolor": "#b8b8b8", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.5, "lines.markersize": 3.5, "axes.unicode_minus": True,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 3,
    })
    return plt


def _fr(value, pos=None):
    """Tick label in French: decimal comma, true minus sign."""
    return f"{value:g}".replace("-", "−").replace(".", ",")


def _french(ax, x=True, y=True):
    from matplotlib.ticker import FuncFormatter
    if x:
        ax.xaxis.set_major_formatter(FuncFormatter(_fr))
    if y:
        ax.yaxis.set_major_formatter(FuncFormatter(_fr))


def _powers_of_ten(ax):
    from matplotlib.ticker import FuncFormatter
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{v:g}}}$"))


def plot(R: dict) -> None:
    plt = _style()
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    x_imb = (np.arange(21) - 10) / 10

    # --- validation of the baseline model ----------------------------------
    ref, qr = R["ref"], R["qr"]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.9))
    (a, b, c), (d, e, f) = axes
    names = ["ajout", "annulation", "création (vente)", "création (achat)", "transaction"]
    pos = np.arange(len(names))
    for k, (data, color) in enumerate(((ref, BLUE), (qr, ORANGE))):
        a.bar(pos + (k - 0.5) * 0.38, data["shares"], width=0.36, color=color, edgecolor="white", linewidth=0.5)
    a.set_yscale("log")
    a.set_xticks(pos, names, fontsize=6.5, rotation=30, ha="right", rotation_mode="anchor")
    a.set(ylabel="part des événements", title="(a) types d'événements")
    for data, color, marker in ((ref, BLUE, "o"), (qr, ORANGE, "s")):
        b.plot(x_imb, data["trade_imb"], marker=marker, color=color, lw=1.1, ms=2.8)
    b.set(xlabel="classe de déséquilibre", ylabel="part des transactions", title="(b) déséquilibre avant transaction")
    for ax, key, label, title in ((c, "hourly", "volume (unités)", "(c) volume horaire"),
                                  (d, "vol", r"$\sigma_{\mathrm{jour}}$ (\$)", "(d) volatilité réalisée")):
        parts = ax.boxplot([ref[key], qr[key]], patch_artist=True, widths=0.5,
                           medianprops=dict(color=INK, lw=1), whiskerprops=dict(color=INK2, lw=0.7),
                           capprops=dict(color=INK2, lw=0.7), flierprops=dict(marker="o", ms=2, mec=MUTED))
        for patch, color in zip(parts["boxes"], (BLUE, ORANGE)):
            patch.set(facecolor=color, alpha=0.75, edgecolor=color)
        ax.set_xticks([1, 2], ["référence", "QR"])
        ax.grid(axis="x", visible=False)
        ax.set(ylabel=label, title=title)
    edges = np.arange(-20.25, 20.3, 0.5)
    for data, color in ((ref, BLUE), (qr, ORANGE)):
        h, _ = np.histogram(data["returns"], bins=edges, density=True)
        e.plot(edges[:-1] + 0.25, h, drawstyle="steps-mid", color=color, lw=1.1)
    e.set(xlim=(-12, 12), xlabel="rendement à 5 min (ticks)", ylabel="densité", title="(e) rendements à 5 minutes")
    q = np.linspace(0.001, 0.999, 400)
    qa, qb = np.quantile(ref["returns"], q), np.quantile(qr["returns"], q)
    lim = np.abs(np.r_[qa, qb]).max() * 1.05
    f.plot([-lim, lim], [-lim, lim], "--", color=MUTED, lw=0.9)
    f.plot(qa, qb, "o", color=INK2, ms=2)
    f.set(xlabel="quantiles de la référence (ticks)", ylabel="quantiles du QR (ticks)", title="(f) QQ-plot des rendements")
    for ax in axes.flat:
        _french(ax, x=ax not in (a, c, d), y=ax is not a)
    handles = [Line2D([], [], color=BLUE, lw=6), Line2D([], [], color=ORANGE, lw=6)]
    fig.legend(handles, ["marché de référence", "modèle QR estimé"], loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.04), handlelength=1.2)
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    fig.savefig(OUT / "fig_validation.pdf")
    plt.close(fig)

    # --- waiting times and races -------------------------------------------
    mode, left, right = R["mode"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.4), gridspec_kw=dict(width_ratios=[1.25, 1]))
    a.axvspan(left, right, color=MUTED, alpha=0.25, lw=0)
    a.bar(CENTRES, ref["log_dt"], width=0.115, color=BLUE, alpha=0.6, label="marché de référence")
    a.plot(CENTRES, qr["log_dt"], color=ORANGE, lw=1.3, label="QR, horloge exponentielle")
    fine, fit = R["mix_fit"]
    a.plot(fine, fit, color=AQUA, lw=1.3, label="mélange gaussien estimé")
    _powers_of_ten(a)
    _french(a, x=False)
    a.set(xlim=(2, 11.5), xlabel=r"$\Delta t$ (ns)", ylabel="densité", title=r"(a) temps d'attente, $\log_{10}$")
    a.set_ylim(0, 1.6 * max(ref["log_dt"].max(), qr["log_dt"].max()))
    a.legend(loc="upper right", fontsize=7)
    a.annotate(f"mode $\\approx$ {10 ** mode / 1e3:.0f} µs", (mode, ref["log_dt"].max()), xytext=(8, -2),
               textcoords="offset points", fontsize=7, color=INK2)
    for counts, color, marker, label in ((R["fast"], BLUE, "o", "rapides (bande du mode)"),
                                         (R["control"], ORANGE, "s", "lentes (au-delà)")):
        b.plot(x_imb, counts / counts.sum(), marker=marker, color=color, lw=1.1, ms=2.8, label=label)
    b.set(xlabel="classe de déséquilibre", ylabel="part des transactions", title="(b) déséquilibre avant transaction")
    b.legend(loc="upper center")
    _french(b)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig_horloge.pdf")
    plt.close(fig)

    # --- metaorder ----------------------------------------------------------
    meta = R["meta"]
    t = meta["t"]
    peak = int(np.searchsorted(t, meta["t_exec"]))
    u = t / meta["t_exec"]
    target = np.where(u <= 1, np.sqrt(u), np.sqrt(u) - np.sqrt(np.maximum(u - 1, 0)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.4))
    a.axvspan(0, meta["t_exec"] / 60, color=MUTED, alpha=0.2, lw=0)
    for key, color, label in (("none", ORANGE, "sans mémoire"), ("impact", BLUE, "avec mémoire")):
        mean, se = meta[key]["mean"], meta[key]["se"]
        curve, band = mean / mean[peak], 1.96 * se / mean[peak]
        a.fill_between(t / 60, curve - band, curve + band, color=color, alpha=0.18, lw=0)
        a.plot(t / 60, curve, color=color, label=label)
    a.plot(t / 60, target, "--", color=INK, lw=1, label="profil cible")
    a.set(xlabel="temps (minutes)", ylabel=r"$\mathbb{E}[P_t - P_0]\,/\,\mathbb{E}[P_T - P_0]$",
          title="(a) trajectoire moyenne du prix")
    a.set_ylim(-0.05, 1.75)
    a.legend(loc="upper right")
    _french(a)
    executing = (t > 0) & (t <= meta["t_exec"])
    for key, color, marker, label in (("none", ORANGE, "s", "sans mémoire"), ("impact", BLUE, "o", "avec mémoire")):
        v, i = meta[key]["volume"][executing], meta[key]["mean"][executing]
        keep = (v > 0) & (i > 0)
        slope, const = np.polyfit(np.log(v[keep]), np.log(i[keep]), 1)
        b.loglog(v[keep], i[keep], marker, color=color, ms=2.8, alpha=0.85,
                 label=f"{label} : pente {slope:.2f}".replace(".", ","))
        b.loglog(v[keep], np.exp(const) * v[keep] ** slope, "--", color=color, lw=0.9)
    b.set(xlabel="volume exécuté (unités)", ylabel="impact (ticks)", title="(b) impact pendant l'exécution")
    b.legend(loc="upper left")
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig_impact.pdf")
    plt.close(fig)

    # --- one trading day ----------------------------------------------------
    trace, _ = R["trace"]
    hours = 10 + trace.time / 3600
    fig, axes = plt.subplots(5, 1, figsize=(WIDTH, 5.6), sharex=True)
    axes[0].plot(hours, trace.alpha, color=BLUE, lw=0.9)
    for level in (0.6, -0.6):
        axes[0].axhline(level, color=INK2, lw=0.8, ls="--")
    axes[0].set(ylabel=r"$\alpha_t$", title=r"signal $\alpha_t$ et seuils $\pm\theta$")
    axes[1].step(hours, trace.inventory, where="post", color=BLUE, lw=0.9)
    axes[1].set(ylabel="unités", title=r"position, dans $[-\bar I, \bar I] = [-30, 30]$")
    axes[2].plot(hours, trace.mid - trace.mid.iloc[0], color=BLUE, lw=0.9)
    axes[2].set(ylabel="ticks", title="mi-prix, depuis l'ouverture")
    axes[3].plot(hours, trace.memory_bias, color=BLUE, lw=0.9, label=r"mémoire $m\phi_t$")
    axes[3].plot(hours, trace.signal_bias, color=ORANGE, lw=0.9, label=r"signal $-\lambda\alpha_t$")
    axes[3].set(ylabel="biais", title="les deux composantes du biais des transactions")
    axes[3].legend(loc="lower right", bbox_to_anchor=(1.0, 0.98), ncol=2, frameon=False, borderaxespad=0)
    axes[4].plot(hours, trace.pnl / 1000, color=BLUE, lw=0.9)
    axes[4].set(ylabel="milliers", title="P&L cumulé (ticks × unités), position valorisée au mi-prix",
                xlabel="heure")
    for ax in axes[3:]:
        ax.axhline(0, color=MUTED, lw=0.7)
    for ax in axes:
        _french(ax)
    fig.tight_layout(h_pad=0.6)
    fig.savefig(OUT / "fig_journee.pdf")
    plt.close(fig)

    # --- P&L against the position limit, four markets -----------------------
    abl = R["ablation"]
    style = {"no memory": dict(color=AQUA, ls="-", marker="o", label="sans mémoire"),
             "market memory": dict(color=ORANGE, ls="-", marker="s", label="mémoire du marché"),
             "own memory": dict(color=BLUE, ls="--", marker="o", mfc="white", label="mémoire complète, horloge exp."),
             "full": dict(color=BLUE, ls="-", marker="o", label="complet (mélange et courses)")}
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6))
    for name, st in style.items():
        s = abl[abl.market == name].sort_values("max_inventory")
        for ax, scale in ((axes[0], 1000.0), (axes[1], s.max_inventory.to_numpy())):
            y, half = s.pnl.to_numpy() / scale, 1.96 * s.se.to_numpy() / scale
            ax.fill_between(s.max_inventory, y - half, y + half, color=st["color"], alpha=0.12, lw=0)
            ax.plot(s.max_inventory, y, ms=3.5, lw=1.3, **st)
    for ax in axes:
        ax.axhline(0, color=MUTED, lw=0.7)
        ax.set_xlabel(r"position maximale $\bar I$ (unités)")
        _french(ax)
    axes[0].set(ylabel="P&L journalier (milliers)", title=r"(a) P&L en fonction de $\bar I$")
    axes[1].set(ylabel=r"P&L journalier / $\bar I$", title=r"(b) le même, par unité de $\bar I$")
    axes[0].legend(loc="upper left", fontsize=7)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(OUT / "fig_ablation.pdf")
    plt.close(fig)

    # --- the (theta, I) landscape --------------------------------------------
    cmap = LinearSegmentedColormap.from_list("pnl", PNL_COLORS)

    def heatmap(ax, land, title, outlined):
        grid = land.pivot(index="theta", columns="max_inventory", values="pnl").loc[THETAS, INVS].to_numpy() / 1000
        top = max(abs(grid.max()), 0.1)
        low = grid.min() if grid.min() < 0 else -top
        norm = TwoSlopeNorm(vmin=low, vcenter=0, vmax=top)
        image = ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto", origin="lower")
        for (row, col), v in np.ndenumerate(grid):
            r, g, bl, _ = cmap(norm(v))
            dark = 0.2126 * r + 0.7152 * g + 0.0722 * bl < 0.45
            ax.text(col, row, f"{v:.1f}".replace("-", "−").replace(".", ","), ha="center", va="center", fontsize=6,
                    color="white" if dark else INK)
        for (theta, inv), width in outlined:
            ax.add_patch(Rectangle((INVS.index(inv) - 0.5, THETAS.index(theta) - 0.5), 1, 1,
                                   fill=False, ec=INK, lw=width))
        ax.set_xticks(range(len(INVS)), INVS)
        ax.set_yticks(range(len(THETAS)), [_fr(v) for v in THETAS])
        ax.set(xlabel=r"position maximale $\bar I$", ylabel=r"seuil $\theta$", title=title)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        return image

    naive, full = R["land_naive"], R["land_full"]
    best = naive.loc[naive.pnl.idxmax()]
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.7))
    image = heatmap(axes[0], naive, "(a) sans mémoire", [((best.theta, best.max_inventory), 1.6)])
    fig.colorbar(image, ax=axes[0], fraction=0.05, pad=0.02).ax.tick_params(labelsize=6.5)
    outlined = [(c, 0.7) for c in FINALISTS if c != CHOSEN] + [(CHOSEN, 1.8)]
    image = heatmap(axes[1], full, "(b) marché complet", outlined)
    fig.colorbar(image, ax=axes[1], fraction=0.05, pad=0.02).ax.tick_params(labelsize=6.5)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(OUT / "fig_paysage.pdf")
    plt.close(fig)

    # --- sensitivity to m -------------------------------------------------------
    m_values, m_names, sens = R["sens"]
    fig, ax = plt.subplots(figsize=(4.9, 2.6))
    for m, name, color in zip(m_values, m_names, M_RAMP):
        s = sens[sens.market == name].sort_values("max_inventory")
        y, half = s.pnl.to_numpy() / 1000, 1.96 * s.se.to_numpy() / 1000
        ax.fill_between(s.max_inventory, y - half, y + half, color=color, alpha=0.10, lw=0)
        ax.plot(s.max_inventory, y, "o-", color=color, ms=3, lw=1.3, label=f"$m = {m:.3f}$".replace(".", "{,}"))
        k = int(np.argmax(y))
        ax.plot([s.max_inventory.iloc[k]], [y[k]], "o", ms=8, mfc="none", mec=color, mew=1.3)
    ax.axhline(0, color=MUTED, lw=0.7)
    ax.set(xlabel=r"position maximale $\bar I$ (unités)", ylabel="P&L journalier (milliers)")
    ax.legend(loc="lower left", fontsize=7)
    _french(ax)
    fig.tight_layout()
    fig.savefig(OUT / "fig_sensibilite_m.pdf")
    plt.close(fig)
    print("figures written to", OUT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true", help="draw from the cache, without simulating")
    parser.add_argument("--compute", action="store_true", help="simulate and cache, without drawing")
    args = parser.parse_args()
    if args.plot:
        with open(CACHE, "rb") as f:
            results = pickle.load(f)
    else:
        with timer("all simulations"):
            results = compute()
        with open(CACHE, "wb") as f:
            pickle.dump(results, f)
    if not args.compute:
        plot(results)

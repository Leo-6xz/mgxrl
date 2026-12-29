"""Figures of the revised manuscript, from results/feeder only.   python scripts/31_feeder_figures.py [names]"""
import os, sys, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "src"))
R = os.path.join(H, "..", "results", "feeder"); O = os.path.join(H, "..", "figures", "feeder"); os.makedirs(O, exist_ok=True)
C = dict(none="#8a8985", wmsr="#eb6834", proposed="#2a78d6", oracle="#1baf7a"); LB = dict(none="No defense", wmsr="W-MSR", proposed="Proposed", oracle="Oracle")
LS = dict(none="-", wmsr=(0, (5, 1.5)), proposed="-", oracle=(0, (1, 1)))
INK, MUT, GRD = "#1f1f1d", "#5f5e5a", "#e4e3de"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.edgecolor": MUT, "axes.linewidth": .6, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.width": .6, "ytick.major.width": .6, "axes.grid": True, "grid.color": GRD, "grid.linewidth": .6, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.3, "legend.frameon": False, "savefig.dpi": 600, "svg.fonttype": "none"})
W = 7.0


def save(f, name):
    f.savefig(f"{O}/{name}.png", bbox_inches="tight", pad_inches=.03); f.savefig(f"{O}/{name}.svg", bbox_inches="tight", pad_inches=.03); plt.close(f); print(name, flush=True)


def lab(ax, s): ax.text(0, 1.03, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=9)


def ev(ax, *ts):
    for t in ts: ax.axvline(t, color=MUT, lw=.7, ls=(0, (2, 2)), zorder=0)


_T = None
def tr():
    global _T
    if _T is None: _T = np.load(f"{R}/traces.npz")
    return _T


def system():
    from mgxrl.feeder import feeder33 as F
    f = plt.figure(figsize=(W, 4.55)); ax = f.add_axes([0, .47, 1, .53]); ax.set_xlim(.4, 19.6); ax.set_ylim(-3.05, 3.55); ax.axis("off")
    xy = {i: (i, 0) for i in range(1, 19)}
    for k, b in enumerate(range(19, 23)): xy[b] = (2 + k, 1.35)
    for k, b in enumerate(range(23, 26)): xy[b] = (3 + k, -1.35)
    for k, b in enumerate(range(26, 34)): xy[b] = (7 + k, 1.35)
    for a, b in F.FEEDER[:, :2].astype(int):
        (x0, y0), (x1, y1) = xy[a], xy[b]; ax.plot([x0, x0, x1] if y0 != y1 else [x0, x1], [y0, y1, y1] if y0 != y1 else [y0, y1], color=INK, lw=1.0, zorder=1)
    for b, (x, y) in xy.items():
        ax.plot([x, x], [y - .2, y + .2], color=INK, lw=2.2, solid_capstyle="butt", zorder=2); ax.text(x + .1, y - .2, str(b), ha="left", va="top", fontsize=7, color=MUT)
    for k, (b, s) in enumerate(zip(F.DG_BUS, F.DG_MVA)):
        x, y = xy[b]; up = 1 if (y > 0 or b == 14) else -1
        if b == 3: ax.plot([x, x - .55, x - .55], [-.12, -.45, -1.2], color=INK, lw=.9); x -= .55
        else: ax.plot([x, x], [y + up * .2, y + up * .75], color=INK, lw=.9, zorder=1)
        yy = (y + up * 1.05) if b != 3 else -1.5
        if b == 14: x, yy = x, 0
        if b == 14:
            ax.plot([14, 14], [-.2, -.75], color="white", lw=0); ax.plot([14, 14], [.2, .2], lw=0); yy = -1.05; ax.lines[-3].set_data([14, 14], [-.2, -.75])
        ax.plot(x, yy, "o", ms=16, mfc="white", mec=C["proposed"], mew=1.3, zorder=4); ax.text(x, yy - .02, str(k + 1), ha="center", va="center", fontsize=8.5, zorder=5)
        if b == 3: ax.text(x, yy - .42, f"DG {k+1}, {s:.1f} MVA", ha="center", va="top", fontsize=7.5)
        else: ax.text(x + .48, yy, f"DG {k+1}, {s:.1f} MVA", ha="left", va="center", fontsize=7.5)
    ax.text(.4, 3.5, "(a) IEEE 33-bus feeder, 12.66 kV, 3.72 MW and 2.30 Mvar of load", fontsize=9, va="top")
    ax = f.add_axes([0, .055, .3, .36]); ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.45, 1.6); ax.set_aspect("equal"); ax.axis("off"); q = np.pi / 2 - np.arange(6) * np.pi / 3; X = np.c_[np.cos(q), np.sin(q)] * 1.15
    for i in range(6):
        j = (i + 1) % 6; ax.plot(*X[[i, j]].T, color=INK, lw=1.2, zorder=1)
        if i < 3: ax.plot(*X[[i, i + 3]].T, color=C["wmsr"], lw=1.0, ls=(0, (4, 2)), zorder=1)
        ax.plot(*X[i], "o", ms=16, mfc="white", mec=C["proposed"], mew=1.3, zorder=3); ax.text(X[i, 0], X[i, 1] - .02, str(i + 1), ha="center", va="center", fontsize=8.5, zorder=4)
    f.text(.02, .43, "(b) Communication graph", fontsize=9, va="top"); f.text(.02, .0, "Solid: ring (base case). Dashed: three\nextra links of the 3-connected graph.", fontsize=7.5, va="bottom")
    ax = f.add_axes([.31, 0, .69, .43]); ax.set_xlim(0, 69.5); ax.set_ylim(0, 43); ax.axis("off"); ax.text(0, 43, "(c) Controller of one unit $i$", fontsize=9, va="top")
    def box(x, y, w, h, t, new=False, fs=7.6):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.8", fc="#e6f0fb" if new else "white", ec=C["proposed"] if new else INK, lw=1.3 if new else .8, zorder=2)); ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, zorder=3, linespacing=1.15)
    def arr(*p, t=None, at=None, ha="center"):
        for a, b in zip(p[:-2], p[1:-1]): ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=.8, zorder=1)
        ax.annotate("", p[-1], p[-2], arrowprops=dict(arrowstyle="-|>", lw=.8, color=INK, mutation_scale=7, shrinkA=0, shrinkB=0), zorder=1)
        if t: ax.text(*at, t, fontsize=7.6, ha=ha, va="bottom")
    box(9, 25, 16, 10, "Influence limiter\n$\\psi_\\tau(x_j^{rx}-x_i)$", True); box(32, 25, 17, 10, "Secondary control\n(consensus), 10 ms"); box(56, 25, 13, 10, "Droop\ncontrol")
    box(56, 7, 13, 9, "Voltage and\ncurrent loops"); box(34, 7, 15, 9, "Inverter,\n$LC$ filter"); box(11, 7, 16, 9, "Transformer,\nfeeder bus")
    arr((0, 30), (9, 30), t="$\\xi_j^{rx},\\zeta_j^{rx}$", at=(4.3, 30.7)); arr((25, 30), (32, 30), t="limited", at=(28.4, 30.7)); arr((49, 30), (56, 30), t="$\\xi_i,\\zeta_i$", at=(54, 26)); arr((62.5, 25), (62.5, 16), t="$\\omega_i,V_i$", at=(63.2, 19), ha="left")
    arr((56, 11.5), (49, 11.5)); arr((34, 11.5), (27, 11.5)); arr((51, 30), (51, 38.5), (17, 38.5), (17, 35)); ax.text(35, 39.2, "own $\\xi_i,\\zeta_i$ (and transmitted to neighbors)", fontsize=7.2, ha="center")
    arr((30.5, 11.5), (30.5, 20), (40.5, 20), (40.5, 25)); ax.text(41.2, 20.4, "measured $\\omega_i,V_i$", fontsize=7.2, ha="left")
    save(f, "Fig01_system")


def triple(case, arms, name, evs, zoom=None):
    z = tr(); f, ax = plt.subplots(4, len(arms), figsize=(W, 6.3), sharex=True, sharey="row"); t = z[f"{case}|none|t"]
    from matplotlib import cm
    cols = ["#184f95", "#6da7ec", "#1baf7a", "#e34948", "#eda100", "#4a3aa7"]
    for j, a in enumerate(arms):
        for i, (k, yl) in enumerate((("f", "Frequency (Hz)"), ("P", "Active power (pu)"), ("I", "Loading (pu)"), ("Vbus", "Bus voltage (pu)"))):
            x = ax[i, j]; d = z[f"{case}|{a}|{k}"]
            if k == "Vbus":
                x.fill_between(t, d.min(1), d.max(1), color=C["proposed"], alpha=.25, lw=0); x.plot(t, d.mean(1), color="#184f95", lw=1); x.axhline(.95, color=MUT, lw=.7, ls="--")
            else:
                for u in range(6): x.plot(t, d[:, u], color=cols[u], lw=1.0, label=f"DG {u+1}")
                if k == "I": x.axhline(1, color=MUT, lw=.7, ls="--")
            ev(x, *evs)
            if j == 0: x.set_ylabel(yl)
            if i == 3: x.set_xlabel("Time (s)")
            if i == 0: x.set_title(LB[a], pad=6)
    ax[0, 0].set_xlim(0, 60); f.align_ylabels(); h, l = ax[0, 0].get_legend_handles_labels()
    f.tight_layout(h_pad=.6, w_pad=.8); f.legend(h, l, ncol=6, loc="upper center", bbox_to_anchor=(.52, 1.025), handlelength=1.4, columnspacing=1.4); save(f, name)


def freq(): triple("fbias", ("none", "wmsr", "proposed"), "Fig03_frequency_bias", (10, 25, 42))


def free():
    z = tr(); f, ax = plt.subplots(1, 3, figsize=(W, 2.25)); t = z["free|none|t"]
    for a in ("none", "wmsr", "proposed"):
        for i, d in enumerate((z[f"free|{a}|P"].max(1) - z[f"free|{a}|P"].min(1), z[f"free|{a}|I"].max(1), z[f"free|{a}|loss"])):
            ax[i].plot(t, d, color=C[a], label=LB[a], ls=LS[a] if a != "proposed" else (0, (3, 2)), lw=1.5 if a != "proposed" else 1.6)
    for x, y, s in zip(ax, ("Active-power spread (pu)", "Highest unit loading (pu)", "Feeder losses (kW)"), "abc"): x.set_ylabel(y); x.set_xlabel("Time (s)"); x.set_xlim(0, 60); x.set_ylim(0); lab(x, f"({s})"); ev(x, 25, 42)
    ax[1].axhline(1, color=MUT, lw=.7, ls="--"); f.tight_layout(w_pad=1.2)
    h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(.52, 1.06)); save(f, "Fig02_attack_free")


def volt():
    z = tr(); f, ax = plt.subplots(2, 2, figsize=(W, 4.3)); t = z["vlow|none|t"]; bus = np.arange(1, 34)
    for r, case in enumerate(("vlow", "vhigh")):
        k = np.searchsorted(t, 40)
        for a in ("none", "wmsr", "proposed"):
            d = z[f"{case}|{a}|Vbus"]; ax[r, 0].plot(t, d.min(1) if r == 0 else d.max(1), color=C[a], ls=LS[a], label=LB[a]); ax[r, 1].plot(bus, d[k], color=C[a], ls=LS[a], marker="o", ms=2.8, lw=1)
        d = z["free|none|Vbus"][k]; ax[r, 1].plot(bus, d, color=INK, lw=.8, ls=(0, (1, 1.5)), label="Attack-free")
        ax[r, 0].set_ylabel(("Lowest" if r == 0 else "Highest") + " bus voltage (pu)"); ax[r, 1].set_ylabel("Bus voltage at 40 s (pu)"); ev(ax[r, 0], 10, 25, 42); ax[r, 0].set_xlim(0, 60); ax[r, 1].set_xlim(.4, 33.6)
        for x in ax[r]: x.axhline(.95, color=MUT, lw=.7, ls="--")
    ax[1, 0].set_xlabel("Time (s)"); ax[1, 1].set_xlabel("Bus number")
    for x, s in zip(ax.ravel(), "abcd"): lab(x, f"({s})")
    f.tight_layout(w_pad=1.4); h, l = ax[0, 0].get_legend_handles_labels(); h2, l2 = ax[0, 1].get_legend_handles_labels()
    f.legend(h + h2[-1:], l + l2[-1:], ncol=4, loc="upper center", bbox_to_anchor=(.52, 1.035)); save(f, "Fig04_voltage_bias")


def dyn():
    z = tr(); f, ax = plt.subplots(3, 3, figsize=(W, 5.0), sharex=True); t = z["ramp|none|t"]
    for j, (case, nm) in enumerate((("ramp", "Ramp, 0.15 rad/s$^2$"), ("sin", "Sinusoid, 0.25 Hz"), ("cleared", "Bias cleared at 35 s"))):
        for a in ("none", "wmsr", "proposed"):
            f_ = z[f"{case}|{a}|f"]; P = z[f"{case}|{a}|P"]; V = z[f"{case}|{a}|Vbus"]
            ax[0, j].plot(t, 1e3 * (f_.mean(1) - 50), color=C[a], ls=LS[a], label=LB[a]); ax[1, j].plot(t, P.max(1) - P.min(1), color=C[a], ls=LS[a]); ax[2, j].plot(t, V.min(1), color=C[a], ls=LS[a])
        ax[0, j].set_title(nm, pad=5); ax[2, j].set_xlabel("Time (s)"); ax[2, j].axhline(.95, color=MUT, lw=.7, ls="--")
        for x in ax[:, j]: ev(x, *((10, 25, 42) + ((35,) if j == 2 else ()))); x.set_xlim(0, 60)
    for i, y in enumerate(("Frequency\ndeviation (mHz)", "Active-power\nspread (pu)", "Lowest bus\nvoltage (pu)")): ax[i, 0].set_ylabel(y)
    f.align_ylabels(); f.tight_layout(w_pad=.8, h_pad=.6); h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(.52, 1.03)); save(f, "Fig05_time_varying")


def crit():
    c = pd.read_csv(f"{R}/critical.csv"); c["af"] = c.f_end_mHz.abs(); f, ax = plt.subplots(1, 3, figsize=(W, 2.45))
    for a in ("none", "proposed"):
        for x, ch, y in ((ax[0], "xi", "af"), (ax[1], "xi", "load_max"), (ax[2], "ze", "Vmin")):
            q = c[(c.ch == ch) & (c.arm == a)]; q = q[q.b < 0] if ch == "ze" else q; g = q.groupby("b")[y]; b = np.abs(g.mean().index.values)
            x.fill_between(b, g.min(), g.max(), color=C[a], alpha=.25, lw=0); x.plot(b, g.mean(), color=C[a], marker="o", ms=3, label=LB[a])
    ax[0].axhline(200, color=MUT, lw=.7, ls="--"); ax[1].axhline(1, color=MUT, lw=.7, ls="--"); ax[2].axhline(.95, color=MUT, lw=.7, ls="--")
    for x, l, y, t in zip(ax, ("Frequency-channel bias (rad/s)",) * 2 + ("Voltage-channel bias, downward (pu)",), ("Steady frequency offset (mHz)", "Highest unit loading (pu)", "Lowest bus voltage (pu)"), "abc"): x.set_xlabel(l); x.set_ylabel(y); lab(x, f"({t})")
    ax[0].text(5, 212, "\u00b1200 mHz", ha="right", va="bottom", fontsize=7.5, color=MUT); ax[1].text(0, 1.015, "rating", ha="left", va="bottom", fontsize=7.5, color=MUT); ax[2].text(.1, .951, "0.95 pu", ha="right", va="bottom", fontsize=7.5, color=MUT)
    f.tight_layout(w_pad=1.1); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=2, loc="upper center", bbox_to_anchor=(.52, 1.06)); save(f, "Fig06_critical")


def stats():
    d = pd.read_csv(f"{R}/stats.csv"); cl = list(dict.fromkeys(d.attack)); f, ax = plt.subplots(2, 2, figsize=(W, 5.2), sharey=True); rg = np.random.default_rng(0)
    for x, (k, l, lim) in zip(ax.ravel(), (("f_dev_mHz", "Peak frequency deviation (mHz)", None), ("V_out_s", "Time with any bus outside \u00b15% (s)", None), ("load_max", "Highest unit loading (pu)", 1), ("spread_end", "Active-power spread at the end (pu)", None))):
        for i, c in enumerate(cl):
            for j, a in enumerate(("none", "wmsr", "proposed")):
                v = d[(d.attack == c) & (d.arm == a)][k].values; y = i + (j - 1) * .27
                x.plot(v, y + rg.uniform(-.07, .07, len(v)), "o", ms=2.4, color=C[a], alpha=.45, mew=0); x.plot([v.mean()], [y], "D", ms=4.6, color=C[a], mec="white", mew=.6, label=LB[a] if i == 0 else None, zorder=5)
        if k in ("f_dev_mHz", "spread_end"): x.set_xscale("log")
        if lim: x.axvline(lim, color=MUT, lw=.7, ls="--")
        x.set_xlabel(l); x.grid(axis="y", visible=False); x.set_yticks(range(len(cl)), cl); x.tick_params(axis="y", length=0)
        for i in range(1, len(cl)): x.axhline(i - .5, color=GRD, lw=.6)
    ax[0, 0].set_ylim(len(cl) - .5, -.5)
    for x, t in zip(ax.ravel(), "abcd"): lab(x, f"({t})")
    f.tight_layout(w_pad=1.0, h_pad=1.0); h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(.55, 1.03)); save(f, "Fig07_statistics")


def clock():
    d = pd.read_csv(f"{R}/clock.csv"); f, ax = plt.subplots(1, 2, figsize=(W, 2.5)); q = np.array(sorted(d.ppm.unique()), float); rg = np.random.default_rng(0)
    for a in ("none", "wmsr", "proposed"):
        g = d[d.arm == a].assign(g=lambda v: v.slope * 60).groupby("ppm")
        for x, y in ((ax[0], "g"), (ax[1], "spread_end")):
            if a == "wmsr":
                v = d[d.arm == a].assign(g=lambda v: v.slope * 60); x.plot(v.ppm + rg.uniform(-.5, .5, len(v)), v[y], "o", ms=2.4, color=C[a], alpha=.4, mew=0)
            x.plot(q, g[y].mean(), color=C[a], ls=LS[a] if a != "proposed" else (0, (3, 2)), marker="D", ms=4.2, mec="white", mew=.5, label=LB[a], lw=1.3)
    ax[0].plot(q, 2 * 5 * 2 * np.pi * 50e-6 * q / (.005 * 2 * np.pi * 50) * 60, color=INK, lw=.9, ls=(0, (1, 1.5)), label="Largest possible rate")
    for k, (y, t) in enumerate((("Growth of active-power\nspread (pu/min)", "a"), ("Active-power spread\nafter 60 s (pu)", "b"))): ax[k].set_ylabel(y); ax[k].set_xlabel("Clock tolerance (\u00b1ppm)"); lab(ax[k], f"({t})"); ax[k].set_xlim(-1, 52)
    f.tight_layout(w_pad=1.4); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(.53, 1.06)); save(f, "Fig08_clock")


def graph():
    d = pd.read_csv(f"{R}/graphs.csv"); t = pd.read_csv(f"{R}/trips.csv"); rg = np.random.default_rng(0)
    rows = [("Attack-free", d[d.attack == "Attack-free"]), ("One source", d[d.attack == "One source"]), ("Two opposite sources", d[d.attack == "Two opposite sources"]), ("Unit trip, no attack", t[t.attack == "Unit trip"]), ("Attack, then unit trip", t[t.attack == "Attack and unit trip"])]
    f, ax = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True, sharex=True)
    for x, g, nm, s in zip(ax, ("ring", "K33"), ("Ring", "Three extra links (3-connected)"), "ab"):
        for i, (n, q) in enumerate(rows):
            for j, a in enumerate(("none", "wmsr", "proposed", "oracle")):
                v = q[(q.graph == g) & (q.arm == a)].spread_end.values; y = i + (j - 1.5) * .21
                x.plot(v, y + rg.uniform(-.05, .05, len(v)), "o", ms=2.2, color=C[a], alpha=.4, mew=0); x.plot([v.mean()], [y], "D", ms=4.4, color=C[a], mec="white", mew=.6, label=LB[a] if i == 0 else None, zorder=5)
        for i in range(1, 5): x.axhline(i - .5, color=GRD, lw=.6)
        x.set_xscale("log"); x.set_ylim(4.5, -.5); x.set_yticks(range(5), [r[0] for r in rows]); x.tick_params(axis="y", length=0); x.grid(axis="y", visible=False); x.set_xlabel("Active-power spread at the end (pu)"); lab(x, f"({s}) {nm}")
    f.tight_layout(w_pad=1.0); h, l = ax[0].get_legend_handles_labels(); f.legend(h, l, ncol=4, loc="upper center", bbox_to_anchor=(.55, 1.06)); save(f, "Fig09_graphs")


def lv():
    z = np.load(f"{R}/lv_traces.npz"); f, ax = plt.subplots(3, 3, figsize=(W, 5.0), sharex=True)
    for j, (c, nm) in enumerate((("free", "Attack-free"), ("fbias", "Frequency bias"), ("vbias", "Voltage bias"))):
        for a in ("none", "wmsr", "proposed"):
            t = z[f"{c}|{a}|t"]; ls = LS[a]
            ax[0, j].plot(t, z[f"{c}|{a}|f"].mean(1), color=C[a], ls=ls, label=LB[a]); P = z[f"{c}|{a}|P"] * 10; ax[1, j].plot(t, P.max(1) - P.min(1), color=C[a], ls=ls); V = z[f"{c}|{a}|Vbus"]; ax[2, j].plot(t, V.min(1), color=C[a], ls=ls)
        ax[0, j].set_title(nm, pad=5); ax[2, j].set_xlabel("Time (s)"); ax[2, j].axhline(.95, color=MUT, lw=.7, ls="--")
        for x in ax[:, j]: ev(x, 25, *(() if j == 0 else (10,))); x.set_xlim(0, 60)
    for r in range(3):
        lo = min(x.get_ylim()[0] for x in ax[r]); hi = max(x.get_ylim()[1] for x in ax[r]); [x.set_ylim(lo, hi) for x in ax[r]]
    for i, y in enumerate(("Frequency (Hz)", "Active-power\nspread (kW)", "Lowest bus\nvoltage (pu)")): ax[i, 0].set_ylabel(y)
    f.align_ylabels(); f.tight_layout(w_pad=.8, h_pad=.6); h, l = ax[0, 0].get_legend_handles_labels(); f.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(.52, 1.03)); save(f, "Fig10_lv380")


if __name__ == "__main__":
    for n in (sys.argv[1:] or "system freq volt free dyn crit stats clock graph lv".split()): globals()[n]()

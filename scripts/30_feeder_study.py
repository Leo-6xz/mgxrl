"""Operational study on the islanded IEEE 33-bus feeder and the 380 V microgrid.
Every table and data figure of the revised manuscript comes from this script.

    python scripts/30_feeder_study.py --part all          (about two hours on two cores)
Parts: calib traces stats critical clock graphs trips comms margin aware near frozen ablation modes lv
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mgxrl.feeder import feeder33 as F
from mgxrl.feeder.defense import Attack, Defense, ring, circulant, admissible
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "feeder"); os.makedirs(OUT, exist_ok=True)
MU = 3.0      # margin on the calibrated threshold; meets Proposition 2 for +/- 20 ppm (script 32)
GR = {"ring": ring(6), "ring+1": None, "K33": circulant(6, (1, 3))}
GR["ring+1"] = ring(6).copy(); GR["ring+1"][0, 3] = GR["ring+1"][3, 0] = 1
ARMS = ("none", "wmsr", "proposed", "oracle"); KIND = {"none": "none", "wmsr": "wmsr", "proposed": "clip", "oracle": "oracle", "reject": "local", "source": "screen"}
CL = ("Attack-free", "Frequency bias", "Voltage bias", "Combined bias", "Ramp", "Sinusoid", "Coordinated", "Frozen value")


def tau_of(g="ring"):
    return json.load(open(f"{OUT}/thresholds.json"))[g]


def defense(arm, atk, g="ring", margin=MU, **kw):
    t = tau_of(g); tau = np.array(t["pair"] if arm != "source" else t["source"]) * margin
    return Defense(KIND[arm], tau=tuple(tau), attack=atk, **kw)


def metrics(r, t0, atk=None):
    t = r["t"]; m = t >= t0 - 1e-9; e = t >= t[-1] - 3; f = r["f"][m]; P = r["P"]; I = r["I"]
    sp = np.nanmax(P, 1) - np.nanmin(P, 1); qs = np.nanmax(r["Q"], 1) - np.nanmin(r["Q"], 1)
    fm = np.nanmean(r["f"], 1); k = 10; rocof = np.abs(fm[k:] - fm[:-k]) / (k * .01)
    Vb = r["Vbus"][m]; src = list(atk.src) if atk is not None else []
    w = np.delete(r["w"], src, axis=2) if len(src) < r["w"].shape[2] else r["w"]
    return dict(f_dev_mHz=1e3 * np.nanmax(np.abs(f - 50)), f_end_mHz=1e3 * (np.nanmean(r["f"][e]) - 50), rocof=rocof[m[k:]].max(),
                Vmin=Vb.min(), Vmax=Vb.max(), V_out_s=.01 * ((Vb < .95) | (Vb > 1.05)).any(1).sum(), nbus_out=int(((Vb < .95) | (Vb > 1.05)).any(0).sum()),
                load_max=I[m].max(), over_s=.01 * (I[m] > 1).any(1).sum(), spread_max=sp[m].max(), spread_end=sp[e].mean(), Pmax=np.nanmax(P[m]), Pmin=np.nanmin(P[m]),
                qspread_end=qs[e].mean(), loss_kW=float(np.mean(r["loss"][e])) if "loss" in r else np.nan, false_src=int((w[m] < 1).any((1, 2)).any()) , T=t[-1])


def make_attack(cl, rng, t0=None):
    t0 = float(rng.uniform(5, 20)) if t0 is None else t0; s = rng.uniform(.5, 1.5); q = rng.choice([-1, 1]); j = int(rng.integers(6))
    if cl == "Attack-free": return Attack("none", (), t0)
    if cl == "Frequency bias": return Attack("bias", (j,), t0, 1.0 * s * q, 0)
    if cl == "Voltage bias": return Attack("bias", (j,), t0, 0, .06 * s * q)
    if cl == "Combined bias": return Attack("bias", (j,), t0, 1.0 * s * q, .06 * s * rng.choice([-1, 1]))
    if cl == "Ramp": return Attack("ramp", (j,), t0, .1 * s * q, 0)
    if cl == "Sinusoid": return Attack("sin", (j,), t0, 1.0 * s, .06 * s, freq=float(rng.uniform(.1, 1)))
    if cl == "Coordinated": return Attack("bias", (j, (j + 1) % 6), t0, .6 * s * q, .04 * s * rng.choice([-1, 1]))
    if cl == "Frozen value": return Attack("freeze", (j,), t0)


def day(seed, T=60.):
    return F.random_day(seed, T)


def job(a):
    tag, cl, arm, seed, g, kw = a; rng = np.random.default_rng(1000 + seed); atk = kw.pop("atk", None) or make_attack(cl, rng)
    d = day(seed); ev = list(d["events"]) + kw.pop("extra", []); mg = kw.pop("margin", MU); dk = kw.pop("dk", {})
    r = F.simulate(atk, defense(arm, atk, g, mg, **dk), T=60., scale=d["scale"], events=ev, seed=seed, A=GR[g], **kw)
    return dict(tag=tag, attack=cl, arm=arm, seed=seed, graph=g, t0=atk.t0, b_xi=atk.b_xi, b_ze=atk.b_ze, src=str(atk.src), **metrics(r, atk.t0, atk))


def run(jobs, name):
    """Runs already archived in the CSV are kept; delete the file to repeat them."""
    t = time.time(); f = f"{OUT}/{name}.csv"; k = ["tag", "attack", "arm", "seed", "graph"]; old = pd.read_csv(f, dtype={"tag": str}) if os.path.exists(f) else None
    have = set(map(tuple, old[k].values.tolist())) if old is not None else set(); n = len(jobs); jobs = [j for j in jobs if tuple(j[:5]) not in have]
    with Pool(2) as p: df = pd.DataFrame(p.map(job, jobs, chunksize=4))
    df = pd.concat([x for x in (old, df) if x is not None and len(x)], ignore_index=True)
    df.to_csv(f"{OUT}/{name}.csv", index=False); print(name, len(df), "runs", round(time.time() - t), "s", flush=True); return df


def calib():
    d = {}
    for g, A in GR.items():
        s, l = F.calibrate(range(500, 520), margin=1.0, A=A); d[g] = dict(source=list(s), pair=list(l))
    json.dump(d, open(f"{OUT}/thresholds.json", "w"), indent=1); print(d, flush=True)


TR = dict(T=60., seed=1, events=[(25., "load", np.ones(33) * 1.15), (42., "load", np.ones(33) * .95)])


def traces():
    cases = dict(free=Attack("none", (), 10.), fbias=Attack("bias", (3,), 10., 1.2), vlow=Attack("bias", (3,), 10., 0, -.08), vhigh=Attack("bias", (3,), 10., 0, .10),
                 ramp=Attack("ramp", (3,), 10., .15), sin=Attack("sin", (3,), 10., 1.0, .06, freq=.25), frozen=Attack("freeze", (3,), 10.), cleared=Attack("bias", (3,), 10., 1.2, -.08, t1=35.))
    o = {}; rows = []
    for c, atk in cases.items():
        for arm in ARMS + ("reject",):
            r = F.simulate(atk, defense(arm, atk), **TR); rows.append(dict(case=c, arm=arm, **metrics(r, 10., atk)))
            for k in ("t", "f", "P", "I", "Vbus", "loss") if arm in ("none", "wmsr", "proposed") else (): o[f"{c}|{arm}|{k}"] = r[k][::2].astype(np.float32)
    np.savez_compressed(f"{OUT}/traces.npz", **o); pd.DataFrame(rows).to_csv(f"{OUT}/traces_metrics.csv", index=False); print("traces", flush=True)


def stats(): run([("stats", c, a, s, "ring", {}) for c in CL for a in ARMS for s in range(20)], "stats")


def critical():
    """Undefended and defended response to a constant bias of growing size, worst source, high load."""
    J = []
    for ch, grid in (("xi", (.05, .1, .2, .4, .6, .8, 1., 1.5, 2., 2.5, 3., 4., 5.)), ("ze", (-.1, -.08, -.06, -.04, -.02, -.01, .01, .02, .04, .06, .08, .1, .12))):
        for b in grid:
            for j in range(6):
                for arm in ("none", "proposed"): J.append((ch, b, j, arm))
    with Pool(2) as p: df = pd.DataFrame(p.map(_crit, J, chunksize=4))
    df.to_csv(f"{OUT}/critical.csv", index=False); print("critical", flush=True)


def _crit(a):
    ch, b, j, arm = a; atk = Attack("bias", (j,), 2., b if ch == "xi" else 0, b if ch == "ze" else 0)
    r = F.simulate(atk, defense(arm, atk), T=25., seed=1); return dict(ch=ch, b=b, src=j, arm=arm, **metrics(r, 2., atk))


def clock():
    with Pool(2) as p: df = pd.DataFrame(p.map(_clk, [(q, a, s) for q in (0, 1, 2, 5, 10, 20, 50) for a in ("none", "wmsr", "proposed") for s in range(20)], chunksize=4))
    df.to_csv(f"{OUT}/clock.csv", index=False); print("clock", flush=True)


def _clk(a):
    q, arm, s = a; d = day(s); r = F.simulate(None, defense(arm, None), T=60., seed=s, par=F.Par(ppm=q), **d)
    sp = r["P"].max(1) - r["P"].min(1); return dict(ppm=q, arm=arm, seed=s, slope=(sp[-300:].mean() - sp[:300].mean()) / 57., **metrics(r, 0.))


def graphs():
    J = []
    for g in GR:
        for arm in ARMS:
            for s in range(20):
                rng = np.random.default_rng(3000 + s); t0 = float(rng.uniform(5, 20)); q = float(rng.choice([-1, 1])); m = float(rng.uniform(.5, 1.5)); j = int(rng.integers(6))
                J.append(("free", "Attack-free", arm, s, g, dict(atk=Attack("none", (), t0)))); J.append(("one", "One source", arm, s, g, dict(atk=Attack("bias", (j,), t0, m * q, .06 * m))))
                J.append(("opp", "Two opposite sources", arm, s, g, dict(atk=Attack("bias", (j, (j + 3) % 6), t0, .6 * m * q, .04 * m))))
    run(J, "graphs")


def trips():
    J = []
    for g in ("ring", "K33"):
        for s in range(20):
            rng = np.random.default_rng(4000 + s); j = int(rng.integers(6)); k = int((j + rng.integers(1, 6)) % 6); q = float(rng.choice([-1, 1])); m = float(rng.uniform(.5, 1.5))
            for arm in ARMS:
                J.append(("trip only", "Unit trip", arm, s, g, dict(atk=Attack("none", (), 30.), extra=[(30., "trip", k)])))
                J.append(("attack+trip", "Attack and unit trip", arm, s, g, dict(atk=Attack("bias", (j,), 20., m * q, .06 * m), extra=[(30., "trip", k)])))
    run(J, "trips")


def comms():
    J = []
    for nm, dl, ls in (("ideal", 0, 0.), ("10 ms", 1, 0.), ("50 ms", 5, 0.), ("100 ms", 10, 0.), ("20% loss", 0, .2), ("50% loss", 0, .5), ("50 ms, 20% loss", 5, .2)):
        for cl in ("Attack-free", "Combined bias", "Sinusoid"):
            for arm in ("none", "proposed", "reject"):
                for s in range(20): J.append((nm, cl, arm, s, "ring", dict(delay=dl, loss=ls)))
    run(J, "comms")


def margin():
    run([(str(mu), c, "proposed", s, "ring", dict(margin=mu)) for mu in (1., 1.5, 2., 3., 5., 10.) for c in ("Attack-free", "Combined bias", "Coordinated") for s in range(20)], "margin")


def aware():
    tau = np.array(tau_of()["pair"]) * MU
    run([(str(al), "Threshold-aware", arm, s, "ring", dict(atk=Attack("aware", (s % 6,), 10., alpha=al * (1 if s % 2 else -1), tau=tuple(tau)))) for al in (.5, 1., 10.) for arm in ("none", "proposed") for s in range(20)], "aware")


def near():
    """Constant biases close to the threshold (multiples of tau on both channels)."""
    tau = np.array(tau_of()["pair"]) * MU
    run([(str(b), "Near-threshold bias", arm, s, "ring", dict(atk=Attack("bias", (s % 6,), 10., b * tau[0] * (1 if s % 2 else -1), b * tau[1] * (1 if (s // 2) % 2 else -1))))
         for b in (.5, .8, 1., 1.2, 1.5, 2., 3., 4., 6.) for arm in ("none", "proposed") for s in range(20)], "near")


def frozen():
    """Frozen value on the three graphs, with bounded influence and with hard rejection."""
    run([("frozen", "Frozen value", arm, s, g, {}) for g in GR for arm in ("none", "proposed", "reject", "oracle") for s in range(20)], "frozen")


def ablation():
    J = []
    for nm, dk in (("mu 3", {}), ("mu 1.5", {}), ("mu 3, 40 ms late", dict(lag=4))):
        for arm in ("proposed", "reject"):
            for cl in ("Attack-free", "Combined bias", "Coordinated", "Frozen value"):
                for s in range(20): J.append((nm, cl, arm, s, "ring", dict(dk=dict(dk), margin=1.5 if nm == "mu 1.5" else MU)))
    run(J, "ablation")


def modes():
    """Small-signal modes of the full inverter/network model for every admissible isolation."""
    import itertools
    from scipy.optimize import root
    par = F.Par(); g = F.DG_BUS - 1; c = par.vec(); rows = []
    v0 = np.zeros(90); Y = v0[:78].reshape(6, 13); Y[:, 9] = 1; Y[:, 1] = .6; Y[:, 2] = .35; Y[:, 11] = .6; Y[:, 12] = -.35; Y[:, 7] = .6; Y[:, 8] = -.3
    for lv in (.6, 1., 1.4):
        Z = F.bus_impedance(np.ones(33) * lv)[np.ix_(g, g)]
        for gn, A in GR.items():
            for S in [()] + list(itertools.combinations(range(6), 1)) + list(itertools.combinations(range(6), 2)):
                iso = np.zeros(6, bool); iso[list(S)] = True
                if S and not admissible(A, iso): continue
                W = A * (~iso)[None, :]; L = np.diag(W.sum(1)) - W; h = 1e-6
                def f(v):
                    y = v[:78].reshape(6, 13); xi, ze = v[78:84], v[84:]
                    dy = (F.advance_np(y, xi, ze, c, F.DG_MVA, np.ones(6), Z, 1, h) - y) / h
                    w = F.WN - par.m * (y[:, 1] - par.Pset) + xi
                    return np.r_[dy.ravel(), -par.kp * (w - F.WN) - par.cf * L @ xi, -par.kq * (np.hypot(y[:, 9], y[:, 10]) - 1) - par.cv * L @ ze]
                s = root(f, v0, method="lm", options=dict(maxiter=4000)); v = s.x
                J = np.array([(f(v + 1e-6 * e) - f(v - 1e-6 * e)) / 2e-6 for e in np.eye(90)]).T; ev = np.linalg.eigvals(J)
                ev = ev[np.argsort(np.abs(ev))]; zero = np.abs(ev[0]); ev = ev[1:]; osc = ev[np.abs(ev.imag) > 1]
                rows.append(dict(load=lv, graph=gn, isolated=str(S), n_iso=len(S), residual=np.abs(f(v)).max(), zero_mode=zero, slowest=ev.real.max(), min_damping=(-osc.real / np.abs(osc)).min()))
    pd.DataFrame(rows).to_csv(f"{OUT}/modes.csv", index=False); print("modes", len(rows), flush=True)


def _lv(a):
    from mgxrl.feeder import lv380 as LV
    kind, arm, T, tr = a; g = np.array([0, 0, 0, 1, 0, 0, 0, 1.]) / 60.
    A = ring(8); at = dict(free=Attack("none", (), 10.), fbias=Attack("bias", (1,), 10., 1.0), vbias=Attack("bias", (1,), 10., 0, -.06 * LV.VN), sin=Attack("sin", (1,), 10., 1.0, .05 * LV.VN, freq=.25), adj=Attack("bias", (1, 2), 10., .6, -.04 * LV.VN))[kind]
    t = json.load(open(f"{OUT}/thresholds_lv.json")); d = Defense(KIND[arm], tau=tuple(1.5 * np.array(t["pair"])), attack=at)
    r = LV.simulate(at, d, T=T, seed=1, events=[(25., "load", g)]); m = metrics(r, 10., at); m["load_max"] = float(np.max(np.hypot(r["P"], r["Q"])[r["t"] >= 10])); m["over_s"] = np.nan
    return dict(case=kind, arm=arm, **m), ({k: r[k][::2].astype(np.float32) for k in ("t", "f", "V", "P", "Q", "Vbus", "w")} if tr else None)


def _lvcal(s):
    from mgxrl.feeder import lv380 as LV
    r = np.random.default_rng(600 + s); ev = [(float(t), "load", r.uniform(0, 1 / 60., 8) * (r.random(8) < .5)) for t in np.sort(r.uniform(1, 11, 3))]
    q = LV.simulate(T=12., seed=500 + s, events=ev); return [float((np.abs(q[k][:, :, None] - q[k][:, None, :]) * ring(8)).max()) for k in ("xi", "ze")]


def lv():
    with Pool(2) as p:
        c = np.max(p.map(_lvcal, range(10), chunksize=1), 0); json.dump(dict(pair=list(c)), open(f"{OUT}/thresholds_lv.json", "w")); print("lv tau", c, flush=True)
        J = [(k, a, 60., True) for k in ("free", "fbias", "vbias", "sin", "adj") for a in ARMS]; R = p.map(_lv, J, chunksize=1)
    pd.DataFrame([r[0] for r in R]).to_csv(f"{OUT}/lv.csv", index=False)
    np.savez_compressed(f"{OUT}/lv_traces.npz", **{f"{j[0]}|{j[1]}|{k}": v for j, r in zip(J, R) for k, v in r[1].items()}); print("lv", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--part", nargs="+", default=["all"]); P = ap.parse_args().part
    for nm in ("calib traces stats critical clock graphs trips comms margin aware near frozen ablation modes lv".split() if P == ["all"] else P): globals()[nm]()

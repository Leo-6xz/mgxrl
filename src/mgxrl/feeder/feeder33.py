"""Islanded IEEE 33-bus feeder (Baran and Wu, 12.66 kV) with six unequal grid-forming
inverters, distributed consensus secondary control, and trust-weighted defenses.

Fidelity: averaged inverters with LC filter, cascaded voltage/current PI loops
(structure of Pogaku et al., 2007), coupling transformer, power filters and droop; the
feeder and its constant-impedance loads are solved algebraically at nominal frequency,
so every bus voltage and branch current is available. The secondary layer is digital:
it samples, exchanges and updates every Ts = 10 ms.

Per-unit: inverter quantities on each unit's own rating, network on 1 MVA, 12.66 kV.
The inner loop runs in C when a compiler is available and in numpy otherwise; both
give the same trajectories (tests/test_feeder33.py).
"""
from __future__ import annotations
import ctypes, os, shutil, subprocess, tempfile
from dataclasses import dataclass, field, replace
import numpy as np
from .defense import Attack, Defense, ring

WN = 2 * np.pi * 50.0
SB, VB = 1.0, 12.66            # MVA, kV
ZB = VB ** 2 / SB

# from, to, r (ohm), x (ohm), load P (kW), Q (kvar) at the receiving bus
FEEDER = np.array([
 [1,2,.0922,.0470,100,60],[2,3,.4930,.2511,90,40],[3,4,.3660,.1864,120,80],[4,5,.3811,.1941,60,30],
 [5,6,.8190,.7070,60,20],[6,7,.1872,.6188,200,100],[7,8,.7114,.2351,200,100],[8,9,1.0300,.7400,60,20],
 [9,10,1.0440,.7400,60,20],[10,11,.1966,.0650,45,30],[11,12,.3744,.1238,60,35],[12,13,1.4680,1.1550,60,35],
 [13,14,.5416,.7129,120,80],[14,15,.5910,.5260,60,10],[15,16,.7463,.5450,60,20],[16,17,1.2890,1.7210,60,20],
 [17,18,.7320,.5740,90,40],[2,19,.1640,.1565,90,40],[19,20,1.5042,1.3554,90,40],[20,21,.4095,.4784,90,40],
 [21,22,.7089,.9373,90,40],[3,23,.4512,.3083,90,50],[23,24,.8980,.7091,420,200],[24,25,.8960,.7011,420,200],
 [6,26,.2030,.1034,60,25],[26,27,.2842,.1447,60,25],[27,28,1.0590,.9337,60,20],[28,29,.8042,.7006,120,70],
 [29,30,.5075,.2585,200,600],[30,31,.9744,.9630,150,70],[31,32,.3105,.3619,210,100],[32,33,.3410,.5302,60,40]])

DG_BUS = np.array([3, 8, 14, 31, 25, 22])
DG_MVA = np.array([1.5, 1.0, 0.8, 1.2, 1.0, 0.6])


@dataclass
class Par:
    m: float = 0.005 * WN           # rad/s per pu of own rating
    nq: float = 0.05
    Pset: float = 0.5
    Qset: float = 0.2
    tf: float = 0.016
    Lf: float = 0.10
    rf: float = 0.005
    Cf: float = 0.05
    Lt: float = 0.06                # coupling transformer
    rt: float = 0.01
    Kpv: float = 0.50
    Kiv: float = 200.0
    Kpc: float = 1.0
    Kic: float = 50.0
    F: float = 0.75
    Xv: float = 0.10                # virtual output reactance
    kp: float = 5.0
    cf: float = 10.0
    kq: float = 5.0
    cv: float = 10.0
    xi_lim: float = 0.1 * WN
    ze_lim: float = 0.10
    Ts: float = 0.010
    h: float = 5e-5
    noise_f: float = 2e-4           # Hz
    noise_v: float = 2e-4           # pu
    ppm: float = 20.0               # clock error of each unit, uniform in +/- ppm
    voff: float = 0.002             # voltage-sensor gain error, uniform in +/- (pu)

    def vec(self):
        return np.array([WN, self.m, self.Pset, self.nq, self.Qset, self.tf, self.Lf, self.rf, self.Cf,
                         self.Lt, self.rt, self.Kpv, self.Kiv, self.Kpc, self.Kic, self.F, self.Xv])


# ------------------------------------------------------------------ network
def line_y():
    return 1.0 / ((FEEDER[:, 2] + 1j * FEEDER[:, 3]) / ZB)


def bus_impedance(scale):
    """33 x 33 bus impedance matrix with constant-impedance loads (pu, 1 MVA)."""
    Y = np.zeros((33, 33), complex)
    for (a, b), y in zip(FEEDER[:, :2].astype(int) - 1, line_y()):
        Y[a, a] += y; Y[b, b] += y; Y[a, b] -= y; Y[b, a] -= y
    b = FEEDER[:, 1].astype(int) - 1
    Y[b, b] += (FEEDER[:, 4] - 1j * FEEDER[:, 5]) / 1e3 / SB * np.asarray(scale)[b]
    return np.linalg.inv(Y)


# ------------------------------------------------------------------ inner loop
_LIB = None


def _lib():
    global _LIB
    if _LIB is None:
        _LIB = False
        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if cc and not os.environ.get("MGXRL_NO_C"):
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_advance.c")
            out = os.path.join(tempfile.mkdtemp(), "adv.dll" if os.name == "nt" else "adv.so")
            try:
                subprocess.run([cc, "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", src, "-o", out, "-lm"], check=True, capture_output=True)
                _LIB = ctypes.CDLL(out)
            except Exception:
                _LIB = False
    return _LIB


def advance_np(y, xi, ze, c, S, on, Z, steps, h):
    wn, m, Pset, nq, Qset, tf, Lf, rf, Cf, Lt, rt, Kpv, Kiv, Kpc, Kic, F, Xv = c

    def rhs(y):
        d, P, Q = y[:, 0], y[:, 1], y[:, 2]
        ph, ga, il, vo, io = (y[:, k] + 1j * y[:, k + 1] for k in (3, 5, 7, 9, 11))
        e = np.exp(1j * d)
        vb = (Z @ (io * e * S * on)) * e.conj()
        s = vo * io.conj()
        w = wn - m * (P - Pset) + xi; wr = w / wn
        vr = 1.0 - nq * (Q - Qset) + ze - 1j * Xv * io
        ir = F * io + 1j * Cf * vo + Kpv * (vr - vo) + Kiv * ph
        vi = 1j * Lf * il + Kpc * (ir - il) + Kic * ga
        cx = [vr - vo, ir - il, wn / Lf * (vi - vo - rf * il - 1j * wr * Lf * il),
              wn / Cf * (il - io - 1j * wr * Cf * vo), on * wn / Lt * (vo - vb - rt * io - 1j * wr * Lt * io)]
        return np.column_stack([w - wn, (s.real - P) / tf, (s.imag - Q) / tf]
                               + [f(z) for z in cx for f in (np.real, np.imag)])
    for _ in range(steps):
        k1 = rhs(y); k2 = rhs(y + .5 * h * k1); k3 = rhs(y + .5 * h * k2); k4 = rhs(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y


def advance(y, xi, ze, c, S, on, Z, steps, h):
    lib = _lib()
    if not lib:
        return advance_np(y, xi, ze, c, S, on, Z, steps, h)
    y = np.ascontiguousarray(y, float).copy(); Zr = np.ascontiguousarray(Z).view(float)
    p = lambda a: np.ascontiguousarray(a, float).ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    lib.advance(ctypes.c_int(len(y)), p(y), p(xi), p(ze), p(c), p(S), p(on), p(Zr), ctypes.c_int(steps), ctypes.c_double(h))
    return y


# ------------------------------------------------------------------ simulation
def simulate(attack=None, defense=None, T=30.0, events=(), par=None, A=None, seed=0, scale=None,
             settle=15.0, delay=0, loss=0.0, y0=None, noise=True):
    """events: list of (t, 'load', 33-vector scale) or (t, 'trip', dg index).
    Returns dict of 10 ms records; bus voltages for all 33 buses in kV-pu."""
    par = par or Par(); n = len(DG_BUS); A0 = ring(n) if A is None else A
    attack = attack or Attack(); defense = defense or Defense("none")
    rng = np.random.default_rng(seed)
    rc = np.random.default_rng(77_000 + seed)
    clk = 2 * np.pi * 50 * 1e-6 * par.ppm * rc.uniform(-1, 1, n) * noise; vof = par.voff * rc.uniform(-1, 1, n) * noise
    g = DG_BUS - 1; c = par.vec(); S = DG_MVA / SB
    scale = np.ones(33) if scale is None else np.asarray(scale, float).copy()
    Z = bus_impedance(scale); Zgg = Z[np.ix_(g, g)]
    on = np.ones(n); A_ = A0.copy()
    y = np.zeros((n, 13)); y[:, 9] = 1.0; y[:, 1] = .6; y[:, 2] = .3
    xi, ze = np.zeros(n), np.zeros(n)
    if y0 is not None:
        y, xi, ze = (a.copy() for a in y0)
    steps = int(round(par.Ts / par.h)); N = int(round(T / par.Ts)); Ns = 0 if y0 is not None else int(round(settle / par.Ts))
    defense.reset(A_)
    ev = sorted(events, key=lambda e: e[0]); buf = []; held = None
    R = {k: [] for k in ("t", "f", "V", "P", "Q", "I", "Vbus", "Ibr", "xi", "ze", "w", "inn", "loss")}
    yl = line_y(); ab = FEEDER[:, :2].astype(int) - 1; snap = None
    for k in range(-Ns, N):
        t = k * par.Ts
        if k == 0:
            snap = (y.copy(), xi.copy(), ze.copy())
        w = WN - par.m * (y[:, 1] - par.Pset) + xi
        vo = y[:, 9] + 1j * y[:, 10]
        if k >= 0:
            io = y[:, 11] + 1j * y[:, 12]; e = np.exp(1j * y[:, 0])
            Vb = Z[:, g] @ (io * e * S * on)
            Ib = (Vb[ab[:, 0]] - Vb[ab[:, 1]]) * yl
            s = vo * io.conj(); off = on < .5
            R["t"].append(t); R["f"].append(np.where(off, np.nan, w / 2 / np.pi)); R["V"].append(np.where(off, np.nan, np.abs(vo)))
            R["P"].append(np.where(off, np.nan, s.real)); R["Q"].append(np.where(off, np.nan, s.imag))
            R["I"].append(np.abs(io)); R["Vbus"].append(np.abs(Vb)); R["Ibr"].append(np.abs(Ib) * SB / (np.sqrt(3) * VB) * 1e3)
            R["xi"].append(xi.copy()); R["ze"].append(ze.copy()); R["loss"].append(float((np.abs(Ib) ** 2 * (1 / yl).real).sum()) * SB * 1e3)
        while ev and t >= ev[0][0] - 1e-9 and k >= 0:
            _, kind, val = ev.pop(0)
            if kind == "load":
                scale = np.asarray(val, float); Z = bus_impedance(scale); Zgg = Z[np.ix_(g, g)]
            else:
                on[val] = 0; y[val, 11:13] = 0; A_[val, :] = 0; A_[:, val] = 0; xi[val] = ze[val] = 0
        # --- digital secondary layer: measure, transmit, weigh, update
        wm, vm = w + clk, np.abs(vo) + vof
        if noise:
            wm = wm + 2 * np.pi * par.noise_f * rng.standard_normal(n); vm = vm + par.noise_v * rng.standard_normal(n)
        xr, zr = attack(t, xi, ze, A_) if k >= 0 else (xi.copy(), ze.copy())
        if delay or loss:
            buf.append((xr, zr)); xr, zr = (a.copy() for a in buf[max(0, len(buf) - 1 - delay)])
            if held is not None and loss:
                lost = rng.random(n) < loss; xr[lost], zr[lost] = held[0][lost], held[1][lost]
            held = (xr.copy(), zr.copy())
        Wx, Wz = defense.weights(t, A_, (xi, ze), (xr, zr)) if (k >= 0 or defense.kind == "wmsr") else (A_, A_)
        if k >= 0:
            deg = np.maximum(A_.sum(0), 1)
            R["w"].append(defense.src_w.copy()); R["inn"].append(np.array([(A_.T @ xi) / deg - xr, (A_.T @ ze) / deg - zr]) * (A_.sum(0) > 0))
        xi_n = np.clip(xi + par.Ts * (-par.kp * (wm - WN) - par.cf * (Wx.sum(1) * xi - Wx @ xr)), -par.xi_lim, par.xi_lim)
        ze_n = np.clip(ze + par.Ts * (-par.kq * (vm - 1.0) - par.cv * (Wz.sum(1) * ze - Wz @ zr)), -par.ze_lim, par.ze_lim)
        xi, ze = xi_n * on, ze_n * on
        y = advance(y, xi, ze, c, S, on, Zgg, steps, par.h)
        if not np.isfinite(y).all():
            break
    out = {k: np.array(v) for k, v in R.items()}; out["snap"] = snap; out["final"] = (y, xi, ze)
    return out


def calibrate(seeds=range(500, 520), margin=1.5, T=12.0, par=None, A=None, **kw):
    """Largest attack-free innovation (source) and pairwise difference (local), times margin."""
    A = ring(len(DG_BUS)) if A is None else A
    src, loc = np.zeros(2), np.zeros(2)
    for s in seeds:
        r = simulate(T=T, seed=s, par=par, A=A, **random_day(s, T), **kw)
        src = np.maximum(src, np.abs(r["inn"]).max(axis=(0, 2)))
        for c, k in enumerate(("xi", "ze")):
            d = np.abs(r[k][:, :, None] - r[k][:, None, :]) * A
            loc[c] = max(loc[c], d.max())
    return margin * src, margin * loc


def random_day(seed, T, n_steps=3, mag=0.15):
    """Random load level per bus and `n_steps` benign feeder-wide load steps."""
    r = np.random.default_rng(10_000 + seed); s0 = r.uniform(0.8, 1.2, 33)
    ts = np.sort(r.uniform(0.1 * T, 0.95 * T, n_steps)); ev = []; s = s0
    for t in ts:
        s = s * (1 + r.uniform(-mag, mag, 33) * (r.random(33) < .5)); ev.append((float(t), "load", s.copy()))
    return dict(scale=s0, events=ev)

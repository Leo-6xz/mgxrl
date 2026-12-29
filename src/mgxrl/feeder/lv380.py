"""Eight-inverter 380 V microgrid, full order: LC filters, inner loops, coupling inductors,
dynamic RL lines and dynamic RL loads (parameters of Pogaku et al., 2007; model and
parameters from github.com/Leo-6xz/ticps-topology-vulnerability, src/gfm/gfm_reference.py).
Second test system: a different voltage level, network and code base from the 33-bus feeder.
Needs a C compiler (dt = 2.5 us, set by the fastest line mode)."""
from __future__ import annotations
import ctypes, os, shutil, subprocess, tempfile
import numpy as np
from .defense import Attack, Defense, ring

WN = 2 * np.pi * 50; VN = 310.27; SR = 10e3; MP = 9.4e-5
LINES = [(0, 1), (1, 2), (2, 3), (3, 4), (2, 5), (5, 6), (6, 7)]
KP, CF, KQ, CV = 5., 10., 5., 10.
PV = np.array([WN, 1.35e-3, 50e-6, .1, .35e-3, .03, 31.41, MP, 1.3e-3, VN, .05, 390., 10.5, 16e3, .75, 50., 100., .1])
N = 8; TS = .01; _L = None


def lib():
    global _L
    if _L is None:
        cc = os.environ.get("CC") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            raise RuntimeError("lv380 needs a C compiler; archived results are in results/feeder")
        out = os.path.join(tempfile.mkdtemp(), "lv.dll" if os.name == "nt" else "lv.so")
        subprocess.run([cc, "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", os.path.join(os.path.dirname(os.path.abspath(__file__)), "_lv.c"), "-o", out, "-lm"], check=True)
        _L = ctypes.CDLL(out)
        a = np.array(LINES, np.int32); r = np.full(7, .2); l = np.full(7, .3e-3)
        _L.setup(8, 7, _p(PV), a[:, 0].copy().ctypes.data_as(ctypes.POINTER(ctypes.c_int)), a[:, 1].copy().ctypes.data_as(ctypes.POINTER(ctypes.c_int)), _p(r), _p(l))
        _L.setload(_p(np.zeros(8)))
    return _L


def _p(a):
    a = np.ascontiguousarray(a, float); return a.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def simulate(attack=None, defense=None, T=20., events=(), A=None, seed=0, settle=12., y0=None, noise=True, ppm=20., voff=.002, h=2.5e-6):
    L = lib(); A = ring(N) if A is None else A; attack = attack or Attack(); defense = defense or Defense()
    rng = np.random.default_rng(seed); rc = np.random.default_rng(77_000 + seed)
    clk = WN * 1e-6 * ppm * rc.uniform(-1, 1, N) * noise; vof = VN * voff * rc.uniform(-1, 1, N) * noise
    y = np.zeros(13 * N + 14 + 16); y[9:13 * N:13] = VN; xi = np.zeros(N); ze = np.zeros(N)
    if y0 is not None:
        y, xi, ze = (a.copy() for a in y0)
    ns = 0 if y0 is not None else int(round(settle / TS)); defense.reset(A); ev = sorted(events, key=lambda e: e[0])
    L.setload(_p(np.zeros(N))); steps = int(round(TS / h)); R = {k: [] for k in ("t", "f", "V", "P", "Q", "I", "Vbus", "xi", "ze", "w", "inn")}
    snap = None; deg = A.sum(0); vb = np.zeros(N)
    for k in range(-ns, int(round(T / TS))):
        t = k * TS
        if k == 0:
            snap = (y.copy(), xi.copy(), ze.copy())
        u = y[:13 * N].reshape(N, 13); w = WN - MP * u[:, 1] + xi; v = np.hypot(u[:, 9], u[:, 10])
        if k >= 0:
            L.busv(_p(y), vb.ctypes.data_as(ctypes.POINTER(ctypes.c_double)))
            for key, val in zip(("t", "f", "V", "P", "Q", "I", "Vbus", "xi", "ze"),
                                (t, w / 2 / np.pi, v / VN, 1.5 * (u[:, 9] * u[:, 11] + u[:, 10] * u[:, 12]) / SR, 1.5 * (u[:, 10] * u[:, 11] - u[:, 9] * u[:, 12]) / SR,
                                 np.hypot(u[:, 11], u[:, 12]), vb / VN, xi, ze)):
                R[key].append(np.array(val))
            while ev and t >= ev[0][0] - 1e-9:
                L.setload(_p(ev.pop(0)[2]))
        wm = w + clk + 2 * np.pi * 2e-4 * rng.standard_normal(N) * noise; vm = v + vof + VN * 2e-4 * rng.standard_normal(N) * noise
        xr, zr = attack(t, xi, ze, A) if k >= 0 else (xi.copy(), ze.copy())
        Wx, Wz = defense.weights(t, A, (xi, ze), (xr, zr)) if (k >= 0 or defense.kind == "wmsr") else (A, A)
        if k >= 0:
            R["w"].append(defense.src_w.copy()); R["inn"].append(np.array([(A.T @ xi) / deg - xr, (A.T @ ze) / deg - zr]))
        xi = xi + TS * (-KP * (wm - WN) - CF * (Wx.sum(1) * xi - Wx @ xr))
        ze = np.clip(ze + TS * (-KQ * (vm - VN) - CV * (Wz.sum(1) * ze - Wz @ zr)), -.1 * VN, .1 * VN)
        y = np.ascontiguousarray(y).copy(); L.advlv(y.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), _p(xi), _p(ze), steps, ctypes.c_double(h))
        if not np.isfinite(y).all():
            break
    out = {k: np.array(v) for k, v in R.items()}; out["snap"] = snap; out["final"] = (y, xi, ze)
    return out

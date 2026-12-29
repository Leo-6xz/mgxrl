"""Attacks on, and defenses of, the consensus exchange. Shared by both test systems."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def ring(n):
    A = np.zeros((n, n)); i = np.arange(n); A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1; return A


def circulant(n, offs):
    A = np.zeros((n, n)); i = np.arange(n)
    for d in offs:
        A[i, (i + d) % n] = A[(i + d) % n, i] = 1
    return A


@dataclass
class Attack:
    """Corruption of the values transmitted by `src` (0-based unit indices) from t0 to t1.
    kind: bias | ramp | sin | freeze | aware. b_xi in rad/s, b_ze in the units of zeta
    (per second for ramp). `aware` holds the innovation at alpha*tau."""
    kind: str = "none"
    src: tuple = ()
    t0: float = 5.0
    b_xi: float = 0.0
    b_ze: float = 0.0
    freq: float = 0.5
    signs: tuple = ()
    t1: float = 1e9
    alpha: float = 0.9
    tau: tuple = (0.0, 0.0)
    _h: tuple = None

    def __call__(self, t, xi, ze, A=None):
        x, z = xi.copy(), ze.copy()
        if self.kind == "none" or t < self.t0 - 1e-9 or t >= self.t1 - 1e-9:
            self._h = None
            return x, z
        e = t - self.t0; J = list(self.src)
        if self.kind == "freeze":
            if self._h is None:
                self._h = (xi.copy(), ze.copy())
            x[J], z[J] = self._h[0][J], self._h[1][J]
            return x, z
        if self.kind == "aware":
            for j in J:
                nb = np.flatnonzero(A[:, j])
                x[j] = xi[nb].mean() + self.alpha * self.tau[0]; z[j] = ze[nb].mean() + self.alpha * self.tau[1]
            return x, z
        g = {"bias": 1.0, "ramp": e, "sin": np.sin(2 * np.pi * self.freq * e)}[self.kind]
        for k, j in enumerate(J):
            q = self.signs[k] if self.signs else 1.0
            x[j] += q * self.b_xi * g; z[j] += q * self.b_ze * g
        return x, z


def wmsr(A, own, rx, F=1):
    """Receiver-side W-MSR edge mask (LeBlanc et al., 2013)."""
    M = A.copy()
    for i in range(len(A)):
        nb = np.flatnonzero(A[i])
        hi = sorted([j for j in nb if rx[j] > own[i]], key=lambda j: -rx[j])
        lo = sorted([j for j in nb if rx[j] < own[i]], key=lambda j: rx[j])
        M[i, hi[:F]] = 0; M[i, lo[:F]] = 0
    return M


def admissible(A, iso):
    """True if, with the sources in `iso` removed as transmitters, the trusted units form a
    connected graph and every unit still receives from it (directly or through others)."""
    act = A.sum(0) > 0; H = act & ~iso
    if not H.any():
        return False
    seen = np.zeros(len(A), bool); seen[np.flatnonzero(H)[0]] = True
    while True:                                 # spread over edges j -> i with j trusted
        new = act & ~seen & ((A * (seen & H)[None, :]).sum(1) > 0)
        if not new.any():
            return bool(seen[act].all())
        seen |= new


class Defense:
    """none | clip | wmsr | local | screen | oracle.

    clip    the proposed rule: each neighbor difference is limited to +/- tau (written here as a
            weight min(1, tau/|difference|)). Memoryless; no link is ever cut.
    screen  rejection on the source average. The innovation of each source is tested on the received values
            BEFORE they are used; distrust acts in the same period. Candidates are isolated
            largest innovation first, each only if the isolation stays admissible. A source is
            trusted again after `hold` seconds with its innovation below tau.
    local   rejection: each receiver drops a neighbor whose difference exceeds tau.
    oracle  isolates the true attacked sources from the true onset, same projection.
    """

    def __init__(self, kind="none", tau=(np.inf, np.inf), hold=1.0, attack=None, F=1, project=True, lag=0):
        self.kind, self.tau, self.hold, self.attack, self.F, self.project = kind, tau, hold, attack, F, project
        self.lag = lag            # ablation: periods between the test and its effect

    def reset(self, A):
        n = len(A)
        self.until = np.full((2, n), -1e9); self.iso = np.zeros((2, n), bool); self.src_w = np.ones((2, n))
        self.edge_until = np.full((2, n, n), -1e9); self.kept = np.ones(2); self.q = ([], []); self.blocked = np.zeros((2, n), bool)

    def weights(self, t, A, own, rx):
        n = len(A); deg = np.maximum(A.sum(0), 1); out = []
        for c in range(2):
            x, r = own[c], rx[c]
            if self.kind == "none":
                out.append(A); continue
            if self.kind == "clip":
                M = np.minimum(1.0, self.tau[c] / np.maximum(np.abs(x[:, None] - r[None, :]), 1e-300))
                if self.lag:
                    self.q[c].append(M); M = self.q[c][max(0, len(self.q[c]) - 1 - self.lag)]
                W = A * M
                self.src_w[c] = np.where(A.sum(0) > 0, W.sum(0) / deg, 1.0); out.append(W); continue
            if self.kind in ("wmsr", "local"):
                if self.kind == "wmsr":
                    W = wmsr(A, x, r, self.F)
                else:
                    self.edge_until[c][np.abs(x[:, None] - r[None, :]) > self.tau[c]] = t + self.hold
                    M = (t >= self.edge_until[c] - 1e-9).astype(float)
                    if self.lag:
                        self.q[c].append(M); M = self.q[c][max(0, len(self.q[c]) - 1 - self.lag)]
                    W = A * M
                self.src_w[c] = W.sum(0) / deg; self.kept[c] = W.sum() / max(A.sum(), 1); out.append(W); continue
            inn = np.abs((A.T @ x) / deg - r) * (A.sum(0) > 0)
            if self.kind == "oracle":
                a = self.attack; want = np.zeros(n, bool)
                if a is not None and a.kind != "none" and a.t0 - 1e-9 <= t < a.t1 - 1e-9:
                    want[list(a.src)] = True
                order = list(np.flatnonzero(want))
            else:
                over = inn > self.tau[c]
                self.until[c, over] = t + self.hold
                cand = np.flatnonzero(t < self.until[c] - 1e-9)
                order = sorted(cand, key=lambda j: (not (self.iso[c, j] and over[j]), not over[j], -inn[j]))
            iso = np.zeros(n, bool); self.blocked[c] = False
            for j in order:
                iso[j] = True
                if self.project and not admissible(A, iso):
                    iso[j] = False; self.blocked[c, j] = True
            self.iso[c] = iso; self.src_w[c] = np.where(iso, 0.0, 1.0)
            out.append(A * self.src_w[c][None, :])
        return out

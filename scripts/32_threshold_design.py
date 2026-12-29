"""Smallest frequency-channel threshold for which every honest cut keeps a restoring margin
(Proposition 2 of the manuscript), for any clock error within +/- ppm and any attack in which
the sources transmit one common value to all neighbors.   python scripts/32_threshold_design.py"""
import itertools, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from mgxrl.feeder.defense import circulant, ring

KP, CF, WN = 5.0, 10.0, 2 * np.pi * 50


def required_tau(A, S, ppm=20.0):
    """|sum_U g| < cf tau e(U, H-U) for every U, with u_i = tau d_i^S (saturated, one sign) and
    clock errors at the vertices of the box: tau (e - |a_U|) > (kp/cf) max |sum_U (eta - mean eta)|."""
    H = [i for i in range(len(A)) if i not in S]; n = len(H); eta = WN * ppm * 1e-6; d = A[np.ix_(H, list(S))].sum(1) if S else np.zeros(n); B = A[np.ix_(H, H)]; need = 0.0
    for r in range(1, n):
        for U in itertools.combinations(range(n), r):
            V = [i for i in range(n) if i not in U]; e = B[np.ix_(U, V)].sum(); a = abs(d[list(U)].sum() - r / n * d.sum())
            c = 2 * eta * r * (n - r) / n * KP / CF        # maximum of |sum_U (eta - mean)| over the box
            if e - a <= 0: return np.inf
            need = max(need, c / (e - a))
    return need


if __name__ == "__main__":
    for nm, A in (("ring of six", ring(6)), ("three extra links", circulant(6, (1, 3))), ("ring of eight", ring(8))):
        n = len(A); f = lambda k: [required_tau(A, S) for S in itertools.combinations(range(n), k)]
        adj = max(required_tau(A, (i, (i + 1) % n)) for i in range(n)); print(f"{nm}: attack-free {f(0)[0]:.5f}, one source {max(f(1)):.5f}, adjacent pair {adj:.5f}, any pair {max(f(2)):.5f} rad/s")

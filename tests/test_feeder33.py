"""Checks on the 33-bus feeder model, the defenses and the 380 V reference model."""
import os, sys
import numpy as np, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from mgxrl.feeder import feeder33 as F
from mgxrl.feeder.defense import Attack, Defense, admissible, circulant, ring

TAU = (3 * 5.538e-3, 3 * 2.658e-3)              # results/feeder/thresholds.json, ring, x 3


def test_feeder_totals_and_impedance():
    assert F.FEEDER[:, 4].sum() == 3715 and F.FEEDER[:, 5].sum() == 2300      # Baran and Wu, kW and kvar
    Z = F.bus_impedance(np.ones(33)); assert np.allclose(Z, Z.T)


def test_c_and_numpy_inner_loops_agree():
    if not F._lib():
        pytest.skip("no C compiler")
    r = np.random.default_rng(0); n = 6; y = r.normal(0, .05, (n, 13)); y[:, 9] += 1; g = F.DG_BUS - 1
    a = (y, r.normal(0, .1, n), r.normal(0, .01, n), F.Par().vec(), F.DG_MVA, np.ones(n), F.bus_impedance(np.ones(33))[np.ix_(g, g)], 40, 5e-5)
    assert np.abs(F.advance(*a) - F.advance_np(*a)).max() < 1e-11


def test_power_balance_of_recorded_solution():
    r = F.simulate(T=1., noise=False); k = -1; Vb = r["Vbus"][k]; b = F.FEEDER[:, 1].astype(int) - 1
    load = (F.FEEDER[:, 4] / 1e3 * Vb[b] ** 2).sum(); io = r["I"][k]
    gen = ((r["P"][k] - 0.01 * io ** 2) * F.DG_MVA).sum()                      # behind the 0.01 pu transformer resistance
    assert abs(gen - load - r["loss"][k] / 1e3) < 1e-4


def test_admissible_isolations_of_ring_and_k33():
    A = ring(6); m = lambda *s: np.isin(np.arange(6), s)
    assert admissible(A, m(0)) and admissible(A, m(0, 1)) and not admissible(A, m(0, 3))
    B = circulant(6, (1, 3)); assert all(admissible(B, m(i, j)) for i in range(6) for j in range(i))


def test_identical_to_commissioned_controller_without_attack():
    d = F.random_day(3, 12.); a = F.simulate(T=12., seed=3, **d); b = F.simulate(None, Defense("clip", tau=TAU), T=12., seed=3, **d)
    assert all(np.array_equal(a[k], b[k]) for k in ("f", "P", "Vbus"))


@pytest.mark.parametrize("src,links,honest", [((3,), 2, 5), ((3, 4), 2, 4), ((0, 3), 4, 4)])
def test_frequency_bound_of_proposition_1_is_attained(src, links, honest):
    p = F.Par(); bound = p.cf * TAU[0] * links / (p.kp * honest) / 2 / np.pi
    r = F.simulate(Attack("bias", src, 2., 1.2), Defense("clip", tau=TAU), T=20., noise=False)
    assert abs(r["f"][-1].mean() - 50 - bound) < 2e-6


def test_influence_of_a_neighbor_never_exceeds_the_limit():
    atk = Attack("sin", (2,), 1., 1., .06, freq=.3); d = Defense("clip", tau=TAU); seen = []; w0 = d.weights
    def spy(t, A, own, rx):
        W = w0(t, A, own, rx)
        if t >= 0: seen.append([np.abs((own[c][:, None] - rx[c][None, :]) * W[c]).max() / TAU[c] for c in (0, 1)])
        return W
    d.weights = spy; F.simulate(atk, d, T=8., seed=2); assert np.max(seen) <= 1 + 1e-12


@pytest.mark.skipif(not F._lib(), reason="the 380 V model needs a C compiler")
def test_lv380_reproduces_published_reference_values():
    """Golden values of github.com/Leo-6xz/ticps-topology-vulnerability (doi 10.5281/zenodo.25267425)."""
    from mgxrl.feeder import lv380 as LV
    r = LV.simulate(T=1, settle=15, noise=False); a = LV.simulate(Attack("bias", (1,), 0, .1), T=20, y0=r["final"], noise=False)
    assert abs(r["P"][-1].mean() * 1e4 - 4196.013) < .01
    assert abs(np.ptp(a["P"][-1] - r["P"][-1]) * 1e4 - 1196.8) < .1 and abs((a["f"][-1].mean() - 50) * 1e3 - 7.95775) < 1e-3

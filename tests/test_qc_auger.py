import pytest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from qc_auger import (
    precompute_channels,
    AugerOverlapCalculator,
    Channel,
    LEVELS_33,
    benchmark_two_level_overlaps,
    build_absorption_rate_grid,
    detweiler_rate,
    evolve_figure3,
    evolve_figure3_cached,
    flat_annihilation_coefficient,
    flat_transition_strength,
    flat_transition_multipole,
    Level,
    leading_channels,
    quadrupole_transition_strength,
    sequential_322_saturation,
)
from core import Enlm_over_mu, Gnlm, eV_to_Hz, mu_f


def test_figure3_basis_and_channels():
    assert len(LEVELS_33) == 33
    assert [level.label for level in LEVELS_33[:6]] == [
        "211",
        "322",
        "433",
        "544",
        "655",
        "766",
    ]
    assert [level.label for level in LEVELS_33[6:21]] == [
        f"{n}44" for n in range(6, 21)
    ]
    assert [level.label for level in LEVELS_33[21:]] == [
        f"{n}88" for n in range(9, 21)
    ]
    channels = leading_channels()
    assert len(channels) == 17_416
    assert sum(channel.kind == "emission" for channel in channels) == 4_393


def test_paper_overlap_benchmarks():
    values = benchmark_two_level_overlaps()
    assert abs(values["a0"] - 0.1828) < 3e-4
    assert abs(values["I3"] - 0.01532) < 5e-5
    assert abs(values["I5"] - 4.43e-4) < 5e-6


def test_detweiler_rate_matches_s56_normalization():
    alpha, chi = 0.1, 0.9
    mu_eV = mu_f(alpha, 10.0)
    mu_rate = mu_eV * eV_to_Hz
    r_plus = 1.0 + np.sqrt(1.0 - chi**2)
    paper_coefficients = {(2, 1, 1): 1.0 / 48.0, (3, 2, 2): 4.0 / 885_735.0}
    for state, c_nl in paper_coefficients.items():
        n, ell, m = state
        frequency = Enlm_over_mu(state, alpha, chi)
        horizon_product = np.prod(
            [
                order**2 * (1.0 - chi**2)
                + (m * chi - 2.0 * alpha * r_plus * frequency) ** 2
                for order in range(1, ell + 1)
            ]
        )
        expected = (
            2.0
            * mu_rate
            * c_nl
            * horizon_product
            * (m * chi - 2.0 * alpha * r_plus * frequency)
            * alpha ** (4 * ell + 4)
        )
        assert np.isclose(Gnlm(state, alpha, chi, mu_eV), expected, rtol=2e-14, atol=0.0)
        level = next(level for level in LEVELS_33 if (level.n, level.ell, level.m) == state)
        assert np.isclose(detweiler_rate(level, alpha, chi, mu_eV), expected, rtol=2e-14, atol=0.0)


def test_gw_spectral_factor_preserves_integer_power_order():
    from numba import njit
    from qc_auger import _gw_spectral_factor

    @njit
    def reference(delta, alpha, order):
        return alpha**(2*order)*delta**(2*order+1)

    rng = np.random.default_rng(531)
    for alpha, delta in rng.uniform([.001, 1.e-10], [.2, .13], size=(100, 2)):
        for order in range(6):
            assert _gw_spectral_factor(delta, alpha, False, order) == reference(delta, alpha, order)
        assert _gw_spectral_factor(delta, alpha, True, 0) == pytest.approx(.4*delta**5, rel=1.e-15, abs=0)


def test_flat_space_gw_coefficients_and_selection_rules():
    # Ref. [24], Table I (values follow analytically from its Eq. 57c).
    expected = {"211": 1.5625e-3, "322": 1.887945e-7, "433": 2.894553e-11,
                "544": 3.166015e-15, "644": 3.982566e-15, "744": 2.979651e-15}
    for label, coefficient in expected.items():
        level = next(level for level in LEVELS_33 if level.label == label)
        assert np.isclose(flat_annihilation_coefficient(level), coefficient, rtol=2e-7)

    level = {item.label: item for item in LEVELS_33}
    assert quadrupole_transition_strength(level["744"], level["644"]) > 0.0
    assert quadrupole_transition_strength(level["988"], level["766"]) > 0.0
    # A spin-2 graviton cannot connect Delta ell=3 at quadrupole order.
    assert quadrupole_transition_strength(level["544"], level["211"]) == 0.0


def test_sr_threshold_uses_bound_frequency_not_rest_mass():
    alpha=.1
    mu=mu_f(alpha,10.0)
    for level in LEVELS_33[:2]:
        # Between the omega_nlm and mu thresholds, growth is still positive.
        rest_threshold=4*alpha/level.m/(1+4*alpha**2/level.m**2)
        chi=rest_threshold*(1-2.5e-4)
        rp=1+np.sqrt(1-chi**2)
        assert level.m*chi/(2*alpha*rp) < 1.0
        assert detweiler_rate(level,alpha,chi,mu)>0.0
        assert Gnlm((level.n,level.ell,level.m),alpha,chi,mu)>0.0


def test_core_sr_rate_matches_log_prefactor_for_every_figure3_level():
    # In particular, integer n**(2*l+4) must not overflow in core.Cnlm.
    alpha,chi=.1,.9
    mu=mu_f(alpha,10.)
    for level in LEVELS_33:
        state=(level.n,level.ell,level.m)
        assert np.isclose(Gnlm(state,alpha,chi,mu),
                          detweiler_rate(level,alpha,chi,mu),rtol=2e-12,atol=0.)


def test_sequential_322_saturation_matches_no_scattering_normalization():
    expected = sequential_322_saturation(0.9, 0.1)
    assert np.isclose(expected, 0.0806483027, rtol=2e-8)


def test_flat_transition_matches_published_6g_5g_power():
    # arXiv:1411.2263, Table VII. Integrate sin(theta)^4 over the sphere
    # and divide the power by the emitted energy (11/1800)*mu*alpha^2.
    initial, final = Level(6,4,4), Level(5,4,4)
    splitting = 11.0/1800.0
    expected = (2.0**28*3.0**4*5.0**5/11.0**22)*(32.0/15.0)/splitting
    actual = 1.6*splitting*flat_transition_strength(initial,final)
    assert np.isclose(actual,expected,rtol=2e-11)
    mass_quadrupole = .4*splitting**5*quadrupole_transition_strength(initial,final)
    assert np.isclose(actual/mass_quadrupole,4.0,rtol=2e-11)


def test_odd_parity_transition_matches_published_322_211_power():
    # Ref. [29], Eq. (100), not the rounded 5e-6 tabulated approximation.
    order,strength=flat_transition_multipole(Level(3,2,2),Level(2,1,1))
    splitting=5.0/72.0
    exact=(2.0**8*5717.0)/(3.0**5*5.0**11*7.0**3)/splitting
    assert order==1
    assert np.isclose(splitting**3*strength,exact,rtol=2e-11,atol=0.0)


def test_resonant_residue_matches_whittaker_pole():
    calculator = AugerOverlapCalculator()
    index = {level.label:i for i,level in enumerate(LEVELS_33)}
    channel = Channel(index['1188'],index['1144'],index['1144'],
                      -.5/11**2,0,0,'absorption')
    _, ns, residues = calculator.absorption_data(channel)
    source = calculator._source_term(channel.b,channel.c,channel.d,0)
    delta = 2.e-8
    extracted = delta/2*(
        calculator._absorption_amplitude(channel.epsilon+delta,0,source)
        - calculator._absorption_amplitude(channel.epsilon-delta,0,source))
    assert np.isclose(extracted,residues[ns.index(11)],rtol=2e-8)


def test_beat_density_conjugation_phase():
    from scipy.special import sph_harm_y
    from sympy.physics.wigner import gaunt
    calculator = AugerOverlapCalculator()
    b,c,L = 2,0,2  # 433*211 has a negative conjugation phase.
    initial, final = LEVELS_33[b],LEVELS_33[c]
    cosine, weight = np.polynomial.legendre.leggauss(48)
    theta = np.arccos(cosine)
    magnetic = final.m-initial.m
    direct = 2*np.pi*np.dot(weight,
        sph_harm_y(L,magnetic,theta,0).conj()
        *sph_harm_y(initial.ell,initial.m,theta,0).conj()
        *sph_harm_y(final.ell,final.m,theta,0))
    expected = (-1)**final.m*float(gaunt(L,initial.ell,final.ell,
                                        -magnetic,-initial.m,final.m))
    assert np.isclose(direct,expected,rtol=2e-13)
    # The resulting potential has the physical D_L sign, independently of
    # the source projection and any rate squaring.
    assert np.sign(calculator.potential(b,c,L)[650]) == -np.sign(direct.real)


def test_high_l_coulomb_overlap_uses_stable_solution():
    """Regression for the spurious depletion that erased 988/1188/766."""

    calculator = AugerOverlapCalculator()
    index = {level.label: i for i, level in enumerate(LEVELS_33)}
    channel = Channel(
        index["322"], index["988"], index["988"],
        0.043209876543209874, 14, 14, "emission"
    )
    # The retired hypergeometric implementation gave 3.62e-5 here.
    assert np.isclose(calculator.emission_overlap(channel), -3.51073366e-7,
                      rtol=2e-7)


@pytest.mark.parametrize("epsilon,ell", [
    (0., 0), (-0.1, 0), (np.nan, 0), (np.inf, 0), (0.1, -1),
])
def test_coulomb_emission_rejects_invalid_channel_before_cache_lookup(epsilon, ell):
    calculator = AugerOverlapCalculator()
    with pytest.raises(ValueError, match="Emission requires"):
        calculator.coulomb_f(epsilon, ell)
    assert not calculator._coulomb_cache


def test_numba_absorption_grid_matches_reference():
    channels = precompute_channels(LEVELS_33[:4], progress=False)
    channels = [channel for channel in channels if channel.kind == "absorption"][:24]
    assert channels
    alpha_axis = np.array([0.091, 0.1])
    chi_axis = np.array([0.3, 0.9])
    arguments = (channels, LEVELS_33, alpha_axis, chi_axis, 0.1, mu_f(0.1, 10.0))
    _, fast = build_absorption_rate_grid(
        *arguments, progress=False, use_numba=True
    )
    _, reference = build_absorption_rate_grid(
        *arguments, progress=False, use_numba=False
    )
    assert np.allclose(fast, reference, rtol=5e-11, atol=1e-25)


def test_evolution_disk_cache(tmp_path, monkeypatch):
    channels = precompute_channels(LEVELS_33[:2], progress=False)
    arguments = dict(
        t_years=np.geomspace(1.0, 1.0e3, 16),
        two_level=True,
        include_scattering=False,
        solver_method="LSODA",
        progress=False,
    )
    first = evolve_figure3_cached(channels, tmp_path, **arguments)
    files_after_first_run = list(tmp_path.glob("evolution_*.npz"))
    second = evolve_figure3_cached(channels, tmp_path, **arguments)
    assert len(files_after_first_run) == 1
    assert list(tmp_path.glob("evolution_*.npz")) == files_after_first_run
    assert np.array_equal(first["occupation"], second["occupation"])

    with np.load(files_after_first_run[0]) as saved:
        payload = dict(saved)
    payload["occupation"] = np.zeros_like(payload["occupation"])
    np.savez_compressed(files_after_first_run[0], **payload)
    repaired = evolve_figure3_cached(channels, tmp_path, **arguments)
    np.testing.assert_array_equal(first["occupation"], repaired["occupation"])

    import qc_auger
    monkeypatch.setattr(qc_auger, "EVOLUTION_VERSION", qc_auger.EVOLUTION_VERSION + 1)
    evolve_figure3_cached(channels, tmp_path, **arguments)
    assert len(list(tmp_path.glob("evolution_*.npz"))) == 2


def test_production_gw_network_includes_odd_transitions_once():
    """Check the mixed network and the sign of the bound-to-bound flux."""
    from qc_auger import gw_transition_network, _accumulate_gw_transitions

    network = gw_transition_network(LEVELS_33)
    src, dst, strength, quadrupole, order = network
    edges = list(zip(src, dst))
    assert len(set(edges)) == len(edges) == 542
    assert np.count_nonzero(quadrupole) == 233
    assert all(i != j and LEVELS_33[i].n >= LEVELS_33[j].n for i, j in edges)
    i, j = edges.index((2, 1)), edges.index((1, 0))  # 433→322 and 322→211
    assert order[i] == order[j] == 1 and not quadrupole[[i, j]].any()
    assert strength[i] == pytest.approx(.03774082261665, rel=2e-9)
    assert strength[j] * (5/72)**3 == pytest.approx(5.1784550195444e-6, rel=2e-10)
    # Select 433→322 in isolation, including the evolving mass normalization.
    one = tuple(values[i:i+1] for values in network)
    n = np.array([0., .02, .08])
    alpha, alpha0, mu, seed = .13, .15, 7., .001
    freq = 1 - .5*alpha**2 / np.arange(2., 5.)**2
    flux = _accumulate_gw_transitions(n, seed, freq, *one, alpha, alpha0, mu)
    rate = mu * alpha0**2 * alpha**8 * (7/288)**3 * strength[i] * n[2] * (n[1]+seed)
    np.testing.assert_allclose(flux, [0., rate, -rate], rtol=1e-11, atol=0.)
    for energies in (freq[::-1].copy(), np.ones(3)):
        np.testing.assert_array_equal(
            _accumulate_gw_transitions(n, seed, energies, *one, alpha, alpha0, mu), 0.)

"""Detector normalization, numerical convergence and stale-table regression checks."""

import pytest

pytestmark = pytest.mark.requires_data
import math

import numpy as np
from scipy.special import jv
from scipy.optimize import brentq
from scipy.integrate import quad

import fast_rates as rates


def harmonic_power(n, e):
    n = np.asarray(n, dtype=float)
    x = n * e
    jm2, jm1, j0, jp1, jp2 = [jv(n + k, x) for k in (-2, -1, 0, 1, 2)]
    a = jm2 - 2*e*jm1 + 2*j0/n + 2*e*jp1 - jp2
    b = jm2 - 2*j0 + jp2
    return n**4/32 * (a*a + (1-e*e)*b*b + 4*j0*j0/(3*n*n))


@pytest.mark.parametrize("n,expected", [(1, 0.), (2, 1.), (3, 0.), (10, 0.)])
def test_exact_circular_harmonic(n, expected):
    assert rates.g_OLeary_2009(n, 0.) == expected


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_nearly_circular_harmonics_resolve_small_powers(n):
    # The dominant n=2 term can lie below the detector band. Even tiny
    # higher harmonics must retain relative accuracy in that regime.
    e = rates.eLSO(1.e5, .99)
    reference = harmonic_power(n, e)
    assert reference > 0.
    np.testing.assert_allclose(rates.g_OLeary_2009(n, e), reference, rtol=2e-12, atol=0.)


@pytest.mark.parametrize("n", [-3, -1, 0, 1, 6])
def test_bessel_series_and_quadrature_join(n):
    for x in (-.5, 0., .5, np.nextafter(.5, 1.)):
        np.testing.assert_allclose(rates.bessel_j(n, x), jv(n, x), rtol=1e-12, atol=2e-15)


@pytest.mark.parametrize("n", [65536,100000,200000])
def test_high_integer_harmonic_power_has_no_integer_prefactor_overflow(n):
    # Integer signatures must agree with independent SciPy Bessel powers.
    # The .999 harmonic cutoff exceeds 200,000; n**4 cannot use int64.
    expected = harmonic_power(n,.999)
    actual = rates.g_OLeary_2009(n,.999)
    assert expected > 0. and actual > 0.
    assert actual == pytest.approx(expected,rel=2e-6)


def test_lso_can_lie_above_old_point99_bracket_for_high_initial_eccentricity():
    rho0,e0 = 4.003,.999
    def independent_residual(e):
        rho = rho0*(1+e0)/(1+e)*(e/e0)**(12/19)
        rho *= ((1+121/304*e*e)/(1+121/304*e0*e0))**(870/2299)
        return rho-(6+2*e)/(1+e)
    expected = brentq(independent_residual,1e-10,e0,xtol=1e-14)
    assert .99 < expected < e0
    assert rates.eLSO(rho0,e0) == pytest.approx(expected,rel=2e-13)


@pytest.mark.parametrize("e0", [.9, .99, .999, .9999])
def test_peters_duration_and_finite_observation_against_direct_orbit_integral(e0):
    rho0, mass, eta = 40., 60., .25
    t_mass = rates.GN_KM_MSUN * mass / rates.CLIGHT

    def dt_de(e):
        a = rho0 * (1 + e0) / (1 - e*e) * (e / e0)**(12/19)
        a *= ((1 + 121/304*e*e) / (1 + 121/304*e0*e0))**(870/2299)
        return t_mass * 15/304/eta * a**4 * (1-e*e)**2.5 / (e * (1+121/304*e*e))

    emin = rates.eLSO(rho0, e0)
    total = quad(dt_de, emin, e0, epsabs=1e-11, epsrel=1e-10)[0]
    assert rates.t_merge_peters(rho0, e0, mass, eta) == pytest.approx(total, rel=1e-9)
    e_obs = rates.find_e_before_merger(mass, eta, rho0, e0, .8*total/rates.YR_TO_SEC)
    assert emin < e_obs < e0
    observed = quad(dt_de, emin, e_obs, epsabs=1e-11, epsrel=1e-10)[0]
    assert observed == pytest.approx(.8 * total, rel=1e-9)
    assert rates.find_e_before_merger(mass, eta, rho0, e0, 1.1*total/rates.YR_TO_SEC) == e0


@pytest.mark.parametrize("e0", [.5, .9, .99])
@pytest.mark.parametrize("e", [.05, .3])
def test_eccentric_factor_against_independent_power_and_peters_time(e0, e):
    rho0, eta, n = 40., .25, 2
    # G=c=M=1. Assemble a(e) independently of rhop_evol and s_OLeary.
    a = rho0*(1+e0)/(1-e*e)*(e/e0)**(12/19)
    a *= ((1+121/304*e*e)/(1+121/304*e0*e0))**(870/2299)
    power = 32/5*eta**2/a**5*harmonic_power(n, e)
    frequency = n/(2*math.pi*a**1.5)
    dtde = 15/304/eta*a**4*(1-e*e)**2.5/(e*(1+121/304*e*e))
    expected = 2/(5*math.pi**2)*power/frequency**2*dtde
    actual = (48/95*eta*rho0**2*rates.g_OLeary_2009(n, e)
              * rates.s_OLeary_2009(e, e0)/(n*n*e))
    assert actual == pytest.approx(expected, rel=1e-8)


def direct_power_time_distance(mass, rho0, nodes):
    """Independent SI-time SNR integral with every integer harmonic included."""
    e0, eta = .99, .25
    t_mass = rates.GN_KM_MSUN*mass/rates.CLIGHT
    emin = rates.eLSO(rho0, e0)
    xgrid = np.linspace(np.log(emin/(1-emin)), np.log(e0/(1-e0)), nodes)
    values = []
    for x in xgrid:
        e = 1/(1+np.exp(-x))
        a = rho0*(1+e0)/(1-e*e)*(e/e0)**(12/19)
        a *= ((1+121/304*e*e)/(1+121/304*e0*e0))**(870/2299)
        n = np.arange(1, int(5*np.sqrt(1+e)/(1-e)**1.5) + 1)
        frequency = n/(2*np.pi*t_mass*a**1.5)
        mask = (frequency >= rates.Sh_f[0]) & (frequency <= rates.Sh_f[-1])
        n, frequency = n[mask], frequency[mask]
        power = 32/5*eta**2/a**5*harmonic_power(n, e)
        dtde = t_mass*15/304/eta*a**4*(1-e*e)**2.5/(e*(1+121/304*e*e))
        asd = np.interp(frequency, rates.Sh_f, rates.Sh_h)
        values.append(np.sum(power/frequency**2/asd**2)*dtde*e*(1-e))
    integral = np.trapezoid(values, xgrid)
    return 2/(5*np.pi**2*8**2)*integral*(rates.CLIGHT/(rates.PC_TO_KM*1e6))**2


def test_detector_integral_against_independent_power_time_and_scipy_bessel():
    # Same e grid isolates normalization/units/harmonics from quadrature error.
    reference = direct_power_time_distance(60., 20., 513)
    actual = rates.dLmax_squared(30., 30., 20., n_e=513)
    assert actual == pytest.approx(reference, rel=2e-4)


@pytest.mark.parametrize("rho0", [20., 100.])
def test_default_eccentricity_grid_converges_on_actual_o4_asd(rho0):
    coarse = rates.dLmax_squared(30., 30., rho0)
    fine = rates.dLmax_squared(30., 30., rho0, n_e=8193)
    assert coarse == pytest.approx(fine, rel=1e-3)


def test_first_harmonic_is_included(monkeypatch):
    # Manufactured radiation in n=1 only: the historical n=2 start returns zero.
    monkeypatch.setattr(rates, "g_OLeary_2009", lambda n, e: float(n == 1))
    monkeypatch.setattr(rates, "Sh_interp", lambda frequency: 1.)
    assert rates.dLmax_squared.py_func(30., 30., 20., n_e=65) > 0.


@pytest.mark.parametrize("loader", [
    "generate_dL2_tabulation", "get_dL2_tabulation",
    "generate_Vdet_cosmo_tabulation", "get_Vdet_cosmo_tabulation",
])
def test_finite_observation_tables_rejected_before_io(loader):
    with pytest.raises(ValueError, match="Tobs=0"):
        getattr(rates, loader)(Tobs=1.)


@pytest.mark.parametrize("e0,tobs", [(.9, .01), (.99, .01), (.999, .01)])
def test_supplied_table_cannot_ignore_observation_time(e0, tobs):
    with pytest.raises(ValueError, match="use direct evaluation"):
        rates.detector_dL2_redshifted(
            30., 30., 1., 20., e0, tobs, 0.,
            np.array([20., 100.]), np.array([8., 200.]), np.ones((2, 2)),
        )


def write_fake_dl2(path, value, **overrides):
    payload = dict(
        table_version=rates.DL2_TABLE_VERSION, detector_name="aLIGO_O4", Tobs=0.,
        Mtot_min=8., Mtot_max=200., Mtot_grid=np.array([8., 200.]),
        rho_grid=np.array([8., 100.]), dL2_grid=np.full((2, 2), value),
        **rates._detector_table_provenance(),
    )
    payload.update(overrides)
    np.savez(path, **payload)


@pytest.mark.parametrize("stale_metadata", [
    {"table_version": 3}, {"detector_model_version": "legacy"},
    {"detector_e0": .9}, {"detector_eccentricity_nodes": 100},
    {"detector_noise_sha256": "wrong-asd"}, {"Tobs": 1.},
])
def test_stale_distance_table_regenerated(tmp_path, monkeypatch, stale_metadata):
    path = tmp_path / "distance.npz"
    write_fake_dl2(path, 1., **stale_metadata)
    calls = []
    def regenerate(**kwargs):
        calls.append(kwargs)
        write_fake_dl2(path, 7.)
    monkeypatch.setattr(rates, "_DL2_CACHE", {})
    monkeypatch.setattr(rates, "set_detector_noise", lambda *a, **k: "aLIGO_O4")
    monkeypatch.setattr(rates, "dL2_tabulation_path", lambda **kwargs: path)
    monkeypatch.setattr(rates, "generate_dL2_tabulation", regenerate)
    result = rates.get_dL2_tabulation()
    np.testing.assert_array_equal(result[2], np.full((2, 2), 7.))
    assert len(calls) == 1
    rates.get_dL2_tabulation()
    assert len(calls) == 1


def test_old_cosmology_table_regenerated(tmp_path, monkeypatch):
    path = tmp_path / "volume.npz"
    def write(value, version):
        np.savez(path, table_version=version, detector_name="aLIGO_O4", Tobs=0.,
                 Mtot_source_min=8., Mtot_source_max=250., dL2_Mtot_z_max=400.,
                 Mtot_source_grid=np.array([8., 250.]), q_grid=np.array([.1, 1.]),
                 rho_grid=np.array([8., 100.]), Vdet_grid=np.full((2, 2, 2), value),
                 dLmax_grid=np.full((2, 2, 2), value),
                 **rates._detector_table_provenance())
    write(1., 2)
    monkeypatch.setattr(rates, "_VDET_COSMO_CACHE", {})
    monkeypatch.setattr(rates, "set_detector_noise", lambda *a, **k: "aLIGO_O4")
    monkeypatch.setattr(rates, "Vdet_cosmo_tabulation_path", lambda **kwargs: path)
    monkeypatch.setattr(rates, "generate_Vdet_cosmo_tabulation",
                        lambda **kwargs: write(7., rates.VDET_COSMO_TABLE_VERSION))
    np.testing.assert_array_equal(rates.get_Vdet_cosmo_tabulation()[3],
                                  np.full((2, 2, 2), 7.))


def test_small_table_generation_records_provenance(tmp_path, monkeypatch):
    path = tmp_path / "distance.npz"
    monkeypatch.setattr(rates, "set_detector_noise", lambda *a, **k: "aLIGO_O4")
    monkeypatch.setattr(rates, "precompute_dL2_grid",
                        lambda m1, m2, e0, rho, Tobs: np.full(len(rho), 7.))
    rates.generate_dL2_tabulation(n_M=2, n_rho=2, save_path=path)
    with np.load(path) as data:
        assert rates._detector_table_provenance_matches(data)
        assert int(data["table_version"]) == 4


@pytest.mark.parametrize("mass", [np.nextafter(8., 0.), np.nextafter(400., np.inf)])
def test_detector_table_endpoint_roundoff_uses_table(mass):
    grid = np.array([8., 400.])
    rho = np.array([8., 100.])
    result = rates.detector_dL2_redshifted(
        mass/2, mass/2, 1., 20., .99, 0., 0., grid, rho, np.ones((2, 2)))
    assert result == pytest.approx(1.)


def test_genuinely_out_of_range_detector_mass_uses_direct_evaluation(monkeypatch):
    monkeypatch.setattr(rates, "dLmax_squared", lambda *a, **k: 123.)
    result = rates.detector_dL2_redshifted.py_func(
        3.9, 3.9, 1., 20., .99, 0., 0., np.array([8., 400.]),
        np.array([8., 100.]), np.ones((2, 2)))
    assert result == 123.


def test_table_only_secondary_checks_the_redshifted_bracket():
    missing = (np.empty(0), np.empty(0))
    table = (np.array([60., 60.001]), np.array([8., 1.e4]), np.ones((2, 2)))
    args = (30., 30., 1., 20., .99, 0.)
    # At z=0 the table suffices. A cosmological reach calculation needs a
    # higher mass already at the first positive redshift of the bracket.
    assert rates.detection_volume_and_dLmax_Mpc(*args, False, *table, missing)[0] > 0.
    assert rates.detection_volume_and_dLmax_Mpc(*args, True, *table, missing) == (-1., -1.)
    wide = (np.array([55., 90.]), *table[1:])
    actual = rates.detection_volume_and_dLmax_Mpc(*args, True, *wide, missing)
    expected = rates.detection_volume_and_dLmax_Mpc(*args, True, *wide)
    assert actual == pytest.approx(expected) and actual[0] > 0.


@pytest.mark.parametrize("fixed", [False, True])
def test_unidentified_secondary_outside_table_rejects_entire_batch(fixed, rate_execution):
    from numba import get_num_threads, set_num_threads
    from rate_numerics import seed_monte_carlo

    rho = np.array([8., 1.e4])
    primary = (np.array([8., 400.]), rho, np.full((2, 2), 1.e4))
    uncovered = (np.array([1., 2.]), rho, np.ones((2, 2)))
    options = dict(dL2_tab_data=primary, dL2_tab_data_et=uncovered,
                   n_batches=2, cosmological_volume=False)
    previous = get_num_threads()
    try:
        set_num_threads(1)
        seed_monte_carlo(237)
        with pytest.raises(ValueError, match="Specify detector_et"):
            if fixed:
                rates.detection_rate_Mtot_q(45., .8, n=4096, **options)
            else:
                rates.detection_rate_tot(n=400, **options)
    finally:
        set_num_threads(previous)


def test_named_noise_is_used_for_out_of_table_distance(monkeypatch):
    def reject_recompile():
        pytest.fail("The population kernels take runtime detector arrays")

    for kernel in (rates._detection_rate_tot_single, rates._detection_rate_Mtot_q_single):
        monkeypatch.setattr(kernel, "recompile", reject_recompile)
    m_grid = np.array([8., 50.])
    r_grid = np.array([8., 200.])
    o4_table = (m_grid, r_grid, np.ones((2, 2)))
    design_table = (m_grid, r_grid, np.ones((2, 2)))
    monkeypatch.setattr(rates, "_DL2_CACHE", {
        ("aLIGO_O4",): o4_table, ("aLIGO_DESIGN",): design_table,
    })
    args = (30., 30., 1., 20., .99, 0., 0.)
    old_detector = rates.DETECTOR_NAME
    try:
        rates.set_detector_noise("aLIGO_O4")
        active_o4 = rates._fallback_detector_asd(None, None, None)
        expected_o4 = rates.detector_dL2_redshifted(*args, *o4_table)
        rates.set_detector_noise("aLIGO_DESIGN")
        active_design = rates._fallback_detector_asd(None, None, None)
        expected_design = rates.detector_dL2_redshifted(*args, *design_table)
        assert expected_o4 > 0 and expected_design > 0
        assert expected_design != pytest.approx(expected_o4)
        for table, expected, active in ((o4_table, expected_o4, active_o4),
                                        (design_table, expected_design, active_design)):
            asd = rates._fallback_detector_asd(None, table, None)
            for curve, saved in zip(asd, active, strict=True):
                np.testing.assert_array_equal(curve, saved)
            actual = rates.detector_dL2_redshifted(*args, *table, asd)
            assert actual == pytest.approx(expected, rel=1e-12)
    finally:
        rates.set_detector_noise(old_detector)


@pytest.mark.parametrize("kind", ["distance", "volume"])
@pytest.mark.parametrize("state", ["missing", "stale", "valid"])
def test_detector_load_only_mode_never_generates(tmp_path, monkeypatch, kind, state):
    """Laptop examples must fail promptly instead of launching table generation."""
    path = tmp_path / "table.npz"
    if kind == "distance":
        loader = rates.get_dL2_tabulation
        monkeypatch.setattr(rates, "_DL2_CACHE", {})
        path_name, generator = "dL2_tabulation_path", "generate_dL2_tabulation"
        if state != "missing":
            write_fake_dl2(path, 7., table_version=0 if state == "stale" else rates.DL2_TABLE_VERSION)
    else:
        loader = rates.get_Vdet_cosmo_tabulation
        monkeypatch.setattr(rates, "_VDET_COSMO_CACHE", {})
        path_name, generator = "Vdet_cosmo_tabulation_path", "generate_Vdet_cosmo_tabulation"
        if state != "missing":
            np.savez(path, table_version=0 if state == "stale" else rates.VDET_COSMO_TABLE_VERSION,
                     detector_name="aLIGO_O4", Tobs=0., Mtot_source_min=8., Mtot_source_max=250.,
                     dL2_Mtot_z_max=400., Mtot_source_grid=[8., 250.], q_grid=[.1, 1.],
                     rho_grid=[8., 100.], Vdet_grid=np.full((2, 2, 2), 7.),
                     dLmax_grid=np.full((2, 2, 2), 7.), **rates._detector_table_provenance())
    monkeypatch.setattr(rates, path_name, lambda **kwargs: path)
    monkeypatch.setattr(rates, generator, lambda **kwargs: pytest.fail("Load-only mode attempted generation"))
    before = path.read_bytes() if path.exists() else None
    if state == "missing":
        with pytest.raises(FileNotFoundError, match="missing"):
            loader(allow_generate=False)
        assert not path.exists()
    elif state == "stale":
        with pytest.raises(ValueError, match="stale"):
            loader(allow_generate=False)
        assert path.read_bytes() == before
    else:
        result = loader(allow_generate=False)
        assert np.all(result[2 if kind == "distance" else 3] == 7.)
        assert path.read_bytes() == before

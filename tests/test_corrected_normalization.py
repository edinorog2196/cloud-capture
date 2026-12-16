"""Independent physical integrals and actual-production rate-measure checks."""

import pytest

import numpy as np
from scipy.integrate import quad
from scipy.special import beta as beta_function

import rate_numerics as numerics


@pytest.fixture
def rates():
    """Import the production driver only for tests opting into input tables."""
    import fast_rates
    return fast_rates


@pytest.mark.parametrize("beta", [0., .5, 1.-1e-11, 1., 1.+1e-11, 2.35, 4.])
@pytest.mark.requires_data
def test_mass_pdf_unit_integral_and_support(rates, beta):
    value = quad(lambda mass: rates._normalized_bh_mass_pdf(mass, beta, 5., 100.),
                 5., 100., epsabs=2e-13, epsrel=2e-13)[0]
    assert value == pytest.approx(1., abs=3e-13)
    assert rates._normalized_bh_mass_pdf(4.9, beta, 5., 100.) == 0.
    assert rates._normalized_bh_mass_pdf(100.1, beta, 5., 100.) == 0.
    if beta == 1.:
        assert rates._normalized_bh_mass_pdf(20., beta, 5., 100.) == pytest.approx(
            1/(20*np.log(100/5)), rel=2e-14)


@pytest.mark.parametrize("alpha", [1.5, 1.525, 1.75, 2., 2.7, 3.])
def test_vector_velocity_density_normalizes_with_three_dimensional_measure(alpha):
    integral = quad(lambda v: 4*np.pi*v*v*(1-v*v)**(alpha-1.5),
                    0., 1., epsabs=2e-12)[0]
    assert numerics.velocity_normalization(alpha)*integral == pytest.approx(1., abs=3e-12)


@pytest.mark.parametrize("alpha", [1.5, 2., 3.-1e-10, 3., 3.+1e-10, 3.5])
def test_radial_density_normalizes_on_its_own_support(alpha):
    rmin, rmax = 200., 3e7
    # Integrate in physical log radius rather than mirroring the closed form.
    integral = quad(lambda log_r: 4*np.pi*np.exp((3-alpha)*log_r),
                    np.log(rmin), np.log(rmax), epsabs=1e-10)[0]
    assert numerics.radial_normalization(alpha, rmin, rmax)*integral == pytest.approx(1., rel=3e-13)
    if alpha == 3.:
        assert numerics.radial_normalization(alpha, rmin, rmax) == pytest.approx(
            1/(4*np.pi*np.log(rmax/rmin)), rel=2e-15)


@pytest.mark.parametrize("p1,p2", [(0.,0.), (.025,.025), (.025,.5),
                                  (.7,.035), (.5,.5), (1.5,.025), (1.5,1.5)])
def test_relative_speed_density_unit_integral_and_exchange(p1, p2):
    integral = quad(lambda u: numerics.relative_speed_pdf(u,p1,p2),
                    0., 2., points=[1.], epsabs=1e-10, epsrel=1e-10)[0]
    assert integral == pytest.approx(1., abs=3e-9)
    for speed in [0., 1e-9, 1e-7, .01, .3, 1., 1.7, 2.-1e-9, 2.]:
        value = numerics.relative_speed_pdf(speed,p1,p2)
        assert value >= 0
        assert value == numerics.relative_speed_pdf(speed,p2,p1)
    assert numerics.relative_speed_pdf(0.,p1,p2) == 0.
    assert numerics.relative_speed_pdf(2.,p1,p2) == 0.


def test_uniform_velocity_ball_exact_relative_speed_distribution():
    # The overlap volume of two unit balls gives an independent closed form.
    for speed in np.r_[0.,np.geomspace(1e-10,.1,15),np.linspace(.1,1.9,20),2.-1e-9,2.]:
        expected = 3/16*speed**2*(2-speed)**2*(speed+4)
        assert numerics.relative_speed_pdf(speed,0.,0.) == pytest.approx(expected, rel=2e-12, abs=1e-30)


@pytest.mark.parametrize("p1,p2", [(.025,.025), (.5,.1), (1.5,.025)])
def test_relative_speed_small_speed_limit_from_velocity_overlap(p1,p2):
    # P(u)/u^2 -> 4*pi*integral f1(v)f2(v) d^3v. Evaluate with a beta
    # integral independently of the relative-speed quadrature.
    overlap = (numerics.velocity_normalization(1.5+p1)
               * numerics.velocity_normalization(1.5+p2)
               * 2*np.pi*beta_function(1.5,1+p1+p2))
    speed = 1e-9
    assert numerics.relative_speed_pdf(speed,p1,p2)/speed**2 == pytest.approx(
        4*np.pi*overlap, rel=2e-8)


@pytest.mark.parametrize("speed,p1,p2", [(.05,.025,.5),(.7,.1,.3),
                                        (1.,.7,.035),(1.8,1.5,.025)])
def test_speed_convolution_matches_independent_adaptive_integral(speed,p1,p2):
    # Signed-x expression evaluated by adaptive quadrature: different domain
    # and numerical method from the production positive-domain endpoint maps.
    integral = quad(lambda x: x*max(0.,1-x*x)**p1
                    * max(0.,1-(x-speed)**2)**(p2+1),speed-1.,1.,
                    epsabs=1e-14,epsrel=1e-11,limit=200)[0]
    expected = 4*np.pi**2*speed/(p2+1)*integral
    assert numerics.relative_speed_kernel(speed,p1,p2) == pytest.approx(expected, rel=2e-9)


@pytest.mark.parametrize("p0", [0., .5, 1.5])
@pytest.mark.requires_data
def test_actual_total_and_fixed_kernels_count_same_unordered_pair(rates, monkeypatch,p0):
    primary, secondary = 70., 21.
    mass_min, mass_max = 5., 100.
    draw = iter([primary,secondary])
    monkeypatch.setattr(np.random,"uniform",lambda low=0.,high=1.,size=None:
                        next(draw,(low+high)/2))
    kwargs = dict(n=1,beta=1.,p0=p0,detection_volume=False,cloud=False,
                  MBH_MIN=mass_min,MBH_MAX=mass_max)
    total,_ = rates._detection_rate_tot_single.py_func(**kwargs)
    fixed = rates._detection_rate_Mtot_q_single.py_func(
        primary+secondary,secondary/primary,**kwargs)
    initial_J = primary**2/(primary+secondary)
    inverse_mass_proposal = (mass_max-mass_min)*(primary-mass_min)
    assert total.rate_merger > 0
    assert total.rate_merger/inverse_mass_proposal == pytest.approx(
        fixed.rate_merger/initial_J,rel=2e-12)


@pytest.mark.requires_data
def test_actual_fixed_kernel_keeps_alpha_three_shell(rates, monkeypatch):
    monkeypatch.setattr(np.random,"uniform",lambda low=0.,high=1.,size=None:(low+high)/2)
    kwargs = dict(n=1,beta=1.,detection_volume=False,cloud=False,MBH_MAX=100.)
    central = rates._detection_rate_Mtot_q_single.py_func(180.,.8,p0=1.5,**kwargs).rate_merger
    nearby = [rates._detection_rate_Mtot_q_single.py_func(180.,.8,p0=1.5+delta,**kwargs).rate_merger
              for delta in [-1e-8,1e-8]]
    assert central > 0
    np.testing.assert_allclose(nearby,central,rtol=1e-6)


@pytest.mark.parametrize("kind", ["total", "fixed"])
@pytest.mark.requires_data
def test_actual_kernels_use_each_populations_own_radial_support(rates, monkeypatch,kind):
    primary, secondary = 70., 21.
    draws = iter([primary,secondary] if kind == "total" else [])
    monkeypatch.setattr(np.random,"uniform",lambda low=0.,high=1.,size=None:
                        next(draws,(low+high)/2))
    calls = []
    def record(alpha, rmin, rmax):
        calls.append((alpha,rmin,rmax))
        return numerics.radial_normalization(alpha,rmin,rmax)
    monkeypatch.setattr(rates,"radial_normalization",record)
    kwargs = dict(n=1,beta=1.,p0=.5,detection_volume=False,cloud=False,MBH_MAX=100.)
    if kind == "total":
        rates._detection_rate_tot_single.py_func(**kwargs)
    else:
        rates._detection_rate_Mtot_q_single.py_func(primary+secondary,secondary/primary,**kwargs)
    host = (rates.MSMBH_MIN+rates.MSMBH_MAX)/2
    expected = [rates._r_min_over_rG_SMBH_numba(
        mass,host,rates.R_MAX_MODEL_POWER_LAW,rates.R_INFL_A_DEFAULT,rates.R_INFL_B_DEFAULT)
        for mass in [primary,secondary]]
    assert len(calls) == 2
    np.testing.assert_allclose([c[1] for c in calls],expected,rtol=1e-13)
    assert calls[0][1] != calls[1][1]


@pytest.mark.requires_data
@pytest.mark.slow
def test_numba_compiles_corrected_helpers_in_both_production_kernels(rates):
    # A compiled call catches unsupported helper operations or import binding.
    kwargs = dict(n=2,beta=1.,p0=.5,detection_volume=False,cloud=False,MBH_MAX=100.)
    fixed = rates._detection_rate_Mtot_q_single(90.,.5,**kwargs)
    total,catalog = rates._detection_rate_tot_single(collect_samples=True,**kwargs)
    assert np.isfinite(fixed.rate_merger) and fixed.rate_merger >= 0
    assert np.isfinite(total.rate_merger) and total.rate_merger >= 0
    assert catalog.shape[0] == 2
    assert rates._detection_rate_Mtot_q_single.nopython_signatures
    assert rates._detection_rate_tot_single.nopython_signatures

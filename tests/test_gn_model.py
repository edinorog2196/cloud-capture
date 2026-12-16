"""Physics and numerical invariants of the independent GN capture integrator."""
import numpy as np
import pytest
from pathlib import Path
import sys
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from gn_model import (
    GNConfig, capture_pericenter_width, normalized_mass_pdf,
    relative_speed_pdf, scan_rates, velocity_normalization,
)


@pytest.mark.parametrize("beta", [0.0, 1.0-1e-9, 1.0, 1.0+1e-9, 3.0])
def test_mass_pdf_normalized_and_bounded(beta):
    integral = quad(lambda m: normalized_mass_pdf(m,beta,5,100),5,100)[0]
    assert integral == pytest.approx(1, abs=2e-10)
    assert normalized_mass_pdf(4,beta,5,100) == 0
    assert normalized_mass_pdf(101,beta,5,100) == 0


def test_beta_one_continuity():
    m = np.geomspace(5,100,50)
    expected = 1/(m*np.log(20))
    for beta in [1-1e-10,1,1+1e-10]:
        np.testing.assert_allclose(normalized_mass_pdf(m,beta,5,100),expected,rtol=2e-10)


@pytest.mark.parametrize("alpha", [1.5,1.75,2.0])
def test_velocity_density_has_unit_three_dimensional_integral(alpha):
    integral = quad(lambda v: 4*np.pi*v*v*(1-v*v)**(alpha-1.5),0,1)[0]
    assert velocity_normalization(alpha)*integral == pytest.approx(1,rel=1e-9)
    assert velocity_normalization(alpha,"legacy")*integral == pytest.approx(
        (2*alpha-1)/(alpha-1)**2,rel=1e-9)


@pytest.mark.parametrize("p1,p2", [(0,0),(.1,.5),(.5,.2)])
def test_relative_speed_pdf_normalization_and_exchange_symmetry(p1,p2):
    u = np.linspace(0,2,801)
    pdf = relative_speed_pdf(u,p1,p2,nodes=96)
    assert np.all(pdf >= 0)
    assert np.trapezoid(pdf,u) == pytest.approx(1,rel=2e-5)
    np.testing.assert_allclose(pdf,relative_speed_pdf(u,p2,p1,nodes=96),rtol=1e-4,atol=1e-5)


def test_relative_speed_matches_uniform_sphere_analytic_distribution():
    # Exact overlap volume of two unit velocity balls (p1=p2=0).
    u = np.linspace(0,2,101)
    expected = 3*u*u*(1-3*u/4+u**3/16)
    np.testing.assert_allclose(relative_speed_pdf(u,0,0,nodes=16),expected,
                               atol=2e-14,rtol=2e-13)


@pytest.mark.parametrize("speed,eta", [(1e-5,.25),(.001,.1),(.01,.2),(.2,.25)])
def test_analytic_pericenter_matches_capture_condition(speed,eta):
    # Invert the original velocity boundary and integrate its indicator.
    boundary = .5*(340*np.pi/3*eta)**(2/7)*speed**(-4/7)
    numerical = quad(lambda rho: float(speed <= (
        .5*(340*np.pi/3*eta)**(2/7)/rho)**(7/4)),8,1e4,
        points=[boundary] if 8 < boundary < 1e4 else None)[0]
    assert capture_pericenter_width(speed,eta) == pytest.approx(numerical,abs=1e-8)


def test_scan_reproducible_subsets_thresholds_and_scaling():
    first = scan_rates([0,1,3],[40,100],power=9,scrambles=3,velocity_nodes=32,seed=4)
    second = scan_rates([0,1,3],[40,100],power=9,scrambles=3,velocity_nodes=32,seed=4,
                        config=GNConfig(xi=15))
    assert np.all(np.isfinite(first.rates)) and np.all(first.rates >= 0)
    assert np.all(first.stderr >= 0)
    assert np.all(first.rates[...,1] <= first.rates[...,0])
    assert np.all(first.rates[...,2] <= first.rates[...,0])
    assert np.all(first.rates[...,3] <= first.rates[...,1])
    assert np.all(first.rates[...,3] <= first.rates[...,2])
    assert np.all(first.rates[:,:,0,1] == 0)
    assert np.all(first.rates[1] >= first.rates[0])
    np.testing.assert_allclose(second.rates,2*first.rates,rtol=3e-14)


def test_legacy_reference_and_resolution_convergence():
    # Independent archived S9 Monte Carlo, 1e6 points, with quoted MC errors.
    archived = np.array([1.6087237314,1.2587047494,.4338943098])
    archived_sigma = np.array([.079752638,.077735178,.038514426])
    low = scan_rates([1],[100],power=11,scrambles=4,velocity_nodes=48,seed=9)
    high = scan_rates([1],[100],power=13,scrambles=4,velocity_nodes=96,seed=19)
    assert np.all(np.abs(high.rates[1,0,0,:3]-archived) < 4*archived_sigma)
    difference = np.abs(low.rates-high.rates)
    tolerance = 5*np.hypot(low.stderr,high.stderr)+.01*high.rates
    assert np.all(difference <= tolerance)


def test_invalid_configuration_rejected():
    with pytest.raises(ValueError):
        GNConfig(p0=1.5)
    with pytest.raises(ValueError):
        scan_rates([1],[4],power=4,scrambles=2)


def test_observational_windows_are_applied_to_both_mass_and_q():
    result = scan_rates([1],[40,100],power=9,scrambles=3,velocity_nodes=32,
        regions={"restricted":(50,76,.15,.3), "empty":(101,200,0,1)})
    assert result.channels[-2:] == ("restricted","empty")
    assert np.all(result.rates[...,4] <= result.rates[...,3])
    assert np.all(result.rates[...,5] == 0)
    with pytest.raises(ValueError):
        scan_rates([1],[100],regions={"total":(0,100,0,1)})
    with pytest.raises(ValueError):
        scan_rates([1],[100],regions={"bad":(100,50,0,1)})


def test_custom_cuts_appear_in_channel_names():
    result = scan_rates([1], [100], power=9, scrambles=2, velocity_nodes=16,
        config=GNConfig(primary_cut=60., q_cut=.25),
        regions={"explicit": (60., np.inf, 0., .25)})
    assert result.channels == ("total", "m1_gt60", "q_lt025", "joint", "explicit")
    np.testing.assert_array_equal(result.rates[..., 3], result.rates[..., 4])


def test_rasskazov_population_limits_and_mass_dependence():
    from gn_model import rasskazov_zeta
    for H in [1e5, 4.3e6, 1e7]:
        radius = 10**1.601*(H/1e8)**.75
        values = [rasskazov_zeta(m,H,radius) for m in [5,20,100,200]]
        assert np.all(np.diff(values)>0)
        assert np.all((np.array(values)>1)&(np.array(values)<8.5))
        assert rasskazov_zeta(10,H,radius,0)==1
    assert rasskazov_zeta(10,4e6,3,3.8)==pytest.approx(1+7.5*(1-2.016**(-.1308)))


def test_rasskazov_pair_normalization_and_enhancement():
    options=dict(power=9,scrambles=3,velocity_nodes=32,seed=38)
    fixed=scan_rates([0,1,3],[40,100],**options)
    initial=scan_rates([0,1,3],[40,100],config=GNConfig(population='rasskazov',accumulation_time_gyr=0),**options)
    accumulated=scan_rates([0,1,3],[40,100],config=GNConfig(population='rasskazov'),**options)
    np.testing.assert_allclose(initial.replicate_rates,1.2298**2*fixed.replicate_rates,rtol=1e-13)
    assert np.all(accumulated.rates>=initial.rates)
    assert np.all(accumulated.rates<=8.5**2*initial.rates)
    # Mass dependence means a single amplitude cannot replace the population change.
    ratios=accumulated.rates[0,:,1,:]/initial.rates[0,:,1,:]
    assert np.ptp(ratios)>0.1
    for kwargs in [dict(population='bad'),dict(accumulation_time_gyr=-1),dict(accumulation_time_gyr=np.nan)]:
        with pytest.raises(ValueError):GNConfig(**kwargs)

"""Physical initial-measure and cloud-state invariants in actual kernel bodies."""

import pytest

pytestmark = pytest.mark.requires_data
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fast_rates as f


def run_evolved_pair(monkeypatch, m1=60., m2=30., shrink=.9, qc=.01,
                     valid=True, alpha_override=None, qmax=2.,
                     allow_invalid=False, allow_q=False):
    """Controlled trajectories isolate mass measures, not astrophysical biases."""
    monkeypatch.setattr(f, 'alpha_f', lambda mu, mass: .002*mass)
    monkeypatch.setattr(f, 'Mbh_f', lambda alpha, mu: alpha/.002)
    monkeypatch.setattr(f, 'sample_initial_spin', lambda *args: .8)
    monkeypatch.setattr(f, 'sample_BH_age', lambda *args: 1e9)
    monkeypatch.setattr(f, 'sample_inclination_row', lambda *args: 0)
    # Keep the actual response body, avoiding JIT capture of patched samplers.
    monkeypatch.setattr(f, 'cloud_wbar_max_phys', f.cloud_wbar_max_phys.py_func)
    monkeypatch.setattr(f, '_cloud_evolution_at_age', lambda age, mu, alpha, *args:
        (qc, 0., shrink*alpha if alpha_override is None else alpha_override, .3, valid))
    yp = np.array([1e-8, 1e6])
    response = (np.array([.001, qmax]), [np.array([yp, [0., 0.]]) for _ in range(2)],
                np.array([0.]), .1)
    axis = np.array([0.]); cube = np.zeros((1, 1, 1, 1))
    state = (axis,axis,axis,axis,cube,axis,cube,1e-30,axis,cube,cube,1)
    common = dict(n=1,beta=1.,p0=.5,xi=3.,detection_volume=False,cloud=True,
                  cloud_tab_data=response,cloud_qc_tab_data=state,integrate_spins=True,
                  MBH_MIN=5.,MBH_MAX=100.,cloud_inclinations=np.array([0.]))
    common.update(allow_invalid_cloud_state=allow_invalid,
                  allow_cloud_q_extrapolation=allow_q)
    calls = []
    original_pdf = f._normalized_bh_mass_pdf
    def traced_pdf(mass, *args):
        calls.append(mass)
        return original_pdf(mass, *args)
    monkeypatch.setattr(f, '_normalized_bh_mass_pdf', traced_pdf)
    draws = [m1, m2]
    monkeypatch.setattr(np.random, 'uniform', lambda lo=0.,hi=1.,size=None:
                        draws.pop(0) if draws else (lo+hi)/2)
    total, catalog = f._detection_rate_tot_single.py_func(collect_samples=True, **common)
    fixed = f._detection_rate_Mtot_q_single.py_func(m1+m2,m2/m1,**common)
    return total, fixed, dict(zip(f.DETECTION_SAMPLE_FIELDS,catalog[0])), calls


@pytest.mark.parametrize('shrink',[1.,.9,.7])
def test_initial_probability_and_coordinate_measures(monkeypatch,shrink):
    total,fixed,sample,calls=run_evolved_pair(monkeypatch,shrink=shrink)
    initial_J=60**2/(60+30)
    triangle_proposal=95*(60-5)
    assert total.rate_merger > 0
    assert total.rate_merger/triangle_proposal == pytest.approx(
        fixed.rate_merger/initial_J,rel=2e-12)
    assert calls == [60.,30.,60.,30.]
    assert sample['cloud_host_mass'] == pytest.approx(60*shrink)
    assert sample['M1_initial']==60
    assert sample['M2_initial']==30


def test_ordering_preserves_cloud_host_identity(monkeypatch):
    total,fixed,sample,_=run_evolved_pair(monkeypatch,m1=51.,m2=50.5)
    assert sample['cloud_host_mass']==pytest.approx(45.9)
    assert sample['cloud_host_q']==pytest.approx(50.5/45.9)
    assert sample['M1']==50.5
    assert sample['M2']==pytest.approx(45.9)
    assert sample['q']==pytest.approx(45.9/50.5)
    assert sample['valid']==1
    assert sample['m1_gt50']==1
    assert total.m1_gt50_rate_merger==total.rate_merger
    assert fixed.m1_gt50_rate_merger==fixed.rate_merger


@pytest.mark.parametrize('qc,alpha_override,host',[(0.,None,54.),(.01,.004,2.)])
def test_mass_evolution_survives_cloud_response_gates(monkeypatch,qc,alpha_override,host):
    _,_,sample,calls=run_evolved_pair(monkeypatch,qc=qc,alpha_override=alpha_override)
    assert sample['cloud_host_mass']==pytest.approx(host)
    assert sample['M1']==max(host,30.)
    assert calls==[60.,30.,60.,30.]


def test_initial_cutoff_does_not_clip_valid_evolved_mass(monkeypatch):
    total,_,sample,calls=run_evolved_pair(monkeypatch,m1=5.2,m2=5.1)
    assert sample['cloud_host_mass']==pytest.approx(4.68)
    assert total.rate_merger>0
    assert calls==pytest.approx([5.2,5.1,5.2,5.1],rel=1e-14)


def test_no_silent_missing_state_fallback(monkeypatch):
    with pytest.raises(ValueError,match='Invalid cloud evolution state'):
        run_evolved_pair(monkeypatch,valid=False)


def test_no_silent_response_extrapolation(monkeypatch):
    with pytest.raises(ValueError,match='outside response-table coverage'):
        run_evolved_pair(monkeypatch,m1=60.,m2=59.,qmax=1.)


def test_explicit_benchmark_fallback_is_flagged(monkeypatch):
    total,fixed,sample,calls=run_evolved_pair(monkeypatch,valid=False,allow_invalid=True)
    assert total.rate_merger>0 and fixed.rate_merger>0
    assert sample['cloud_host_mass']==60.
    assert sample['cloud_state_fallback']==1
    assert sample['qc1']==0
    assert sample['cloud_chi1_current']==.8
    assert sample['cloud_mode_1']==0
    assert calls==[60.,30.,60.,30.]


@pytest.mark.parametrize('alpha_now',[np.nan,np.inf,0.,-.002])
def test_malformed_evolved_mass_uses_requested_fallback_in_both_kernels(monkeypatch,alpha_now):
    # An interpolator claiming validity must not make an unusable evolved
    # mass silently lose its Monte Carlo weight under the gw_only policy.
    total,fixed,sample,calls=run_evolved_pair(
        monkeypatch,valid=True,alpha_override=alpha_now,allow_invalid=True)
    assert np.all(np.isfinite(total)) and np.all(np.isfinite(fixed))
    assert total.rate_merger>0. and fixed.rate_merger>0.
    assert sample['cloud_host_mass']==60.
    assert sample['cloud_state_fallback']==1
    assert sample['cloud_response_q_extrapolated']==0
    assert sample['cloud_alpha1_current']==sample['cloud_alpha1']
    assert sample['cloud_chi1_current']==.8
    assert sample['qc1']==0. and sample['cloud_mode_1']==0.
    assert sample['wbar_max_phys']==pytest.approx(sample['wmax_GW']/sample['vmax'])
    assert calls==[60.,30.,60.,30.]


def test_explicit_benchmark_q_boundary_is_flagged(monkeypatch):
    total,fixed,sample,_=run_evolved_pair(monkeypatch,m1=60.,m2=59.,qmax=1.,allow_q=True)
    assert total.rate_merger>0 and fixed.rate_merger>0
    assert sample['cloud_response_q_extrapolated']==1
    assert sample['cloud_host_q']>1 and sample['q']<1


def test_eccentric_volume_is_observer_frame():
    full=f.time_dilated_comoving_volume_lcdm_Mpc3(1.)
    wanted=f.time_dilated_comoving_volume_lcdm_Mpc3(.5)
    assert f.eccentric_detection_volume(full,15.,10.,True,True)==pytest.approx(wanted)
    assert f.eccentric_detection_volume(full,9.,10.,True,True)==0
    assert f.eccentric_detection_volume(full,15.,10.,False,True)==full
    assert f.eccentric_detection_volume(1.,15.,10.,True,False)==1


def test_wen_frequency_from_semimajor_axis():
    e=.3; rho=40.; mass=60.
    a_seconds=f.GN_KM_MSUN*mass/f.CLIGHT*rho/(1-e)
    mass_seconds=f.GN_KM_MSUN*mass/f.CLIGHT
    reference=np.sqrt(mass_seconds)*(1+e)**1.1954/(np.pi*(a_seconds*(1-e*e))**1.5)
    assert f.peak_frequency_wen_source(mass,rho,e)==pytest.approx(reference,rel=1e-13)


def test_one_batch_has_unestimated_uncertainty():
    nfields=len(f.DetectionRateResult._fields)
    result=f._summarize_rate_batches([f.DetectionRateResult(*np.ones(nfields))],10)
    assert np.all(np.isnan(result.stderr))
    assert np.all(np.isnan(result.batch_std))


@pytest.mark.parametrize('kwargs',[{'q':2.},{'e0':.05},{'xi':np.nan}])
def test_invalid_fixed_conventions_are_rejected(kwargs):
    args=dict(Mtot=60.,q=.5,n=2,n_batches=2,detection_volume=False)
    args.update(kwargs)
    with pytest.raises(ValueError):f.detection_rate_Mtot_q(**args)


def test_cached_detector_tables_reject_finite_observation_window():
    table=(np.array([1.,1e4]),np.array([8.,1e4]),np.ones((2,2)))
    with pytest.raises(ValueError,match='Tobs=0'):
        f.detection_rate_tot_legacy(n=2,n_batches=2,e0=.9,Tobs=1.,dL2_tab_data=table)

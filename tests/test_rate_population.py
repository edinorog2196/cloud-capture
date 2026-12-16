import pytest

pytestmark = pytest.mark.requires_data
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.integrate import quad

import fast_rates as rates
import rate_population as population
import run_detection_rate_task as runner


def test_perturber_density_matches_independent_mass_integral():
    host = 4.3e6
    outer = rates.r_max_over_rG_SMBH(host)
    radius = .01 * outer
    rg = rates.GN_PC_MSUN * host
    for model in ('fixed', 'rasskazov'):
        def integrand(mass):
            inner = rates.r_min_over_rG_SMBH(mass, host)
            alpha = 1.5 + .5 * mass / 100
            spatial = ((3-alpha) / (4*np.pi*(outer**(3-alpha)-inner**(3-alpha)))
                       * radius**(-alpha) / rg**3)
            abundance = 2e4 * host / 4.3e6
            if model == 'rasskazov':
                abundance = 2*.00286*host*population.migration_zeta(mass, host, outer*rg)
            return abundance * spatial / (mass*np.log(100/5))
        expected = quad(integrand, 5, 100, epsrel=1e-7)[0]
        actual = rates.bh_perturber_number_density(radius, host, population_model=model)
        assert actual == pytest.approx(expected, rel=2e-4)


def test_perturber_density_has_single_abundance_factor_and_radial_support():
    hosts = np.array([1e5, 4.3e6, 1e7])
    radii = .1 * rates.r_max_over_rG_SMBH(hosts)
    fixed = rates.bh_perturber_number_density(radii, hosts, population_model='fixed')
    initial = rates.bh_perturber_number_density(radii, hosts, population_age_gyr=0)
    migrated = rates.bh_perturber_number_density(radii, hosts)
    np.testing.assert_allclose(initial/fixed, 2*.00286*4.3e6/2e4, rtol=1e-12)
    assert np.all(migrated > initial)
    np.testing.assert_array_equal(
        rates.bh_perturber_number_density(2*rates.r_max_over_rG_SMBH(hosts), hosts), 0)
    np.testing.assert_array_equal(
        rates.bh_perturber_number_density(.5*rates.r_min_over_rG_SMBH(5., hosts), hosts), 0)


def test_perturber_density_volume_integral_recovers_migrated_abundance():
    # Integrate every normalized radial cusp over its actual support, including
    # the alpha=3 limit. This also checks the pc^-3 conversion independently.
    host = 1e6
    rg = rates.GN_PC_MSUN*host
    outer = rates.r_max_over_rG_SMBH(host)
    masses = np.geomspace(5., 100., 5)
    inner = rates.r_min_over_rG_SMBH(masses, host)
    edges = np.r_[inner, outer]
    total = sum(quad(
        lambda log_r: 4*np.pi*(rg*np.exp(log_r))**3
        * rates.bh_perturber_number_density(np.exp(log_r), host, n_mass=5, p0=1.5),
        np.log(lo), np.log(hi), epsrel=1e-8)[0]
        for lo, hi in zip(edges[:-1], edges[1:]))
    pdf = 1/(masses*np.log(20.))
    zeta = np.array([population.migration_zeta(m, host, outer*rg) for m in masses])
    expected = 2*.00286*host*np.trapezoid(pdf*zeta, masses)/np.trapezoid(pdf, masses)
    assert total == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize('mass,host,radius', [(5.,1e5,.224),(40.,4.3e6,3.768),(100.,1e7,7.14)])
def test_migration_solves_orbital_decay_equation(mass,host,radius):
    zeta=population.migration_zeta(mass,host,radius)
    x=(1-(zeta-1)/7.5)**(-5)
    elapsed=quad(lambda t:t**.7*(6-5*t**(-.2))**1.5,1,x,epsabs=1e-11)[0]
    expected=12/(3.8*(mass/10)**-1*(radius/3)**1.5*(host/4e6)**.5)
    assert elapsed == pytest.approx(expected,rel=8e-6)
    assert 1 < zeta < 8.5
    assert population.migration_zeta(mass,host,radius,0)==1


@pytest.mark.parametrize('kwargs', [dict(model='bad'),dict(age_gyr=-1),dict(k=0),dict(k=np.nan)])
def test_invalid_population_options(kwargs):
    options=dict(model='rasskazov',age_gyr=12,k=.00286);options.update(kwargs)
    with pytest.raises(ValueError):population.prepare_population(**options)


def controlled_total(monkeypatch,model,age=12):
    draws=iter([70.,21.])
    monkeypatch.setattr(np.random,'uniform',lambda low=0.,high=1.,size=None:next(draws,(low+high)/2))
    return rates._detection_rate_tot_single.py_func(
        n=1,beta=1,MBH_MAX=100,detection_volume=False,cloud=False,
        collect_samples=True,population_model=model,population_age_gyr=age)


def test_production_all_rates_weighted_once_acceptance_unchanged(monkeypatch):
    fixed,samples=controlled_total(monkeypatch,0)
    migrated,other=controlled_total(monkeypatch,1)
    host=(rates.MSMBH_MIN+rates.MSMBH_MAX)/2
    r0=10**rates.R_INFL_B_DEFAULT*(host/1e8)**rates.R_INFL_A_DEFAULT
    factor=population.population_pair_weight(70.,21.,host,r0,1)
    assert factor>1 and fixed.rate_merger>0
    for name,old,new in zip(fixed._fields,fixed,migrated):
        assert new==pytest.approx(old if 'acceptance' in name else old*factor,rel=1e-12)
    zero,_=controlled_total(monkeypatch,1,age=0)
    assert zero.rate_merger/fixed.rate_merger==pytest.approx((2*.00286*4.3e6/2e4)**2)
    assert migrated.rate_merger/fixed.rate_merger==pytest.approx(factor)


def test_cloud_evolution_uses_initial_masses_for_population(monkeypatch):
    from test_corrected_population import run_evolved_pair
    calls=[]
    original=population.population_pair_weight
    def trace(a,b,host,radius,model,age,k):
        calls.append((a,b,host,radius))
        return original(a,b,host,radius,1,age,k)
    monkeypatch.setattr(rates,'population_pair_weight',trace)
    total,fixed,sample,_=run_evolved_pair(monkeypatch,m1=51,m2=50.5)
    assert sample['cloud_host_mass']<sample['M1']
    assert [(a,b) for a,b,*_ in calls]==[(51.,50.5),(51.,50.5)]
    assert total.rate_merger/(95*46)==pytest.approx(fixed.rate_merger/(51**2/101.5))


def test_public_population_dispatch(python_rate_kernels):
    result=rates.detection_rate_tot_legacy(n=4,n_batches=2,detection_volume=False,
        population_model='rasskazov',MBH_MAX=100)
    assert result.n_samples==4
    assert np.all(np.isfinite(result.mean))
    result=rates.detection_rate_Mtot_q(90,.5,n=4,n_batches=2,detection_volume=False,
        population_model='rasskazov',MBH_MAX=100)
    assert np.all(np.isfinite(result.mean))


def test_resume_rejects_old_normalization_even_with_same_schema():
    mismatch=runner.existing_run_configuration_mismatches(
        {'schema_version':rates.DETECTION_RUN_SCHEMA_VERSION},
        n_samples=4,n_batches=2,detector='aLIGO_O4',mtot_source_max=250,dl2_mtot_z_max=400)
    assert 'rate_model_version' in mismatch
    assert 'population_model_version' in mismatch
    assert 'detector_model_version' in mismatch


def test_default_cluster_launch_is_o4_rasskazov_and_dry_only():
    root=Path(rates.__file__).parents[1]
    env=dict(os.environ,PROJECT=str(root),PYTHON=sys.executable,
             SUBMIT_DRY_RUN='1',TOTAL_TASKS='1',QC_REBUILD_MODEL='legacy')
    result=subprocess.run(['bash',str(root/'cluster/submit_detection_rate_scan.sh')],env=env,
                          check=True,text=True,capture_output=True)
    assert 'poprasskazov' in result.stdout
    assert 'no jobs submitted' in result.stdout
    env.update(DRY_RUN='1',TASK_ID='0')
    result=subprocess.run(['bash',str(root/'cluster/launch_detection_rates.slurm')],env=env,
                          check=True,text=True,capture_output=True)
    assert '--population-model rasskazov' in result.stdout
    assert '--et-detector none' in result.stdout
    assert '--r-infl-A 0.75' in result.stdout


def test_installed_detector_tables_match_manifest_and_versions():
    root=Path(rates.__file__).parents[1]
    import hashlib
    for row in json.loads((root/'data/input/detectors/manifest.json').read_text()):
        p=root/'data/input/detectors'/row['file']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
        with np.load(p) as data:
            assert str(data['detector_model_version'])==rates.DETECTOR_MODEL_VERSION
            assert int(data['table_version'])==(rates.DL2_TABLE_VERSION if p.name.startswith('dL2') else rates.VDET_COSMO_TABLE_VERSION)


def test_corrected_o4_tables_load_without_regeneration(monkeypatch):
    def reject(*args,**kwargs):
        raise AssertionError("Installed table unexpectedly requires regeneration")
    monkeypatch.setattr(rates,"generate_dL2_tabulation",reject)
    monkeypatch.setattr(rates,"generate_Vdet_cosmo_tabulation",reject)
    for e0 in (.9,.99,.999):
        d=rates.get_dL2_tabulation(detector="aLIGO_O4",Mtot_min=8.,Mtot_max=400.,e0=e0)
        v=rates.get_Vdet_cosmo_tabulation(detector="aLIGO_O4",Mtot_source_min=8.,
            Mtot_source_max=250.,dL2_Mtot_z_max=400.,e0=e0)
        assert d[0][0]<=8 and d[0][-1]>=400
        assert v[0][0]<=8 and v[0][-1]>=250
        assert np.all(np.isfinite(v[3])) and np.all(v[3]>=0)


def test_packer_rejects_mixed_population_runs(tmp_path):
    from detection_scan_summary import pack_detection_summary
    zero=rates.DetectionRateResult(*([0.]*len(rates.DetectionRateResult._fields)))
    estimate=rates.DetectionRateEstimate(zero,zero,zero,4,2,2)
    for i,model in enumerate(('fixed','rasskazov')):
        params=runner.bound_rate_parameters(dict(n=4,n_batches=2,population_model=model))
        runner.save_rate_only_run(tmp_path/f'run{i}',f'run{i}',estimate,params,overwrite=False)
    with pytest.raises(ValueError,match='mixed rate/population/detector'):
        pack_detection_summary(tmp_path,tmp_path/'summary.npz')

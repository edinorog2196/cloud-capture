"""Physical normalization and tagged legacy compatibility inside MC readers."""

import json

import pytest

pytestmark = pytest.mark.requires_data
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
import fast_rates as r
import cloud_qc as c
from core import mu_f
from data_io import save_s_table,RESPONSE_COORDINATE_FORMULA,RESPONSE_COORDINATE_NAME


def make_table(path,metadata=True,current_mass=False,model=None):
    parameters=np.array([[a,f,chi] for a in [.005,.2] for f in [1e15,1e19] for chi in [.01,.998]])
    results=np.empty((8,3,4))
    for i,(a,f,chi) in enumerate(parameters):
        results[i,:,0]=.01/(.8**2 if current_mass else 1.)
        results[i,:,1]=.002/(.8**2 if current_mass else 1.)
        results[i,:,2]=chi
        results[i,:,3]=a*.8
    payload=dict(parameter_table=parameters,mu_times=np.array([1e-8,1e8,1e30]),results=results,
        result_columns=np.array(['eps211','eps322','a_st','alpha']),valid_cases=np.ones(8,bool),Mbh_initial_reference=5.)
    if metadata:payload['eps_convention']='N/(G*M(t)^2)' if current_mass else 'N/(G*M_initial^2)'
    if model:payload.update(cloud_model=model,cloud_model_version=5 if model=="corrected" else 2)
    np.savez_compressed(path,**payload)
    return path


def query_payload(payload,alpha=.05,chi=.05):
    return r._cloud_evolution_at_age(1e9,mu_f(alpha,5.),alpha,1e19,chi,*payload[:11],bool(payload[11]))


def test_MC_reader_physical_qc_retains_initially_inactive_modes(tmp_path):
    filename=make_table(tmp_path/'physical.npz')
    payload=r.prepare_cloud_qc_tab_data(filename)
    assert len(payload)==12 and payload[-1]==1
    q1,q2,alpha_now,chi_now,ok=query_payload(payload)
    assert ok and q1>0  # chi=.05 is not initially SR for alpha=.05.
    assert q1==pytest.approx(.05*.01/.8,rel=2e-6)
    assert q2==pytest.approx(.05*.002/.8,rel=2e-6)
    assert alpha_now==pytest.approx(.8*.05,rel=2e-6)
    assert chi_now==pytest.approx(.05)
    table=c.load_physical_cloud_qc_table(filename.resolve())
    assert r._coerce_cloud_qc_tab_data(table)[-1]==1
    legacy_class=c.load_cloud_qc_table(filename,effective_time_points=4)
    upgraded=r._coerce_cloud_qc_tab_data(legacy_class)
    assert upgraded[-1]==1 and query_payload(upgraded)[0]>0
    with pytest.raises(ValueError,match='seven-entry'):
        r._coerce_cloud_qc_tab_data(table.as_numba_tuple())


@pytest.mark.parametrize("model", ["legacy", "corrected"])
def test_rebuilt_rate_reader_requires_physical_initial_mass_fractions(tmp_path, model):
    path = make_table(tmp_path / "rebuilt.npz", model=model)
    payload = r.prepare_cloud_qc_tab_data(path)
    q211, q322, _, _, ok = query_payload(payload)
    assert ok and payload[-1] == 1
    assert (q211, q322) == pytest.approx((.05*.01/.8, .05*.002/.8), rel=2e-6)
    with pytest.raises(ValueError, match="load_physical_cloud_qc_table"):
        r.prepare_cloud_qc_tab_data(path, eps_convention="legacy")
    other = make_table(tmp_path / "wrong.npz", model=model, current_mass=True)
    with pytest.raises(ValueError, match="initial-mass"):
        r.prepare_cloud_qc_tab_data(other)


@pytest.mark.parametrize("model,family", [("legacy", 1), ("corrected", 2)])
def test_mc_reader_uses_refined_model_at_saved_node(tmp_path, model, family):
    path = make_table(tmp_path / "base.npz", model=model)
    with np.load(path) as data:
        fields = dict(data)
    path = tmp_path / "refined.npz"
    np.savez(path, **fields, manifest_json=json.dumps({"sampling": c.SAMPLING}),
             case_tau_max=np.full(8, 1.e30), extra=np.empty((0, 5)),
             extra_offsets=np.zeros(9, dtype=int))
    payload = r.prepare_cloud_qc_tab_data(path)
    assert payload[8][6] == family
    q211, q322, alpha_now, chi_now, ok = query_payload(payload, alpha=.2, chi=.998)
    assert ok
    assert (q211, q322, alpha_now, chi_now) == pytest.approx(
        (.2*.01/.8, .2*.002/.8, .16, .998), rel=2e-6,
    )


def test_MC_reader_preserves_legacy_current_mass_correction(tmp_path):
    filename=make_table(tmp_path/'legacy.npz',metadata=False,current_mass=True)
    with pytest.warns(RuntimeWarning,match='preserving legacy'):
        payload=r.prepare_cloud_qc_tab_data(filename,effective_time_points=32)
    assert payload[-1]==0
    q1,q2,a,chi,ok=query_payload(payload,alpha=.005,chi=.998)
    assert ok
    assert q1==pytest.approx(.005*.01/.8,rel=5e-6)
    assert q2==pytest.approx(.005*.002/.8,rel=5e-6)
    explicit=r.prepare_cloud_qc_tab_data(filename,eps_convention='current_mass')
    assert query_payload(explicit,alpha=.005,chi=.998)[0]==pytest.approx(q1,rel=5e-6)


def test_rate_api_does_not_pair_default_v2_responses_with_an_implicit_old_grid(tmp_path, monkeypatch):
    monkeypatch.delenv("CLOUD_CAPTURE_QC_TABLE", raising=False)
    with pytest.raises(ValueError, match="CLOUD_CAPTURE_QC_TABLE"):
        r._coerce_cloud_qc_tab_data(True)
    monkeypatch.setenv("CLOUD_CAPTURE_QC_TABLE", str(make_table(tmp_path / "selected.npz")))
    assert r.prepare_cloud_qc_tab_data()[-1] == 1


def test_historical_path_is_stable_even_when_newer_table_is_present(tmp_path):
    folder=tmp_path/'data/input/cloud';folder.mkdir(parents=True)
    old=folder/'qc_table_alpha_f_chi.npz';old.touch()
    assert r.default_rate_cloud_qc_table_path(tmp_path)==old
    new=folder/'qc_table_alpha_f_chi_legacy_v2.npz';new.touch()
    assert r.default_rate_cloud_qc_table_path(tmp_path)==old
    old.unlink()
    # Missing legacy input must not silently switch the physical model.
    assert r.default_rate_cloud_qc_table_path(tmp_path)==old


def test_readers_reject_unsupported_cloud_models(tmp_path):
    path = tmp_path / "other.npz"
    np.savez(path, cloud_model="other")
    for load in (c.load_cloud_qc_table, c.load_physical_cloud_qc_table):
        with pytest.raises(ValueError, match="Unsupported cloud model"):
            load(path)


def test_new_rate_runs_reject_old_reader_or_different_input_table():
    from run_detection_rate_task import existing_run_configuration_mismatches
    settings=dict(n_samples=20,n_batches=2,detector='aLIGO_O4',mtot_source_max=250.,dl2_mtot_z_max=400.,
        cloud_qc_reader_version=r.CLOUD_QC_READER_VERSION,cloud_qc_table_sha256='new_table')
    meta={'detector_configuration':{}}
    mismatches=existing_run_configuration_mismatches(meta,**settings)
    assert 'cloud_qc_reader_version' in mismatches and 'cloud_qc_table_sha256' in mismatches
    meta['detector_configuration'].update(cloud_qc_reader_version=r.CLOUD_QC_READER_VERSION,
        cloud_qc_table_sha256='new_table')
    mismatches=existing_run_configuration_mismatches(meta,**settings)
    assert 'cloud_qc_reader_version' not in mismatches and 'cloud_qc_table_sha256' not in mismatches


def response_data(directory,auto):
    velocity=np.logspace(-8,-2,8);response=np.ones((len(r.CLOUD_INCLINATIONS_DEFAULT),8))
    save_s_table(directory/'S_211_q_1.npz',state=(2,1,1),q=1.,alpha_ref=.1,qc_ref=.01,
        inclinations=r.CLOUD_INCLINATIONS_DEFAULT,velocity=velocity,chi=np.logspace(-6,2,8),
        response=response,sigma_capture=response,sigma_gw=np.ones(8),
        metadata={'response_coordinate':RESPONSE_COORDINATE_NAME,'xi_formula':RESPONSE_COORDINATE_FORMULA})
    single=r.load_cloud_data_legacy(results_dir=directory,required_q_values=(1.,))
    # Synthetic reader test spans the sampled host-q domain, including flips.
    single=(np.array([.001,2.]),[single[1][0],single[1][0]],*single[2:])
    return (*single,*single) if auto else single


@pytest.mark.parametrize('auto',[False,True])
def test_total_rate_samples_use_physical_qc_once(tmp_path,auto,rate_execution):
    filename=make_table(tmp_path/'physical.npz')
    payload=r.prepare_cloud_qc_tab_data(filename)
    estimate,samples=r.detection_rate_tot_legacy(n=8,detection_volume=False,cloud=True,
        cloud_tab_data=response_data(tmp_path,auto),cloud_qc_tab_data=payload,
        integrate_spins=True,Xi_min=.05,Xi_max=.9,cloud_m=1,mu=1e-12,
        MBH_MIN=5.,MBH_MAX=20.,legacy_cloud_wbar=True,require_p_low=False,
        BH_age_yr=1e9,return_samples=True)
    alpha_initial=samples['cloud_alpha1']
    expected=alpha_initial*.01/.8
    assert np.all(np.isfinite(estimate))
    np.testing.assert_allclose(samples['qc211_1'],expected,rtol=3e-6)
    np.testing.assert_allclose(samples['cloud_alpha1_current'],alpha_initial*.8,rtol=3e-6)


def test_fixed_binary_rate_accepts_physical_table(tmp_path,rate_execution):
    payload=r.prepare_cloud_qc_tab_data(make_table(tmp_path/'physical.npz'))
    for auto in (False,True):
        estimate=r.detection_rate_Mtot_q(30.,.5,n=4,detection_volume=False,cloud=True,
            cloud_tab_data=response_data(tmp_path,auto),cloud_qc_tab_data=payload,
            integrate_spins=True,Xi_min=.05,Xi_max=.9,cloud_m=1,mu=1e-12,
            MBH_MIN=5.,MBH_MAX=30.,legacy_cloud_wbar=True,require_p_low=False)
        assert np.all(np.isfinite(estimate))

"""Physical q_c API, normalization metadata, ungated scattering and bounds."""
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "scripts"))
import cloud_qc as c
from core import mu_f


def make_table(path,convention='initial_mass',metadata=True,stopped=False):
    parameters=np.array([[a,f,chi] for a in [.05,.1] for f in [1e19,1e15] for chi in [.9,.05]])
    tau=np.array([1e6,1e8,1e10])
    results=np.empty((8,3,4))
    for i,(a,f,chi) in enumerate(parameters):
        results[i,:,0]=.01 if convention=='initial_mass' else .01/.8**2
        results[i,:,1]=.002 if convention=='initial_mass' else .002/.8**2
        results[i,:,2]=chi
        results[i,:,3]=a*.8
    if stopped:results[0,-1]=np.nan
    payload=dict(parameter_table=parameters,mu_times=tau,results=results,
        result_columns=np.array(['eps211','eps322','a_st','alpha']),
        valid_cases=np.ones(8,bool),Mbh_initial_reference=5.)
    if metadata:payload['eps_convention']=('N/(G*M_initial^2)' if convention=='initial_mass' else 'N/(G*M(t)^2)')
    np.savez_compressed(path,**payload)
    return path


def at_tau(tau,alpha=.05):return tau/(mu_f(alpha,5.)*1e-9*c.YR_GEV_INV)


def test_normalization_metadata_gives_same_physical_fraction(tmp_path):
    initial=make_table(tmp_path/'initial.npz')
    current=make_table(tmp_path/'current.npz',convention='current_mass')
    for filename in (initial,current):
        # chi=.05 is below initial SR threshold: a populated mode must survive.
        q1,q2=c.qc(at_tau(1e8),.05,.05,1e15,mode='both',filename=filename)
        assert q1==pytest.approx(.05*.01/.8,rel=2e-6)
        assert q2==pytest.approx(.05*.002/.8,rel=2e-6)
    with pytest.raises(ValueError,match='conflicts'):
        c.qc(at_tau(1e8),.05,.05,1e15,filename=initial,eps_convention='current_mass')


def test_legacy_normalization_is_never_guessed(tmp_path):
    filename=make_table(tmp_path/'legacy.npz',convention='current_mass',metadata=False)
    with pytest.raises(ValueError,match='metadata'):
        c.qc(at_tau(1e8),.9,.05,1e19,filename=filename)
    assert c.qc(at_tau(1e8),.9,.05,1e19,filename=filename,
        eps_convention='current_mass')==pytest.approx(.05*.01/.8,rel=2e-6)


def test_broadcast_queries_and_numba_payload(tmp_path):
    filename=make_table(tmp_path/'grid.npz')
    times=at_tau(np.array([1e6,1e8,1e10]))
    values=c.qc(times,.9,.05,1e19,filename=filename)
    np.testing.assert_allclose(values,.05*.01/.8,rtol=2e-6)
    table=c.load_physical_cloud_qc_table(filename)
    assert c.load_physical_cloud_qc_table(filename) is table
    value,ok=c.cloud_qc_physical_from_table(times[1],mu_f(.05,5.),.05,1e19,.9,211,*table.as_numba_tuple())
    assert ok and value==pytest.approx(values[1])
    with pytest.raises(ValueError,match='outside'):
        c.qc(times[1],.9,.2,1e19,filename=filename)
    assert np.isnan(c.qc(times[1],.9,.2,1e19,filename=filename,bounds_error=False))


def test_stopped_tails_are_not_extrapolated_or_allowed_to_poison_exact_nodes(tmp_path):
    filename=make_table(tmp_path/'stopped.npz',stopped=True)
    # Exact middle knot remains usable even though the next one is NaN.
    assert c.qc(at_tau(1e8),.9,.05,1e19,filename=filename)>0
    with pytest.raises(ValueError,match='stopped'):
        c.qc(at_tau(1e10),.9,.05,1e19,filename=filename)
    # A zero-weight stopped neighbor cannot invalidate a different exact row.
    assert c.qc(at_tau(1e10),.05,.05,1e19,filename=filename)>0


def test_Mbh_keyword_matches_explicit_mu_and_reference_time_rescaling(tmp_path):
    filename=make_table(tmp_path/'grid.npz')
    with np.load(filename) as data:payload={k:data[k] for k in data.files}
    payload['results'][:,:,:2]*=np.array([.5,1.,2.])[None,:,None]
    np.savez_compressed(filename,**payload)
    time=at_tau(1e8)
    q10=c.qc(time,.9,.05,1e19,filename=filename,Mbh=10.)
    assert q10==pytest.approx(c.qc(time,.9,.05,1e19,filename=filename,mu_eV=mu_f(.05,10.)))
    assert q10==pytest.approx(c.qc(time/2,.9,.05,1e19,filename=filename))
    assert q10<c.qc(time,.9,.05,1e19,filename=filename)
    with pytest.raises(ValueError,match='not both'):
        c.qc(time,.9,.05,1e19,filename=filename,Mbh=10.,mu_eV=1e-13)

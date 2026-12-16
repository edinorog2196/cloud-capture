"""Eccentricity-specific detector caches and exact Tobs=0 mass-ratio scaling."""

import pytest

pytestmark = pytest.mark.requires_data

from pathlib import Path

import numpy as np

import fast_rates as rates


@pytest.mark.parametrize("path_function", [rates.dL2_tabulation_path,
                                          rates.Vdet_cosmo_tabulation_path])
def test_default_path_is_unchanged_and_other_eccentricities_are_distinct(path_function):
    default = path_function(detector="aLIGO_O4")
    assert default == path_function(detector="aLIGO_O4",e0=.99)
    assert "_e0_" not in default.name
    paths = [path_function(detector="aLIGO_O4",e0=e0)
             for e0 in (.9,.99,.999,np.nextafter(.99,1.))]
    assert len(set(paths)) == 4
    assert paths[0].name.endswith("_e0_0.9.npz")
    assert paths[2].name.endswith("_e0_0.999.npz")


@pytest.mark.parametrize("name", ["generate_dL2_tabulation","get_dL2_tabulation",
                                 "generate_Vdet_cosmo_tabulation","get_Vdet_cosmo_tabulation"])
@pytest.mark.parametrize("e0", [-.1,0.,1.,np.inf,np.nan])
def test_invalid_eccentricity_is_rejected_before_io(name,e0,monkeypatch):
    def forbidden(*args,**kwargs):
        pytest.fail("invalid eccentricity reached detector I/O")
    monkeypatch.setattr(rates,"set_detector_noise",forbidden)
    with pytest.raises(ValueError,match="0 < e0 < 1"):
        getattr(rates,name)(e0=e0)


def write_fake_table(path,kind,e0,value):
    common = dict(detector_name="aLIGO_O4",Tobs=0.,
                  **rates._detector_table_provenance(e0=e0))
    if kind == "distance":
        np.savez(path,**common,table_version=rates.DL2_TABLE_VERSION,
                 Mtot_min=8.,Mtot_max=200.,Mtot_grid=np.array([8.,200.]),
                 rho_grid=np.array([8.,100.]),dL2_grid=np.full((2,2),value))
    else:
        np.savez(path,**common,table_version=rates.VDET_COSMO_TABLE_VERSION,
                 Mtot_source_min=8.,Mtot_source_max=250.,dL2_Mtot_z_max=400.,
                 Mtot_source_grid=np.array([8.,250.]),q_grid=np.array([.1,1.]),
                 rho_grid=np.array([8.,100.]),Vdet_grid=np.full((2,2,2),value),
                 dLmax_grid=np.full((2,2,2),value))


def fake_paths_and_empty_cache(monkeypatch,tmp_path,kind):
    stem = "dL2" if kind == "distance" else "Vdet_cosmo"
    real_path = getattr(rates,f"{stem}_tabulation_path")
    path_for = lambda **kwargs: tmp_path/real_path(**kwargs).name
    monkeypatch.setattr(rates,f"{stem}_tabulation_path",path_for)
    monkeypatch.setattr(rates,"_DL2_CACHE" if kind == "distance" else "_VDET_COSMO_CACHE",{})
    monkeypatch.setattr(rates,"set_detector_noise",lambda *a,**k:"aLIGO_O4")
    return stem,path_for


@pytest.mark.parametrize("kind", ["distance","volume"])
def test_loader_memory_and_disk_caches_do_not_cross_eccentricities(kind,tmp_path,monkeypatch):
    stem,path_for = fake_paths_and_empty_cache(monkeypatch,tmp_path,kind)
    for e0,value in ((.9,9.),(.99,99.),(.999,999.)):
        write_fake_table(path_for(e0=e0),kind,e0,value)
    def forbidden(**kwargs):
        pytest.fail("a valid table was regenerated")
    monkeypatch.setattr(rates,f"generate_{stem}_tabulation",forbidden)
    index = 2 if kind == "distance" else 3
    loader = getattr(rates,f"get_{stem}_tabulation")
    for e0,value in ((.9,9.),(.999,999.),(.99,99.),(.9,9.)):
        np.testing.assert_array_equal(loader(e0=e0)[index],value)
    cache = rates._DL2_CACHE if kind == "distance" else rates._VDET_COSMO_CACHE
    assert len(cache) == 3
    old_key = ("aLIGO_O4",0.,8.,200.) if kind == "distance" else ("aLIGO_O4",0.,8.,250.,400.)
    assert old_key in cache


@pytest.mark.parametrize("kind", ["distance","volume"])
def test_copied_wrong_eccentricity_metadata_regenerates_even_with_matching_filename(kind,tmp_path,monkeypatch):
    stem,path_for = fake_paths_and_empty_cache(monkeypatch,tmp_path,kind)
    path = path_for(e0=.999)
    write_fake_table(path,kind,.99,1.)
    calls = []
    def regenerate(**kwargs):
        calls.append(kwargs)
        write_fake_table(Path(kwargs["save_path"]),kind,kwargs["e0"],7.)
    monkeypatch.setattr(rates,f"generate_{stem}_tabulation",regenerate)
    index = 2 if kind == "distance" else 3
    np.testing.assert_array_equal(getattr(rates,f"get_{stem}_tabulation")(e0=.999)[index],7.)
    assert len(calls) == 1 and calls[0]["e0"] == .999
    with np.load(path) as data:
        assert rates._detector_table_provenance_matches(data,e0=.999)
        assert not rates._detector_table_provenance_matches(data,e0=.99)


@pytest.mark.parametrize("e0", [.9,.999])
def test_volume_generation_propagates_eccentricity_through_distance_and_horizon(e0,tmp_path,monkeypatch):
    _,distance_path = fake_paths_and_empty_cache(monkeypatch,tmp_path,"distance")
    _,volume_path = fake_paths_and_empty_cache(monkeypatch,tmp_path,"volume")
    distance_calls,volume_calls = [],[]
    def distance_grid(m1,m2,eccentricity,rho,Tobs):
        distance_calls.append((eccentricity,Tobs))
        return np.full(len(rho),100.*eccentricity)
    def volume_grid(masses,qs,rhos,eccentricity,Tobs,mz,rz,dz):
        volume_calls.append((eccentricity,Tobs))
        np.testing.assert_array_equal(dz,100.*e0)
        shape = (len(masses),len(qs),len(rhos))
        return np.full(shape,1000.*eccentricity),np.full(shape,10.*eccentricity)
    monkeypatch.setattr(rates,"precompute_dL2_grid",distance_grid)
    monkeypatch.setattr(rates,"precompute_vdet_cosmo_grid",volume_grid)
    rates.generate_Vdet_cosmo_tabulation(n_M=2,n_q=2,n_rho=2,
                                         dL2_n_M=2,dL2_n_rho=2,e0=e0)
    assert distance_calls == [(e0,0.),(e0,0.)]
    assert volume_calls == [(e0,0.)]
    for path in (distance_path(Mtot_max=400.,e0=e0),volume_path(e0=e0)):
        with np.load(path) as data:
            assert rates._detector_table_provenance_matches(data,e0=e0)
    np.testing.assert_array_equal(rates.get_Vdet_cosmo_tabulation(e0=e0)[3],1000.*e0)


@pytest.mark.parametrize("e0", [.9,.999])
def test_generated_distance_invalidates_only_matching_eccentricity_cache(e0,tmp_path,monkeypatch):
    monkeypatch.setattr(rates,"set_detector_noise",lambda *a,**k:"aLIGO_O4")
    monkeypatch.setattr(rates,"precompute_dL2_grid",
                        lambda m1,m2,ecc,rho,Tobs: np.full(len(rho),ecc))
    default_key = ("aLIGO_O4",0.,8.,200.)
    requested_key = (*default_key,e0)
    other_e0 = .999 if e0 == .9 else .9
    other_key = (*default_key,other_e0)
    monkeypatch.setattr(rates,"_DL2_CACHE",{default_key:"default",requested_key:"old",other_key:"other"})
    rates.generate_dL2_tabulation(n_M=2,n_rho=2,save_path=tmp_path/"distance.npz",e0=e0)
    assert requested_key not in rates._DL2_CACHE
    assert rates._DL2_CACHE[default_key] == "default"
    assert rates._DL2_CACHE[other_key] == "other"


@pytest.mark.parametrize("e0", [.9,.999])
def test_actual_direct_eta_scaling_matches_table_node_at_requested_eccentricity(e0):
    # A common modest e grid isolates the exact eta scaling, not convergence.
    equal_mass = rates.dLmax_squared(30.,30.,100.,e0,n_e=33)
    unequal_mass = rates.dLmax_squared(40.,20.,100.,e0,n_e=33)
    assert equal_mass > 0. and np.isfinite(equal_mass)
    expected = equal_mass*4.*(40.*20.)/60.**2
    assert unequal_mass == pytest.approx(expected,rel=3e-13)
    at_node = rates.detector_dL2_redshifted(
        40.,20.,.5,100.,e0,0.,0.,np.array([60.,120.]),
        np.array([100.,200.]),np.full((2,2),equal_mass))
    assert at_node == pytest.approx(unequal_mass,rel=3e-13)


@pytest.mark.parametrize("e0", [.9,.999])
def test_public_rate_conventions_accept_matching_eccentricity_tables(e0):
    # Raw arrays cannot prove e0 provenance; the matching loader is responsible.
    table = (np.array([8.,400.]),np.array([8.,1e5]),np.ones((2,2)))
    rates._validate_rate_conventions(e0,.03,10.,0.,True,(table,),
                                     5.,100.,1e5,1e7,1.,.5,3.)


@pytest.mark.parametrize("e0", [0.,1.,np.nan])
def test_compiled_table_reach_rejects_invalid_eccentricity(e0):
    with pytest.raises(ValueError,match="0 < e0 < 1"):
        rates.detector_dL2_redshifted(
            30.,30.,1.,100.,e0,0.,0.,np.array([8.,400.]),
            np.array([8.,1e5]),np.ones((2,2)))

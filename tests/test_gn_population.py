"""Cut integration, coordinate measure, and posterior-draw alignment checks."""
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from gn_population import (aligned_hyperparameter, bin_overlap_widths,
    conditional_low_q_probability, load_default_bbh, load_pixelpop_m1q,
    integrate_binned_joint, integrate_linear_marginal, rectangular_grid_order,
    reshape_cell_densities, summarize_draws, marginal_rate_posterior_z0)


def test_z0_pixelpop_marginal_jacobian_and_partial_cut(tmp_path):
    path = tmp_path / "pixelpop.h5"
    with h5py.File(path, "w") as file:
        group = file.create_group("posterior/rates_on_grids/log_mass_1")
        group.attrs["parameters"] = ["log_mass_1"]
        group["positions"] = np.log([10., 20., 40.])
        group["rates"] = [[2., 2., 6.], [4., 4., 12.]]
    result = marginal_rate_posterior_z0(
        path, "log_mass_1", [5., 15., 30., 50.], binned=True,
        lower=15., upper=30.)
    expected = np.array([2*np.log(20/15)+6*np.log(30/20)]) * [1, 2]
    np.testing.assert_allclose(result["integrated_quantiles"],
                               np.quantile(expected, [.05, .5, .95]))
    np.testing.assert_allclose(result["bands"][1], [0., 3/15, 9/30, 0.])


def test_z0_marginal_integrates_draws_before_quantiles(tmp_path):
    path = tmp_path / "default.h5"
    with h5py.File(path, "w") as file:
        group = file.create_group("posterior/rates_on_grids/mass_ratio")
        group.attrs["parameters"] = ["mass_ratio"]
        group["positions"] = [0., 1.]
        group["rates"] = [[0., 2.], [2., 0.]]
    result = marginal_rate_posterior_z0(path, "mass_ratio", [0., 1.])
    np.testing.assert_allclose(result["integrated_quantiles"], [1., 1., 1.])
    assert not np.isclose(np.trapezoid(result["bands"][0], [0., 1.]), 1.)


def test_partial_bin_overlap_and_outside_support():
    np.testing.assert_allclose(bin_overlap_widths([0,1,3,4],.5,3.5),[.5,2,.5])
    np.testing.assert_equal(bin_overlap_widths([0,1,3],4,5),[0,0])
    np.testing.assert_equal(bin_overlap_widths([0,1,3],1,1),[0,0])


def test_joint_integral_preserves_correlations_and_partial_bins():
    density = np.array([[[1,2],[3,7]], [[7,3],[2,1]]],dtype=float)
    regions = [(0,3,0,1),(1,3,0,1),(0,3,0,.3),(1,3,0,.3)]
    result = integrate_binned_joint([0,1,3],[0,.2,1],density,regions)
    expected = [[14.2,12.4,3.0,2.6],[6.2,2.4,2.7,1.0]]
    np.testing.assert_allclose(result,expected)
    assert np.all(result[:,3] <= np.minimum(result[:,1],result[:,2]))
    # Marginal products would give different intersections for correlated grids.
    assert not np.allclose(result[:,3],result[:,1]*result[:,2]/result[:,0])


def test_log_mass_measure_has_no_extra_mass_jacobian():
    edges = np.log([10,40,100])
    result = integrate_binned_joint(edges,[0,.2,1],np.ones((3,2,2)),
        [(np.log(50),np.inf,0,.3)])
    np.testing.assert_allclose(result[:,0],np.log(2)*.3)


@pytest.mark.parametrize("indexing",["ij","xy"])
def test_grid_orientation_and_flat_cell_order(indexing):
    x, y = np.array([1,2,4]), np.array([0,.1,.4,1])
    xx,yy = np.meshgrid(x,y,indexing=indexing)
    a,b,order = rectangular_grid_order(np.array([xx.ravel(),yy.ravel()]))
    np.testing.assert_equal(a,x)
    np.testing.assert_equal(b,y)
    assert order == indexing
    physical = np.arange(12).reshape(2,2,3)
    stored = physical if indexing == "ij" else physical.swapaxes(-1,-2)
    np.testing.assert_equal(reshape_cell_densities(stored.reshape(2,6),2,3,indexing),physical)


def test_smooth_marginal_exact_cut_interpolation():
    x=np.array([0,1,2,4],dtype=float)
    density=np.array([x,2*x+3])
    result=integrate_linear_marginal(x,density,.3,3.7)
    np.testing.assert_allclose(result,[.5*(3.7**2-.3**2),3.7**2-.3**2+3*(3.7-.3)])
    np.testing.assert_equal(integrate_linear_marginal(x,density,5,6),[0,0])


def test_rate_quantiles_are_taken_after_integration():
    draws=np.array([[0,10],[10,0],[4,4]])
    result=summarize_draws(draws.sum(axis=1)[:,None],channels=("total",))
    assert result["total"]["median"] == 10
    assert np.median(draws,axis=0).sum() == 8


def test_hyperparameter_mapping_is_honored(tmp_path):
    path=tmp_path/"example.h5"
    with h5py.File(path,"w") as f:
        f.attrs["hyperparameters"]=["rate","lamb"]
        f.create_dataset("posterior/hyperparameter_samples",data=[[10,1],[11,2],[12,3]])
        g=f.create_group("posterior/rates_on_grids/joint")
        g.create_dataset("rates",data=np.zeros((2,4)))
        g.attrs["hyperparameter_sample_idx_map"]=[2,0]
    np.testing.assert_equal(aligned_hyperparameter(path,"joint","lamb"),[3,1])
    with h5py.File(path,"a") as f:
        del f["posterior/rates_on_grids/joint"].attrs["hyperparameter_sample_idx_map"]
    with pytest.raises(ValueError,match="no index map"):
        aligned_hyperparameter(path,"joint","lamb")


def test_invalid_density_and_irregular_grid_rejected():
    with pytest.raises(ValueError):
        integrate_binned_joint([0,1],[0,1],np.array([[[-1]]]),[(0,1,0,1)])
    with pytest.raises(ValueError):
        rectangular_grid_order([[0,0,1],[0,1,0]])
    with pytest.raises(ValueError):
        bin_overlap_widths([0,1,1])


@pytest.mark.parametrize("beta",[-1-1e-10,-1,-1+1e-10,0,2])
def test_conditional_q_matches_unsmoothed_powerlaw(beta):
    m=np.array([10,20,50,100])
    lower=5/m
    if abs(beta+1)<1e-8:
        expected=np.maximum(0,np.log(.3/lower))/np.log(1/lower)
    else:
        expected=np.where(lower<.3,(.3**(beta+1)-lower**(beta+1))/(1-lower**(beta+1)),0)
    np.testing.assert_allclose(conditional_low_q_probability(m,beta,5,0),expected,
                               atol=1e-10,rtol=1e-9)


def test_conditional_q_planck_taper_matches_adaptive_quadrature():
    from scipy.integrate import quad
    from scipy.special import expit
    beta,low,delta=1.2,3.5,4.1
    def shape(m):
        if m<=low: return 0
        if m>=low+delta: return m**beta
        t=(m-low)/delta
        return m**beta*expit(-1/t+1/(1-t))
    masses=np.array([5,10,30,80])
    expected=[]
    for m in masses:
        numerator=quad(shape,low,max(low,.3*m),epsabs=1e-9,
                       points=[low+delta] if .3*m>low+delta else None)[0]
        denominator=quad(shape,low,m,epsabs=1e-9,
                         points=[low+delta] if m>low+delta else None)[0]
        expected.append(numerator/denominator)
    np.testing.assert_allclose(conditional_low_q_probability(masses,beta,low,delta),expected,
                               atol=1e-9,rtol=1e-7)


def test_chunked_pixelpop_reader_native_redshift_and_partial_cells(tmp_path):
    path=tmp_path/"pixelpop.h5"
    x,y=np.log([10,40,100]),np.array([0,.2,1])
    xx,yy=np.meshgrid(x,y,indexing="ij")
    with h5py.File(path,"w") as f:
        f.attrs["hyperparameters"]=["lamb","mmin","delta_m","log_rate"]
        f.create_dataset("posterior/hyperparameter_samples",data=np.column_stack((
            np.arange(1,4),np.ones(3),np.zeros(3),np.log(np.arange(1,4)*np.log(10)))))
        g=f.create_group("posterior/rates_on_grids/joint_pixelpop_rate")
        g.attrs["parameters"]=["log_mass_1","mass_ratio"]
        g.create_dataset("positions",data=[xx.ravel(),yy.ravel()])
        g.create_dataset("rates",data=np.arange(1,4)[:,None]*np.ones((3,4)))
        for key,grid,factor in [("log_mass_1",x,1),("mass_ratio",y,np.log(10))]:
            mg=f.create_group(f"posterior/rates_on_grids/{key}")
            mg.attrs["parameters"]=[key]
            mg.create_dataset("positions",data=grid[None,:])
            mg.create_dataset("rates",data=np.arange(1,4)[:,None]*factor*np.ones((3,3)))
    local=load_pixelpop_m1q(path,chunk_size=2)
    expected=np.array([np.log(10),np.log(2),.3*np.log(10),.3*np.log(2)])
    np.testing.assert_allclose(local.draws,np.arange(1,4)[:,None]*expected)
    evolved=load_pixelpop_m1q(path,z=.2,chunk_size=1)
    np.testing.assert_allclose(evolved.draws,local.draws*(1.2**np.arange(1,4))[:,None])
    with pytest.raises(ValueError,match="within"):
        load_pixelpop_m1q(path,primary_cut=200)
    with h5py.File(path,"a") as f:
        f.create_dataset("posterior/weights",data=[1,1,2])
    with pytest.raises(ValueError,match="Weighted posterior"):
        load_pixelpop_m1q(path)


def test_default_joint_reconstruction_and_cross_grid_draw_alignment(tmp_path):
    path=tmp_path/"default.h5"
    m=np.linspace(10,100,2001)
    q=np.linspace(0,1,2001)
    low=np.array([3.,5.])
    rate=np.array([10.,20.])
    qmarg=[]
    for floor,r in zip(low,rate):
        left=np.full_like(q,100.)
        np.divide(floor,q,out=left,where=q>0)
        left=np.clip(left,10,100)
        qmarg.append(r/90*((100-left)+floor*np.log((100-floor)/(left-floor))))
    with h5py.File(path,"w") as f:
        f.attrs["hyperparameters"]=["beta","mlow_2","delta_m_2","lamb","rate","mlow_1","mmax"]
        f.create_dataset("posterior/hyperparameter_samples",data=[[0,3,0,1,10,10,100],[0,5,0,2,20,10,100]])
        for name,grid,values in [("mass_1",m,rate[:,None]/90*np.ones((2,len(m)))),
                                  ("mass_ratio",q,np.asarray(qmarg)[::-1])]:
            g=f.create_group(f"posterior/rates_on_grids/{name}")
            g.attrs["parameters"]=[name]
            g.attrs["hyperparameter_sample_idx_map"]="None"
            g.create_dataset("positions",data=grid[None,:])
            g.create_dataset("rates",data=values)
            if name=="mass_ratio":
                g.attrs["hyperparameter_sample_idx_map"]=[1,0]
    result=load_default_bbh(path,chunk_size=1)
    expected_joint=rate/90*(.3*50-.7*low*np.log((100-low)/(50-low)))
    np.testing.assert_allclose(result.draws[:,0],rate,rtol=1e-12)
    np.testing.assert_allclose(result.draws[:,1],rate*50/90,rtol=1e-12)
    np.testing.assert_allclose(result.draws[:,3],expected_joint,rtol=1e-7)
    assert result.metadata["validation"]["conditional_vs_released_q_relative_max"]<1e-5
    evolved=load_default_bbh(path,z=.2)
    np.testing.assert_allclose(evolved.draws,result.draws*np.array([1.2,1.44])[:,None])
    with h5py.File(path,"a") as f:
        f["posterior/hyperparameter_samples"][0,6]=101
    with pytest.raises(ValueError,match="full model support"):
        load_default_bbh(path)
    with h5py.File(path,"a") as f:
        f["posterior/hyperparameter_samples"][0,6]=100
        f["posterior/hyperparameter_samples"][0,4]=30
    with pytest.raises(ValueError,match="validation failed"):
        load_default_bbh(path)

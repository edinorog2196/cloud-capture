"""Integrate population-rate posterior draws before taking quantiles.

PixelPop's joint grid is piecewise constant in its native coordinates. Partial
cells are therefore integrated by their exact overlap widths. Smooth BBH
Default marginal grids instead use piecewise-linear integration. Neither
operation multiplies separately marginalized mass and mass-ratio posteriors.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.special import expit


CHANNELS = ("total", "m1_gt50", "q_lt03", "joint")


@dataclass
class PopulationRates:
    """Aligned posterior draws of integrated intrinsic rates and provenance.

    R_s(C,z) = (1+z)^lambda_s integral_C dR_s(0), in Gpc^-3 yr^-1.
    Each row is one posterior draw; columns select total, high primary mass,
    low mass ratio and their intersection. The redshift law is the intrinsic
    rate factor in LVK (arXiv:2605.27226v2), Eq. (B17).
    """
    draws: np.ndarray
    metadata: dict
    channels: tuple = CHANNELS
    lamb: np.ndarray | None = None

    def summary(self):
        r"""Return channel-wise posterior rate quantiles from aligned integrated draws.

        For channel C, report Q_p({R_s(C)}) at p = 0.05, 0.5, 0.9 and 0.95
        over posterior draws s. These are empirical quantiles of the integrated
        rates in LVK (arXiv:2605.27226v2) (data products for Fig. 9).

        Rates remain in the units of draws; integrations precede quantiles so
        correlations within each population-posterior draw are preserved.
        """
        return summarize_draws(self.draws, self.channels)


def _validate_rate_subsets(draws):
    """Require 0 <= R_(A intersect B) <= min(R_A,R_B) <= R_total per draw.
    These subset inequalities follow from the nonnegative cut-rate measure,
    as in Khalaf et al. (arXiv:2609.12052v1), Eq. (S67)."""
    if np.any(~np.isfinite(draws)) or np.any(draws<0):
        raise ValueError("Integrated posterior rates must be finite and nonnegative")
    tolerance=1e-10*np.maximum(draws[:,0],1e-100)
    if (np.any(draws[:,1]>draws[:,0]+tolerance)
            or np.any(draws[:,2]>draws[:,0]+tolerance)
            or np.any(draws[:,3]>np.minimum(draws[:,1],draws[:,2])+tolerance)):
        raise ValueError("Integrated rates violate intersection/marginal subset bounds")


def _edges(values, name):
    values = np.asarray(values, dtype=float)
    if (values.ndim != 1 or values.size < 2 or np.any(~np.isfinite(values))
            or np.any(np.diff(values) <= 0)):
        raise ValueError(f"{name} must be a finite, strictly increasing 1D grid")
    return values


def bin_overlap_widths(edges, lower=-np.inf, upper=np.inf):
    """Widths of each bin inside an interval, including partial boundary bins.

    Delta_i = max(0, min(x_(i+1),upper)-max(x_i,lower)).
    This grid-intersection rule is used to integrate the PixelPop rates
    of LVK (arXiv:2605.27226v2), Appendix B.1.
    """
    edges = _edges(edges, "edges")
    if np.isnan(lower) or np.isnan(upper) or lower > upper:
        raise ValueError("Invalid integration interval")
    return np.maximum(0.0, np.minimum(edges[1:], upper)
                      - np.maximum(edges[:-1], lower))


def integrate_binned_joint(x_edges, y_edges, density, regions):
    """Integrate every draw of a rectangular piecewise-constant density.

    R_s(C) = sum_ij D_(s,ij) |C_x intersect bin_i| |C_y intersect bin_j|.
    D is the rate per unit x and y in the released cells. This is a direct
    cell integral of the PixelPop rate field of LVK (arXiv:2605.27226v2),
    Appendix B.1 (its smoothing prior is Eq. (B1)).

    ``density`` has shape ``(..., nx, ny)``. Each region is
    ``(x_lower, x_upper, y_lower, y_upper)`` in the *native* grid coordinates.
    For ``x=ln(m1)``, use ``ln(mass_cut)``; no extra mass Jacobian is needed.
    The final output axis follows the region order.
    """
    x = _edges(x_edges, "x_edges")
    y = _edges(y_edges, "y_edges")
    density = np.asarray(density, dtype=float)
    if density.shape[-2:] != (len(x)-1, len(y)-1):
        raise ValueError("Density shape must match bin counts")
    if np.any(~np.isfinite(density)) or np.any(density < 0):
        raise ValueError("Rate densities must be finite and nonnegative")
    integrals = []
    for region in regions:
        if len(region) != 4:
            raise ValueError("Each region needs four bounds")
        dx = bin_overlap_widths(x, *region[:2])
        dy = bin_overlap_widths(y, *region[2:])
        integrals.append(np.einsum("...ij,i,j->...", density, dx, dy))
    if not integrals:
        raise ValueError("At least one integration region is required")
    return np.stack(integrals, axis=-1)


def integrate_linear_marginal(coordinates, density, lower=-np.inf, upper=np.inf):
    """Exactly integrate the piecewise-linear grid representation per draw.

    R_s(C) = sum_i (b_i-a_i) [D_s(a_i)+D_s(b_i)]/2,
    where [a_i,b_i] is the overlap of C with grid segment i and D_s
    is its linear interpolant. This is the analysis quadrature for the
    released rates in LVK (arXiv:2605.27226v2), Fig. 9.

    No extrapolation beyond the supplied grid is performed. Bounds outside the
    grid clip to the actual support, which the caller must record explicitly.
    """
    x = _edges(coordinates, "coordinates")
    values = np.asarray(density, dtype=float)
    if values.shape[-1] != len(x):
        raise ValueError("Density's final axis must match coordinates")
    if np.any(~np.isfinite(values)) or np.any(values < 0):
        raise ValueError("Rate densities must be finite and nonnegative")
    width = bin_overlap_widths(x, lower, upper)
    left = np.maximum(x[:-1], np.minimum(lower, x[1:]))
    right = left + width
    slope = np.diff(values, axis=-1)/np.diff(x)
    return np.sum(values[..., :-1]*width
                  + 0.5*slope*((right-x[:-1])**2-(left-x[:-1])**2), axis=-1)


def rectangular_grid_order(positions):
    """Identify native x/y edge vectors and C-order flattening of a grid.

    Supports the two standard NumPy meshgrid conventions, ``ij`` and ``xy``.
    An irregular grid is rejected rather than silently reordered.
    """
    positions = np.asarray(positions, dtype=float)
    if positions.ndim != 2 or positions.shape[0] != 2:
        raise ValueError("Joint positions must have shape (2, number_of_edges)")
    x, y = np.unique(positions[0]), np.unique(positions[1])
    _edges(x, "x_edges")
    _edges(y, "y_edges")
    if len(x)*len(y) != positions.shape[1]:
        raise ValueError("Positions do not form a complete rectangular edge grid")
    for indexing in ("ij", "xy"):
        xx, yy = np.meshgrid(x, y, indexing=indexing)
        if (np.allclose(positions[0], xx.ravel(), rtol=1e-12, atol=1e-14)
                and np.allclose(positions[1], yy.ravel(), rtol=1e-12, atol=1e-14)):
            return x, y, indexing
    raise ValueError("Unsupported or irregular joint-grid flattening")


def reshape_cell_densities(values, n_x, n_y, indexing):
    """Convert flat native cell rows to (..., nx, ny) without changing units."""
    values = np.asarray(values, dtype=float)
    if values.shape[-1] != n_x*n_y:
        raise ValueError("Rate array does not have one value per grid cell")
    if indexing == "ij":
        return values.reshape(values.shape[:-1]+(n_x,n_y))
    if indexing == "xy":
        return values.reshape(values.shape[:-1]+(n_y,n_x)).swapaxes(-1,-2)
    raise ValueError("Unknown grid indexing")


def decode_labels(values):
    """Decode PopSummary string metadata without depending on its package."""
    return tuple(v.decode() if isinstance(v, bytes) else str(v)
                 for v in np.atleast_1d(values))


def _optional_index_map(group):
    # PopSummary 0.1.0 serializes an absent map as the literal string "None".
    value=group.attrs.get("hyperparameter_sample_idx_map")
    if isinstance(value,(str,bytes)) and decode_labels(value)==("None",):
        return None
    return value


def read_grid_metadata(path, key):
    """Inspect one official PopSummary rates_on_grids group without large reads.

    Schema verified against PopSummary 0.1.0, ``PopulationResult`` methods
    ``get_rates_on_grids`` and ``get_hyperparameter_samples``.
    """
    with h5py.File(path, "r") as file:
        if any(name in file["posterior"] for name in
               ("weights","log_weights","sample_weights","posterior_weights")):
            raise ValueError("Weighted posterior format requires explicit weighted-quantile support")
        group = file[f"posterior/rates_on_grids/{key}"]
        return {
            "positions": group["positions"][...],
            "rates_shape": group["rates"].shape,
            "parameters": decode_labels(group.attrs["parameters"]),
            "attributes": dict(group.attrs),
            "hyperparameters": decode_labels(file.attrs.get("hyperparameters", [])),
        }


def marginal_rate_posterior_z0(path, key, coordinates, *, binned=False,
                               probability=.90, lower=-np.inf, upper=np.inf):
    """Pointwise bands and integrated-rate quantiles from native z=0 draws.

    For each posterior draw s, R_s(C) = integral_C (dR_s/dx) dx at z=0.
    The integrated interval is [Q_((1-p)/2), Q_((1+p)/2)] of R_s(C).
    This is the analysis operation on the released rates in
    LVK (arXiv:2605.27226v2), Fig. 9 and Appendix B, with x=m1, ln(m1) or q.

    Use ``binned=True`` for the released PixelPop edge-padded marginals.
    ``log_mass_1`` is a density per natural log mass: plotting dR/dm requires
    division by m, while integration uses native log-mass overlap widths.
    Cut bounds and requested coordinates are always in physical mass or q.
    Integrated intervals are quantiles *after* integrating each draw.
    """
    if key not in ("mass_1", "log_mass_1", "mass_ratio"):
        raise ValueError("Unsupported marginal coordinate")
    if not 0 < probability < 1 or lower >= upper:
        raise ValueError("Invalid probability or integration bounds")
    info = read_grid_metadata(path, key)
    if info["parameters"] != (key,):
        raise ValueError("Unexpected marginal parameters")
    native = _edges(info["positions"].ravel(), key)
    points = np.asarray(coordinates, dtype=float)
    if points.ndim != 1 or np.any(~np.isfinite(points)):
        raise ValueError("Coordinates must be a finite vector")
    log_mass = key == "log_mass_1"
    if log_mass and np.any(points <= 0):
        raise ValueError("Mass coordinates must be positive")
    x = np.log(points) if log_mass else points
    lo = np.log(lower) if log_mass and lower > 0 else lower
    hi = np.log(upper) if log_mass and upper > 0 else upper
    if log_mass and lower <= 0:
        lo = -np.inf
    if log_mass and upper <= 0:
        raise ValueError("Upper mass bound must be positive")
    with h5py.File(path, "r") as file:
        rates = np.asarray(file[f"posterior/rates_on_grids/{key}/rates"], dtype=float)
    if (rates.ndim != 2 or rates.shape[1] != len(native)
            or np.any(~np.isfinite(rates)) or np.any(rates < 0)):
        raise ValueError("Invalid released marginal density")
    if binned:
        if not np.array_equal(rates[:, 0], rates[:, 1]):
            raise ValueError("Expected PixelPop first-cell edge padding")
        density = rates[:, 1:]
        indices = np.clip(np.searchsorted(native, x, side="right") - 1,
                          0, len(native) - 2)
        values = density[:, indices].copy()
        values[:, (x < native[0]) | (x > native[-1])] = 0
        integrated = density @ bin_overlap_widths(native, lo, hi)
    else:
        values = np.array([np.interp(x, native, row, left=0, right=0)
                           for row in rates])
        integrated = integrate_linear_marginal(native, rates, lo, hi)
    if log_mass:
        values /= points[None, :]
    quantiles = [(1 - probability) / 2, .5, (1 + probability) / 2]
    return dict(coordinates=points, bands=np.quantile(values, quantiles, axis=0),
                integrated_quantiles=np.quantile(integrated, quantiles),
                probability=probability, redshift=0.,
                source_file=str(Path(path).resolve()), grid_key=key)


def aligned_hyperparameter(path, grid_key, parameter):
    """Read a hyperparameter in exactly the corresponding grid-draw order."""
    with h5py.File(path, "r") as file:
        labels = decode_labels(file.attrs["hyperparameters"])
        index = labels.index(parameter)
        hypers = file["posterior/hyperparameter_samples"][:, index]
        grid = file[f"posterior/rates_on_grids/{grid_key}"]
        n_rows = grid["rates"].shape[0]
        mapping = _optional_index_map(grid)
        if mapping is not None:
            mapping = np.asarray(mapping)
            if (mapping.shape != (n_rows,) or not np.issubdtype(mapping.dtype, np.integer)
                    or np.any(mapping < 0) or np.any(mapping >= len(hypers))):
                raise ValueError("Invalid hyperparameter_sample_idx_map")
            return np.asarray(hypers)[mapping]
        if len(hypers) != n_rows:
            raise ValueError("Hyperparameter and grid draws differ with no index map")
        return np.asarray(hypers)


def grid_draw_indices(path, grid_key):
    """Canonical hyperparameter-row IDs for a grid, rejecting invalid mappings."""
    with h5py.File(path,"r") as file:
        grid=file[f"posterior/rates_on_grids/{grid_key}"]
        n=grid["rates"].shape[0]
        n_hyper=file["posterior/hyperparameter_samples"].shape[0]
        mapping=_optional_index_map(grid)
        if mapping is None:
            if n!=n_hyper:
                raise ValueError("Grid/hyperparameter sizes differ without an index map")
            return np.arange(n)
        mapping=np.asarray(mapping)
        if (mapping.shape!=(n,) or not np.issubdtype(mapping.dtype,np.integer)
                or np.any(mapping<0) or np.any(mapping>=n_hyper)
                or len(np.unique(mapping))!=n):
            raise ValueError("Invalid or repeated grid draw index mapping")
        return mapping


def _power_integral(lower, upper, exponent):
    """Integral of m^exponent for positive endpoints, stable at exponent=-1.

    I(a,b;p) = (b^(p+1)-a^(p+1))/(p+1), or ln(b/a) at p=-1.
    Here I integrates the untapered part of the secondary-mass power law
    in LVK (arXiv:2605.27226v2), Appendix B.4, following Eq. (B14).
    """
    lower, upper, exponent = np.broadcast_arrays(lower, upper, exponent)
    log_ratio = np.log(upper/lower)
    z = (exponent+1)*log_ratio
    ratio = np.ones_like(z)
    np.divide(np.expm1(z), z, out=ratio, where=z != 0)
    return lower**(exponent+1)*log_ratio*ratio


def _smoothed_secondary_integral(upper, beta, mass_min, delta, nodes, weights):
    """Integrate the tapered conditional secondary-mass law.

    I(b) = integral_(m_min)^b m^beta S(m) dm. For 0<t=(m-m_min)/delta<1,
    S = 1/[1+exp(1/t-1/(1-t))]; it is zero below and one above the taper.
    LVK (arXiv:2605.27226v2), Appendix B.4, Eqs. (B13)-(B14)."""
    upper, beta, mass_min, delta = np.broadcast_arrays(upper,beta,mass_min,delta)
    upper = np.maximum(upper,mass_min)
    width = np.minimum(delta,upper-mass_min)
    safe_delta = np.where(delta > 0,delta,1)
    t = width[...,None]/safe_delta[...,None]*(nodes+1)/2
    # Gauss nodes never include either taper endpoint; zero widths can be set
    # to a harmless interior value because they multiply the integral by zero.
    t = np.clip(t,np.finfo(float).tiny,1-np.finfo(float).eps)
    taper = expit(-1/t+1/(1-t))
    mass = mass_min[...,None]+width[...,None]*(nodes+1)/2
    integral = np.sum(weights*mass**beta[...,None]*taper,axis=-1)*width/2
    plateau_start = mass_min+delta
    plateau_upper = np.maximum(upper,plateau_start)
    integral += _power_integral(plateau_start,plateau_upper,beta)
    return integral


def conditional_low_q_probability(m1, beta, m2_min, delta_m2, *, q_cut=.3,
                                  quadrature_nodes=48):
    """Default-BBH P(q<q_cut | m1, hyperparameters) from its conditional law.

    P(q<q_c | m1) = I(min(q_c m1,m1)) / I(m1),
    I(b) = integral_(m2_min)^b m2^beta S(m2) dm2, zero on empty support.
    LVK (arXiv:2605.27226v2), Appendix B.4, gives the conditional power law
    in the text and the taper in Eqs. (B13)-(B14).

    The code integrates the tapered part by quadrature and the tail
    analytically. Inputs broadcast; use m1[None,:], beta[:,None] for
    multiple posterior draws. It returns zero when the denominator is zero.
    """
    m1,beta,m2_min,delta_m2 = np.broadcast_arrays(
        np.asarray(m1,float),np.asarray(beta,float),np.asarray(m2_min,float),
        np.asarray(delta_m2,float))
    if (np.any(~np.isfinite(m1+beta+m2_min+delta_m2)) or np.any(m1<=0)
            or np.any(m2_min<=0) or np.any(delta_m2<0)
            or not 0<=q_cut<=1 or quadrature_nodes<8):
        raise ValueError("Invalid conditional-mass-ratio parameters")
    nodes,weights=np.polynomial.legendre.leggauss(quadrature_nodes)
    numerator=_smoothed_secondary_integral(
        np.minimum(q_cut*m1,m1),beta,m2_min,delta_m2,nodes,weights)
    denominator=_smoothed_secondary_integral(
        m1,beta,m2_min,delta_m2,nodes,weights)
    probability=np.zeros_like(numerator)
    np.divide(numerator,denominator,out=probability,where=denominator>0)
    return np.clip(probability,0,1)


def load_pixelpop_m1q(path, *, primary_cut=50., q_cut=.3, z=0., chunk_size=128,
                     grid_key="joint_pixelpop_rate", validation_rtol=5e-6):
    """Read the released BBH (ln m1,q) PixelPop grid in bounded memory.

    R_s(C,z) = (1+z)^lambda_s sum_ij R_(s,ij) Delta ln(m1)_i Delta q_j,
    using intersection widths within C for each draw s. The cell model is
    from LVK (arXiv:2605.27226v2), Appendix B.1; the intrinsic redshift factor
    is the one in Eq. (B17).

    The native GWTC-5 rates are at z=0, as verified against the official
    ``make_fig_9.ipynb``. A requested nonzero z uses each aligned ``lamb`` draw.
    All four cuts use the same joint posterior, so their correlations survive.
    """
    if primary_cut<=0 or not 0<q_cut<=1 or not np.isfinite(z) or z<0:
        raise ValueError("Invalid cut or redshift")
    if not isinstance(chunk_size,int) or chunk_size<1:
        raise ValueError("chunk_size must be a positive integer")
    info=read_grid_metadata(path,grid_key)
    expected=("log_mass_1","mass_ratio")
    if info["parameters"] != expected:
        raise ValueError(f"Expected {expected} native grid; got {info['parameters']}")
    stored_x,stored_y,indexing=rectangular_grid_order(info["positions"])
    mass_info=read_grid_metadata(path,"log_mass_1")
    q_info=read_grid_metadata(path,"mass_ratio")
    if mass_info["parameters"]!=("log_mass_1",) or q_info["parameters"]!=("mass_ratio",):
        raise ValueError("Unexpected same-analysis PixelPop marginal coordinates")
    x=_edges(mass_info["positions"].ravel(),"log mass edges")
    y=_edges(q_info["positions"].ravel(),"mass ratio edges")
    # Joint positions were stored as float32, while these same-analysis edges
    # retain float64 precision. Verify their agreement before using the latter.
    if (len(x)!=len(stored_x) or len(y)!=len(stored_y)
            or not np.allclose(x,stored_x,rtol=2e-7,atol=2e-7)
            or not np.allclose(y,stored_y,rtol=2e-7,atol=2e-7)):
        raise ValueError("Joint and marginal PixelPop bin edges disagree")
    if info["rates_shape"][1:] != ((len(x)-1)*(len(y)-1),):
        raise ValueError("PixelPop rate cells do not match the edge grid")
    if y[0]<0 or y[-1]>1:
        raise ValueError("PixelPop mass ratio support is outside [0,1]")
    if not (x[0]<=np.log(primary_cut)<=x[-1] and y[0]<=q_cut<=y[-1]):
        raise ValueError("Requested cut must lie within the released joint grid")
    regions=[(-np.inf,np.inf,-np.inf,np.inf),
             (np.log(primary_cut),np.inf,-np.inf,np.inf),
             (-np.inf,np.inf,-np.inf,q_cut),
             (np.log(primary_cut),np.inf,-np.inf,q_cut)]
    n=info["rates_shape"][0]
    joint_ids=grid_draw_indices(path,grid_key)
    marginal_arrays={}
    for key,expected_columns in (("log_mass_1",len(x)),("mass_ratio",len(y))):
        ids=grid_draw_indices(path,key)
        lookup={int(v):i for i,v in enumerate(ids)}
        if not set(joint_ids).issubset(lookup):
            raise ValueError("PixelPop marginal lacks aligned joint posterior draws")
        with h5py.File(path,"r") as file:
            marginal=file[f"posterior/rates_on_grids/{key}/rates"][...]
        if marginal.shape[1]!=expected_columns:
            raise ValueError("Expected PixelPop edge-padded marginal rates")
        marginal_arrays[key]=marginal[[lookup[int(v)] for v in joint_ids]]
    # The released native mask is evaluated at cell centers, not on a curved
    # within-cell boundary. Re-applying a continuous m2 cutoff would change it.
    mmin=aligned_hyperparameter(path,grid_key,"mmin")
    delta=aligned_hyperparameter(path,grid_key,"delta_m")
    if not np.all(mmin==mmin[0]) or not np.all(delta==0):
        raise ValueError("Unexpected varying or tapered PixelPop support")
    secondary_center=np.exp((x[:-1]+x[1:])/2)[:,None]*(y[:-1]+y[1:])[None,:]/2
    native_mask=secondary_center>=mmin[0]
    draws=np.empty((n,4))
    mass_error=0.
    q_error=0.
    mask_disagreements=0
    with h5py.File(path,"r") as file:
        data=file[f"posterior/rates_on_grids/{grid_key}/rates"]
        for start in range(0,n,chunk_size):
            stop=min(n,start+chunk_size)
            density=reshape_cell_densities(data[start:stop],len(x)-1,len(y)-1,indexing)
            draws[start:stop]=integrate_binned_joint(x,y,density,regions)
            mask_disagreements+=int(np.count_nonzero((density>0)!=native_mask[None,:,:]))
            reconstructed_m=np.einsum("ijk,k->ij",density,np.diff(y))
            reconstructed_q=np.einsum("ijk,j->ik",density,np.diff(x))
            for key,reconstructed in (("log_mass_1",reconstructed_m),("mass_ratio",reconstructed_q)):
                supplied=marginal_arrays[key][start:stop]
                if not np.array_equal(supplied[:,0],supplied[:,1]):
                    raise ValueError("PixelPop marginal does not repeat its first cell at edge zero")
                relative=np.abs(supplied[:,1:]-reconstructed)/np.maximum(reconstructed,1e-100)
                if key=="log_mass_1":
                    mass_error=max(mass_error,float(relative.max()))
                else:
                    q_error=max(q_error,float(relative.max()))
    log_rate=aligned_hyperparameter(path,grid_key,"log_rate").astype(float)
    rate=np.exp(log_rate)
    rate_error=np.abs(draws[:,0]/rate-1)
    if (max(mass_error,q_error,rate_error.max())>validation_rtol or mask_disagreements):
        raise ValueError("PixelPop joint/marginal/total or native-mask validation failed: "
            f"mass={mass_error}, q={q_error}, total={rate_error.max()}, mask={mask_disagreements}")
    lamb=(aligned_hyperparameter(path,grid_key,"lamb")
          if "lamb" in info["hyperparameters"] else None)
    if z!=0:
        if lamb is None:
            raise ValueError("Redshift evolution requested but no aligned lamb draws exist")
        draws*=np.power(1+z,lamb)[:,None]
    _validate_rate_subsets(draws)
    metadata={"source_file":str(Path(path).resolve()),"grid_key":grid_key,
        "model":"PixelPop (m1,q)","redshift":float(z),"native_redshift":0.,
        "native_density":"dR0/dln(m1)/dq","units":"Gpc^-3 yr^-1",
        "grid_indexing":indexing,"mass_support_Msun":[round(float(np.exp(x[0])),12),round(float(np.exp(x[-1])),12)],
        "q_support":[float(y[0]),float(y[-1])],"grid_cells":[len(x)-1,len(y)-1],
        "n_draws":n,"primary_cut_Msun":float(primary_cut),"q_cut":float(q_cut),
        "posterior_weights":"equal-weight native hyperparameter_samples",
        "integration":"exact overlap of piecewise-constant native cells",
        "edge_precision":"float64 same-analysis marginal edges, verified against float32 joint edges",
        "marginal_padding":"column zero duplicates first cell; native cells are columns 1:",
        "native_secondary_cut_Msun":float(mmin[0]),
        "native_secondary_mask":"geometric primary-mass center times arithmetic q center >= mmin",
        "nonzero_native_cells":int(np.count_nonzero(native_mask)),
        "validation":{"mass_marginal_relative_max":mass_error,"q_marginal_relative_max":q_error,
                      "total_vs_exp_log_rate_relative_max":float(rate_error.max()),
                      "total_vs_exp_log_rate_relative_median":float(np.median(rate_error)),
                      "mask_disagreements":mask_disagreements,"relative_tolerance":validation_rtol},
        "redshift_reference":"Zenodo 20292639 scripts.tar.gz / make_fig_9.ipynb"}
    return PopulationRates(draws,metadata,lamb=lamb)


def load_default_bbh(path, *, primary_cut=50., q_cut=.3, z=0., chunk_size=64,
                     beta_parameter="beta", secondary_min_parameter="mlow_2",
                     secondary_taper_parameter="delta_m_2", quadrature_nodes=48,
                     mass_subdivisions=1, q_validation_max=.015,
                     q_validation_p99=.001, rate_validation_max=.06,
                     rate_validation_p99=.01):
    """Integrate Default BBH marginals and reconstruct the documented joint cut.

    R_s(joint,0) = integral_(m1>cut) (dR_s/dm1) P_s(q<q_cut|m1) dm1.
    The two single-cut rates integrate the respective released marginals.
    Each channel scales as (1+z)^lambda_s. LVK (arXiv:2605.27226v2),
    Appendix B.4 (conditional law; taper in Eqs. (B13)-(B14)), Eq. (B17).

    The high-mass/low-q intersection is reconstructed using the *conditional*
    mass-ratio law from GWTC-5 Appendix B.4 with each draw's own secondary
    taper. As an independent check, its all-mass q<q_cut integral is compared
    against the released mass-ratio marginal. Hyperparameter index maps are
    honored for both grids. Names of secondary parameters must match the file.
    """
    if primary_cut<=0 or not 0<q_cut<=1 or not np.isfinite(z) or z<0:
        raise ValueError("Invalid cut or redshift")
    if not isinstance(chunk_size,int) or chunk_size<1:
        raise ValueError("chunk_size must be a positive integer")
    if not isinstance(mass_subdivisions,int) or mass_subdivisions<1:
        raise ValueError("mass_subdivisions must be a positive integer")
    minfo=read_grid_metadata(path,"mass_1")
    qinfo=read_grid_metadata(path,"mass_ratio")
    if minfo["parameters"]!=("mass_1",) or qinfo["parameters"]!=("mass_ratio",):
        raise ValueError("Unexpected Default BBH grid coordinates")
    m=_edges(np.asarray(minfo["positions"]).ravel(),"primary mass grid")
    q=_edges(np.asarray(qinfo["positions"]).ravel(),"mass-ratio grid")
    if m[0]<=0 or q[0]<0 or q[-1]>1:
        raise ValueError("Unexpected Default BBH mass or q support")
    if not (m[0] <= primary_cut <= m[-1] and q[0] <= q_cut <= q[-1]):
        raise ValueError("Requested cut must lie within the released grid")
    if minfo["rates_shape"][1:]!=(len(m),) or qinfo["rates_shape"][1:]!=(len(q),):
        raise ValueError("Default BBH rates do not match point-grid dimensions")
    midx=grid_draw_indices(path,"mass_1")
    qidx=grid_draw_indices(path,"mass_ratio")
    q_lookup={int(v):i for i,v in enumerate(qidx)}
    if not set(midx).issubset(q_lookup):
        raise ValueError("Mass-ratio grid lacks matching primary-mass posterior draws")
    q_order=np.asarray([q_lookup[int(v)] for v in midx])
    beta=aligned_hyperparameter(path,"mass_1",beta_parameter)
    m2low=aligned_hyperparameter(path,"mass_1",secondary_min_parameter)
    delta=aligned_hyperparameter(path,"mass_1",secondary_taper_parameter)
    lamb=aligned_hyperparameter(path,"mass_1","lamb")
    rate=aligned_hyperparameter(path,"mass_1","rate")
    mlow1=aligned_hyperparameter(path,"mass_1","mlow_1")
    mmax=aligned_hyperparameter(path,"mass_1","mmax")
    if (np.any(rate<=0) or np.any(~np.isfinite(rate)) or m[0]>mlow1.min()
            or m[-1]<mmax.max() or q[0]>(m2low/mmax).min() or q[-1]<1):
        raise ValueError("Released grids do not cover the full model support or invalid rate")
    integration_m=np.unique(np.concatenate((
        (m[:-1,None]+np.diff(m)[:,None]
         *np.arange(mass_subdivisions)[None,:]/mass_subdivisions).ravel(),
        [m[-1],primary_cut])))
    draws=np.empty((len(midx),4))
    mass_total=np.empty(len(midx))
    reconstructed_q=np.empty(len(midx))
    q_integral=np.empty(len(qidx))
    q_total=np.empty(len(qidx))
    with h5py.File(path,"r") as file:
        mdata=file["posterior/rates_on_grids/mass_1/rates"]
        qdata=file["posterior/rates_on_grids/mass_ratio/rates"]
        for start in range(0,len(qidx),chunk_size):
            stop=min(len(qidx),start+chunk_size)
            density=qdata[start:stop]
            q_integral[start:stop]=integrate_linear_marginal(q,density,upper=q_cut)
            q_total[start:stop]=integrate_linear_marginal(q,density)
        for start in range(0,len(midx),chunk_size):
            stop=min(len(midx),start+chunk_size)
            density=mdata[start:stop]
            cdf=conditional_low_q_probability(integration_m[None,:],beta[start:stop,None],
                m2low[start:stop,None],delta[start:stop,None],q_cut=q_cut,
                quadrature_nodes=quadrature_nodes)
            mass_total[start:stop]=integrate_linear_marginal(m,density)
            draws[start:stop,0]=rate[start:stop]
            draws[start:stop,1]=integrate_linear_marginal(m,density,lower=primary_cut)
            interpolated=np.asarray([np.interp(integration_m,m,row) for row in density])
            reconstructed_q[start:stop]=integrate_linear_marginal(integration_m,interpolated*cdf)
            draws[start:stop,3]=integrate_linear_marginal(
                integration_m,interpolated*cdf,lower=primary_cut)
    draws[:,2]=q_integral[q_order]
    scale=np.maximum(draws[:,2],1e-12*draws[:,0])
    q_relative_difference=np.abs(reconstructed_q-draws[:,2])/scale
    total_relative_difference=np.abs(q_total[q_order]-mass_total)/rate
    mass_rate_difference=np.abs(mass_total-rate)/rate
    q_rate_difference=np.abs(q_total[q_order]-rate)/rate
    # Retain diagnostics for scientific review, rather than hide a mismatch by
    # renormalizing either released marginal or the reconstructed conditional.
    diagnostics={"conditional_vs_released_q_relative_max":float(q_relative_difference.max()),
        "conditional_vs_released_q_relative_median":float(np.median(q_relative_difference)),
        "conditional_vs_released_q_relative_p99":float(np.quantile(q_relative_difference,.99)),
        "marginal_total_relative_max":float(total_relative_difference.max()),
        "marginal_total_relative_median":float(np.median(total_relative_difference)),
        "mass_grid_vs_rate_relative_max":float(mass_rate_difference.max()),
        "mass_grid_vs_rate_relative_median":float(np.median(mass_rate_difference)),
        "mass_grid_vs_rate_relative_p99":float(np.quantile(mass_rate_difference,.99)),
        "q_grid_vs_rate_relative_max":float(q_rate_difference.max()),
        "q_grid_vs_rate_relative_p99":float(np.quantile(q_rate_difference,.99)),
        "grid_rate_discrepancy_above_1percent_count":int(np.sum(mass_rate_difference>.01))}
    tolerances={"conditional_q_max":q_validation_max,"conditional_q_p99":q_validation_p99,
                "grid_vs_rate_max":rate_validation_max,"grid_vs_rate_p99":rate_validation_p99}
    if (q_relative_difference.max()>q_validation_max
            or np.quantile(q_relative_difference,.99)>q_validation_p99
            or max(mass_rate_difference.max(),q_rate_difference.max())>rate_validation_max
            or max(np.quantile(mass_rate_difference,.99),
                   np.quantile(q_rate_difference,.99))>rate_validation_p99):
        raise ValueError(f"Default population validation failed: {diagnostics}")
    native_quantiles=np.quantile(draws[:,1:],[.05,.5,.95],axis=0)
    rescaled_quantiles=np.quantile(draws[:,1:]*(rate/mass_total)[:,None],[.05,.5,.95],axis=0)
    quantile_shifts=np.zeros_like(native_quantiles)
    np.divide(rescaled_quantiles-native_quantiles,native_quantiles,
              out=quantile_shifts,where=native_quantiles>0)
    diagnostics["hypothetical_grid_renormalization_quantile_relative_shifts"]={
        channel: [float(v) for v in quantile_shifts[:,i]]
        for i,channel in enumerate(CHANNELS[1:])}
    diagnostics["renormalization_sensitivity_only"]=(
        "Hypothetical per-draw rate/grid-total rescaling; NOT applied to results. "
        "Values are relative shifts in q05,median,q95.")
    if z!=0:
        draws*=np.power(1+z,lamb)[:,None]
    _validate_rate_subsets(draws)
    metadata={"source_file":str(Path(path).resolve()),"model":"Default BBH",
        "redshift":float(z),"native_redshift":0.,"units":"Gpc^-3 yr^-1",
        "mass_support_Msun":[float(m[0]),float(m[-1])],"q_support":[float(q[0]),float(q[-1])],
        "n_draws":len(midx),"primary_cut_Msun":float(primary_cut),"q_cut":float(q_cut),
        "integration":"piecewise-linear released marginals; conditional-law intersection",
        "joint_formula":"integral R(m1)*P(q<qcut|m1,beta,m2low,delta_m2) dm1, m1>cut",
        "conditional_hyperparameters":[beta_parameter,secondary_min_parameter,secondary_taper_parameter],
        "conditional_reference":"arXiv:2605.27226v2 Appendix B.4",
        "redshift_reference":"Zenodo 20292639 scripts.tar.gz / make_fig_2.ipynb",
        "conditional_quadrature_nodes":quadrature_nodes,
        "conditional_mass_subdivisions":mass_subdivisions,
        "model_mmax_Msun_range":[float(mmax.min()),float(mmax.max())],
        "total_rate_source":"rate hyperparameter; subpopulation grids not renormalized",
        "posterior_weights":"equal-weight native hyperparameter_samples",
        "validation_tolerances":tolerances,
        "grid_validation_note":"6% max/1% p99 allowance for validated released-grid mismatch, not nominal accuracy",
        "validation":diagnostics}
    return PopulationRates(draws,metadata,lamb=lamb)


def summarize_draws(draws, channels=CHANNELS):
    """Posterior quantiles of already integrated rates, preserving joint draws.

    For channel C, report Q_p({R_s(C)}) at p = 0.05, 0.5, 0.9 and 0.95
    over posterior draws s. These are empirical quantiles of the integrated
    rates in LVK (arXiv:2605.27226v2) (data products for Fig. 9).
    """
    draws = np.asarray(draws, dtype=float)
    if (draws.ndim != 2 or draws.shape[1] != len(channels) or not len(draws)
            or np.any(~np.isfinite(draws)) or np.any(draws < 0)):
        raise ValueError("Expected finite nonnegative draws of shape (N,channels)")
    percentiles = np.quantile(draws, [.05,.5,.9,.95], axis=0)
    return {channel: {"q05":float(percentiles[0,i]),
                      "median":float(percentiles[1,i]),
                      "upper90":float(percentiles[2,i]),
                      "upper95":float(percentiles[3,i])}
            for i,channel in enumerate(channels)}


def rate_mixture_quantile(probability, *, count_weights, exposure_yr):
    """Quantile of the notebook's two-stage Poisson-binomial/Gamma rate mixture.

    Solve sum_k p_k P(k+1,T R_p) = p, with P the regularized lower
    incomplete gamma function, p_k the event-count probabilities and T the
    exposure in years. This project mixture extends the fixed-count upper
    limit in Khalaf et al. (arXiv:2609.12052v1), Eq. (S68), using a flat rate prior.

    This is an approximate detected-rate posterior, not the intrinsic population
    hyperposterior handled elsewhere in this module.
    """
    from scipy.stats import gamma
    from scipy.optimize import brentq
    weights = np.asarray(count_weights, dtype=float)
    if not 0 < probability < 1 or exposure_yr <= 0 or np.any(weights < 0):
        raise ValueError("Require probability in (0,1), positive exposure, and nonnegative weights")
    np.testing.assert_allclose(weights.sum(), 1, atol=1e-12)
    counts = np.arange(weights.size)
    def cdf(rate):
        """F(R) = sum_k p_k P(k+1,T R) for the discrete count mixture.
        For a single count its quantile agrees with Khalaf et al.
        (arXiv:2609.12052v1), Eq. (S68)."""
        return float(weights @ gamma.cdf(rate, a=counts + 1, scale=1/exposure_yr))
    upper = 1/exposure_yr
    while cdf(upper) < probability:
        upper *= 2
    return brentq(lambda rate: cdf(rate)-probability, 0, upper)


# Single-event posterior diagnostics, shared by the probability notebook.
def float_or_nan(value):
    """Parse a reported catalog value; missing values remain NaN."""
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def normalize_posterior_weights(n, values=None, *, logarithmic=False):
    """Normalize released posterior weights without using likelihood/prior columns.

    w_i = a_i/sum_j a_j for released sample weights a_i; for log weights
    use a_i = exp(log_a_i-max_j log_a_j). Missing weights give w_i = 1/N.
    This is a sample normalization in the event-posterior analysis.
    """
    if n <= 0:
        raise ValueError('No posterior samples')
    if values is None:
        return np.full(n, 1.0 / n)
    weights = np.asarray(values, dtype=float)
    if weights.shape != (n,):
        raise ValueError('One weight is required per posterior draw')
    if logarithmic:
        if np.any(np.isnan(weights)) or np.any(np.isposinf(weights)):
            raise ValueError('Invalid log weights')
        if not np.any(np.isfinite(weights)):
            raise ValueError('All log weights are -infinity')
        weights = np.exp(weights - np.max(weights))
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError('Weights must be finite and nonnegative')
    if np.max(weights) <= 0:
        raise ValueError('Weights sum to zero')
    weights = weights / np.max(weights)
    return weights / np.sum(weights)


def summarize_event_mass_ratio(q, weights, threshold=0.3):
    """Weighted strict-cut probability and 5/50/95 percentiles of paired draws.

    For normalized sample weights w_i, p_cut = sum_(q_i<threshold) w_i
    and N_eff = 1/sum_i w_i^2. The event-wise cut probability is a catalog
    diagnostic for the selection C in Khalaf et al. (arXiv:2609.12052v1), Eq. (S67).
    """
    q = np.asarray(q, dtype=float)
    weights = normalize_posterior_weights(len(q), weights)
    if q.ndim != 1 or not np.all(np.isfinite(q)) or np.any((q <= 0) | (q > 1)):
        raise ValueError('Expected finite, ordered mass ratios 0 < q <= 1')
    if np.all(weights == weights[0]):
        quantiles = np.quantile(q, [0.05, 0.5, 0.95])
    else:
        keep = weights > 0
        order = np.argsort(q[keep])
        x, w = (q[keep][order], weights[keep][order])
        quantiles = np.interp([0.05, 0.5, 0.95], np.cumsum(w) - 0.5 * w, x)
    return dict(n_samples=len(q), n_below=int(np.count_nonzero(q < threshold)), probability=float(np.sum(weights[q < threshold])), quantiles=quantiles, weight_effective_size=float(1.0 / np.sum(weights ** 2)))


def read_event_posterior(input_info, analysis):
    """Read verified compact/HDF5 draws, preserving weights and mass pairing.

    The checked mass ratio is q = m2_detector/m1_detector =
    m2_source/m1_source. Both masses have the same (1+z) factor. This
    is the mass-ratio cut variable in Khalaf et al. (arXiv:2609.12052v1), Eq. (S67).
    """
    path = input_info['path']
    extra_weights = {}
    if input_info['kind'] == 'compact':
        info = input_info['provenance']
        with np.load(path, allow_pickle=False) as archive:
            posterior = archive['posterior_samples']
            extra_weights = {name: archive[name] for name in archive.files if name != 'posterior_samples'}
        assert list(posterior.dtype.names) == info['fields']
        assert len(posterior) == info['n_samples']
        assert hashlib.sha256(posterior.tobytes()).hexdigest() == info['posterior_bytes_sha256']
    else:
        with h5py.File(path, 'r') as handle:
            if analysis not in handle:
                raise KeyError(f'Missing {analysis}; available groups: {list(handle)}')
            group = handle[analysis]
            posterior = group['posterior_samples'][()]
            for name in ('weight', 'weights', 'log_weight', 'log_weights'):
                if name in group and isinstance(group[name], h5py.Dataset):
                    extra_weights[name] = group[name][()]
    names = posterior.dtype.names
    if names is None:
        raise ValueError('Expected structured posterior_samples')
    required = ('mass_ratio', 'mass_1', 'mass_2', 'mass_1_source', 'mass_2_source')
    if not set(required).issubset(names):
        raise ValueError(f'Missing mass columns; available: {names}')
    q = np.asarray(posterior['mass_ratio'], dtype=float).copy()
    m1, m2 = (posterior['mass_1'], posterior['mass_2'])
    assert np.all(np.isfinite(m1)) and np.all(m1 > 0)
    assert np.all(np.isfinite(m2)) and np.all(m2 > 0)
    np.testing.assert_allclose(q, m2 / m1, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(q, posterior['mass_2_source'] / posterior['mass_1_source'], rtol=1e-12, atol=1e-12)
    candidates = []
    for name in ('weight', 'weights', 'log_weight', 'log_weights'):
        if name in names:
            candidates.append((f'posterior_samples/{name}', posterior[name], name.startswith('log_')))
        if name in extra_weights:
            candidates.append((name, extra_weights[name], name.startswith('log_')))
    if len(candidates) > 1:
        raise ValueError(f'Ambiguous weight sources: {[x[0] for x in candidates]}')
    if candidates:
        weight_source, values, logarithmic = candidates[0]
        weights = normalize_posterior_weights(len(q), values, logarithmic=logarithmic)
    else:
        weight_source = 'equal-weight released posterior samples (no weight field)'
        weights = normalize_posterior_weights(len(q))
    return (q, weights, weight_source, names)


def poisson_binomial_count_distribution(probabilities):
    """Exact count probabilities for independent event classifications.

    P(N=k) is the coefficient of t^k in product_i [(1-p_i)+p_i t].
    This project count model treats membership indicators as independent
    Bernoulli draws before applying the fixed-count limit of Khalaf et al. (arXiv:2609.12052v1),
    Eq. (S68).
    """
    probabilities = np.asarray(probabilities, dtype=float)
    if probabilities.ndim != 1 or not np.all(np.isfinite(probabilities)):
        raise ValueError('Expected a finite vector of probabilities')
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError('Probabilities must lie in [0, 1]')
    weights = np.array([1.0])
    for probability in probabilities:
        weights = np.convolve(weights, [1 - probability, probability])
    np.testing.assert_allclose(weights.sum(), 1, atol=1e-12)
    return weights


def rank_events_by_probability(summaries):
    """Rank events stably by their posterior cut probability."""
    return sorted(summaries, key=lambda event: summaries[event]["probability"], reverse=True)

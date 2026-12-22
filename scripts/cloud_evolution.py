"""Compiled gravitational network with coherent quartic terms for 211 and 322.

The contact terms use the fixed initial occupation scale G M_0^2. Only
the two dominant quartic reactions are included in the 33-level network.
"""
from array import array
from copy import deepcopy
from functools import lru_cache, partial
from hashlib import sha256
from os import fstat
from pathlib import Path
import json
from time import perf_counter
from warnings import warn

import numpy as np
from numba import njit
from scipy.integrate import DenseOutput, Radau, solve_ivp
from scipy.linalg import LinAlgWarning
from scipy.linalg.lapack import dgetrf, dgetrs, zgetrf, zgetrs

if __package__:
    from . import qc_auger as a
    from . import cloud_legacy_dop as dop
else:
    import qc_auger as a
    import cloud_legacy_dop as dop

ENGINE_VERSION = 5
QUARTIC_CLOSURE = 'foster_rodd_two_level'
DEFAULT_CORRECTED_PHYSICS = dict(gw_model=a.DEFAULT_GW_MODEL, quartic_closure=QUARTIC_CLOSURE,
                                 coupling='coherent', basis='full', include_sg=True, include_gw=True)

# Signed contact overlaps in the conventions of arXiv:2611.18833, Eqs. (6)
# and (8). The last projects the same contact source on the l=5 partner
# normalized as in Eqs. (S48)–(S50). See the independent quadrature test.
CONTACT_H = 0.00183501433622
CONTACT_E3 = -0.000339941618637
CONTACT_E5 = np.sqrt(12./np.pi) * 3.68745205267e-6
ROOT=Path(__file__).resolve().parents[1]
_MIN_MASS_RATIO = .65
_TRIAL_MAX_MASS_RATIO = 1.4
_DEFAULT_LOG_TRIAL_POPULATION = np.log(64.)


def _channel_cache_path(cache_directory=None):
    directory = Path(cache_directory) if cache_directory else ROOT/'data/input/cloud'
    path = directory/f'qc_auger_channels_v{a.CHANNEL_CACHE_VERSION}.pkl'
    if not path.is_file():
        raise FileNotFoundError(f'Missing Auger channel cache: {path}. Install the evolution input bundle.')
    return path


def _file_signature(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=4)
def _channel_payload(path, signature):
    """Read and hash one generation of the trusted channel input."""
    with path.open('rb') as stream:
        payload = stream.read()
        if (_file_signature(fstat(stream.fileno())) != signature
                or _file_signature(path.stat()) != signature):
            raise ValueError(f'Auger channel cache changed during read: {path}')
    return sha256(payload).hexdigest(), payload


def _channel_pin(path, expected_sha256=None):
    digest, payload = _channel_payload(path, _file_signature(path.stat()))
    a._check_channel_cache_sha256(path, digest, expected_sha256)
    return digest, payload


@lru_cache(maxsize=4)
def _decode_channels(payload):
    """Decode the immutable bytes returned by the channel fingerprint check."""
    return a._ChannelCacheUnpickler(payload).load()


def channel_cache_sha256(cache_directory=None, *, expected_sha256=None):
    """Verify and return the released digest or a trusted custom digest."""
    return _channel_pin(_channel_cache_path(cache_directory), expected_sha256)[0]


def load_channels(cache_directory=None, *, expected_sha256=None):
    r"""Verify and load the versioned Auger channel cache.

    Each entry describes $c+d\to b+X$ and stores an emission overlap
    or the absorption pole data from Foster and Rodd (arXiv:2611.18833),
    Eqs. (S11), (S26) and (S40).

    Args:
        cache_directory: Directory containing the channel pickle; defaults to
            data/input/cloud.
        expected_sha256: Trusted fingerprint for an intentionally supplied custom
            cache. Defaults to the released cache digest.

    Returns:
        Channel data decoded with the trusted qc_auger cache reader.

    Raises:
        FileNotFoundError: The cache must be generated or installed first.
        ValueError: The SHA-256 does not match the expected fingerprint."""
    path = _channel_cache_path(cache_directory)
    _, payload = _channel_pin(path, expected_sha256)
    return deepcopy(_decode_channels(payload))


def absorption_grid(alpha_initial,basis='full',cache_directory=None,n_alpha=16,n_chi=56,
                    *, channel_sha256=None):
    r"""Cache the nonnegative horizon prefactors on an $(\alpha,\chi)$ grid.

    $(GM_0^2)^2\bar\Gamma_{H,\sigma}=\mu_{\rm rate}\alpha_0^4T_\sigma
    (w_X-m_X\Omega_H/\mu)$ with $\mu_{\rm rate}=\mu/\hbar$ in inverse seconds.
    Interpolate $T_\sigma$ and evaluate the detuning at the instantaneous state.
    Uses the leading partner partial wave of Foster and Rodd (arXiv:2611.18833),
    Eqs. (S31), (S33) and (S41). Grid spacing and cached interpolation are numerical choices.
    ``channel_sha256`` can pin a trusted custom cache in place of the released input.
    """
    cache_path = _channel_cache_path(cache_directory)
    digest, payload = _channel_pin(cache_path, channel_sha256)
    directory = cache_path.parent if cache_directory else ROOT/'data/output/evolution_cache'
    directory.mkdir(parents=True, exist_ok=True)
    key = sha256(json.dumps(dict(v=a.CHANNEL_CACHE_VERSION, engine=ENGINE_VERSION,
        channels=digest, alpha=alpha_initial, basis=basis, na=n_alpha, nc=n_chi),
        sort_keys=True).encode()).hexdigest()
    path = directory/f'cloud_absorption_{key[:16]}.npz'
    try:
        file_signature = _file_signature(path.stat())
    except FileNotFoundError:
        file_signature = None
    return _absorption_grid_for_file(path,key,file_signature,payload,
                                    alpha_initial,basis,n_alpha,n_chi)


@lru_cache(maxsize=3)
def _absorption_grid_for_file(path,key,file_signature,payload,
                              alpha_initial,basis,n_alpha,n_chi):
    """Read a validated file generation or rebuild it from the pinned inputs."""
    levels=a.LEVELS_33 if basis=='full' else a.LEVELS_33[:2]
    channels=[c for c in _decode_channels(payload)
              if max(c.b,c.c,c.d)<len(levels) and c.kind=='absorption']
    alpha_axis=np.linspace(.65*alpha_initial,1.025*alpha_initial,n_alpha)
    # Extra samples near extremality resolve the horizon square root.
    chi_axis=np.unique(np.r_[np.linspace(1.e-7,.95,n_chi),.97,.98,.99,.995,.998,.999,.9999,.9999999])
    expected_shape=(len(alpha_axis),len(chi_axis),len(channels))
    saved=a._load_derived_npz(path,key) if file_signature is not None else None
    if (saved is not None and set(saved)=={'alpha','chi','table'}
            and np.array_equal(saved['alpha'],alpha_axis)
            and np.array_equal(saved['chi'],chi_axis)
            and saved['table'].shape==expected_shape and saved['table'].dtype==np.float32
            and np.isfinite(saved['table']).all() and (saved['table']>=0).all()):
        table=saved['table']
    else:
        _,table=a.build_absorption_rate_grid(channels,levels,alpha_axis,chi_axis,
            1.,1./a.eV_to_Hz,progress=False,factor_out_detuning=True)
        table=table.astype(np.float32)
        if table.shape!=expected_shape or not np.isfinite(table).all() or (table<0).any():
            raise ValueError('Generated absorption prefactors are invalid')
        a._save_derived_npz(path,key,dict(alpha=alpha_axis,chi=chi_axis,table=table))
    for array in (alpha_axis,chi_axis,table):
        array.setflags(write=False)
    return alpha_axis,chi_axis,table


_last_compacted_absorption = None


def _compact_zero_absorption(network, table):
    r"""Remove gravitational absorption terms with identically zero prefactors.

    The bilinear rate prefactor $T_k=\sum_{p,q=0}^1 w_{pq}T_{i+p,j+q,k}$
    vanishes for a column whose table entries are all zero. This makes its
    population and black-hole flux terms vanish in Foster and Rodd
    (arXiv:2611.18833), Eqs. (S33), (S51)–(S54). The contact coefficient
    includes the separate amplitude of Eq. (6), so retain that slot.
    """
    global _last_compacted_absorption
    previous = _last_compacted_absorption
    if previous is not None and previous[0] is network and previous[1] is table:
        return previous[2]

    active = np.any(table, axis=(0, 1))
    contact_absorption, contact_emission = network[18]
    active[contact_absorption] = True
    if active.all():
        compacted = network, table
    else:
        indices = np.flatnonzero(active)
        channels = tuple(values[indices] for values in network[8:12])
        contact = np.array((np.searchsorted(indices, contact_absorption), contact_emission),
                           dtype=np.int64)
        compacted_table = np.take(table, indices, axis=2)
        for array in (*channels, contact, compacted_table):
            array.setflags(write=False)
        compacted = network[:8] + channels + network[12:18] + (contact, network[19]), compacted_table

    # Keep one immutable table generation for successive cases at the same
    # alpha. Identity matching also invalidates the cache on a table reload.
    if not table.flags.writeable and all(not array.flags.writeable for array in network[:-1]):
        _last_compacted_absorption = network, table, compacted
    return compacted


def _network(basis,gw_model,channel_sha256=None):
    path = _channel_cache_path()
    _, payload = _channel_pin(path, channel_sha256)
    return _network_for_channels(basis,gw_model,payload)


def _grid_gw_network(levels, model, directory):
    r"""Cache the fixed GW matrix elements used in Foster and Rodd, Eq. (S53)
    (arXiv:2611.18833), across grid workers.

    Only the ordered indices, strengths, quadrupole mask and multipole orders
    are shared. The splitting $\delta=(w_i-w_f)/\alpha^2$ and the rate
    $C=\mu_{\rm rate}\alpha_0^2\alpha^6 S(\delta,\alpha)$ are recomputed
    for each state. See `gw_transition_network` for the multipole prescription.
    """
    if len(levels) <= 2:
        return a.gw_transition_network(levels, model)
    import platform
    import scipy
    import sympy
    # The radial integrals and angular factors depend only on this ordered
    # basis and the implementation in qc_auger, independently of the Auger input.
    spec = (model, [(level.n, level.ell, level.m) for level in levels],
            sha256(Path(a.__file__).read_bytes()).hexdigest(),
            platform.system(), platform.machine(), np.__version__, scipy.__version__,
            sympy.__version__)
    key = sha256(json.dumps(spec).encode()).hexdigest()
    path = directory / f"gw_transitions_{key[:20]}.npz"
    fields = ('initial', 'final', 'strength', 'quadrupole', 'order')
    cached = a._load_derived_npz(path, key)
    if cached is not None and set(cached) == set(fields):
        arrays = tuple(cached[name] for name in fields)
        i, j, strength, _, order = arrays
        if (i.ndim == 1 and all(v.shape == i.shape for v in arrays)
                and all(v.dtype == dt for v,dt in zip(
                    arrays, (np.int64, np.int64, np.float64, np.bool_, np.int64)))
                and np.all((i >= 0) & (i < len(levels)) & (j >= 0) & (j < len(levels)) & (i != j))
                and np.all(np.isfinite(strength) & (strength > 0.)) and np.all(order >= 0)):
            return arrays
    arrays = a.gw_transition_network(levels, model)
    try:
        directory.mkdir(parents=True, exist_ok=True)
        a._save_derived_npz(path, key, dict(zip(fields, arrays)))
    except OSError as error:
        # A read-only installation can still evaluate the complete network.
        warn(f'Could not persist GW matrix elements at {path}: {error}', RuntimeWarning)
    return arrays


@lru_cache(maxsize=8)
def _network_for_channels(basis,gw_model,payload):
    r"""Assemble the level coefficients and channel selection for the cloud ODE.

    For an emitting channel, $E_\sigma=4\sum_\ell|I_\ell|^2/\sqrt{2\epsilon}$
    multiplies $\mu_{\rm rate}\alpha_0^4$. For $322+322\to211+X$ the
    $\ell=3$ fraction is $|I_3|^2/(|I_3|^2+|I_5|^2)$.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S24), (S26), (S49) and (S53).
    The GW channels are selected by qc_auger.gw_transition_network.
    """
    levels=a.LEVELS_33 if basis=='full' else a.LEVELS_33[:2]
    channels = _decode_channels(payload)
    channels=[c for c in channels if max(c.b,c.c,c.d)<len(levels)]
    emission=[c for c in channels if c.kind=='emission']
    absorption=[c for c in channels if c.kind=='absorption']
    principal=np.array([l.n for l in levels],dtype=np.int64)
    ell=np.array([l.ell for l in levels],dtype=np.int64)
    magnetic=np.array([l.m for l in levels],dtype=np.int64)
    from scipy.special import gammaln
    log_prefactor=np.array([(4*l.ell+2)*np.log(2.)+gammaln(l.n+l.ell+1)
        -(2*l.ell+4)*np.log(float(l.n))-gammaln(l.n-l.ell)
        +2*(gammaln(l.ell+1)-gammaln(2*l.ell+1)-gammaln(2*l.ell+2)) for l in levels])
    # The full basis has 33 levels. Keep channel lookups compact in the
    # scattering loops. The emitted magnetic number must remain signed.
    def indices(channels,which):
        return np.array([getattr(c,which) for c in channels],dtype=np.uint8)
    emission_norm=np.array([4/np.sqrt(2*c.epsilon)*c.overlap**2 for c in emission])
    absorption_m=np.array([c.m_x for c in absorption],dtype=np.int8)
    si_h=next(i for i,c in enumerate(absorption) if (c.b,c.c,c.d)==(1,0,0))
    si_e=next(i for i,c in enumerate(emission) if (c.b,c.c,c.d)==(0,1,1))
    calc=a.AugerOverlapCalculator(a.LEVELS_33[:2],x_max=300.,dx_outer=.1)
    eps=1./72.
    i3=calc.emission_overlap(a.Channel(0,1,1,eps,3,3,'emission'))
    i5=calc.emission_overlap(a.Channel(0,1,1,eps,3,5,'emission'))
    fraction3=i3*i3/(i3*i3+i5*i5)
    network = (principal,ell,magnetic,log_prefactor,
        indices(emission,'b'),indices(emission,'c'),indices(emission,'d'),emission_norm,
        indices(absorption,'b'),indices(absorption,'c'),indices(absorption,'d'),absorption_m,
        *_grid_gw_network(levels, gw_model, ROOT/'data/output/evolution_cache'),
        np.array([a.flat_annihilation_coefficient(l) for l in levels]),
        np.array([si_h,si_e],dtype=np.int64),float(fraction3))
    for array in network[:-1]:
        array.setflags(write=False)
    return network


@njit(cache=not __package__)
def _mixed_coefficients(sg_h,sg_e,alpha,mu_rate,fourth_power,chi,coherent,fraction3,alpha_initial):
    r"""Combine the signed contact and gravitational amplitudes for 211 and 322.

    With $n=N/(GM_0^2)$, $\lambda=(\mu/f)^2$, $P=G^{-1/2}$ and
    $u=\bar\lambda/q=\alpha^2(P/f)^2/8$, the SI-only coefficients are
    $H=8\tilde r_+\mu_{\rm rate}\alpha_0^4\alpha^3(u I_{\lambda,H})^2$
    and $E_\ell=2\pi\mu_{\rm rate}\alpha_0^4(u I_{\lambda,\ell})^2$.
    Here $\tilde r_+=1+\sqrt{1-\chi^2}$ and $\alpha=\alpha_0 M/M_0$.
    Coherent rates are $(\sqrt{H_G}-\sqrt{H})^2$ and
    $\sum_{\ell=3,5}(\sqrt{F_\ell E_G}+\mathrm{sgn}(I_{\lambda,\ell})
    \sqrt{E_\ell})^2$ with $F_5=1-F_3$. Adding rates omits interference.
    Foster and Rodd (arXiv:2611.18833), Eqs. (4), (6), (8), (S48)–(S51).
    The small contact $\ell=5$ projection extends their truncated Eq. (8).
    The horizon term uses the regulated gravitational modulus and the
    leading contact amplitude, with the relative sign of Eq. (6).
    """
    r_plus=1.+np.sqrt(max(1.-chi*chi,0.))
    common=mu_rate*alpha_initial**4*alpha**4*fourth_power/64.
    h_amp=np.sqrt(8.*r_plus*alpha**3*common)*CONTACT_H
    e_scale=np.sqrt(2.*np.pi*common)
    if coherent:
        h=(np.sqrt(max(sg_h,0.))-h_amp)**2
        e3=np.sqrt(max(sg_e*fraction3,0.))+e_scale*CONTACT_E3
        e5=np.sqrt(max(sg_e*(1.-fraction3),0.))+e_scale*CONTACT_E5
        return h,e3*e3+e5*e5
    return sg_h+h_amp*h_amp,sg_e+e_scale**2*(CONTACT_E3**2+CONTACT_E5**2)


@njit(cache=not __package__,inline='always')
def _interpolation_cell(alpha_axis,chi_axis,alpha,chi):
    r"""Compute bilinear weights at the grid-clamped $(\alpha,\chi)$.

    With fractional cell coordinates $u,v$, the weights are
    $w_{00}=(1-u)(1-v)$, $w_{10}=u(1-v)$, $w_{01}=(1-u)v$, $w_{11}=uv$.
    This numerical interpolation serves Foster and Rodd (arXiv:2611.18833), Eq. (S33).
    """
    x=min(max(alpha,alpha_axis[0]),alpha_axis[-1])
    y=min(max(chi,chi_axis[0]),chi_axis[-1])
    ix=max(0,min(np.searchsorted(alpha_axis,x,side='right')-1,len(alpha_axis)-2))
    iy=max(0,min(np.searchsorted(chi_axis,y,side='right')-1,len(chi_axis)-2))
    tx=(x-alpha_axis[ix])/(alpha_axis[ix+1]-alpha_axis[ix])
    ty=(y-chi_axis[iy])/(chi_axis[iy+1]-chi_axis[iy])
    return ix,iy,(1-tx)*(1-ty),tx*(1-ty),(1-tx)*ty,tx*ty


@njit(cache=not __package__,inline='always')
def _coefficient_at(table,cell,k):
    r"""Interpolate $T_k=\sum_{p,q=0}^1w_{pq}T_{i+p,j+q,k}$ for a single channel.

    $T_k$ is the normalized nonnegative prefactor from Foster and Rodd
    (arXiv:2611.18833), Eqs. (S31), (S33) and (S41).
    """
    ix,iy,w00,w10,w01,w11=cell
    return (w00*table[ix,iy,k]+w10*table[ix+1,iy,k]
            +w01*table[ix,iy+1,k]+w11*table[ix+1,iy+1,k])


def _scattering_groups(network):
    r"""Find consecutive channels with the same incoming pair $(c,d)$.

    In Foster and Rodd (arXiv:2611.18833), Eqs. (S51)–(S54), each channel
    contributes $(+R,-R,-R)$ to $(b,c,d)$. Holding the two incoming sums
    locally preserves their update order as long as $b$ is distinct from
    both. Fall back to single-channel updates for overlapping indices.
    """
    groups = []
    for b, c, d in (network[4:7], network[8:11]):
        if np.any((b == c) | (b == d)):
            return None
        boundary = (c[1:] != c[:-1]) | (d[1:] != d[:-1])
        groups.append(np.r_[0, 1 + np.flatnonzero(boundary), len(c)] if len(c)
                      else np.zeros(1, dtype=np.int64))
    return tuple(groups)


@njit(cache=not __package__)
def _fused_scattering(n,seed,frequencies,network,cell,table,parameters,alpha,chi,groups=None):
    r"""Accumulate bound occupations and black-hole flux from $c+d\to b+X$.

    $C_\sigma=\mu_{\rm rate}\alpha_0^4 T_\sigma(w_X-m_X\Omega_H/\mu)$
    for gravitational absorption. For $n_i=N_i/(GM_0^2)$ and
    $s=(GM_0^2)^{-1}$, the rate is
    $R_\sigma=C_\sigma n_c n_d(n_b+s)$ for $C_\sigma\ge0$ and
    $R_\sigma=C_\sigma n_b(n_c+s)(n_d+s)$ for negative absorption.
    Each channel adds $(+1,-1,-1)R_\sigma$ to $(b,c,d)$.
    Absorption also contributes $(w_c+w_d-w_b)R_\sigma$ and $m_XR_\sigma$
    to the scaled energy and angular flux, where $w_i=\omega_i/\mu$.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S11), (S26), (S33) and (S51)–(S54).
    The optional quartic term changes only the two coefficients in
    `_mixed_coefficients` (arXiv:2611.18833, Eqs. (6) and (8)).
    """
    eb,ec,ed,enorm=network[4:8]
    ab,ac,ad,am=network[8:12]
    ih,ie=network[18]
    alpha0,mu_rate,_,fourth,sg_on,_,coherent,_=parameters
    alpha04=alpha0**4
    change=np.zeros_like(n)
    energy=0.;angular=0.
    if sg_on==0 and fourth==0:return change,energy,angular
    horizon=a._horizon_frequency_ratio(alpha,chi,1.+np.sqrt(max(1.-chi*chi,0.)))
    grav_scale=mu_rate*alpha04*sg_on
    h=0.;e=0.
    if fourth>0:
        omega_h=frequencies[ac[ih]]+frequencies[ad[ih]]-frequencies[ab[ih]]
        sg_h=_coefficient_at(table,cell,ih)*grav_scale*(omega_h-am[ih]*horizon)
        sg_e=enorm[ie]*grav_scale
        h,e=_mixed_coefficients(sg_h,sg_e,alpha,mu_rate,fourth,chi,coherent>0,network[19],alpha0)
    # Keep all channel sums in their original order, including two
    # successive subtractions when both incoming levels coincide.
    for slot in range(len(groups[0])-1 if groups is not None else (len(enorm) if sg_on else 1)):
        if groups is None:
            start=slot if sg_on else ie
            end=start+1
        else:
            start,end=groups[0][slot],groups[0][slot+1]
        c,d=ec[start],ed[start]
        nc,nd=n[c],n[d]
        x,y=change[c],change[d]
        for k in range(start,end):
            b=eb[k]
            coefficient=e if fourth>0 and k==ie else enorm[k]*grav_scale
            rate=coefficient*nc*nd*(n[b]+seed)
            change[b]+=rate
            if groups is None:
                change[c]-=rate;change[d]-=rate
            else:
                x-=rate
                if c==d:x-=rate
                else:y-=rate
        if groups is not None:
            change[c]=x
            if c!=d:change[d]=y
    for slot in range(len(groups[1])-1 if groups is not None else (len(ab) if sg_on else 1)):
        if groups is None:
            start=slot if sg_on else ih
            end=start+1
        else:
            start,end=groups[1][slot],groups[1][slot+1]
        c,d=ac[start],ad[start]
        nc,nd=n[c],n[d]
        x,y=change[c],change[d]
        omega_pair=frequencies[c]+frequencies[d]
        for k in range(start,end):
            b=ab[k]
            omega_x=omega_pair-frequencies[b]
            coefficient=(h if fourth>0 and k==ih else
                _coefficient_at(table,cell,k)*grav_scale*(omega_x-am[k]*horizon))
            if coefficient>=0:rate=coefficient*nc*nd*(n[b]+seed)
            else:rate=coefficient*n[b]*(nc+seed)*(nd+seed)
            change[b]+=rate
            if groups is None:
                change[c]-=rate;change[d]-=rate
            else:
                x-=rate
                if c==d:x-=rate
                else:y-=rate
            energy+=omega_x*rate
            angular+=am[k]*rate
        if groups is not None:
            change[c]=x
            if c!=d:change[d]=y
    return change,energy,angular


@njit(cache=not __package__, inline='always')
def _log_population_switch(seed):
    # Keep one-boson seeds in log coordinates and stop dividing by an
    # exponentially smaller n when a mode decays essentially to zero.
    return max(-480., min(-230., np.log(seed)-40.)) if seed > 0. else -230.


@njit(cache=not __package__)
def _population_coordinates(state, seed, log_cap):
    log_switch = _log_population_switch(seed)
    scale = np.exp(log_switch)
    population = np.empty_like(state)
    slope = np.empty_like(state)
    logarithmic = np.empty(len(state), dtype=np.bool_)
    for i in range(len(state)):
        logarithmic[i] = state[i] >= log_switch
        if logarithmic[i]:
            population[i] = np.exp(min(state[i], log_cap))
            slope[i] = population[i]
        else:
            # The linear continuation includes a small signed interval around
            # n=0 so implicit stages can resolve the non-negative boundary.
            population[i] = scale * max(1. + (state[i] - log_switch), -1.)
            slope[i] = scale
    return population, slope, logarithmic


@njit(cache=not __package__)
def _rhs(log_time,state,network,alpha_axis,chi_axis,table,parameters,
         log_cap=_DEFAULT_LOG_TRIAL_POPULATION, mass_cap=_TRIAL_MAX_MASS_RATIO, groups=None):
    r"""Evaluate $d(u_i,r,j)/d\ln t=t(\dot n_i/n'_i(u_i),\dot r,\dot j)$.

    $n_i=N_i/(GM_0^2)$, $r=M/M_0$, $j=J/(GM_0^2)$, $\alpha=\alpha_0r$,
    $\chi=j/r^2$, and $t$ is in seconds. The population coordinate $u_i$
    equals $\ln n_i$ above a microscopic switch and continues linearly
    below it, with continuous $n_i$ and $n'_i$. With signed growth rate $\gamma_i$,
    $S_i=\gamma_i n_i+\max(\gamma_i,0)/(GM_0^2)$ and
    $\dot n_i=S_i+\sum_\sigma\nu_{i\sigma}R_\sigma
     -2A_i n_i^2+\sum_k(R_{k\to i}-R_{i\to k})$.
    Here $A_i=\mu_{\rm rate}D_i\alpha^{4\ell_i+10}/(2r^2)$, with the
    linear-in-$\alpha$ fits for 211/322 and flat-space values for higher modes.
    $\dot r=\alpha_0(\sum_{H}w_XR_\sigma-\sum_iw_iS_i)$ and
    $\dot j=\sum_{H}m_XR_\sigma-\sum_im_iS_i$, where $w=\omega/\mu$.
    Foster and Rodd (arXiv:2611.18833), Eqs. (10), (S51)–(S54), (S56), and
    Yoshino and Kodama (arXiv:1312.2326), Eq. (57c).
    The contact terms use Eqs. (6) and (8) with the normalization in
    _mixed_coefficients. Only the historical mass-quadrupole option uses
    $C_{322\to211}=5\times10^{-6}\mu_{\rm rate}\alpha^{10}$ for that channel,
    based on Baryakhtar et al. (arXiv:2011.11646), Eq. (101).
    """
    (principal,ell,magnetic,log_prefactor,eb,ec,ed,enorm,ab,ac,ad,am,
     ti,tf,ts,tq,to,ann,si_indices,fraction3)=network
    alpha0,mu_rate,seed,si_fourth,sg_on,gw_on,coherent,special=parameters
    count=len(principal)
    occupation,slope,_=_population_coordinates(state[:count],seed,log_cap)
    # Bound the extrapolation seen by Newton stages well outside the
    # accepted mass and spin domain.
    mass=min(max(state[count],.05),mass_cap)
    angular=state[count+1]
    chi=min(max(angular/(mass*mass),0.),1.)
    alpha=alpha0*mass
    frequencies,rates=a._level_frequencies_and_rates(principal,ell,magnetic,
        log_prefactor,alpha,chi,mu_rate)
    sr=rates*occupation+np.maximum(rates,0.)*seed
    change=sr.copy()
    cell=_interpolation_cell(alpha_axis,chi_axis,alpha,chi)
    scattering,absorbed_energy,absorbed_angular=_fused_scattering(
        occupation,seed,frequencies,network,cell,table,parameters,alpha,chi,groups)
    change+=scattering
    mass_change=alpha0*(absorbed_energy-np.dot(frequencies,sr))
    angular_change=absorbed_angular-np.dot(magnetic.astype(np.float64),sr)
    if gw_on>0:
        change+=a._accumulate_gw_transitions(occupation,seed,frequencies,ti,tf,
            ts,tq,to,alpha,alpha0,mu_rate)
        if special>0:
            transition=5.e-6*mu_rate*alpha**10*occupation[1]*(occupation[0]+seed)
            change[1]-=transition;change[0]+=transition
        for i in range(count):
            if i<2:
                coefficient=.011 if i==0 else 6.5e-7
                correction=2.65 if i==0 else 1.74
                scaled=mu_rate/2*coefficient*max(1-correction*alpha,0.)*alpha**(4*ell[i]+10)/mass**2
            else:
                scaled=.5*mu_rate*ann[i]*alpha**(4*ell[i]+10)/mass**2
            change[i]-=2*scaled*occupation[i]**2
    result=np.empty(count+2)
    result[:count]=change/slope
    result[count]=mass_change;result[count+1]=angular_change
    return np.exp(log_time)*result


@njit(cache=not __package__)
def _scatter_jac(jac,inverse,logarithmic,b,c,d,rate,db,dc,dd,energy,angular):
    r"""Add channel contributions to the population Jacobian of `_rhs`.

    $\partial_{u_j}(\nu_iR/n'_i)
     =\nu_i[\partial_{u_j}R-R\delta_{ij}\partial_{u_i}\ln n'_i]/n'_i$.
    The black-hole rows add the energy and angular weights times
    $\partial_{\ln n_j}R$. Differentiate Foster and Rodd (arXiv:2611.18833),
    Eqs. (S51), (S53) and (S54), in the normalized state variables.
    """
    for column,derivative in ((b,db),(c,dc),(d,dd)):
        jac[b,column]+=derivative*inverse[b]
        jac[c,column]-=derivative*inverse[c]
        jac[d,column]-=derivative*inverse[d]
        jac[-2,column]+=energy*derivative
        jac[-1,column]+=angular*derivative
    # Differentiate the denominator channel by channel to avoid subtracting
    # the entire RHS, including the large population-independent SR term.
    if logarithmic[b]:jac[b,b]-=rate*inverse[b]
    if logarithmic[c]:jac[c,c]+=rate*inverse[c]
    if logarithmic[d]:jac[d,d]+=rate*inverse[d]


@njit(cache=not __package__)
def _transition_jac(jac,n,slope,inverse,logarithmic,initial,final,coefficient,seed):
    r"""Differentiate $R_{i\to f}=C n_i(n_f+s)$ in the population equations.

    The contributions are $J_{if}=-Cn_f$, $J_{fi}=Cn_i(n_f+s)/n_f$,
    $J_{ff}=-Cn_i s/n_f$ before multiplication by $t$.
    This differentiates the last sum of Foster and Rodd (arXiv:2611.18833), Eq. (S53).
    """
    if not logarithmic[initial]:
        jac[initial,initial]-=coefficient*(n[final]+seed)
    jac[initial,final]-=coefficient*n[initial]*inverse[initial]*slope[final]
    jac[final,initial]+=coefficient*slope[initial]*(n[final]+seed)*inverse[final]
    if logarithmic[final]:
        jac[final,final]-=coefficient*n[initial]*seed*inverse[final]
    else:
        jac[final,final]+=coefficient*n[initial]


@njit(cache=not __package__)
def _jacobian(log_time,state,network,aa,cc,table,parameters,
              log_cap=_DEFAULT_LOG_TRIAL_POPULATION, mass_cap=_TRIAL_MAX_MASS_RATIO, groups=None):
    r"""Build $J_{ij}=\partial F_i/\partial y_j$ for $F=dy/d\ln t$ in `_rhs`.

    Interior population columns differentiate the normalized rates of Foster and Rodd
    (arXiv:2611.18833), Eqs. (S51)–(S54), using the instantaneous detuning
    $w_X-m_X\Omega_H/\mu$ from Eqs. (S31) and (S33).
    The two black-hole columns use
    $[F(y+h e_j)-F(y-h e_j)]/(2h)$ with $h=10^{-6}\max(|y_j|,0.1)$.
    """
    (principal,ell,magnetic,log_prefactor,eb,ec,ed,enorm,ab,ac,ad,am,
     ti,tf,ts,tq,to,ann,si_indices,fraction3)=network
    alpha0,mu_rate,seed,si_fourth,sg_on,gw_on,coherent,special=parameters
    count=len(principal)
    n,slope,logarithmic=_population_coordinates(state[:count],seed,log_cap)
    inverse=1./slope
    mass=min(max(state[count],.05),mass_cap)
    chi=min(max(state[count+1]/mass**2,0.),1.)
    alpha=alpha0*mass
    freq,gamma=a._level_frequencies_and_rates(principal,ell,magnetic,
        log_prefactor,alpha,chi,mu_rate)
    jac=np.zeros((count+2,count+2))
    for i in range(count):
        jac[i,i]=-max(gamma[i],0.)*seed*inverse[i] if logarithmic[i] else gamma[i]
        jac[count,i]=-alpha0*freq[i]*gamma[i]*slope[i]
        jac[count+1,i]=-magnetic[i]*gamma[i]*slope[i]
    cell=_interpolation_cell(aa,cc,alpha,chi)
    horizon=a._horizon_frequency_ratio(alpha,chi,1.+np.sqrt(max(1.-chi*chi,0.)))
    grav_scale=mu_rate*alpha0**4*sg_on
    ih,ie=si_indices
    h=0.;e=0.
    if si_fourth>0:
        omega_h=freq[ac[ih]]+freq[ad[ih]]-freq[ab[ih]]
        h,e=_mixed_coefficients(_coefficient_at(table,cell,ih)*grav_scale*(omega_h-am[ih]*horizon),
            enorm[ie]*grav_scale,
            alpha,mu_rate,si_fourth,chi,coherent>0,fraction3,alpha0)
    for slot in range(len(enorm) if sg_on else int(si_fourth>0)):
        k=slot if sg_on else ie
        b,c,d=eb[k],ec[k],ed[k]
        coefficient=e if si_fourth>0 and k==ie else enorm[k]*grav_scale
        rate=coefficient*n[c]*n[d]*(n[b]+seed)
        db=coefficient*n[c]*n[d]*slope[b]
        dc=rate if logarithmic[c] else coefficient*slope[c]*n[d]*(n[b]+seed)
        dd=rate if logarithmic[d] else coefficient*n[c]*slope[d]*(n[b]+seed)
        _scatter_jac(jac,inverse,logarithmic,b,c,d,rate,db,dc,dd,0.,0.)
    for slot in range(len(ab) if sg_on else int(si_fourth>0)):
        k=slot if sg_on else ih
        b,c,d=ab[k],ac[k],ad[k]
        omega_x=freq[c]+freq[d]-freq[b]
        coefficient=(h if si_fourth>0 and k==ih else
            _coefficient_at(table,cell,k)*grav_scale*(omega_x-am[k]*horizon))
        if coefficient>=0:
            rate=coefficient*n[c]*n[d]*(n[b]+seed)
            db=coefficient*n[c]*n[d]*slope[b]
            dc=rate if logarithmic[c] else coefficient*slope[c]*n[d]*(n[b]+seed)
            dd=rate if logarithmic[d] else coefficient*n[c]*slope[d]*(n[b]+seed)
        else:
            rate=coefficient*n[b]*(n[c]+seed)*(n[d]+seed)
            db=rate if logarithmic[b] else coefficient*slope[b]*(n[c]+seed)*(n[d]+seed)
            dc=coefficient*n[b]*slope[c]*(n[d]+seed)
            dd=coefficient*n[b]*(n[c]+seed)*slope[d]
        energy=alpha0*omega_x
        _scatter_jac(jac,inverse,logarithmic,b,c,d,rate,db,dc,dd,energy,float(am[k]))
    if gw_on>0:
        for k in range(len(ti)):
            delta=(freq[ti[k]]-freq[tf[k]])/alpha**2
            if delta<=0:continue
            spectral=a._gw_spectral_factor(delta,alpha,tq[k],to[k])
            coefficient=mu_rate*alpha0**2*alpha**6*spectral*ts[k]
            _transition_jac(jac,n,slope,inverse,logarithmic,ti[k],tf[k],coefficient,seed)
        if special>0:
            _transition_jac(jac,n,slope,inverse,logarithmic,1,0,5.e-6*mu_rate*alpha**10,seed)
        for i in range(count):
            if i<2:
                coefficient=.011 if i==0 else 6.5e-7
                correction=2.65 if i==0 else 1.74
                scaled=mu_rate/2*coefficient*max(1-correction*alpha,0.)*alpha**(4*ell[i]+10)/mass**2
            else:
                scaled=.5*mu_rate*ann[i]*alpha**(4*ell[i]+10)/mass**2
            jac[i,i]-=(2. if logarithmic[i] else 4.)*scaled*n[i]
    log_switch=_log_population_switch(seed)
    for i in range(count):
        if state[i] > log_cap or state[i] < log_switch-2.:
            jac[:,i]=0.
    age=np.exp(log_time)
    jac*=age
    for column in (count,count+1):
        step=1.e-6*max(abs(state[column]),.1)
        plus=state.copy();minus=state.copy()
        plus[column]+=step;minus[column]-=step
        jac[:,column]=(_rhs(log_time,plus,network,aa,cc,table,parameters,log_cap,mass_cap,groups)
                      -_rhs(log_time,minus,network,aa,cc,table,parameters,log_cap,mass_cap,groups))/(2*step)
    return jac


@njit(cache=not __package__)
def _check_cloud_state(state,lower,log_switch,log_cap,mass_cap):
    """Validate an accepted state and report whether all modes are logarithmic."""
    count=len(lower)
    mass,angular=state[count],state[count+1]
    if (not .05<mass<mass_cap or not np.isfinite(angular) or angular>mass**2):
        raise RuntimeError('Accepted state outside the cloud solver domain')
    all_log=True
    for i in range(count):
        if not lower[i]<=state[i]<=log_cap:
            raise RuntimeError('Accepted state outside the cloud solver domain')
        if state[i]<log_switch:
            all_log=False
    return all_log


@njit(cache=not __package__)
def _check_cloud_output(states,lower,log_switch,log_cap,mass_cap):
    """Apply the same bounds to all requested dense-output samples."""
    for i in range(states.shape[1]):
        _check_cloud_state(states[:,i],lower,log_switch,log_cap,mass_cap)


def corrected_solver_method(alpha_initial, f_GeV, method='auto'):
    """Resolve the corrected solver backend recorded with each grid row."""
    if method != 'auto':
        return method
    if f_GeV > 1.e17:
        return 'LSODA'
    return 'stiff_radau' if alpha_initial >= .15 else 'Radau'


def solve_cloud(*,alpha_initial=.1,chi_initial=.9,mass_initial_msun=10.,
                f_GeV=np.inf,basis='full',coupling='coherent',include_sg=True,
                include_gw=True,gw_model=a.DEFAULT_GW_MODEL,t_years=None,
                rtol=1.e-5,atol=1.e-8,method='auto',max_step=.08,
                initial_log_occupation=None,qc_max=.1,max_nfev=2_000_000,
                max_runtime_s=240.,grid_resolution=(16,56),use_jacobian=True,
                no_cloud_floor=1.e-30,channel_sha256=None,capture_samples=False):
    r"""Evolve the normalized occupation, black-hole mass and angular momentum.

    $n_i=N_i/(GM_0^2)$, $s=1/(GM_0^2)$, $r=M/M_0$, $\alpha=\alpha_0r$,
    $\chi=J/(GM_0^2r^2)$, $q_{c,i}=\mu N_i/M=\alpha_0 n_i/r$ and
    $q_{c,\mathrm{tot}}=\sum_i q_{c,i}$. The ODE in log time is `_rhs`,
    adapted from Foster and Rodd (arXiv:2611.18833), Eqs. (S51)–(S54).
    The cloud fraction follows the normalization of Khalaf et al.
    (arXiv:2609.12052), Eq. (S5).

    The `stiff_radau` method limits oversolving of Radau's Newton
    stages. The requested local error tolerances still govern step acceptance.
    With `capture_samples`, return the accepted states in columns
    $(\mu t,n_{211},n_{322},\chi,\alpha)$ in addition to the requested output.

    $f=\infty$ disables the quartic. Additive coupling adds rates in the
    two retained channels. Coherent coupling interferes the signed contact
    amplitudes separately for absorption and each emission partial wave, using
    Foster and Rodd (arXiv:2611.18833), Eqs. (6), (8) and (S48)–(S50) as
    the physical prescription. Higher levels retain the gravitational network.
    ``channel_sha256`` can pin a trusted custom cache in place of the released input.
    """
    if not 0<alpha_initial<=.2 or not 0<chi_initial<1 or not (0<mass_initial_msun<np.inf):
        raise ValueError('Require 0<alpha0<=0.2, 0<chi0<1, M0>0')
    if not (f_GeV>0) or basis not in ('full','two_level') or coupling not in ('coherent','additive'):
        raise ValueError('Invalid f, basis, or coupling')
    if gw_model not in (a.DEFAULT_GW_MODEL,'mass_quadrupole','flat_stress'):
        raise ValueError('Unknown GW prescription')
    if not qc_max>0:
        raise ValueError('qc_max must be positive')
    times=np.geomspace(.01,1.e10,1200) if t_years is None else np.asarray(t_years,dtype=float)
    if times.ndim!=1 or len(times)<2 or np.any(~np.isfinite(times)) or np.any(times<=0) or np.any(np.diff(times)<=0):
        raise ValueError('t_years must be positive and strictly increasing')
    start=perf_counter()
    channel_sha256,_=_channel_pin(_channel_cache_path(),channel_sha256)
    network=_network(basis,gw_model,channel_sha256)
    count=len(network[0])
    mu_eV=a.mu_f(alpha_initial,mass_initial_msun)
    mu_rate=mu_eV*a.eV_to_Hz
    scale=a.GN_GEV*(mass_initial_msun*a.MSUN_GEV)**2
    seed=1/scale
    fourth=0. if np.isinf(f_GeV) else (1/np.sqrt(a.GN_GEV)/f_GeV)**4
    parameters=np.array([alpha_initial,mu_rate,seed,fourth,float(include_sg),
        float(include_gw),float(coupling=='coherent'),float(gw_model=='mass_quadrupole')])
    log_seed=np.log(seed) if initial_log_occupation is None else float(initial_log_occupation)
    log_switch=_log_population_switch(seed)
    population_scale=np.exp(log_switch)
    initial_population=log_seed if log_seed>=log_switch else log_switch+np.expm1(log_seed-log_switch)
    if not np.isfinite(initial_population):
        raise ValueError('Initial occupation is outside the solver domain')
    log_q_limit=np.log(qc_max)-np.log(alpha_initial)
    log_initial_q=log_seed+np.log(count)+np.log(alpha_initial)
    if log_initial_q>np.log(qc_max):
        raise ValueError('Initial occupation exceeds the cloud fraction limit')
    # Include the energy of any initially populated cloud in the trial mass
    # margin. Leave room above the event for stages that bracket its root.
    mass_cap=max(_TRIAL_MAX_MASS_RATIO,1.+2.*np.exp(log_initial_q))
    log_cap=max(np.log(4.), min(np.log(1.e40), np.log(2.*mass_cap)+log_q_limit))
    log_cap=max(log_cap, initial_population+np.log(4.))
    initial=np.r_[np.full(count,initial_population),1.,chi_initial]
    log_times=np.log(times*a.yr_to_sec)
    _,initial_rates=a._level_frequencies_and_rates(network[0],network[1],network[2],
        network[3],alpha_initial,chi_initial,mu_rate)
    # Before ANY mode is populated, SG/SI transfer is negligible. This is a
    # finite-horizon growth bound, not the unsafe removal of a depleted mode.
    upper_log=max(log_seed,np.log(seed))+np.log(2.)+max(float(initial_rates.max()),0.)*(times[-1]-times[0])*a.yr_to_sec
    skip=(no_cloud_floor is not None and f_GeV>=1.e14 and upper_log<np.log(no_cloud_floor))
    adaptive={}
    if skip:
        occupation=np.zeros((count,len(times)))
        mass=np.ones(len(times));chi=np.full(len(times),chi_initial)
        qc=occupation.copy()
        if capture_samples:
            adaptive['adaptive_samples']=np.empty((0,5))
        return dict(time_years=times,mu_times=times*a.yr_to_sec*mu_rate,occupation=occupation,
            qc=qc,qc_total=np.zeros(len(times)),mass_ratio=mass,chi=chi,alpha=alpha_initial*mass,
            levels=np.array([l.label for l in (a.LEVELS_33 if basis=='full' else a.LEVELS_33[:2])]),
            mu_eV=mu_eV,nfev=0,njev=0,nlu=0,valid_output_count=len(times),
            stop_reason='no_cloud_within_horizon',runtime_s=perf_counter()-start,
            physics=dict(engine_version=ENGINE_VERSION,basis=basis,quartic_closure=QUARTIC_CLOSURE,
                coupling=coupling,include_sg=include_sg,include_gw=include_gw,gw_model=gw_model,
                alpha_initial=alpha_initial,chi_initial=chi_initial,mass_initial_msun=mass_initial_msun,
                f_GeV=float(f_GeV),initial_log_occupation=initial_log_occupation,
                no_cloud_floor=no_cloud_floor,channel_sha256=channel_sha256),**adaptive)
    if include_sg:
        aa,cc,table=absorption_grid(float(alpha_initial),basis,
            n_alpha=grid_resolution[0],n_chi=grid_resolution[1],channel_sha256=channel_sha256)
        network,table=_compact_zero_absorption(network,table)
    else:
        aa=np.array([.65*alpha_initial,1.025*alpha_initial])
        cc=np.array([1.e-7,.9999999])
        table=np.zeros((2,2,len(network[8])),dtype=np.float32)
        for grid_array in (aa,cc,table):
            grid_array.setflags(write=False)
    groups=_scattering_groups(network) if include_sg else None
    calls=0
    def rhs(t,y):
        r"""Evaluate $dy/d\ln t$ from Foster and Rodd (arXiv:2611.18833), Eqs. (S51)–(S54), with solver budgets."""
        nonlocal calls
        calls+=1
        if calls % 1024 == 0:
            elapsed = perf_counter() - start
            if calls > max_nfev or elapsed > max_runtime_s:
                limit = 'evaluations' if calls > max_nfev else 'wall time'
                raise RuntimeError(f'Solver work/time budget exceeded; case not accepted '
                                   f'({limit}, {calls} RHS calls, {elapsed:.1f} s, '
                                   f'trial age {np.exp(t)/a.yr_to_sec:.6g} yr)')
        return _rhs(t,y,network,aa,cc,table,parameters,log_cap,mass_cap,groups)
    def jac(t,y):
        r"""Evaluate $\partial(dy/d\ln t)/\partial y$ for the rates in Foster and Rodd (arXiv:2611.18833), Eqs. (S51)–(S54)."""
        return _jacobian(t,y,network,aa,cc,table,parameters,log_cap,mass_cap,groups)
    method=corrected_solver_method(alpha_initial,f_GeV,method)
    integrator={'stiff_radau': _StiffCloudRadau, 'Radau': _CloudRadau}.get(method,method)
    def decode_population(u):
        """Recover the physical population without the Newton-stage bounds."""
        below=u<log_switch
        n=np.empty_like(u)
        n[~below]=np.exp(u[~below])
        n[below]=population_scale*np.maximum(1.+(u[below]-log_switch),0.)
        return n
    # An accepted empty mode can be slightly negative at the absolute error
    # scale of the linear coordinate. Only that roundoff is rounded to zero.
    population_atol=np.broadcast_to(np.asarray(atol,dtype=float),(count+2,))[:count]
    empty_tolerance=np.minimum(.5,10.*(population_atol+rtol*abs(log_switch-1.)))
    accepted_samples=array('d') if capture_samples else None
    lower_bounds=log_switch-1.-empty_tolerance
    def cloud_limit(t,y):
        r"""Stop at $q_{c,\max}-\alpha_0\sum_i n_i/r=0$.

        This is a local cutoff on the cloud fraction of Khalaf et al.
        (arXiv:2609.12052), Eq. (S5).
        """
        # SciPy calls events on every accepted step before locating a root.
        # Fail if an accepted point relies on a numerical trial bound.
        all_log=_check_cloud_state(y,lower_bounds,log_switch,log_cap,mass_cap)
        if accepted_samples is not None and (not accepted_samples or t>accepted_samples[-5]):
            # Calls made during root bracketing are inside the last step
            # and cannot append after its right endpoint.
            accepted_samples.extend((t,y[0],y[1],y[count],y[count+1]))
        population=np.exp(y[:count]) if all_log else decode_population(y[:count])
        return qc_max-alpha_initial/y[count]*population.sum()
    def spin_limit(t,y):
        r"""Stop when the normalized spin angular momentum $j=J/(GM_0^2)$ reaches zero in Foster and Rodd (arXiv:2611.18833), Eq. (S54)."""
        return y[count+1]
    def mass_limit(t,y):
        r"""Stop at $r-0.65=0$ along the mass equation of Foster and Rodd (arXiv:2611.18833), Eq. (S54). The cutoff is local."""
        return y[count]-_MIN_MASS_RATIO
    for event in (cloud_limit,spin_limit,mass_limit):
        event.terminal=True;event.direction=-1
    solution=solve_ivp(rhs,(log_times[0],log_times[-1]),initial,t_eval=log_times,
        method=integrator,rtol=rtol,atol=atol,max_step=max_step,
        jac=jac if use_jacobian else None,
        events=(cloud_limit,spin_limit,mass_limit))
    if not solution.success:
        raise RuntimeError(solution.message)
    valid=len(solution.t)
    _check_cloud_output(solution.y,lower_bounds,log_switch,log_cap,mass_cap)
    occupation=np.full((count,len(times)),np.nan)
    occupation[:,:valid]=decode_population(solution.y[:count])
    mass=np.full(len(times),np.nan);mass[:valid]=solution.y[count]
    chi=np.full(len(times),np.nan);chi[:valid]=solution.y[count+1]/mass[:valid]**2
    qc=alpha_initial*occupation/mass
    qc_total=np.sum(qc,axis=0)
    # Reject trajectories whose dense-output samples pass a missed event.
    event_tolerance=1.e-12
    if (np.any(~np.isfinite(qc_total[:valid])) or np.any(qc_total[:valid]>qc_max+event_tolerance)
            or np.any(mass[:valid]<_MIN_MASS_RATIO-event_tolerance)
            or np.any(chi[:valid]<-event_tolerance)):
        raise RuntimeError('Output crosses a terminal cloud solver event')
    event_slot=next((i for i,event in enumerate(solution.t_events) if len(event)),None)
    reason='final_time' if event_slot is None else ('qc_limit','spin_zero','mass_domain')[event_slot]
    if accepted_samples is not None:
        raw=np.asarray(accepted_samples).reshape(-1,5)
        last_time=log_times[-1] if event_slot is None else solution.t_events[event_slot][0]
        raw=raw[raw[:,0]<=last_time]
        adaptive['adaptive_samples']=np.column_stack((
            mu_rate*np.exp(raw[:,0]),decode_population(raw[:,1:3]),
            raw[:,4]/raw[:,3]**2,alpha_initial*raw[:,3]))
    return dict(time_years=times,mu_times=times*a.yr_to_sec*mu_rate,occupation=occupation,
        qc=qc,qc_total=qc_total,mass_ratio=mass,chi=chi,
        alpha=alpha_initial*mass,levels=np.array([l.label for l in (a.LEVELS_33 if basis=='full' else a.LEVELS_33[:2])]),
        mu_eV=mu_eV,nfev=solution.nfev,njev=solution.njev,nlu=solution.nlu,
        valid_output_count=valid,stop_reason=reason,runtime_s=perf_counter()-start,
        physics=dict(engine_version=ENGINE_VERSION,basis=basis,quartic_closure=QUARTIC_CLOSURE,
            coupling=coupling,include_sg=include_sg,include_gw=include_gw,gw_model=gw_model,
            alpha_initial=alpha_initial,chi_initial=chi_initial,mass_initial_msun=mass_initial_msun,
            f_GeV=float(f_GeV),initial_log_occupation=initial_log_occupation,
            channel_sha256=channel_sha256),**adaptive)


def solve_cloud_cached(*,cache_directory=None,force=False,**kwargs):
    r"""Read or compute $(q_{c,i},M/M_0,\chi,\alpha)$ from `solve_cloud`.

    Each cache key includes the requested options and the Auger input SHA-256.
    The trajectory
    uses Foster and Rodd (arXiv:2611.18833), Eqs. (S51)–(S54), and the cloud
    normalization of Khalaf et al. (arXiv:2609.12052), Eq. (S5).
    """
    channel_sha256,_=_channel_pin(_channel_cache_path(),kwargs.get('channel_sha256'))
    kwargs['channel_sha256']=channel_sha256
    directory=Path(cache_directory) if cache_directory else ROOT/'data/output/cloud_trajectories'
    directory.mkdir(parents=True,exist_ok=True)
    def serial(value):
        if isinstance(value,np.ndarray):return value.tolist()
        if isinstance(value,np.generic):return value.item()
        if isinstance(value,Path):return str(value)
        raise TypeError(type(value).__name__)
    encoded=json.dumps(dict(engine_version=ENGINE_VERSION,
        overlap_version=a.CHANNEL_CACHE_VERSION,options=kwargs),sort_keys=True,default=serial)
    key=sha256(encoded.encode()).hexdigest()
    path=directory/f'cloud_{key[:24]}.npz'
    result=None if force else a._load_derived_npz(path,key)
    if result is not None:
        required={'time_years','mu_times','occupation','qc','qc_total','mass_ratio','chi','alpha',
                  'levels','mu_eV','nfev','njev','nlu','valid_output_count','stop_reason',
                  'runtime_s','physics_json'}
        if kwargs.get('capture_samples'):
            required.add('adaptive_samples')
        if required<=result.keys():
            physics=json.loads(str(result.pop('physics_json')))
            if physics.get('engine_version')==ENGINE_VERSION and physics.get('channel_sha256')==channel_sha256:
                result['physics']=physics
                for name in ('nfev','njev','nlu','valid_output_count'):
                    result[name]=int(result[name])
                for name in ('runtime_s','mu_eV'):
                    result[name]=float(result[name])
                result['stop_reason']=str(result['stop_reason'])
                result['cache_hit']=True
                return result
    result=solve_cloud(**kwargs)
    payload={k:v for k,v in result.items() if k!='physics'}
    payload['physics_json']=np.array(json.dumps(result['physics'],sort_keys=True))
    a._save_derived_npz(path,key,payload)
    result['cache_hit']=False
    return result


GN_GEV = a.GN_GEV


# Historical paper-model reproduction, shared with cloud_grid_legacy only.
def _draft_two_level_rhs(logF, lt, f, active_211=True, active_322=True):
    r"""Evaluate the legacy two-level ODE in $\lambda=\ln\tau$, $\tau=\mu t$.

    Write $x=\varepsilon_{211}$, $y=\varepsilon_{322}$,
    $\tilde r_+=1+\sqrt{1-\chi^2}$, and $U=(M_{\rm Pl}/f)^4$.
    The dimensionless rate coefficients are
    $S_1=0.04\alpha^8(\chi-2\alpha\tilde r_+)$,
    $S_2=8\times10^{-5}\alpha^{12}(\chi-\alpha\tilde r_+)$,
    $H=4\times10^{-7}\alpha^{11}U\tilde r_+$,
    $E=10^{-8}\alpha^8U$, $A_1=10^{-2}\alpha^{14}$,
    $A_2=3\times10^{-8}\alpha^{18}$ and $T=5\times10^{-6}\alpha^{10}$.
    The returned derivatives are
    $d\ln x/d\lambda=\tau(S_1-2Hxy+Ey^2-2A_1x+Ty)$,
    $d\ln y/d\lambda=\tau(S_2+Hx^2-2Exy-2A_2y-Tx)$,
    $d\ln\alpha/d\lambda=\tau\alpha(-S_1x-S_2y+Hx^2y)$ and
    $d\ln\chi/d\lambda=-\tau(S_1x+2S_2y)/\chi$.
    Each disabled mode has zero population in these rates and zero log derivative.

    The occupation and spin equations approximate Khalaf et al.
    (arXiv:2609.12052), Eqs. (S3) and (S4a–c). The historical kernel also
    includes the subleading GW terms of Baryakhtar et al. (arXiv:2011.11646),
    Eqs. (34), (35) and (101), with historical coefficients. The logarithmic
    mass derivative includes an extra $\alpha$ relative to Khalaf et al.,
    Eq. (S4d).
    """
    k211SR, k322SR, kBH, kinf = 4e-2, 8e-5, 4e-7, 1e-8
    kGW211, kGW322, kGW322_211 = 1e-2, 3e-8, 5e-6
    Mpl = GN_GEV ** -0.5
    leps211, leps322, lalpha, la = logF
    # LSODA evaluates trial points outside the accepted solution.  Keep those
    # evaluations finite and inside the physical alpha/spin domain.
    t = np.exp(np.clip(lt, -700.0, 700.0))
    a = np.exp(np.clip(la, -700.0, 0.0))
    al = np.exp(np.clip(lalpha, -700.0, 0.0))
    eps211 = np.exp(np.clip(leps211, -700.0, 100.0)) if active_211 else 0.0
    eps322 = np.exp(np.clip(leps322, -700.0, 100.0)) if active_322 else 0.0
    Mpl_f = Mpl / f
    rt_p = 1.0 + np.sqrt(np.maximum(0.0, 1.0 - a**2))
    rhsleps211 = t *\
                (k211SR * al**8 * ( a - 2 * al * rt_p )
                 - 2 * kBH * al**11 * Mpl_f**4 * rt_p * eps211 * eps322
                 + kinf * al**8 * Mpl_f**4 * eps322**2
                 - 2 * kGW211 * al**14 * eps211
                 + kGW322_211 * al**10 * eps322
                 )
    if not active_211:
        rhsleps211 = 0.0
    rhsleps322 = t *\
                ( k322SR * al**12 * ( a -  al * rt_p )
                 + kBH * al**11 * Mpl_f**4 * rt_p * eps211**2
                 - 2 * kinf * al**8 * Mpl_f**4 * eps322 * eps211
                 - 2 * kGW322 * al**18 * eps322
                 - kGW322_211 * al**10 * eps211
                 )
    if not active_322:
        rhsleps322 = 0.0
    rhslalpha  = t * al * (
                - k211SR * al**8 * ( a - 2 * al * rt_p ) * eps211
                - k322SR * al**12 * ( a - al * rt_p ) * eps322
                + kBH * al**11 * Mpl_f**4 * rt_p * eps211**2 * eps322
                )

    rhsla      = t * (
                - k211SR * al**8 * (1 - 2 * al / a * rt_p)*eps211
                - 2*k322SR * al**12 * (1 - al / a * rt_p)*eps322
                )

    return [rhsleps211,rhsleps322,rhslalpha,rhsla]

def solve_draft_two_level(initial_state, log_times, f_GeV, active_211=True,
                         active_322=True, method="LSODA", max_step=0.1,
                         rtol=1e-4, atol=(1e-4, 1e-4, 1e-7, 1e-7), qc_max=0.1):
    r"""Integrate $y=(\ln\varepsilon_{211},\ln\varepsilon_{322},\ln\alpha,\ln\chi)$
    on $\lambda=\ln(\mu t)$ with the historical notebook coefficients.

    See `_draft_two_level_rhs` for the implementation of the leading two-mode
    system of Khalaf et al. (arXiv:2609.12052), Eqs. (S4a–d), including the
    historical difference in Eq. (S4d). The solver stops at
    $\alpha_0(\varepsilon_{211}+\varepsilon_{322})=q_{c,\max}$, $\chi=1$
    or $\alpha=1$ and fills later samples with NaN.
    """
    log_times = np.asarray(log_times, dtype=float)
    alpha_initial = np.exp(initial_state[2])

    def ivp_rhs(log_time, state):
        r"""Evaluate $dy/d\ln(\mu t)$ with the legacy rates adapted from Khalaf et al. (arXiv:2609.12052), Eqs. (S4a–d)."""
        return _draft_two_level_rhs(state, log_time, f_GeV, active_211, active_322)

    def qc_limit(log_time, state):
        r"""Stop at $q_{c,\max}-\alpha_0(\varepsilon_{211}+\varepsilon_{322})=0$.

        This is a local cutoff using the fixed-mass approximation to
        Khalaf et al. (arXiv:2609.12052), Eq. (S5).
        """
        eps211 = np.exp(np.clip(state[0], -700.0, 100.0)) if active_211 else 0.0
        eps322 = np.exp(np.clip(state[1], -700.0, 100.0)) if active_322 else 0.0
        return qc_max - alpha_initial * (eps211 + eps322)

    def spin_upper_limit(log_time, state):
        r"""Stop when $-\ln\chi=0$ in the spin trajectory of Khalaf et al. (arXiv:2609.12052), Eq. (S4c)."""
        return -state[3]  # log(chi)=0 means chi=1

    def alpha_upper_limit(log_time, state):
        r"""Stop when $-\ln\alpha=0$ in the legacy adaptation of Khalaf et al. (arXiv:2609.12052), Eq. (S4d)."""
        return -state[2]  # log(alpha)=0 means alpha=1

    for event in (qc_limit, spin_upper_limit, alpha_upper_limit):
        event.terminal = True
        event.direction = -1

    solution = solve_ivp(
        ivp_rhs, (log_times[0], log_times[-1]), initial_state,
        method=method, t_eval=log_times, rtol=rtol, atol=atol,
        max_step=max_step, events=(qc_limit, spin_upper_limit, alpha_upper_limit),
    )
    output = np.full((len(log_times), len(initial_state)), np.nan)
    n_valid = solution.y.shape[1]
    if n_valid:
        output[:n_valid] = solution.y.T
    event_names = np.array(["qc_max", "chi=1", "alpha=1"])
    event_hit = [i for i, values in enumerate(solution.t_events) if len(values)]
    stop_reason = event_names[event_hit[0]] if event_hit else "final time"
    info = {
        "message": "Integration successful." if solution.success else solution.message,
        "backend": f"solve_ivp/{method}",
        "nst": np.array([max(n_valid - 1, 0)]),
        "nfe": np.array([solution.nfev]),
        "nje": np.array([getattr(solution, "njev", 0)]),
        "valid_output_count": n_valid,
        "terminated_by_event": solution.status == 1,
        "stop_reason": stop_reason,
    }
    return output, info


CONSERVATIVE_TWO_LEVEL_VERSION = 2
CONSERVATIVE_TWO_LEVEL_RTOL = 3e-8
CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F = 1e17


@njit(cache=not __package__)
def _radau_powers(times, start, step):
    r"""Return $(x,x^2,x^3)$ at $x=(t-t_0)/h$ in SciPy's multiplication order."""
    powers = np.empty((3, len(times)))
    for i in range(len(times)):
        x = (times[i] - start) / step
        powers[0,i] = x
        powers[1,i] = x*x
        powers[2,i] = x*x*x
    return powers


class _CloudRadauOutput(DenseOutput):
    """Evaluate SciPy's cubic with one powers buffer, including Newton predictors."""

    def __init__(self, source):
        super().__init__(source.t_old, source.t)
        self.source = source

    def _call_impl(self, t):
        source = self.source
        if t.ndim == 1 and t.dtype == np.float64:
            powers = _radau_powers(t, source.t_old, source.h)
            values = np.dot(source.Q, powers)
            values += source.y_old[:, None]
            return values
        return source(t)


@njit(cache=not __package__)
def _check_radau_vector(vector):
    """Check the real or complex solve vector without allocating a Boolean array."""
    for value in vector:
        if not np.isfinite(value):
            raise ValueError("array must not contain infs or NaNs")


class _CloudRadau(Radau):
    """Use the same dense LAPACK routines as SciPy without batch dispatch.

    Radau repeatedly factorizes real and complex double matrices and solves
    for one vector at a time. Keep its step controller, Newton iteration,
    counters and interpolant. Leave sparse systems to SciPy.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if isinstance(self.J, np.ndarray):
            self.lu = self._factor
            self.solve_lu = self._solve

    def _compute_dense_output(self):
        source = super()._compute_dense_output()
        # Keep the original interpolator for other SciPy layouts.
        if (getattr(source, 'order', None) == 2 and hasattr(source, 'h')
                and hasattr(source, 'Q') and hasattr(source, 'y_old')):
            return _CloudRadauOutput(source)
        return source

    def _factor(self, matrix):
        self.nlu += 1
        matrix = np.asarray_chkfinite(matrix)
        getrf, getrs = (zgetrf, zgetrs) if matrix.dtype == np.complex128 else (dgetrf, dgetrs)
        lu, pivots, info = getrf(matrix, overwrite_a=True)
        if info < 0:
            raise ValueError(f"Invalid argument {-info} to getrf")
        if info > 0:
            warn(f"Diagonal number {info} is exactly zero. Singular matrix.", LinAlgWarning)
        return lu, pivots, getrs

    @staticmethod
    def _solve(factor, rhs):
        lu, pivots, getrs = factor
        if isinstance(rhs, np.ndarray) and rhs.ndim == 1:
            _check_radau_vector(rhs)
        else:
            rhs = np.asarray_chkfinite(rhs)
        result, info = getrs(lu, pivots, rhs, overwrite_b=True)
        if info:
            raise ValueError(f"Invalid argument {-info} to getrs")
        return result


class _StiffCloudRadau(_CloudRadau):
    """Keep the Newton target reachable in stiff cloud collocation stages.

    Cancellation in the logarithmic rates can put SciPy's default Newton
    stopping criterion below the attainable accuracy. Express the floor
    as a fraction of the requested local error scale. Radau still checks
    its original embedded local error estimate before accepting a step.
    """

    newton_tol_floor = .01

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.newton_tol = max(self.newton_tol, self.newton_tol_floor)


class _ConservativeRadau(_StiffCloudRadau):
    """Use a 5% Newton floor for the fast, damped two-level oscillations."""

    newton_tol_floor = .05


class _ConservativeWorkLimit(RuntimeError):
    def __init__(self, method, evaluations):
        super().__init__(f"Conservative two-level solver exceeded its work limit ({method})")
        self.evaluations = evaluations


@njit(cache=not __package__)
def _conservative_two_level_flux(log_time, state, alpha_initial, total_initial,
                                 angular_initial, quartic, active_211, active_322):
    r"""Evolve $(\ln\varepsilon_1,\ln\varepsilon_2,L_E,L_J)$ in $\ln(\mu t)$.

    $L_E$ is escaped energy in units of $\mu G M_i^2$ and $L_J$ is
    escaped angular momentum in units of $G M_i^2$. With
    $r=1+\alpha_i(\sum_s\varepsilon_{s,i}-\sum_s\varepsilon_s-L_E)$,
    $j=j_i-\varepsilon_1-2\varepsilon_2-L_J$, use
    $\alpha=\alpha_i r$ and $\chi=j/r^2$.
    Retain the rounded historical population terms of Khalaf et al.
    (arXiv:2609.12052), Eqs. (S4a,b), and Baryakhtar et al.
    (arXiv:2011.11646), Eqs. (34), (35), and (101). For the emission event
    rates $E,A_1,A_2,T$ (scalar emission, two annihilations, and a 322-to-211
    GW transition), $dL_E/d(\mu t)=E+2A_1+2A_2$ and
    $dL_J/d(\mu t)=3E+2A_1+4A_2+T$. The transition energy is higher order
    in binding, and its angular momentum is retained. The BH balance
    follows Foster and Rodd (arXiv:2611.18833), Eq. (S54).
    """
    # Trial values can leave the physical domain before the event is located.
    # A physical occupation is bounded by the initial total angular momentum.
    log_trial_limit = max(2.0, np.log(angular_initial) + 1.0)
    log_211 = log_trial_limit if state[0].real > log_trial_limit else state[0]
    log_322 = log_trial_limit if state[1].real > log_trial_limit else state[1]
    eps_211 = np.exp(log_211) if active_211 else 0.0
    eps_322 = np.exp(log_322) if active_322 else 0.0
    mass = 1.0 + alpha_initial * (total_initial - eps_211 - eps_322 - state[2])
    if mass.real < 0.05:
        mass = 0.05
    angular = angular_initial - eps_211 - 2.0 * eps_322 - state[3]
    chi = angular / mass**2
    if chi.real >= 1.0:
        chi = 1.0
    elif chi.real <= -1.0:
        chi = -1.0
    alpha = alpha_initial * mass
    r_plus = 1.0 + np.sqrt(1.0 - chi**2)
    sr_211 = 4e-2 * alpha**8 * (chi - 2.0 * alpha * r_plus)
    sr_322 = 8e-5 * alpha**12 * (chi - alpha * r_plus)
    horizon = 4e-7 * alpha**11 * quartic * r_plus
    emission = 1e-8 * alpha**8 * quartic
    annihilation_211 = 1e-2 * alpha**14
    annihilation_322 = 3e-8 * alpha**18
    transition = 5e-6 * alpha**10

    change = np.zeros_like(state)
    if active_211:
        change[0] = (sr_211 - 2.0 * horizon * eps_211 * eps_322
                     + emission * eps_322**2 - 2.0 * annihilation_211 * eps_211
                     + transition * eps_322)
    if active_322:
        change[1] = (sr_322 + horizon * eps_211**2 - 2.0 * emission * eps_211 * eps_322
                     - 2.0 * annihilation_322 * eps_322 - transition * eps_211)
    escaping_scalar = emission * eps_211 * eps_322**2
    escaping_gw_211 = 2.0 * annihilation_211 * eps_211**2
    escaping_gw_322 = 2.0 * annihilation_322 * eps_322**2
    change[2] = escaping_scalar + escaping_gw_211 + escaping_gw_322
    change[3] = (3.0 * escaping_scalar + escaping_gw_211 + 2.0 * escaping_gw_322
                 + transition * eps_211 * eps_322)
    return np.exp(log_time) * change


@njit(cache=not __package__)
def _conservative_two_level_jacobian(log_time, state, alpha_initial, total_initial,
                                     angular_initial, quartic, active_211, active_322):
    r"""Differentiate the conservative $F=dy/d\ln(\mu t)$ with respect to $y$.

    The complex-step derivative $J_{ij}=\operatorname{Im}F_i(y+ih e_j)/h$
    uses the real trial state to select the same guards as the RHS. Its
    occupation and BH fluxes follow Khalaf et al. (arXiv:2609.12052),
    Eqs. (S4a,b), and Foster and Rodd (arXiv:2611.18833), Eq. (S54).
    """
    step = 1e-25
    shifted = state.astype(np.complex128)
    jacobian = np.empty((state.size, state.size))
    for index in range(state.size):
        shifted[index] += 1j * step
        flux = _conservative_two_level_flux(log_time, shifted, alpha_initial, total_initial,
                                          angular_initial, quartic, active_211, active_322)
        jacobian[:, index] = flux.imag / step
        shifted[index] = state[index]
    return jacobian


@njit(cache=not __package__, error_model="numpy")
def _conservative_dop_attempt(args, t, state, slope, step, atol, rtol, a, b, c, e3, e5, stages):
    """Specialize the DOP853 stages once for the conservative cloud flux.

    Passing the RHS dispatcher from Python would put its process-specific
    identity into the Numba cache key. Only numerical inputs vary here.
    """
    return dop._attempt(_conservative_two_level_flux, args, t, state, slope, step,
                        atol, rtol, a, b, c, e3, e5, stages)


def solve_conservative_two_level(initial_state, log_times, f_GeV, active_211=True,
                                 active_322=True, method="LSODA", max_step=0.08,
                                 rtol=CONSERVATIVE_TWO_LEVEL_RTOL, qc_max=0.1,
                                 max_nfev=1_000_000, max_runtime_s=120.0, use_jacobian=False,
                                 *, return_adaptive_samples=False, compiled_dop=False):
    r"""Integrate the two-level closure with fixed-initial-mass occupations.

    Input and output columns are
    $(\ln\varepsilon_{211},\ln\varepsilon_{322},\ln\alpha,\ln\chi)$,
    with $\varepsilon_s=N_s/(GM_i^2)$ and times $\ln(\mu t)$. Disabled
    columns retain their input log placeholder and contribute zero
    occupation to the fluxes.

    With $w_s=w_X=\mu$, the horizon number flux divided by $GM_i^2$ is
    $B=-S_1\varepsilon_1-S_2\varepsilon_2+H\varepsilon_1^2\varepsilon_2$,
    where $S_s$ and $H$ are in units of $\mu$. Then
    $d\ln\alpha/d(\mu t)=(\alpha_i^2/\alpha)B$ and
    $d\chi/d(\mu t)=-(\alpha_i/\alpha)^2(S_1\varepsilon_1+2 S_2\varepsilon_2)
     -2\chi\,d\ln\alpha/d(\mu t)$.
    This restores mass and angular momentum balance using the archived
    rounded occupation coefficients of Khalaf et al. (arXiv:2609.12052),
    Eqs. (S4a,b), and the flux law of Foster and Rodd (arXiv:2611.18833),
    Eq. (S54). The 211-only limit agrees with Baryakhtar et al.
    (arXiv:2011.11646), Eqs. (201)–(202).

    Uses cumulative radiation to reconstruct the BH state. Samples past a
    terminal event are NaN. The cloud event uses the physical total
    $q_c=\alpha_i^2(\varepsilon_1+\varepsilon_2)/\alpha(t)$ of
    Khalaf et al. (arXiv:2609.12052), Eq. (S5).

    Optionally record the states of accepted solver steps ordered by age
    in `info["adaptive_samples"]`, with columns
    $(\mu t,\varepsilon_{211},\varepsilon_{322},\chi,\alpha)$.
    The optional compiled DOP853 steps evaluate the same flux. SciPy
    supplies dense output and locates the physical stopping events.
    """
    initial = np.asarray(initial_state, dtype=float)
    times = np.asarray(log_times, dtype=float)
    if initial.shape != (4,) or not np.all(np.isfinite(initial)):
        raise ValueError("Expected four finite log initial state coordinates")
    if (times.ndim != 1 or times.size < 2 or not np.all(np.isfinite(times))
            or times[0] < -700 or times[-1] > 700 or np.any(np.diff(times) <= 0)):
        raise ValueError("log_times must be finite, strictly increasing and within exp range")
    if not (0 < f_GeV and 0 < qc_max < 1 and 0 < rtol < 1 and 0 < max_step < np.inf):
        raise ValueError("Require positive f_GeV, max_step, rtol and 0 < qc_max < 1")
    if not (max_nfev > 0 and 0 < max_runtime_s < np.inf):
        raise ValueError("Require positive solver work and runtime budgets")
    if initial[2] > np.log(0.2) or initial[3] >= 0 or np.any(initial[2:] < -700):
        raise ValueError("Require 0 < alpha_initial <= 0.2 and 0 < chi_initial < 1")
    alpha_initial, chi_initial = np.exp(initial[2:])
    active = np.array([active_211, active_322], dtype=bool)
    initial_populations = np.zeros(2)
    with np.errstate(over="ignore"):
        initial_populations[active] = np.exp(initial[:2][active])
    total_initial = initial_populations.sum()
    if not alpha_initial * total_initial < qc_max:
        raise ValueError("Initial physical cloud fraction exceeds qc_max")
    angular_initial = chi_initial + initial_populations @ np.array([1.0, 2.0])
    with np.errstate(over="ignore"):
        quartic = (1.0 / np.sqrt(GN_GEV) / f_GeV)**4
    if not np.isfinite(quartic):
        raise ValueError("Quartic coefficients overflow at the supplied f_GeV")

    def physical_state(state):
        r"""Reconstruct $(\varepsilon_s,r,\chi)$ from the two flux invariants."""
        populations = np.zeros_like(state[:2])
        populations[active] = np.exp(state[:2][active])
        mass = 1.0 + alpha_initial * (total_initial - populations.sum(axis=0) - state[2])
        angular = angular_initial - populations[0] - 2.0 * populations[1] - state[3]
        return populations, mass, angular / mass**2

    calls = 0
    started = perf_counter()

    def consume_evaluations(count):
        nonlocal calls
        previous_calls = calls
        calls += count
        if calls > max_nfev or (calls // 512 != previous_calls // 512
                               and perf_counter() - started > max_runtime_s):
            raise _ConservativeWorkLimit(method, calls)

    flux_arguments = (alpha_initial, total_initial, angular_initial,
                      quartic, active_211, active_322)

    def rhs(time, state):
        r"""Return $d(\ln\varepsilon_s,L_E,L_J)/d\ln(\mu t)$ from the flux equations."""
        nonlocal calls
        calls += 1
        if calls > max_nfev or (calls % 512 == 0 and perf_counter() - started > max_runtime_s):
            raise _ConservativeWorkLimit(method, calls)
        return _conservative_two_level_flux(time, state, *flux_arguments)

    def jacobian(time, state):
        r"""Return $\partial (dy/d\ln(\mu t))/\partial y$ for the conservative RHS."""
        return _conservative_two_level_jacobian(time, state, alpha_initial, total_initial,
                                                angular_initial, quartic, active_211, active_322)

    @lru_cache(maxsize=1)
    def event_values(log_211, log_322, energy_loss, angular_loss):
        r"""Share $(q_{c,\max}-q_c,\chi,1-\chi,r-0.65)$ at one state.

        Use the same conserved fluxes as physical_state and Eq. (S5) of
        Khalaf et al. (arXiv:2609.12052). Cache the four scalar values
        because root finding can revisit a time with a different state.
        """
        eps_211 = np.exp(log_211) if active_211 else 0.
        eps_322 = np.exp(log_322) if active_322 else 0.
        total = eps_211 + eps_322
        mass = 1. + alpha_initial * (total_initial - total - energy_loss)
        angular = angular_initial - eps_211 - 2. * eps_322 - angular_loss
        qc = alpha_initial * total / max(mass, .05)
        spin = angular / mass**2
        return qc_max - qc, spin, 1.0 - spin, mass - .65

    def cloud_limit(time, state):
        r"""Stop at $q_{c,\max}-\sum_s q_{c,s}=0$ using Eq. (S5) of arXiv:2609.12052."""
        return event_values(*state)[0]

    def spin_lower(time, state):
        r"""Stop at $\chi=0$ on the spin trajectory from arXiv:2611.18833, Eq. (S54)."""
        return event_values(*state)[1]

    def spin_upper(time, state):
        r"""Stop at $1-\chi=0$ on the spin trajectory from arXiv:2611.18833, Eq. (S54)."""
        return event_values(*state)[2]

    def mass_limit(time, state):
        r"""Stop at the local table limit $M/M_i=0.65$, along Eq. (S54) of arXiv:2611.18833."""
        return event_values(*state)[3]

    events = (cloud_limit, spin_lower, spin_upper, mass_limit)
    for event in events:
        event.terminal = True
        event.direction = -1
    if return_adaptive_samples:
        trace = array("d")

        def record_step(time, state):
            # solve_ivp invokes each event on accepted endpoints. A strictly
            # positive value avoids root searches through this recorder.
            trace.extend((time, *state))
            return 1.0

        events += (record_step,)
    integrator = _CloudRadau if method == "Radau" else method
    if method == "Radau" and use_jacobian and f_GeV <= CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F:
        integrator = _ConservativeRadau
    integrate = solve_ivp
    use_compiled_dop = method == "DOP853" and compiled_dop
    if use_compiled_dop:
        integrate = partial(dop.solve_legacy_dop853, event_values=event_values,
                            record=record_step if return_adaptive_samples else None)
        integrator = dop.compiled_dop853(_conservative_dop_attempt, flux_arguments,
                                         consume_evaluations)
    solution = integrate(rhs, (times[0], times[-1]), np.r_[initial[:2], 0., 0.],
                         method=integrator, t_eval=times, rtol=rtol,
                         atol=(rtol*.01, rtol*.01, rtol*1e-5, rtol*1e-5),
                         max_step=max_step, events=events,
                         **({"jac": jacobian} if use_jacobian and method != "DOP853" else {}))
    valid = len(solution.t)
    output = np.full((times.size, 4), np.nan)
    if valid:
        _, mass, chi = physical_state(solution.y)
        if np.any(mass <= 0.0) or np.any(~np.isfinite(chi)) or np.any((chi <= 0.0) | (chi >= 1.0)):
            raise RuntimeError("Conservative integration returned an invalid state")
        output[:valid, :2] = solution.y[:2].T
        output[:valid, 2] = np.log(alpha_initial * mass)
        output[:valid, 3] = np.log(chi)
    stop_reason = "final time" if solution.status == 0 else "solver failure"
    event_time = np.nan
    for reason, event in zip(("qc_max", "chi=0", "chi=1", "mass_domain"), solution.t_events):
        if len(event):
            stop_reason = reason
            event_time = float(event[0])
            break
    info = {
        "message": "Integration successful." if solution.success else solution.message,
        "backend": f"conservative/{method}{'-numba' if use_compiled_dop else ''}",
        "nst": np.array([max(valid - 1, 0)]),
        "nfe": np.array([solution.nfev]),
        "nje": np.array([solution.njev]),
        "valid_output_count": valid,
        "terminated_by_event": solution.status == 1,
        "stop_reason": stop_reason,
        "event_log_time": event_time,
    }
    if return_adaptive_samples:
        samples = np.empty((0, 5))
        if solution.success:
            raw = np.frombuffer(trace, dtype=np.float64).reshape(-1, 5)
            end = event_time if solution.status == 1 else times[-1]
            # The step locating a terminal event can extend past its root.
            raw = raw[(times[0] < raw[:, 0]) & (raw[:, 0] < end)]
            populations, mass, chi = physical_state(raw[:, 1:].T)
            q_total = alpha_initial * populations.sum(axis=0) / mass
            samples = np.column_stack((np.exp(raw[:, 0]), populations.T, chi, alpha_initial * mass))
            if (np.any(~np.isfinite(samples)) or np.any(np.diff(samples[:, 0]) <= 0.)
                    or np.any((chi <= 0.) | (chi >= 1.)) or np.any(mass < .65)
                    or np.any(q_total > qc_max * (1. + 1e-8))):
                raise RuntimeError("Conservative integration returned an invalid adaptive sample")
        info["adaptive_samples"] = samples
    return output, info


def solve_verified_two_level(initial_state, log_times, f_GeV, active_211=True,
                              active_322=True, method="auto", max_step=0.08, qc_max=0.1,
                              *, extended_work=False, return_adaptive_samples=False):
    r"""Check conservative mass, spin and $q_{c,s}$ at two stiff-solver settings.

    Compare the physical cloud fractions of Khalaf et al. (arXiv:2609.12052),
    Eq. (S5), at the saved knots using a $2\%$ relative and $10^{-7}$
    absolute tolerance. Match $\alpha$ and $\chi$ to $10^{-4}$ relative
    and $10^{-7}$ absolute, and agree on events to $10^{-3}$ in log age.
    These are numerical validation thresholds for the flux model. At strong
    coupling use Radau with a complex-step Jacobian and independently refine
    the tolerances and step limit. The weak-coupling check uses a second
    stiff integration method. Retries increase the work budget and can
    verify a further refinement when both Radau runs complete but disagree.
    If the tight check exhausts its budget, an extended strong-coupling
    retry checks at rtol $2\times10^{-8}$ and half the primary step limit,
    with the same trajectory tests and a tagged verification backend.
    For resolved relaxation oscillations a DOP853 retry verifies the
    entire trajectory with two step limits and tolerances $10^{-11}$
    and $5\times10^{-13}$. Both the common knots and accepted steps must
    satisfy the same physical tolerances as the stiff methods.
    In extended retries a cloud fraction needs the relative check when
    either estimate reaches $10^{-5}$. Apply this to each mode and to
    the total. Mass, spin, and termination still require agreement.
    Optional adaptive samples come from the accepted, verified trajectory.
    """
    strongly_coupled = f_GeV <= CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F
    if method == "auto":
        method = "Radau" if strongly_coupled else "LSODA"
    refined_radau = method == "refined_radau"
    if refined_radau:
        method = "Radau"
    explicit = method == "DOP853"
    options = dict(active_211=active_211, active_322=active_322, qc_max=qc_max, use_jacobian=not explicit)
    if extended_work:
        options.update(max_nfev=8_000_000, max_runtime_s=240.0)
    if explicit:
        max_step *= .5
        if extended_work:
            options.update(max_nfev=16_000_000, max_runtime_s=1800., compiled_dop=True)
        else:
            options.update(max_nfev=12_000_000, max_runtime_s=300.)
    primary_rtol = 1.e-11 if explicit else CONSERVATIVE_TWO_LEVEL_RTOL
    if refined_radau:
        max_step = min(max_step * .2, .02)
        primary_rtol = 2.e-9
    primary, info = solve_conservative_two_level(
        initial_state, log_times, f_GeV, method=method, max_step=max_step,
        rtol=primary_rtol,
        return_adaptive_samples=return_adaptive_samples, **options)
    if info["message"] != "Integration successful.":
        return primary, info
    # The rapid, lightly damped pair falls outside the stability wedges of
    # the higher-order BDF steps. Use an independently refined L-stable
    # integration in this regime.
    check_method = "Radau" if strongly_coupled else ("BDF" if method != "BDF" else "LSODA")
    # Retain the extended-work accuracy target in the roundoff-limited
    # strong-coupling regime. The output agreement tests are identical.
    check_rtol = 1e-8 if strongly_coupled and extended_work else CONSERVATIVE_TWO_LEVEL_RTOL / 10.0
    if explicit:
        check_method, check_rtol = "DOP853", 5.e-13
    if refined_radau:
        check_method, check_rtol = "Radau", 2.e-10
    alpha_initial = np.exp(initial_state[2])
    active = np.array([active_211, active_322], dtype=bool)

    def compare_states(first, second):
        first_qc = alpha_initial**2 * first[:, :2][:, active] / first[:, 2, None]
        second_qc = alpha_initial**2 * second[:, :2][:, active] / second[:, 2, None]
        if extended_work:
            if not (np.isfinite(first_qc).all() and np.isfinite(second_qc).all()):
                return False
            first_qc = np.column_stack((first_qc, first_qc.sum(axis=1)))
            second_qc = np.column_stack((second_qc, second_qc.sum(axis=1)))
            material = np.maximum(first_qc, second_qc) >= 1.e-5
            first_qc, second_qc = first_qc[material], second_qc[material]
        return (np.allclose(first_qc, second_qc, rtol=.02, atol=1e-7)
                and np.allclose(first[:, 2:], second[:, 2:], rtol=1e-4, atol=1e-7))

    def run_check(first_info, step, rtol, record):
        samples = first_info.get("adaptive_samples")
        original_times = np.asarray(log_times)
        times = original_times
        with_samples = samples is not None and len(samples) > 0
        if with_samples:
            sample_times = np.log(samples[:, 0])
            upper = np.searchsorted(original_times, sample_times)
            distance = np.minimum(
                np.abs(sample_times - original_times[np.maximum(upper - 1, 0)]),
                np.abs(sample_times - original_times[np.minimum(upper, len(original_times) - 1)]),
            )
            distinct = (distance > 1e-12) & np.r_[True, np.diff(sample_times) > 1e-12]
            samples, sample_times = samples[distinct], sample_times[distinct]
            first_info["adaptive_samples"] = samples
            # Verify the same phase of sharp pulses captured by the primary
            # solver. Requesting additional output does not change the steps.
            times, inverse = np.unique(np.r_[original_times, sample_times], return_inverse=True)
            at_original, at_samples = inverse[:len(original_times)], inverse[len(original_times):]
        checked, checked_info = solve_conservative_two_level(
            initial_state, times, f_GeV, method=check_method, max_step=step,
            rtol=rtol, return_adaptive_samples=record, **options)
        samples_agree = True
        if with_samples:
            count = checked_info["valid_output_count"]
            # A terminal root can be slightly earlier in the check. Save
            # only adaptive samples inside the common verified domain.
            overlap = at_samples < count
            first_info["adaptive_samples"] = samples[overlap]
            samples_agree = compare_states(samples[overlap][:, [1, 2, 4, 3]],
                                           np.exp(checked[at_samples[overlap]]))
            checked, checked_info["valid_output_count"] = checked[at_original], np.count_nonzero(
                at_original < count)
        return checked, checked_info, samples_agree

    def trajectories_agree(first, first_info, second, second_info):
        count = first_info["valid_output_count"]
        if (count == 0 or count != second_info["valid_output_count"]
                or first_info["stop_reason"] != second_info["stop_reason"]
                or second_info["message"] != "Integration successful."
                or not np.isclose(first_info["event_log_time"], second_info["event_log_time"],
                                  rtol=0., atol=1e-3, equal_nan=True)):
            return False
        return compare_states(np.exp(first[:count]), np.exp(second[:count]))

    record_check = return_adaptive_samples and extended_work and method == check_method == "Radau"
    fallback_evaluations = 0
    try:
        check, check_info, samples_agree = run_check(info, max_step / 2.0, check_rtol, record_check)
    except _ConservativeWorkLimit as error:
        if not (extended_work and strongly_coupled and method == check_method == "Radau"):
            raise
        fallback_evaluations = error.evaluations
        check_rtol = 2e-8
        check, check_info, samples_agree = run_check(info, max_step / 2.0, check_rtol, record_check)
    matches = samples_agree and trajectories_agree(primary, info, check, check_info)
    if (not matches and extended_work and method == check_method == "Radau"
            and not refined_radau
            and check_info["message"] == "Integration successful."):
        # Some rapid late transfers are resolved only in the refined run.
        # Verify that run against a third solve before accepting it.
        previous_nfe, previous_nje = info["nfe"], info["nje"]
        primary, info = check, check_info
        check, check_info, samples_agree = run_check(info, max_step / 4.0, check_rtol / 10.0, False)
        matches = samples_agree and trajectories_agree(primary, info, check, check_info)
        info["nfe"] += previous_nfe
        info["nje"] += previous_nje
    check_backend = check_info["backend"].rsplit("/", 1)[-1]
    info["backend"] += f"+{check_backend}"
    if refined_radau:
        info["backend"] += "-refined"
    if fallback_evaluations:
        info["backend"] += "@2e-8"
        info["nfe"] += fallback_evaluations
    info["nfe"] += check_info["nfe"]
    info["nje"] += check_info["nje"]
    if not matches:
        info["message"] = f"Convergence check failed ({method} versus {check_method})"
        info["stop_reason"] = "convergence_failure"
        info["valid_output_count"] = 0
        info["terminated_by_event"] = False
        info["event_log_time"] = np.nan
        primary[:] = np.nan
        if return_adaptive_samples:
            info["adaptive_samples"] = np.empty((0, 5))
    return primary, info

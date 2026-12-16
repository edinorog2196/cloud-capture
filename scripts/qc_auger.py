"""Optional Auger reaction network and cloud occupation evolution.

The implementation follows Eqs. (S11)--(S17), (S24), (S26), (S30)--(S34)
and (S51)--(S54) of Foster and Rodd, *Black Hole Superradiance and the
Gravitational Auger Effect* (arXiv:2611.18833). Occupations are evolved as
``n_a = N_a / (G M_0**2)`` to avoid numbers of order 10**78.

Run benchmark_two_level_overlaps() for a self-contained example. The
two-level grid, notebooks and capture rates in this release use a separate
evolution model. They do not depend on this module or a channel cache.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
import pickle
from pickletools import genops
from math import factorial
from pathlib import Path
from uuid import uuid4
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
import mpmath as mp
from numba import njit, prange
from scipy.integrate import cumulative_trapezoid, quad, quad_vec, solve_ivp
from scipy.optimize import brentq
from scipy.special import eval_genlaguerre, gammaln, gamma, hyperu, sph_harm_y
from sympy.physics.wigner import gaunt

if __package__:
    from .core import Enlm_over_mu, coulomb_f_grid, eV_to_Hz, mu_f, yr_to_sec
else:
    from core import Enlm_over_mu, coulomb_f_grid, eV_to_Hz, mu_f, yr_to_sec


GN_GEV = 6.70861e-39
MSUN_GEV = 1.11543e57
CHANNEL_CACHE_VERSION = 8
# Reference v8 digest for users who already have that cache.
RELEASED_CHANNEL_CACHE_SHA256 = "45848770eda2bd0c3bc28a54eaba5f9d1aa21ccd22ce0baa64a92603f903666b"
EVOLUTION_VERSION = 4  # Factor the detuning out of internally built horizon grids.
DEFAULT_GW_MODEL = "multipole"


def _derived_payload_sha256(cache_key, payload):
    """Hash the input key, array names, dtypes, shapes and bytes of an NPZ payload."""
    digest = sha256(cache_key.encode())
    for name, value in sorted(payload.items()):
        array = np.asarray(value, order="C")
        digest.update(json.dumps((name, array.dtype.str, array.shape)).encode())
        if array.nbytes:
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _load_derived_npz(path, cache_key):
    """Return a checked derived cache, or None when it needs to be regenerated."""
    try:
        with np.load(path, allow_pickle=False) as saved:
            expected = saved["payload_sha256"].item()
            payload = {name: saved[name] for name in saved.files if name != "payload_sha256"}
        if expected == _derived_payload_sha256(cache_key, payload):
            return payload
    except (OSError, EOFError, ValueError, TypeError, KeyError, BadZipFile, ZlibError):
        pass
    return None


def _save_derived_npz(path, cache_key, payload):
    """Publish a checksummed derived cache with atomic replacement."""
    temporary = path.with_suffix(f".{uuid4().hex}.tmp.npz")
    try:
        checksum = _derived_payload_sha256(cache_key, payload)
        np.savez_compressed(temporary, **payload, payload_sha256=checksum)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True, order=True)
class Level:
    r"""Hydrogenic state $a=(n,\ell,m)$ with $0\le\ell<n$ and $|m|\le\ell$.

    Its dimensionless wavefunction is $F_a(x,\theta,\phi)=R_{n\ell}(x)Y_{\ell m}(\theta,\phi)$,
    as in Foster and Rodd (arXiv:2611.18833), Eq. (S7).
    """

    n: int
    ell: int
    m: int

    @property
    def label(self) -> str:
        r"""Encode the state label $a=(n,\ell,m)$ of Foster and Rodd (arXiv:2611.18833), Eq. (S7), as a compact string."""
        return f"{self.n}{self.ell}{self.m}"


@dataclass
class Channel:
    r"""One Auger channel $c+d\to b+X$ with $m_X=m_c+m_d-m_b$ and
    $\epsilon=e_c+e_d-e_b$, where $e_n=-1/(2n^2)$.

    A precomputed emission channel stores $(\sum_\ell|I_\ell|^2)^{1/2}$.
    Absorption stores $a_\ell^{\rm rem}$, the pole principal numbers and
    their residues for the leading partial wave. Foster and Rodd
    (arXiv:2611.18833), Eqs. (S11), (S24), (S26), (S36), (S37) and (S40).
    """

    b: int
    c: int
    d: int
    epsilon: float
    m_x: int
    ell_x: int
    kind: str
    overlap: float = 0.0
    remainder: complex = 0.0j
    resonance_n: tuple[int, ...] = ()
    residues: tuple[float, ...] = ()


LEVELS_33 = tuple(
    [
        Level(2, 1, 1),
        Level(3, 2, 2),
        Level(4, 3, 3),
        Level(5, 4, 4),
        Level(6, 5, 5),
        Level(7, 6, 6),
    ]
    + [Level(n, 4, 4) for n in range(6, 21)]
    + [Level(n, 8, 8) for n in range(9, 21)]
)


def hydrogen_radial(level: Level, x: np.ndarray) -> np.ndarray:
    r"""Evaluate the dimensionless bound radial factor in Bohr units $x=r/a_0$.

    $R_{n\ell}(x)=\frac{2}{n^2}\sqrt{(n-\ell-1)!/(n+\ell)!}
     (2x/n)^\ell e^{-x/n}L_{n-\ell-1}^{2\ell+1}(2x/n)$.
    It obeys $\int_0^\infty x^2R_{n\ell}^2\,dx=1$ in the wavefunction
    convention of Foster and Rodd (arXiv:2611.18833), Eqs. (S7) and (S35).
    The explicit Laguerre form is Eq. (S8) of Khalaf et al. (arXiv:2609.12052v1).
    """

    n, ell = level.n, level.ell
    rho = 2.0 * x / n
    log_norm = (
        np.log(2.0)
        - 2.0 * np.log(n)
        + 0.5 * (gammaln(n - ell) - gammaln(n + ell + 1))
    )
    return (
        np.exp(log_norm - x / n)
        * rho**ell
        * eval_genlaguerre(n - ell - 1, 2 * ell + 1, rho)
    )


@lru_cache(maxsize=None)
def _quadrupole_radial_moment(initial: Level, final: Level) -> float:
    r"""Evaluate $\int_0^\infty dx\,x^4R_f(x)R_i(x)$ in Bohr units.

    This is the radial factor of the local mass-quadrupole approximation,
    using the normalized states of Foster and Rodd (arXiv:2611.18833), Eq. (S7).
    """

    value, _ = quad(
        lambda radius: radius**4
        * float(hydrogen_radial(initial, np.array([radius]))[0])
        * float(hydrogen_radial(final, np.array([radius]))[0]),
        0.0,
        np.inf,
        epsabs=1.0e-11,
        epsrel=3.0e-11,
        limit=250,
    )
    return float(value)


@lru_cache(maxsize=None)
def quadrupole_transition_strength(initial: Level, final: Level) -> float:
    r"""Evaluate the dimensionless squared mass-quadrupole transition matrix element.

    $Q_{if}^2=\sum_{a,b}|\langle f|x_a x_b-\delta_{ab}x^2/3|i\rangle|^2
    =\frac{8\pi}{15}|\int dx\,x^4R_f R_i|^2
     \sum_{q=-2}^2|\int d\Omega\,Y_f^*Y_{2q}Y_i|^2$.
    This is the local mass-quadrupole prescription for the transition term in
    Foster and Rodd (arXiv:2611.18833), Eq. (S53), with its parity selection
    discussed above Eq. (99) in Baryakhtar et al. (arXiv:2011.11646).
    """

    if abs(initial.ell - final.ell) > 2 or abs(initial.m - final.m) > 2:
        return 0.0
    if (initial.ell + final.ell) % 2:
        return 0.0
    angular = 0.0
    for q_value in range(-2, 3):
        if -final.m + q_value + initial.m != 0:
            continue
        matrix_element = (
            (-1) ** final.m
            * np.sqrt(4.0 * np.pi / 5.0)
            * float(
                gaunt(
                    final.ell,
                    2,
                    initial.ell,
                    -final.m,
                    q_value,
                    initial.m,
                )
            )
        )
        angular += matrix_element**2
    radial = _quadrupole_radial_moment(initial, final)
    return float((2.0 / 3.0) * radial**2 * angular)


def flat_annihilation_coefficient(level: Level) -> float:
    r"""Evaluate the flat-space annihilation coefficient for a maximal-$m$ level.

    $C_{n\ell}=\frac{16^{\ell+1}\ell(2\ell-1)\Gamma(2\ell-1)^2
     \Gamma(n+\ell+1)^2}
     {n^{4\ell+8}(\ell+1)\Gamma(\ell+1)^4\Gamma(4\ell+3)\Gamma(n-\ell)^2}$.
    Yoshino and Kodama (arXiv:1312.2326), Eq. (57c).
    """

    n, ell = level.n, level.ell
    log_coefficient = (
        (ell + 1) * np.log(16.0)
        + np.log(float(ell * (2 * ell - 1)))
        + 2.0 * gammaln(2 * ell - 1)
        + 2.0 * gammaln(ell + n + 1)
        - (4 * ell + 8) * np.log(float(n))
        - np.log(float(ell + 1))
        - 4.0 * gammaln(ell + 1)
        - gammaln(4 * ell + 3)
        - 2.0 * gammaln(n - ell)
    )
    return float(np.exp(log_coefficient))


def _radial_and_derivative(level: Level, x: float) -> tuple[float, float]:
    r"""Evaluate $(R_{n\ell},dR_{n\ell}/dx)$ in dimensionless Bohr coordinates.

    For $R=U(x)L_p^{2\ell+1}(2x/n)$ with $p=n-\ell-1$ and
    $U(x)\propto x^\ell e^{-x/n}$,
    $R'=(\ell/x-1/n)R-(2/n)U L_{p-1}^{2\ell+2}(2x/n)$.
    The last term vanishes at $p=0$. Differentiate the hydrogenic radial
    factor used in Foster and Rodd (arXiv:2611.18833), Eq. (S7).
    """
    n, ell = level.n, level.ell
    p = n - ell - 1
    z = 2.0*x/n
    envelope = np.exp(
        1.5*np.log(2.0/n)
        + .5*(gammaln(n-ell)-np.log(2.0*n)-gammaln(n+ell+1))
        - x/n) * z**ell
    value = envelope * eval_genlaguerre(p, 2*ell+1, z)
    derivative = (ell/x-1.0/n)*value
    if p:
        derivative -= (2.0/n)*envelope*eval_genlaguerre(p-1, 2*ell+2, z)
    return float(value), float(derivative)


@lru_cache(maxsize=None)
def _gradient_angular_tensors(ell_i: int, ell_f: int) -> np.ndarray:
    r"""Integrate the angular tensors of the Cartesian gradient stress.

    $A_s=\hat rY_{\ell\ell}$, $B_s=\nabla_\Omega Y_{\ell\ell}$ and
    $T_{ab}(f,i)=\int d\Omega\,a_f^*\otimes b_i$, for
    $(a,b)=(A,A),(A,B),(B,A),(B,B)$ in that order.
    These split the gradient in Arvanitaki et al. (arXiv:1411.2263),
    Eqs. (43) and (44), into radial and angular pieces.
    """
    cosine, weights = np.polynomial.legendre.leggauss(32)
    phi = np.arange(40)*2.0*np.pi/40
    theta, phi = np.meshgrid(np.arccos(cosine), phi, indexing="ij")
    sine, cosine = np.sin(theta), np.cos(theta)
    er = np.stack((sine*np.cos(phi), sine*np.sin(phi), cosine), axis=-1)
    et = np.stack((cosine*np.cos(phi), cosine*np.sin(phi), -sine), axis=-1)
    ep = np.stack((-np.sin(phi), np.cos(phi), np.zeros_like(phi)), axis=-1)
    yi = sph_harm_y(ell_i, ell_i, theta, phi)
    yf = sph_harm_y(ell_f, ell_f, theta, phi)
    ai, af = er*yi[...,None], er*yf[...,None]
    bi = (ell_i*cosine[...,None]*et + 1j*ell_i*ep)/sine[...,None]*yi[...,None]
    bf = (ell_f*cosine[...,None]*et + 1j*ell_f*ep)/sine[...,None]*yf[...,None]
    weight = np.broadcast_to(weights[:,None]*2.0*np.pi/40, theta.shape)
    return np.array([
        np.einsum("ab,abj,abk->jk", weight, f.conj(), i)
        for f,i in ((af,ai),(af,bi),(bf,ai),(bf,bi))])


@lru_cache(maxsize=None)
def flat_transition_strength(initial: Level, final: Level) -> float:
    r"""Evaluate $\sum_{ab}|\operatorname{STF}M_{ab}|^2$ in Bohr units.

    $M_{ab}=\int d^3x\,(\partial_a F_f)^*\partial_b F_i$ and STF
    symmetrizes the tensor and removes its trace. This is the $k=0$ term
    of the flat-space stress prescription of Arvanitaki et al.
    (arXiv:1411.2263), Eqs. (38)–(44). Odd-parity channels require higher
    terms of the plane-wave expansion.
    """
    if abs(initial.ell-final.ell)>2 or (initial.ell+final.ell)%2:
        return 0.0
    if initial.m != initial.ell or final.m != final.ell:
        raise ValueError("The Figure 3 basis uses maximal-m levels")
    def integrand(x):
        r"""Return the radial weights $(x^2R_f'R_i',xR_f'R_i,xR_f R_i',R_fR_i)$ for the zero-momentum form of Arvanitaki et al. (arXiv:1411.2263), Eqs. (40), (43) and (44)."""
        ri,di = _radial_and_derivative(initial,x)
        rf,df = _radial_and_derivative(final,x)
        return np.array([x*x*df*di,x*df*ri,x*rf*di,rf*ri])
    radial, _ = quad_vec(integrand,0.0,np.inf,epsabs=1.e-14,epsrel=2.e-10)
    tensor = np.einsum("a,ajk->jk",radial,
                       _gradient_angular_tensors(initial.ell,final.ell))
    tensor = .5*(tensor+tensor.T)
    tensor -= np.eye(3)*np.trace(tensor)/3.0
    return float(np.sum(abs(tensor)**2))


@lru_cache(maxsize=None)
def _flat_transition_angular_gram(ell_i: int, ell_f: int, order: int) -> np.ndarray:
    r"""Integrate the TT-projected leading plane-wave multipole.

    For each of the four products $P_a=A_f^*\otimes A_i,\ldots,B_f^*\otimes B_i$,
    $V_a(\hat k)=4\pi(-i)^L\sum_mY_{Lm}(\hat k)
     \int d\Omega\,Y_{Lm}^*P_a/(2L+1)!!$.
    The returned $G_{ab}=\operatorname{Re}\int d\Omega_k
     \operatorname{TT}(V_a):\operatorname{TT}(V_b)^*/\pi$ uses the leading
    $j_L(z)=z^L/(2L+1)!!$. This derives from Arvanitaki et al.
    (arXiv:1411.2263), Eqs. (38)–(40) and (43).
    """
    def angular_grid(nt, np_):
        cosine, weights = np.polynomial.legendre.leggauss(nt)
        theta,phi = np.meshgrid(np.arccos(cosine),np.arange(np_)*2*np.pi/np_,indexing='ij')
        weights = np.broadcast_to(weights[:,None]*2*np.pi/np_,theta.shape).ravel()
        theta,phi = theta.ravel(),phi.ravel()
        er=np.array([np.sin(theta)*np.cos(phi),np.sin(theta)*np.sin(phi),np.cos(theta)]).T
        et=np.array([np.cos(theta)*np.cos(phi),np.cos(theta)*np.sin(phi),-np.sin(theta)]).T
        ep=np.array([-np.sin(phi),np.cos(phi),np.zeros_like(phi)]).T
        return theta,phi,weights,er,et,ep
    theta,phi,weight,er,et,ep = angular_grid(32,48)
    def gradients(ell):
        r"""Return $(\hat rY_{\ell\ell},\nabla_\Omega Y_{\ell\ell})$, the two angular pieces of the gradient in Arvanitaki et al. (arXiv:1411.2263), Eq. (44)."""
        y=sph_harm_y(ell,ell,theta,phi)
        return er*y[:,None],(ell*np.cos(theta)[:,None]*et+1j*ell*ep)/np.sin(theta)[:,None]*y[:,None]
    ai,bi=gradients(ell_i)
    af,bf=gradients(ell_f)
    products=np.array([np.einsum('pi,pj->pij',f.conj(),i)
                       for f,i in ((af,ai),(af,bi),(bf,ai),(bf,bi))])
    kt,kp,kw,ke,_,_=angular_grid(16,32)
    tensor=np.zeros((4,len(kw),3,3),dtype=complex)
    double_factorial=float(np.prod(np.arange(1,2*order+2,2)))
    for m in range(-order,order+1):
        if abs(m-(ell_i-ell_f))>2:
            continue
        coefficients=np.einsum('p,p,apij->aij',weight,
            sph_harm_y(order,m,theta,phi).conj(),products)
        tensor += (4*np.pi*(-1j)**order/double_factorial
                   * sph_harm_y(order,m,kt,kp)[None,:,None,None]
                   * coefficients[:,None,:,:])
    tensor=.5*(tensor+tensor.transpose(0,1,3,2))
    projector=np.eye(3)-np.einsum('pi,pj->pij',ke,ke)
    tt=np.einsum('pik,apkl,plj->apij',projector,tensor,projector)
    tt-=.5*projector[None,:,:,:]*np.trace(tt,axis1=2,axis2=3)[:,:,None,None]
    return np.einsum('p,apij,bpij->ab',kw,tt,tt.conj()).real/np.pi


@lru_cache(maxsize=None)
def flat_transition_multipole(initial: Level, final: Level) -> tuple[int,float]:
    r"""Return $(L,K)$ for the leading flat-stress bound-bound GW transition.

    The coefficient multiplying $n_i(n_f+s)$ is
    $C=\mu_{\rm rate}\alpha_0^2\alpha^{6+2L}\delta^{2L+1}K$ with
    $\delta=(\omega_i-\omega_f)/(\mu\alpha^2)$.
    $L$ is the smallest integer $\ge\max(0,|\ell_i-\ell_f|-2)$ with
    $L\equiv\ell_i+\ell_f\pmod2$. At $L=0$,
    $K=(8/5)\|\operatorname{STF} M\|^2$. At larger $L$, $K=\max(u^TGu,0)$
    for the radial moment vector $u$ and TT Gram matrix $G$.
    Uses Arvanitaki et al. (arXiv:1411.2263), Eqs. (38)–(40) and (43).
    For $322\to211$, $L=1$ recovers the leading power of Baryakhtar et al.
    (arXiv:2011.11646), Eq. (100), before replacing the hydrogenic splitting
    with the supplied level frequencies.
    """
    if initial.m!=initial.ell or final.m!=final.ell:
        raise ValueError("The Figure 3 basis uses maximal-m levels")
    order=max(0,abs(initial.ell-final.ell)-2)
    if order%2 != (initial.ell+final.ell)%2:
        order+=1
    if order==0:
        return 0,1.6*flat_transition_strength(initial,final)
    def integrand(x):
        r"""Return $x^L(x^2R_f'R_i',xR_f'R_i,xR_fR_i',R_fR_i)$ for the leading plane-wave term derived from Arvanitaki et al. (arXiv:1411.2263), Eqs. (40), (43) and (44)."""
        ri,di=_radial_and_derivative(initial,x)
        rf,df=_radial_and_derivative(final,x)
        return x**order*np.array([x*x*df*di,x*df*ri,x*rf*di,rf*ri])
    radial,_=quad_vec(integrand,0.,np.inf,epsabs=1.e-12,epsrel=2.e-10)
    gram=_flat_transition_angular_gram(initial.ell,final.ell,order)
    value=float(radial@gram@radial)
    return order,max(value,0.0)


def gw_transition_network(levels, model=DEFAULT_GW_MODEL):
    r"""Build each ordered bound-state GW transition exactly once.

    For $\delta=(\omega_i-\omega_f)/(\mu\alpha^2)>0$, the rate multiplying
    $n_i(n_f+s)$ in Foster and Rodd (arXiv:2611.18833), Eq. (S53), is
    $C=\mu_{\rm rate}\alpha_0^2\alpha^6 S$. The production prescription
    uses $S=(2/5)\delta^5 Q^2$ for nonvanishing mass quadrupoles and
    $S=\alpha^{2L}\delta^{2L+1}K$ from the leading flat-space stress
    multipole otherwise. See Arvanitaki et al. (arXiv:1411.2263),
    Eqs. (38)–(40), (43) and Appendix A. This choice of approximations
    is local. In particular $433\to322$ and $322\to211$ have $L=1$.
    Equal principal numbers require the instantaneous splitting test
    in the rate kernel. Older quadrupole branches add 322 to 211 separately.
    """
    if model not in (DEFAULT_GW_MODEL, 'mass_quadrupole', 'flat_stress', 'radial_flat'):
        raise ValueError('Unknown GW transition prescription')
    initial, final, strengths, quadrupole, orders = [], [], [], [], []
    for i, upper in enumerate(levels):
        for j, lower in enumerate(levels):
            if i == j or lower.n > upper.n:
                continue
            use_quad = (model in (DEFAULT_GW_MODEL, 'mass_quadrupole') or
                        (model == 'radial_flat' and upper.ell != lower.ell))
            value = quadrupole_transition_strength(upper, lower) if use_quad else 0.
            order = 0
            if not use_quad or (model == DEFAULT_GW_MODEL and value == 0.):
                use_quad = False
                order, value = flat_transition_multipole(upper, lower)
            if value > 0.:
                initial.append(i)
                final.append(j)
                strengths.append(value)
                quadrupole.append(use_quad)
                orders.append(order)
    return (np.asarray(initial, dtype=np.int64), np.asarray(final, dtype=np.int64),
            np.asarray(strengths, dtype=float), np.asarray(quadrupole, dtype=np.bool_),
            np.asarray(orders, dtype=np.int64))


def _trapz_weights(x: np.ndarray) -> np.ndarray:
    r"""Return trapezoid weights $w_j=(x_{j+1}-x_{j-1})/2$ at interior knots,
    with half-interval end weights. The quadrature is used in the Auger
    overlaps of Foster and Rodd (arXiv:2611.18833), Eqs. (S24), (S30) and (S37).
    """
    weights = np.empty_like(x)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


@njit(cache=not __package__)
def _accumulate_scattering(
    occupation: np.ndarray,
    seed: float,
    emission_b: np.ndarray,
    emission_c: np.ndarray,
    emission_d: np.ndarray,
    emission_coeff: np.ndarray,
    absorption_b: np.ndarray,
    absorption_c: np.ndarray,
    absorption_d: np.ndarray,
    absorption_coeff: np.ndarray,
    absorption_omega: np.ndarray,
    absorption_m: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    r"""Add the signed Auger reaction fluxes to the normalized occupations.

    For $n_a=N_a/(GM_0^2)$ and $s=(GM_0^2)^{-1}$,
    $R_\sigma=C_\sigma n_c n_d(n_b+s)$ for $C_\sigma\ge0$ and
    $R_\sigma=C_\sigma n_b(n_c+s)(n_d+s)$ for negative absorption.
    Return $(\sum_\sigma\nu_{a\sigma}R_\sigma,
     \sum_H (\omega_X/\mu)R_\sigma,\sum_H m_XR_\sigma)$.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S51), (S53) and (S54).
    """

    change = np.zeros_like(occupation)
    mass_absorption = 0.0
    angular_absorption = 0.0
    for index in range(len(emission_coeff)):
        b, c, d = emission_b[index], emission_c[index], emission_d[index]
        rate = (
            emission_coeff[index]
            * occupation[c]
            * occupation[d]
            * (occupation[b] + seed)
        )
        change[b] += rate
        change[c] -= rate
        change[d] -= rate
    for index in range(len(absorption_coeff)):
        b, c, d = absorption_b[index], absorption_c[index], absorption_d[index]
        coefficient = absorption_coeff[index]
        if coefficient >= 0.0:
            rate = (
                coefficient
                * occupation[c]
                * occupation[d]
                * (occupation[b] + seed)
            )
        else:
            rate = (
                coefficient
                * occupation[b]
                * (occupation[c] + seed)
                * (occupation[d] + seed)
            )
        change[b] += rate
        change[c] -= rate
        change[d] -= rate
        mass_absorption += absorption_omega[index] * rate
        angular_absorption += absorption_m[index] * rate
    return change, mass_absorption, angular_absorption


@njit(cache=not __package__)
def _level_frequencies_and_rates(
    principal: np.ndarray,
    ell_values: np.ndarray,
    m_values: np.ndarray,
    log_prefactor: np.ndarray,
    alpha: float,
    chi: float,
    mu_rate: float,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return arrays of $(w_{n\ell m},\gamma_{n\ell m})$ for all cloud levels.

    $\gamma_{n\ell m}=2\tilde r_+ C_{n\ell}g_{\ell m}
     (m\Omega_H-\mu_{\rm rate}w)\alpha^{4\ell+5}$, where
    $\tilde r_+=1+\sqrt{1-\chi^2}$, $\Omega_H=\mu_{\rm rate}\chi/(2\alpha\tilde r_+)$,
    $g_{\ell m}=\prod_{j=1}^\ell[j^2(1-\chi^2)+(m\chi-2\alpha\tilde r_+w)^2]$, and
    $C_{n\ell}=\frac{2^{4\ell+2}(n+\ell)!}{n^{2\ell+4}(n-\ell-1)!}
     [\frac{\ell!}{(2\ell)!(2\ell+1)!}]^2$.
    Here $w=\omega/\mu$ and $\mu_{\rm rate}=\mu/\hbar$. This is the
    occupation growth rate $2\operatorname{Im}\omega/\hbar$ from Khalaf et al.
    (arXiv:2609.12052), Eq. (S3), with the frequency and horizon factor
    of Foster and Rodd (arXiv:2611.18833), Eqs. (S31) and (S38).
    """

    count = len(principal)
    frequencies = np.empty(count)
    rates = np.empty(count)
    r_plus = 1.0 + np.sqrt(1.0 - chi * chi)
    horizon_frequency = mu_rate * chi / (2.0 * alpha * r_plus)
    for index in range(count):
        n = float(principal[index])
        ell = int(ell_values[index])
        m = int(m_values[index])
        frequency = (
            1.0
            - alpha**2 / (2.0 * n**2)
            - alpha**4 / (8.0 * n**4)
            + (2.0 * ell - 3.0 * n + 1.0)
            * alpha**4
            / (n**4 * (ell + 0.5))
        )
        if ell > 0:
            frequency += (
                2.0
                * m
                * chi
                * alpha**5
                / (n**3 * ell * (ell + 0.5) * (ell + 1.0))
            )
        frequencies[index] = frequency
        log_product = 0.0
        for order in range(1, ell + 1):
            factor = order**2 * (1.0 - chi**2) + (
                m * chi - 2.0 * alpha * r_plus * frequency
            ) ** 2
            log_product += np.log(factor)
        coefficient = np.exp(log_prefactor[index] + log_product)
        rates[index] = (
            2.0
            * r_plus
            * coefficient
            * (m * horizon_frequency - mu_rate * frequency)
            * alpha ** (4 * ell + 5)
        )
    return frequencies, rates


@njit(cache=not __package__, inline="always")
def _frequency_numba(n: int, ell: int, m: int, alpha: float, chi: float) -> float:
    r"""Evaluate $w_{n\ell m}=\omega_{n\ell m}/\mu$ through $\mathcal O(\alpha^5)$.

    $w=1-\alpha^2/(2n^2)-\alpha^4/(8n^4)
     +(2\ell-3n+1)\alpha^4/[n^4(\ell+1/2)]
     +2m\chi\alpha^5/[n^3\ell(\ell+1/2)(\ell+1)]$.
    The final term vanishes for $\ell=0$. Foster and Rodd
    (arXiv:2611.18833), Eq. (S38).
    """

    n_float = float(n)
    value = (
        1.0
        - alpha**2 / (2.0 * n_float**2)
        - alpha**4 / (8.0 * n_float**4)
        + (2.0 * ell - 3.0 * n_float + 1.0)
        * alpha**4
        / (n_float**4 * (ell + 0.5))
    )
    if ell > 0:
        value += (
            2.0
            * m
            * chi
            * alpha**5
            / (n_float**3 * ell * (ell + 0.5) * (ell + 1.0))
        )
    return value


@njit(cache=not __package__, inline="always")
def _horizon_frequency_ratio(alpha, chi, r_plus):
    r"""Return $\Omega_H/\mu=\chi/(2\alpha\tilde r_+)$ in Eq. (S31) of arXiv:2611.18833."""
    return chi / (2.0 * alpha * r_plus)


@njit(cache=not __package__, parallel=True)
def _absorption_rate_grid_numba(
    alpha_axis: np.ndarray,
    chi_axis: np.ndarray,
    mu_rate: float,
    alpha_initial: float,
    b_n: np.ndarray,
    b_ell: np.ndarray,
    b_m: np.ndarray,
    c_n: np.ndarray,
    c_ell: np.ndarray,
    c_m: np.ndarray,
    d_n: np.ndarray,
    d_ell: np.ndarray,
    d_m: np.ndarray,
    partner_ell: np.ndarray,
    partner_m: np.ndarray,
    k_ell: np.ndarray,
    remainder_real: np.ndarray,
    remainder_imag: np.ndarray,
    resonance_n: np.ndarray,
    resonance_residue: np.ndarray,
    resonance_log_prefactor: np.ndarray,
    resonance_count: np.ndarray,
    factor_out_detuning: bool,
) -> np.ndarray:
    r"""Evaluate the absorption coefficient or its nonnegative prefactor at each node.

    $C_H=(GM_0^2)^2\bar\Gamma_H
     =4\tilde r_+\mu_{\rm rate}\alpha_0^4 K_\ell g_{\ell m_X}
     (w_X-m_X\Omega_H/\mu_{\rm rate})\alpha^{4\ell+3}|\tilde a_\ell|^2$.
    Here $w_X=w_c+w_d-w_b$, $K_\ell=2^{2\ell-1}[\ell!/(2\ell)!]^2$,
    and $\tilde a_\ell=a_\ell^{\rm rem}+
     \sum_N\operatorname{Res}_N/[ (w_X-w_N)/\alpha^2
     -i\gamma_N/(2\mu_{\rm rate}\alpha^2)]$ for signed occupation rate $\gamma_N$.
    With `factor_out_detuning`, omit the factor $w_X-m_X\Omega_H/\mu$.
    Each channel keeps the leading partner partial wave.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S11), (S31), (S33), (S38), (S39) and (S41).
    """

    n_alpha = len(alpha_axis)
    n_chi = len(chi_axis)
    n_channels = len(partner_ell)
    table = np.empty((n_alpha, n_chi, n_channels), dtype=np.float64)
    total = n_alpha * n_chi * n_channels
    for flat_index in prange(total):
        channel_index = flat_index % n_channels
        grid_index = flat_index // n_channels
        chi_index = grid_index % n_chi
        alpha_index = grid_index // n_chi
        alpha = alpha_axis[alpha_index]
        chi = chi_axis[chi_index]
        r_plus = 1.0 + np.sqrt(1.0 - chi * chi)

        omega_x = (
            _frequency_numba(
                c_n[channel_index],
                c_ell[channel_index],
                c_m[channel_index],
                alpha,
                chi,
            )
            + _frequency_numba(
                d_n[channel_index],
                d_ell[channel_index],
                d_m[channel_index],
                alpha,
                chi,
            )
            - _frequency_numba(
                b_n[channel_index],
                b_ell[channel_index],
                b_m[channel_index],
                alpha,
                chi,
            )
        )

        amplitude_real = remainder_real[channel_index]
        amplitude_imag = remainder_imag[channel_index]
        ell_x = partner_ell[channel_index]
        m_x = partner_m[channel_index]
        for pole_index in range(resonance_count[channel_index]):
            n_resonance = resonance_n[channel_index, pole_index]
            resonance_frequency = _frequency_numba(
                n_resonance, ell_x, m_x, alpha, chi
            )
            delta = (omega_x - resonance_frequency) / alpha**2

            log_product = 0.0
            for order in range(1, ell_x + 1):
                factor = order**2 * (1.0 - chi**2) + (
                    m_x * chi
                    - 2.0 * alpha * r_plus * resonance_frequency
                ) ** 2
                log_product += np.log(factor)
            signed_rate = (
                2.0
                * r_plus
                * np.exp(
                    resonance_log_prefactor[channel_index, pole_index]
                    + log_product
                )
                * (
                    m_x * mu_rate * chi / (2.0 * alpha * r_plus)
                    - mu_rate * resonance_frequency
                )
                * alpha ** (4 * ell_x + 5)
            )
            width = -signed_rate / (2.0 * mu_rate * alpha**2)
            denominator = delta * delta + width * width
            residue = resonance_residue[channel_index, pole_index]
            if denominator > 0.0:
                amplitude_real += residue * delta / denominator
                amplitude_imag -= residue * width / denominator

        horizon_product = 1.0
        for order in range(1, ell_x + 1):
            horizon_product *= order**2 * (1.0 - chi**2) + (
                m_x * chi - 2.0 * r_plus * alpha * omega_x
            ) ** 2
        detuning = 1.0
        if not factor_out_detuning:
            detuning = omega_x - m_x * _horizon_frequency_ratio(alpha, chi, r_plus)
        amplitude_squared = (
            amplitude_real * amplitude_real + amplitude_imag * amplitude_imag
        )
        table[alpha_index, chi_index, channel_index] = (
            4.0
            * r_plus
            * mu_rate
            * alpha_initial**4
            * k_ell[channel_index]
            * horizon_product
            * detuning
            * alpha ** (4 * ell_x + 3)
            * amplitude_squared
        )
    return table


@lru_cache(maxsize=None)
def _gaunt_float(l1: int, l2: int, l3: int, m1: int, m2: int, m3: int) -> float:
    r"""Return $\int d\Omega\,Y_{\ell_1m_1}Y_{\ell_2m_2}Y_{\ell_3m_3}$.

    Conjugation phases are applied by the caller for Foster and Rodd
    (arXiv:2611.18833), Eqs. (S13) and (S17).
    """
    return float(gaunt(l1, l2, l3, m1, m2, m3))


class AugerOverlapCalculator:
    """Hydrogenic sources and partner-wave overlaps from the supplement."""

    def __init__(
        self,
        levels: tuple[Level, ...] = LEVELS_33,
        x_max: float = 1800.0,
        dx_outer: float = 0.5,
    ) -> None:
        r"""Tabulate $R_{n\ell}(x)$ at $x=r/a_0$ using inner logarithmic and outer
        uniform knots. Uses the radial factors of Foster and Rodd
        (arXiv:2611.18833), Eq. (S7), for the quadratures in Eqs. (S24) and (S30).
        """
        self.levels = levels
        inner = np.geomspace(1.0e-7, 1.0, 600)
        outer = np.arange(1.0, x_max + dx_outer, dx_outer)
        self.x = np.unique(np.concatenate((inner, outer)))
        self.weights = _trapz_weights(self.x)
        self.radial = np.vstack([hydrogen_radial(level, self.x) for level in levels])
        self._potential_cache: dict[tuple[int, int, int], np.ndarray] = {}
        self._coulomb_cache: dict[tuple[float, int], np.ndarray] = {}

    @staticmethod
    def _multipoles(b: Level, c: Level) -> range:
        r"""Return candidate beat multipoles $L=|\ell_b-\ell_c|,|\ell_b-\ell_c|+2,\ldots,\ell_b+\ell_c$ from the triangle and parity conditions of Foster and Rodd (arXiv:2611.18833), Eq. (S13)."""
        return range(abs(b.ell - c.ell), b.ell + c.ell + 1, 2)

    def potential(self, b_index: int, c_index: int, big_l: int) -> np.ndarray:
        r"""Compute the recoil-subtracted radial beat potential $\hat V_L^{bc}(x)$.

        $\rho_{bc}=R_b R_c$, $M=m_c-m_b$ and
        $D_L^{bc}=\int d\Omega\,Y_{LM}^*Y_b^*Y_c$.
        For $L=1$, $\hat V_1=-\frac{4\pi D_1}{3}
         [x^{-2}\int_0^x y^3\rho_{bc}\,dy-x\int_0^x\rho_{bc}\,dy]$.
        For $L\ne1$, $\hat V_L=-\frac{4\pi D_L}{2L+1}
         [x^{-L-1}\int_0^x y^{L+2}\rho_{bc}\,dy
         +x^L\int_x^\infty y^{1-L}\rho_{bc}\,dy]$.
        The integrals use the finite radial grid. Foster and Rodd
        (arXiv:2611.18833), Eqs. (S13)–(S15).
        """

        key = (b_index, c_index, big_l)
        if key in self._potential_cache:
            return self._potential_cache[key]

        b, c = self.levels[b_index], self.levels[c_index]
        magnetic = c.m - b.m
        # Eq. (S13) contains TWO conjugated harmonics.  Their phases give
        # (-1)**(magnetic + b.m) = (-1)**c.m.  Omitting it changes interference
        # between the two source terms when c.m and d.m have opposite parity.
        coefficient = (-1) ** c.m * _gaunt_float(
            big_l, b.ell, c.ell, -magnetic, -b.m, c.m
        )
        if coefficient == 0.0:
            value = np.zeros_like(self.x)
            self._potential_cache[key] = value
            return value

        x = self.x
        density = self.radial[b_index] * self.radial[c_index]
        if big_l == 1:
            lower_3 = cumulative_trapezoid(x**3 * density, x, initial=0.0)
            lower_0 = cumulative_trapezoid(density, x, initial=0.0)
            bracket = x**-2 * lower_3 - x * lower_0
        else:
            lower = cumulative_trapezoid(
                x ** (big_l + 2) * density, x, initial=0.0
            )
            upper = -cumulative_trapezoid(
                (x ** (1 - big_l) * density)[::-1],
                x[::-1],
                initial=0.0,
            )[::-1]
            bracket = x ** (-big_l - 1) * lower + x**big_l * upper
        value = -4.0 * np.pi * coefficient / (2 * big_l + 1) * bracket
        self._potential_cache[key] = value
        return value

    def _source_term(
        self,
        b_index: int,
        c_index: int,
        d_index: int,
        ell_x: int,
    ) -> np.ndarray:
        r"""Return the projected Auger source for partner $\ell_X$.

        $S_{\ell_X}(x)=\sum_L\hat V^{bc}_L R_d\int d\Omega\,
         Y_{\ell_Xm_X}^*Y_{L,m_c-m_b}Y_d+[c\leftrightarrow d]$,
        where $m_X=m_c+m_d-m_b$ and the exchanged term applies for $c\ne d$.
        Foster and Rodd (arXiv:2611.18833), Eqs. (S11), (S16) and (S17).
        """
        b, c, d = (
            self.levels[b_index],
            self.levels[c_index],
            self.levels[d_index],
        )
        m_x = c.m + d.m - b.m
        source = np.zeros_like(self.x)
        magnetic = c.m - b.m
        phase = (-1) ** m_x
        for big_l in self._multipoles(b, c):
            angular = phase * _gaunt_float(
                ell_x, big_l, d.ell, -m_x, magnetic, d.m
            )
            if angular:
                source += (
                    self.potential(b_index, c_index, big_l)
                    * self.radial[d_index]
                    * angular
                )
        if c_index != d_index:
            magnetic = d.m - b.m
            for big_l in self._multipoles(b, d):
                angular = phase * _gaunt_float(
                    ell_x, big_l, c.ell, -m_x, magnetic, c.m
                )
                if angular:
                    source += (
                        self.potential(b_index, d_index, big_l)
                        * self.radial[c_index]
                        * angular
                    )
        return source

    def coulomb_f(self, epsilon: float, ell: int) -> np.ndarray:
        r"""Return the regular Coulomb wave $F_\ell(-1/k,kx)$ for $k=\sqrt{2\epsilon}>0$.

        The wave satisfies $u''+[k^2+2/x-\ell(\ell+1)/x^2]u=0$ in $x$.
        The valid emission domain uses the compiled grid evaluator.
        Foster and Rodd (arXiv:2611.18833), Eqs. (S23) and (S24).
        """

        if not np.isfinite(epsilon) or epsilon <= 0.0 or ell < 0:
            raise ValueError("Emission requires finite epsilon > 0 and nonnegative ell")
        key = (round(float(epsilon), 15), ell)
        if key not in self._coulomb_cache:
            self._coulomb_cache[key] = coulomb_f_grid(self.x, np.sqrt(2.0 * epsilon), ell)
        return self._coulomb_cache[key]

    def emission_overlap(self, channel: Channel) -> float:
        r"""Evaluate $I_\ell=\int_0^\infty dx\,F_\ell(-1/k,kx)\,x S_\ell(x)$
        on the finite quadrature grid, where $k=\sqrt{2\epsilon}$.
        Foster and Rodd (arXiv:2611.18833), Eq. (S24).
        """
        source = self._source_term(channel.b, channel.c, channel.d, channel.ell_x)
        coulomb = self.coulomb_f(channel.epsilon, channel.ell_x)
        return float(np.dot(self.weights, coulomb * self.x * source))

    def _absorption_amplitude(
        self, epsilon: float, ell: int, source: np.ndarray
    ) -> float:
        r"""Evaluate the unregulated near-horizon amplitude at $\epsilon<0$.

        $a_\ell=-2(2\beta)^\ell\Gamma(\ell+1-\nu)/\Gamma(2\ell+2)
         \int_0^\infty dx\,W_{\nu,\ell+1/2}(2\beta x)\,x S_\ell(x)$,
        where $\beta=\sqrt{-2\epsilon}$ and $\nu=1/\beta$.
        The grid quadrature uses the confluent hypergeometric representation of $W$.
        Foster and Rodd (arXiv:2611.18833), Eq. (S30).
        """
        beta = np.sqrt(-2.0 * epsilon)
        nu = 1.0 / beta
        z = 2.0 * beta * self.x
        whittaker_w = (
            np.exp(-z / 2.0)
            * z ** (ell + 1)
            * hyperu(ell + 1 - nu, 2 * ell + 2, z)
        )
        kernel = gamma(ell + 1 - nu) * whittaker_w
        if not np.all(np.isfinite(kernel)):
            # scipy.special.hyperu loses accuracy for the large-nu channels in
            # the n44/n88 towers.  mpmath's float-context Whittaker W is stable
            # there.  Multiplying by Gamma before converting to float avoids
            # a large cancellation at the hydrogenic poles.
            with mp.workdps(35):
                importance = np.abs(self.weights * self.x * source)
                cutoff = importance.max(initial=0.0) * 1.0e-13
                relevant = importance > cutoff
                kernel = np.zeros_like(z)
                gamma_fp = mp.fp.gamma(ell + 1 - nu)
                relevant_indices = np.flatnonzero(relevant)
                failed: list[int] = []
                for index in relevant_indices:
                    try:
                        value = gamma_fp * mp.fp.whitw(
                            nu, ell + 0.5, float(z[index])
                        )
                        if not np.isfinite(value):
                            raise FloatingPointError
                        kernel[index] = value
                    except (ArithmeticError, OverflowError, ValueError):
                        failed.append(index)
                if failed:
                    gamma_mp = mp.gamma(ell + 1 - nu)
                    for index in failed:
                        kernel[index] = float(
                            gamma_mp
                            * mp.whitw(nu, ell + 0.5, float(z[index]))
                        )
        integral = np.dot(self.weights, kernel * self.x * source)
        return float(
            -2.0
            * (2.0 * beta) ** ell
            / gamma(2 * ell + 2)
            * integral
        )

    def absorption_data(self, channel: Channel) -> tuple[complex, tuple[int, ...], tuple[float, ...]]:
        r"""Return the regular remainder, resonant principal numbers and residues.

        $\operatorname{Res}_N=a_{N\ell}\int dx\,x^2R_{N\ell}S_\ell$ with
        $a_{N\ell}=\lim_{x\to0}R_{N\ell}/x^\ell$.
        $a_\ell^{\rm rem}=a_\ell-\sum_N\operatorname{Res}_N/(\epsilon+1/(2N^2))$.
        The near-degenerate case uses symmetric finite offsets. The code approximates
        $N_{\rm near}$ by $\max(\ell+1,\operatorname{round}(1/\sqrt{-2\epsilon}))$,
        keeps up to three neighbors on either side, and sets the remainder to zero
        for $1/\sqrt{-2\epsilon}>40$. The numerical cut is local.
        Foster and Rodd (arXiv:2611.18833), Eqs. (S36), (S37), (S40) and (S43).
        """

        source = self._source_term(channel.b, channel.c, channel.d, channel.ell_x)
        ell = channel.ell_x
        nu = 1.0 / np.sqrt(-2.0 * channel.epsilon)
        nearest = max(ell + 1, int(round(nu)))
        ns = tuple(
            n
            for n in range(max(ell + 1, nearest - 3), nearest + 4)
        )
        residues: list[float] = []
        for n in ns:
            intermediate = Level(n, ell, channel.m_x)
            u_n = self.x * hydrogen_radial(intermediate, self.x)
            matrix_element = np.dot(self.weights, u_n * self.x * source)
            log_a = (
                (ell + 1.5) * np.log(2.0 / n)
                + 0.5
                * (
                    gammaln(n + ell + 1)
                    - np.log(2.0 * n)
                    - gammaln(n - ell)
                )
                - gammaln(2 * ell + 2)
            )
            residues.append(float(np.exp(log_a) * matrix_element))

        pole_energies = np.array([-0.5 / n**2 for n in ns])
        distances = channel.epsilon - pole_energies
        exact = np.min(np.abs(distances)) < 2.0e-11
        residues_array = np.asarray(residues)
        if nu > 40.0:
            # Extremely shallow partners sit inside a dense Rydberg tower.
            # The explicitly regulated pole sum dominates their smooth
            # continuum remainder and avoids evaluating enormous Gamma factors.
            remainder = 0.0
        elif exact:
            delta = max(2.0e-7, 2.0e-5 * abs(channel.epsilon))
            plus = self._absorption_amplitude(channel.epsilon + delta, ell, source)
            minus = self._absorption_amplitude(channel.epsilon - delta, ell, source)
            regular_terms = np.zeros_like(residues_array)
            not_exact = np.abs(distances) >= 2.0e-11
            regular_terms[not_exact] = residues_array[not_exact] / distances[not_exact]
            remainder = 0.5 * (plus + minus) - np.sum(regular_terms)
        else:
            unregulated = self._absorption_amplitude(channel.epsilon, ell, source)
            remainder = unregulated - np.sum(residues_array / distances)
        return complex(remainder), ns, tuple(residues)


def benchmark_two_level_overlaps() -> dict[str, float]:
    r"""Return $(|a_0|,|I_3|,|I_5|)$ for the two leading channels.

    Use $(\epsilon,m_X)=(-7/36,0)$ for $211+211\to322+X$ and
    $(1/72,3)$ for $322+322\to211+X$. Foster and Rodd
    (arXiv:2611.18833), Eqs. (S45) and (S49).
    """

    calculator = AugerOverlapCalculator(LEVELS_33[:2], x_max=300.0, dx_outer=0.1)
    absorption = Channel(1, 0, 0, -7.0 / 36.0, 0, 0, "absorption")
    source = calculator._source_term(1, 0, 0, 0)
    a0 = calculator._absorption_amplitude(absorption.epsilon, 0, source)
    results = {"a0": abs(a0)}
    emission_epsilon = 1.0 / 72.0
    for ell in (3, 5):
        emission = Channel(0, 1, 1, emission_epsilon, 3, ell, "emission")
        results[f"I{ell}"] = abs(calculator.emission_overlap(emission))
    return results


def allowed_partner_ells(b: Level, c: Level, d: Level) -> tuple[int, ...]:
    r"""Return candidate $\ell$ for the projected cubic source.

    For either assignment of $(c,d)$, the first coupling uses
    $L=|\ell_b-\ell_c|,\ldots,\ell_b+\ell_c$ in steps of two, then
    $\ell=|L-\ell_d|,\ldots,L+\ell_d$ in steps of two, with
    $\ell\ge|m_c+m_d-m_b|$. Foster and Rodd (arXiv:2611.18833),
    Eqs. (S11), (S13) and (S17). The source evaluator calculates the actual Gaunt factors.
    """

    m_x = c.m + d.m - b.m
    allowed: set[int] = set()
    for left, spectator in ((c, d), (d, c)):
        for big_l in range(abs(b.ell - left.ell), b.ell + left.ell + 1, 2):
            for ell_x in range(
                abs(big_l - spectator.ell), big_l + spectator.ell + 1, 2
            ):
                if ell_x >= abs(m_x):
                    allowed.add(ell_x)
    return tuple(sorted(allowed))


def leading_channels(levels: tuple[Level, ...] = LEVELS_33) -> list[Channel]:
    r"""Enumerate $c+d\to b+X$ once per unordered input pair.

    $\epsilon=-1/(2n_c^2)-1/(2n_d^2)+1/(2n_b^2)$,
    $m_X=m_c+m_d-m_b$, and $\ell_X=\min\{\ell\text{ allowed}\}$.
    $\epsilon<0$ selects horizon absorption and $\epsilon>0$ selects emission.
    The routine excludes $b=c,d$ and $|\epsilon|<10^{-14}$.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S11), (S12) and (S17).
    """

    channels: list[Channel] = []
    for c_index, c in enumerate(levels):
        for d_index in range(c_index, len(levels)):
            d = levels[d_index]
            for b_index, b in enumerate(levels):
                if b_index in (c_index, d_index):
                    continue
                epsilon = -0.5 / c.n**2 - 0.5 / d.n**2 + 0.5 / b.n**2
                if abs(epsilon) < 1.0e-14:
                    continue
                m_x = c.m + d.m - b.m
                partner_ells = allowed_partner_ells(b, c, d)
                if not partner_ells:
                    continue
                ell_x = partner_ells[0]
                if epsilon < 0.0:
                    channels.append(
                        Channel(
                            b_index,
                            c_index,
                            d_index,
                            epsilon,
                            m_x,
                            ell_x,
                            "absorption",
                        )
                    )
                elif epsilon > 0.0:
                    channels.append(
                        Channel(
                            b_index,
                            c_index,
                            d_index,
                            epsilon,
                            m_x,
                            ell_x,
                            "emission",
                        )
                    )
    return channels


def precompute_channels(
    levels: tuple[Level, ...] = LEVELS_33,
    progress: bool = True,
) -> list[Channel]:
    r"""Precompute the hydrogenic factors retained by the Auger rates.

    The emission payload is $I_{\rm eff}=(\sum_\ell |I_\ell|^2)^{1/2}$.
    The absorption payload is $(a_\ell^{\rm rem},\{N\},\{\operatorname{Res}_N\})$
    for the smallest candidate partner partial wave.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S24), (S26), (S33) and (S37)–(S41).
    """

    calculator = AugerOverlapCalculator(levels)
    channels = leading_channels(levels)
    for index, channel in enumerate(channels, 1):
        if channel.kind == "emission":
            b, c, d = (
                levels[channel.b],
                levels[channel.c],
                levels[channel.d],
            )
            # Eq. (S26) sums every angularly allowed outgoing partial wave.
            # Higher waves are negligible in the 322+322 benchmark, but can
            # be the first non-cancelling source in the radial-overtone network.
            overlaps = []
            for ell_x in allowed_partner_ells(b, c, d):
                partial = Channel(
                    channel.b,
                    channel.c,
                    channel.d,
                    channel.epsilon,
                    channel.m_x,
                    ell_x,
                    "emission",
                )
                overlaps.append(calculator.emission_overlap(partial))
            channel.overlap = float(np.linalg.norm(overlaps))
        else:
            remainder, ns, residues = calculator.absorption_data(channel)
            channel.remainder = remainder
            channel.resonance_n = ns
            channel.residues = residues
        if progress and (index % 100 == 0 or index == len(channels)):
            print(f"overlaps: {index}/{len(channels)}", flush=True)
    return channels


def _frequency(level: Level, alpha: float, chi: float) -> float:
    r"""Evaluate $w_{n\ell m}=\omega_{n\ell m}/\mu$ through $\mathcal O(\alpha^5)$.

    $w=1-\alpha^2/(2n^2)-\alpha^4/(8n^4)
     +(2\ell-3n+1)\alpha^4/[n^4(\ell+1/2)]
     +2m\chi\alpha^5/[n^3\ell(\ell+1/2)(\ell+1)]$.
    The final term vanishes for $\ell=0$. Foster and Rodd
    (arXiv:2611.18833), Eq. (S38).
    """
    return float(Enlm_over_mu((level.n, level.ell, level.m), alpha, chi))


def detweiler_rate(level: Level, alpha: float, chi: float, mu_eV: float) -> float:
    r"""Return signed small-alpha Detweiler occupation growth in inverse seconds.

    $\gamma_{n\ell m}=2\tilde r_+ C_{n\ell}g_{\ell m}
     (m\Omega_H-\mu_{\rm rate}w)\alpha^{4\ell+5}$, where
    $\tilde r_+=1+\sqrt{1-\chi^2}$, $\Omega_H=\mu_{\rm rate}\chi/(2\alpha\tilde r_+)$,
    $g_{\ell m}=\prod_{j=1}^\ell[j^2(1-\chi^2)+(m\chi-2\alpha\tilde r_+w)^2]$, and
    $C_{n\ell}=\frac{2^{4\ell+2}(n+\ell)!}{n^{2\ell+4}(n-\ell-1)!}
     [\frac{\ell!}{(2\ell)!(2\ell+1)!}]^2$.
    Here $w=\omega/\mu$ and $\mu_{\rm rate}=\mu/\hbar$. This is the
    occupation growth rate $2\operatorname{Im}\omega/\hbar$ from Khalaf et al.
    (arXiv:2609.12052), Eq. (S3), with the frequency and horizon factor
    of Foster and Rodd (arXiv:2611.18833), Eqs. (S31) and (S38).
    """

    n_float = float(level.n)
    ell, m = level.ell, level.m
    r_plus = 1.0 + np.sqrt(1.0 - chi**2)
    frequency = _frequency(level, alpha, chi)
    horizon_product_log = 0.0
    for order in range(1, ell + 1):
        factor = order**2 * (1.0 - chi**2) + (
            m * chi - 2.0 * alpha * r_plus * frequency
        ) ** 2
        horizon_product_log += np.log(factor)
    log_c = (
        (4 * ell + 2) * np.log(2.0)
        + gammaln(level.n + ell + 1)
        - (2 * ell + 4) * np.log(n_float)
        - gammaln(level.n - ell)
        + 2.0
        * (
            gammaln(ell + 1)
            - gammaln(2 * ell + 1)
            - gammaln(2 * ell + 2)
        )
        + horizon_product_log
    )
    coefficient = np.exp(log_c)
    mu_rate = mu_eV * eV_to_Hz
    horizon_frequency = mu_rate * chi / (2.0 * alpha * r_plus)
    return (
        2.0
        * r_plus
        * coefficient
        * (m * horizon_frequency - mu_rate * frequency)
        * alpha ** (4 * ell + 5)
    )


def _regulated_amplitude(
    channel: Channel,
    levels: tuple[Level, ...],
    alpha: float,
    chi: float,
    mu_eV: float,
) -> complex:
    r"""Compute $\tilde a_\ell=a_\ell^{\rm rem}+\sum_N \operatorname{Res}_N/
     [\Delta_N-i\gamma_N/(2\mu_{\rm rate}\alpha^2)]$.

    $\Delta_N=(w_c+w_d-w_b-w_N)/\alpha^2$ uses $w_i=\omega_i/\mu$.
    $\gamma_N$ is the signed Detweiler growth rate in inverse seconds, so
    the width convention is $\Gamma_N=-\gamma_N$.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S38), (S39) and (S41).
    """
    b, c, d = levels[channel.b], levels[channel.c], levels[channel.d]
    numerator_frequency = (
        _frequency(c, alpha, chi)
        + _frequency(d, alpha, chi)
        - _frequency(b, alpha, chi)
    )
    amplitude = channel.remainder if np.isfinite(channel.remainder) else 0.0j
    mu_rate = mu_eV * eV_to_Hz
    for n, residue in zip(channel.resonance_n, channel.residues):
        intermediate = Level(n, channel.ell_x, channel.m_x)
        delta = (
            numerator_frequency - _frequency(intermediate, alpha, chi)
        ) / alpha**2
        signed_rate = detweiler_rate(intermediate, alpha, chi, mu_eV)
        # Eq. (S39) uses Gamma_N=-Gamma_Nlm.  Keep its sign: a
        # superradiant intermediate has a negative width, but its pole is
        # still regulated.  Clipping it to zero creates spurious divergences.
        width = -signed_rate / (2.0 * mu_rate * alpha**2)
        amplitude += residue / complex(delta, width)
    return amplitude


def build_absorption_rate_grid(
    channels: list[Channel],
    levels: tuple[Level, ...],
    alpha_axis: np.ndarray,
    chi_axis: np.ndarray,
    alpha_initial: float,
    mu_eV: float,
    progress: bool = True,
    use_numba: bool = True,
    *,
    factor_out_detuning: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Return ordered absorption-channel indices and normalized rate coefficients.

    $C_H=(GM_0^2)^2\bar\Gamma_H
     =4\tilde r_+\mu_{\rm rate}\alpha_0^4 K_\ell g_{\ell m_X}
     (w_X-m_X\Omega_H/\mu_{\rm rate})\alpha^{4\ell+3}|\tilde a_\ell|^2$.
    Here $w_X=w_c+w_d-w_b$, $K_\ell=2^{2\ell-1}[\ell!/(2\ell)!]^2$,
    and $\tilde a_\ell=a_\ell^{\rm rem}+
     \sum_N\operatorname{Res}_N/[ (w_X-w_N)/\alpha^2
     -i\gamma_N/(2\mu_{\rm rate}\alpha^2)]$ for signed occupation rate $\gamma_N$.
    The default is signed. `factor_out_detuning` returns the coefficient
    with the factor $w_X-m_X\Omega_H/\mu$ omitted.
    Each channel keeps the leading partner partial wave.
    Foster and Rodd (arXiv:2611.18833), Eqs. (S11), (S31), (S33), (S38), (S39) and (S41).
    """

    absorption_indices = np.array(
        [i for i, channel in enumerate(channels) if channel.kind == "absorption"],
        dtype=int,
    )
    mu_rate = mu_eV * eV_to_Hz
    if use_numba:
        absorption_channels = [channels[index] for index in absorption_indices]
        count = len(absorption_channels)
        max_resonances = max(
            (len(channel.resonance_n) for channel in absorption_channels),
            default=0,
        )

        def level_array(which: str, attribute: str) -> np.ndarray:
            return np.asarray(
                [
                    getattr(levels[getattr(channel, which)], attribute)
                    for channel in absorption_channels
                ],
                dtype=np.int64,
            )

        b_n, b_ell, b_m = (
            level_array("b", "n"),
            level_array("b", "ell"),
            level_array("b", "m"),
        )
        c_n, c_ell, c_m = (
            level_array("c", "n"),
            level_array("c", "ell"),
            level_array("c", "m"),
        )
        d_n, d_ell, d_m = (
            level_array("d", "n"),
            level_array("d", "ell"),
            level_array("d", "m"),
        )
        partner_ell = np.asarray(
            [channel.ell_x for channel in absorption_channels], dtype=np.int64
        )
        partner_m = np.asarray(
            [channel.m_x for channel in absorption_channels], dtype=np.int64
        )
        k_ell = np.asarray(
            [
                2.0 ** (2 * channel.ell_x - 1)
                * (
                    factorial(channel.ell_x)
                    / factorial(2 * channel.ell_x)
                )
                ** 2
                for channel in absorption_channels
            ]
        )
        remainder_real = np.asarray(
            [channel.remainder.real for channel in absorption_channels]
        )
        remainder_imag = np.asarray(
            [channel.remainder.imag for channel in absorption_channels]
        )
        resonance_n = np.zeros((count, max_resonances), dtype=np.int64)
        resonance_residue = np.zeros((count, max_resonances))
        resonance_log_prefactor = np.zeros((count, max_resonances))
        resonance_count = np.zeros(count, dtype=np.int64)
        for channel_index, channel in enumerate(absorption_channels):
            resonance_count[channel_index] = len(channel.resonance_n)
            ell = channel.ell_x
            for pole_index, (n, residue) in enumerate(
                zip(channel.resonance_n, channel.residues)
            ):
                resonance_n[channel_index, pole_index] = n
                resonance_residue[channel_index, pole_index] = residue
                resonance_log_prefactor[channel_index, pole_index] = (
                    (4 * ell + 2) * np.log(2.0)
                    + gammaln(n + ell + 1)
                    - (2 * ell + 4) * np.log(float(n))
                    - gammaln(n - ell)
                    + 2.0
                    * (
                        gammaln(ell + 1)
                        - gammaln(2 * ell + 1)
                        - gammaln(2 * ell + 2)
                    )
                )
        table = _absorption_rate_grid_numba(
            np.asarray(alpha_axis, dtype=np.float64),
            np.asarray(chi_axis, dtype=np.float64),
            mu_rate,
            alpha_initial,
            b_n,
            b_ell,
            b_m,
            c_n,
            c_ell,
            c_m,
            d_n,
            d_ell,
            d_m,
            partner_ell,
            partner_m,
            k_ell,
            remainder_real,
            remainder_imag,
            resonance_n,
            resonance_residue,
            resonance_log_prefactor,
            resonance_count,
            factor_out_detuning,
        )
        if progress:
            print(
                f"rate grid: {len(alpha_axis)}x{len(chi_axis)}x{count} "
                "(Numba)",
                flush=True,
            )
        return absorption_indices, table

    table = np.empty((len(alpha_axis), len(chi_axis), len(absorption_indices)))
    for ia, alpha in enumerate(alpha_axis):
        for ic, chi in enumerate(chi_axis):
            r_plus = 1.0 + np.sqrt(1.0 - chi**2)
            for column, channel_index in enumerate(absorption_indices):
                channel = channels[channel_index]
                amplitude = _regulated_amplitude(channel, levels, alpha, chi, mu_eV)
                b, c, d = (
                    levels[channel.b],
                    levels[channel.c],
                    levels[channel.d],
                )
                omega_x = (
                    _frequency(c, alpha, chi)
                    + _frequency(d, alpha, chi)
                    - _frequency(b, alpha, chi)
                )
                ell_x, m_x = channel.ell_x, channel.m_x
                k_ell = 2.0 ** (2 * ell_x - 1) * (
                    factorial(ell_x) / factorial(2 * ell_x)
                ) ** 2
                horizon_product = 1.0
                for order in range(1, ell_x + 1):
                    horizon_product *= order**2 * (1.0 - chi**2) + (
                        m_x * chi - 2.0 * r_plus * alpha * omega_x
                    ) ** 2
                detuning = 1.0 if factor_out_detuning else (
                    omega_x - m_x * _horizon_frequency_ratio.py_func(alpha, chi, r_plus)
                )
                table[ia, ic, column] = (
                    4.0
                    * r_plus
                    * mu_rate
                    * alpha_initial**4
                    * k_ell
                    * horizon_product
                    * detuning
                    * alpha ** (4 * ell_x + 3)
                    * abs(amplitude) ** 2
                )
        if progress:
            print(f"rate grid: {ia + 1}/{len(alpha_axis)}", flush=True)
    return absorption_indices, table


@njit(cache=not __package__)
def _bilinear_same_grid(
    table: np.ndarray,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    x: float,
    y: float,
) -> np.ndarray:
    r"""Interpolate each absorption channel as $C_k=\sum_{a,b=0}^1w_{ab}C_{i+a,j+b,k}$.

    The weights $w_{ab}$ are products of the adjacent linear interpolation weights,
    with both coordinates clamped to the saved axes. This is a numerical evaluation
    of the rates of Foster and Rodd (arXiv:2611.18833), Eqs. (S33) and (S41).
    """
    x = min(max(x, x_axis[0]), x_axis[-1])
    y = min(max(y, y_axis[0]), y_axis[-1])
    ix = min(np.searchsorted(x_axis, x, side="right") - 1, len(x_axis) - 2)
    iy = min(np.searchsorted(y_axis, y, side="right") - 1, len(y_axis) - 2)
    ix, iy = max(ix, 0), max(iy, 0)
    tx = (x - x_axis[ix]) / (x_axis[ix + 1] - x_axis[ix])
    ty = (y - y_axis[iy]) / (y_axis[iy + 1] - y_axis[iy])
    return (
        (1 - tx) * (1 - ty) * table[ix, iy]
        + tx * (1 - ty) * table[ix + 1, iy]
        + (1 - tx) * ty * table[ix, iy + 1]
        + tx * ty * table[ix + 1, iy + 1]
    )


@njit(cache=not __package__, inline='always')
def _gw_spectral_factor(delta, alpha, quadrupole, order):
    r"""Return $(2/5)\delta^5$ or $\alpha^{2L}\delta^{2L+1}$ for $\delta>0$.

    These are the mass-quadrupole and flat-stress factors in
    `_accumulate_gw_transitions` (Arvanitaki et al., arXiv:1411.2263,
    Eqs. (38)–(40)). Use fixed integer powers for the two common orders.
    """
    if quadrupole:
        return .4 * delta**5
    if order == 1:
        return alpha**2 * delta**3
    if order == 2:
        return alpha**4 * delta**5
    return alpha**(2*order) * delta**(2*order+1)


@njit(cache=not __package__)
def _accumulate_gw_transitions(
    occupation: np.ndarray,
    seed: float,
    frequencies: np.ndarray,
    initial_indices: np.ndarray,
    final_indices: np.ndarray,
    strengths: np.ndarray,
    quadrupole_mask: np.ndarray,
    multipole_orders: np.ndarray,
    alpha: float,
    alpha_initial: float,
    mu_rate: float,
) -> np.ndarray:
    r"""Accumulate bound-bound occupation fluxes for $\delta=(w_i-w_f)/\alpha^2>0$.

    $R_{i\to f}=C_{if}n_i(n_f+s)$ and
    $C_{if}=\mu_{\rm rate}\alpha_0^2\alpha^6 S_{if}$.
    For the local mass-quadrupole option $S_{if}=(2/5)\delta^5 Q_{if}^2$.
    For flat stress $S_{if}=\alpha^{2L}\delta^{2L+1}K_{if}$, derived from
    Arvanitaki et al. (arXiv:1411.2263), Eqs. (38)–(40).
    Each event contributes $(-R,+R)$ to $(i,f)$ as in Foster and Rodd
    (arXiv:2611.18833), Eq. (S53).
    """

    change = np.zeros_like(occupation)
    for channel in range(initial_indices.size):
        initial = initial_indices[channel]
        final = final_indices[channel]
        delta = frequencies[initial] - frequencies[final]
        if delta <= 0.0:
            continue
        dimensionless_splitting = delta / (alpha * alpha)
        spectral_factor = _gw_spectral_factor(
            dimensionless_splitting, alpha, quadrupole_mask[channel], multipole_orders[channel])
        coefficient = (mu_rate * alpha_initial**2 * alpha**6
                       * spectral_factor * strengths[channel])
        rate = coefficient * occupation[initial] * (occupation[final] + seed)
        change[initial] -= rate
        change[final] += rate
    return change


def saturation_occupation(
    level: Level,
    chi_initial: float,
    alpha_initial: float,
    mass_ratio_initial: float = 1.0,
    angular_initial: float | None = None,
) -> float:
    r"""Solve for the normalized occupation $n=N/(GM_0^2)$ at a single-mode threshold.

    $r=r_i-\alpha_0 w n$, $j=j_i-mn$, $\alpha=\alpha_0 r$,
    $\chi=j/r^2$, and the root satisfies $m\chi-2\alpha\tilde r_+w=0$.
    Here $r=M/M_0$, $j=J/(GM_0^2)$ and $w=\omega/\mu$ is evaluated
    at the final state by fixed-point iteration. This endpoint-frequency
    approximation uses Foster and Rodd (arXiv:2611.18833), Eqs. (S31),
    (S38) and (S54).
    """

    m_value = float(level.m)
    if angular_initial is None:
        angular_initial = chi_initial * mass_ratio_initial**2

    def threshold(number_scaled: float) -> float:
        r"""Return $m\chi-2\alpha\tilde r_+\omega/\mu$ after the fixed-point mass update, the zero-growth condition of Foster and Rodd (arXiv:2611.18833), Eq. (S31)."""
        mass_ratio = mass_ratio_initial
        for _ in range(12):
            angular = angular_initial - m_value * number_scaled
            chi = angular / mass_ratio**2
            alpha = alpha_initial * mass_ratio
            frequency = Enlm_over_mu(
                (level.n, level.ell, level.m), alpha, chi
            )
            mass_ratio = (
                mass_ratio_initial - alpha_initial * frequency * number_scaled
            )
        angular = angular_initial - m_value * number_scaled
        chi = angular / mass_ratio**2
        alpha = alpha_initial * mass_ratio
        frequency = Enlm_over_mu((level.n, level.ell, level.m), alpha, chi)
        r_plus = 1.0 + np.sqrt(max(1.0 - chi**2, 0.0))
        return m_value * chi - 2.0 * alpha * r_plus * frequency

    upper = 0.999 * angular_initial / m_value
    return float(brentq(threshold, 0.0, upper))


def sequential_322_saturation(
    chi_initial: float,
    alpha_initial: float,
) -> float:
    r"""Evaluate the sequential spin-down estimate for $n_{322}^{\rm sat}$.

    First solve the $211$ threshold. The second stage starts at
    $j_i'=\chi_i-n_{211}^{\rm sat}$ and
    $r_i'=1-\alpha_0w_{211}n_{211}^{\rm sat}$ with the first endpoint frequency.
    Solve $2\chi-2\alpha\tilde r_+w_{322}=0$ starting there.
    This local saturation estimate uses Foster and Rodd (arXiv:2611.18833),
    Eqs. (S31), (S38) and (S54).
    """

    first = saturation_occupation(LEVELS_33[0], chi_initial, alpha_initial)
    mass_ratio = 1.0
    for _ in range(12):
        angular = chi_initial - first
        chi = angular / mass_ratio**2
        alpha = alpha_initial * mass_ratio
        frequency = Enlm_over_mu((2, 1, 1), alpha, chi)
        mass_ratio = 1.0 - alpha_initial * frequency * first
    return saturation_occupation(
        LEVELS_33[1],
        chi_initial,
        alpha_initial,
        mass_ratio_initial=mass_ratio,
        angular_initial=chi_initial - first,
    )


def evolve_figure3(
    channels: list[Channel],
    *,
    levels: tuple[Level, ...] = LEVELS_33,
    mass_initial_msun: float = 10.0,
    chi_initial: float = 0.9,
    alpha_initial: float = 0.1,
    t_years: np.ndarray | None = None,
    include_scattering: bool = True,
    include_gw_transitions: bool = True,
    gw_transition_model: str = DEFAULT_GW_MODEL,
    two_level: bool = False,
    depleted_211_cutoff: float | None = None,
    depleted_mode_cutoff: float | None = None,
    progress: bool = True,
    solver_method: str = "LSODA",
    solver_rtol: float = 3.0e-6,
    solver_atol: float = 1.0e-8,
    prepared_rate_grid: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    prepared_rate_grid_is_prefactor: bool = False,
) -> dict[str, np.ndarray]:
    r"""Evolve $y=(\ln n_i,r,j)$ in $\ln t$ for the Figure 3 setup.

    $n_i=N_i/(GM_0^2)$, $r=M/M_0$, $j=J/(GM_0^2)$ and $\chi=j/r^2$.
    See the nested RHS for the normalized evolution following Foster and Rodd
    (arXiv:2611.18833), Eqs. (S51)–(S54). Sub-quantum occupations remain
    resolved down to the numerical underflow guard. Default absorption knots
    interpolate the nonnegative coefficient prefactor in Eq. (S33), with
    $w_X-m_X\Omega_H/\mu$ evaluated at the instantaneous state. Supplied
    `prepared_rate_grid` values are signed unless `prepared_rate_grid_is_prefactor`.

    The default uses gw_transition_network with leading nonzero multipoles.
    Other GW options are the historical mass quadrupole, the leading
    flat-space gradient stress, and the diagnostic `radial_flat` which
    uses flat stress only for equal-$\ell$ transitions. The optional
    depletion rules zero a population permanently after a downward crossing
    $n_i=n_{\rm cutoff}$, which can suppress later regrowth.
    """

    if t_years is None:
        t_years = np.geomspace(1.0e-2, 1.0e10, 1200)
    t_years = np.asarray(t_years, dtype=float)
    if gw_transition_model not in {DEFAULT_GW_MODEL, "mass_quadrupole", "flat_stress", "radial_flat"}:
        raise ValueError("Unknown GW transition prescription")
    if depleted_211_cutoff is not None and not 0.0 < depleted_211_cutoff < 0.8:
        raise ValueError("depleted_211_cutoff must lie between zero and 0.8")
    if depleted_211_cutoff is not None and not two_level:
        raise ValueError("The depleted-211 approximation is currently tested only for two levels")
    if depleted_mode_cutoff is not None and not 0.0<depleted_mode_cutoff<0.8:
        raise ValueError("depleted_mode_cutoff must lie between zero and 0.8")
    if depleted_mode_cutoff is not None and depleted_211_cutoff is not None:
        raise ValueError("Choose either the all-mode cutoff or the 211-only cutoff")
    active_levels = levels[:2] if two_level else levels
    n_levels = len(active_levels)
    principal = np.array([level.n for level in active_levels], dtype=np.int64)
    ell_values = np.array([level.ell for level in active_levels], dtype=np.int64)
    m_values = np.array([level.m for level in active_levels], dtype=np.int64)
    m_values_float = m_values.astype(np.float64)
    log_prefactor = np.array(
        [
            (4 * level.ell + 2) * np.log(2.0)
            + gammaln(level.n + level.ell + 1)
            - (2 * level.ell + 4) * np.log(float(level.n))
            - gammaln(level.n - level.ell)
            + 2.0
            * (
                gammaln(level.ell + 1)
                - gammaln(2 * level.ell + 1)
                - gammaln(2 * level.ell + 2)
            )
            for level in active_levels
        ]
    )
    channels = [
        channel
        for channel in channels
        if channel.b < n_levels and channel.c < n_levels and channel.d < n_levels
    ]

    scale = GN_GEV * (mass_initial_msun * MSUN_GEV) ** 2
    seed = 1.0 / scale
    log_seed = np.log(seed)
    mu_eV = mu_f(alpha_initial, mass_initial_msun)
    mu_rate = mu_eV * eV_to_Hz

    emission = [channel for channel in channels if channel.kind == "emission"]
    absorption = [channel for channel in channels if channel.kind == "absorption"]
    emission_b = np.array([channel.b for channel in emission], dtype=int)
    emission_c = np.array([channel.c for channel in emission], dtype=int)
    emission_d = np.array([channel.d for channel in emission], dtype=int)
    # Eq. (S26) contains alpha^2*mu*q^2.  Converting particle numbers to
    # n=N/(G M0^2) gives q^2*(G M0^2)^2=alpha0^2/(M/M0)^2;
    # since alpha=alpha0*(M/M0), the scaled coefficient is mu*alpha0^4.
    emission_coeff = np.array(
        [
            4.0
            / np.sqrt(2.0 * channel.epsilon)
            * mu_rate
            * alpha_initial**4
            * channel.overlap**2
            for channel in emission
        ]
    )
    absorption_b = np.array([channel.b for channel in absorption], dtype=int)
    absorption_c = np.array([channel.c for channel in absorption], dtype=int)
    absorption_d = np.array([channel.d for channel in absorption], dtype=int)
    absorption_omega_m = np.array([channel.m_x for channel in absorption])

    (transition_initial_array, transition_final_array, transition_strength_array,
     transition_quadrupole_array, transition_orders_array) = gw_transition_network(
        active_levels, gw_transition_model)
    annihilation_coefficients = np.array(
        [flat_annihilation_coefficient(level) for level in active_levels]
    )

    factor_out_detuning = prepared_rate_grid is None or prepared_rate_grid_is_prefactor
    if include_scattering and absorption:
        if prepared_rate_grid is None:
            alpha_axis = np.linspace(0.085, 0.102, 12)
            chi_axis = np.linspace(0.17, 0.91, 24)
            local_indices, absorption_table = build_absorption_rate_grid(
                absorption,
                active_levels,
                alpha_axis,
                chi_axis,
                alpha_initial,
                mu_eV,
                progress=progress,
                factor_out_detuning=True,
            )
            if not np.array_equal(local_indices, np.arange(len(absorption))):
                raise RuntimeError("Unexpected absorption-channel ordering")
        else:
            alpha_axis, chi_axis, absorption_table = prepared_rate_grid
            if absorption_table.shape[-1] != len(absorption):
                raise ValueError("prepared_rate_grid does not match the active channels")
    else:
        alpha_axis = chi_axis = absorption_table = None

    dropped_modes=np.zeros(n_levels,dtype=bool)
    has_dropped=False

    def rhs(log_time: float, state: np.ndarray) -> np.ndarray:
        r"""Evaluate $dy/d\ln t=t(\dot n_i/n_i,\dot r,\dot j)$ with $t$ measured in seconds.

        $S_i=\gamma_i n_i+\max(\gamma_i,0)/(GM_0^2)$ and
        $\dot n_i=S_i+\sum\nu R-2A_in_i^2+\sum(R_{k\to i}-R_{i\to k})$
        with $A_i=\mu_{\rm rate}D_i\alpha^{4\ell_i+10}/(2r^2)$.
        $\dot r=\alpha_0(\sum_Hw_XR-\sum_iw_i S_i)$ and
        $\dot j=\sum_Hm_XR-\sum_i m_i S_i$, with $w=\omega/\mu$.
        Foster and Rodd (arXiv:2611.18833), Eqs. (10), (S51)–(S54), (S56)
        and Yoshino and Kodama (arXiv:1312.2326), Eq. (57c).
        The fallback $322\to211$ GW coefficient uses the leading
        $5\times10^{-6}\mu_{\rm rate}\alpha^{10}$ from Baryakhtar et al.
        (arXiv:2011.11646), Eq. (101).
        """
        physical_time = np.exp(log_time)
        log_n = np.clip(state[:n_levels], -700.0, np.log(0.8))
        occupation = np.exp(log_n)
        if has_dropped:
            occupation[dropped_modes] = 0.0
        occupied_plus_one = occupation + seed
        mass_ratio = float(np.clip(state[n_levels], 0.75, 1.02))
        angular_momentum = float(np.clip(state[n_levels + 1], 0.05, 0.95))
        chi = float(np.clip(angular_momentum / mass_ratio**2, 0.15, 0.999999))
        alpha = alpha_initial * mass_ratio

        frequencies, sr_rates = _level_frequencies_and_rates(
            principal,
            ell_values,
            m_values,
            log_prefactor,
            alpha,
            chi,
            mu_rate,
        )
        sr_change = sr_rates * occupation
        sr_change += np.maximum(sr_rates, 0.0) * seed
        if has_dropped:
            sr_change[dropped_modes] = 0.0
        change = sr_change.copy()
        mass_change = 0.0
        angular_change = -np.dot(
            m_values_float, sr_change
        )

        if include_scattering and absorption:
            coefficients = _bilinear_same_grid(
                absorption_table, alpha_axis, chi_axis, alpha, chi
            )
            omega_x = (
                frequencies[absorption_c]
                + frequencies[absorption_d]
                - frequencies[absorption_b]
            )
            if factor_out_detuning:
                r_plus = 1.0 + np.sqrt(1.0 - chi**2)
                horizon = _horizon_frequency_ratio(alpha, chi, r_plus)
                coefficients *= omega_x - absorption_omega_m * horizon
        else:
            coefficients = np.empty(0)
            omega_x = np.empty(0)

        if include_scattering:
            scattering_change, absorbed_energy, absorbed_angular = _accumulate_scattering(
                occupation,
                seed,
                emission_b,
                emission_c,
                emission_d,
                emission_coeff,
                absorption_b,
                absorption_c,
                absorption_d,
                coefficients,
                omega_x,
                absorption_omega_m,
            )
            change += scattering_change
            mass_change += alpha_initial * absorbed_energy
            angular_change += absorbed_angular

        # Bound-bound graviton emission: the final sum in Eq. (S53).
        if include_gw_transitions:
            change += _accumulate_gw_transitions(
                occupation,
                seed,
                frequencies,
                transition_initial_array,
                transition_final_array,
                transition_strength_array,
                transition_quadrupole_array,
                transition_orders_array,
                alpha,
                alpha_initial,
                mu_rate,
            )

        # The leading quadrupole vanishes for 322 -> 211.  Ref. [29], Table
        # IV gives the first nonzero flat-space contribution.
        if (include_gw_transitions and gw_transition_model in ("mass_quadrupole", "radial_flat")
                and n_levels >= 2 and frequencies[1] > frequencies[0]):
            transition_322_211 = (
                5.0e-6
                * mu_rate
                * alpha**10
                * occupation[1]
                * (occupation[0] + seed)
            )
            change[1] -= transition_322_211
            change[0] += transition_322_211

        # Eq. (10): barGamma = mu*(mu/M)*D*alpha**(4*l+9)/2.
        # n=N/(G*M0**2) gives scaled=mu*D*alpha**(4*l+10)/(2*r**2).
        # The explicit -2 below counts the two annihilating cloud quanta.
        for level_index, coefficient, correction in (
            (0, 0.011, 2.65),
            (1, 6.5e-7, 1.74),
        ):
            if level_index >= n_levels:
                continue
            ell = active_levels[level_index].ell
            d_nl = coefficient * max(1.0 - correction * alpha, 0.0)
            scaled_annihilation = (
                mu_rate / 2.0 * d_nl * alpha ** (4 * ell + 10) / mass_ratio**2
            )
            change[level_index] -= (
                2.0 * scaled_annihilation * occupation[level_index] ** 2
            )

        # Higher-level annihilations use Ref. [24], Eq. (57c), as specified
        # immediately above Eq. (S53).  Cross-annihilations remain omitted.
        for level_index in range(2, n_levels):
            ell = active_levels[level_index].ell
            scaled_annihilation = (
                0.5
                * mu_rate
                * annihilation_coefficients[level_index]
                * alpha ** (4 * ell + 10)
                / mass_ratio**2
            )
            change[level_index] -= (
                2.0 * scaled_annihilation * occupation[level_index] ** 2
            )

        mass_change += -alpha_initial * np.dot(frequencies, sr_change)
        if has_dropped:
            denominator=occupation.copy()
            denominator[dropped_modes]=1.0
            population_derivative=change/denominator
            population_derivative[dropped_modes]=0.0
        else:
            population_derivative=change/occupation
        derivative = np.concatenate((population_derivative,[mass_change,angular_change]))
        return physical_time * derivative

    evaluation_log_time = np.log(t_years * yr_to_sec)
    initial = np.concatenate(
        (np.full(n_levels, log_seed), [1.0, chi_initial])
    )
    cutoff=depleted_mode_cutoff if depleted_mode_cutoff is not None else depleted_211_cutoff
    drop_log_times=np.full(n_levels,np.nan)
    current_time=evaluation_log_time[0]
    current_state=initial
    remaining_times=evaluation_log_time
    pieces=[]
    nfev=0
    while remaining_times.size:
        event_indices=[]
        events=[]
        if cutoff is not None:
            log_cutoff=np.log(cutoff)
            candidates=range(n_levels) if depleted_mode_cutoff is not None else (0,)
            for index in candidates:
                if dropped_modes[index]:
                    continue
                def depletion_event(log_time,state,index=index):
                    r"""Return $\ln(n_i/n_{\rm cutoff})$ to detect the local downward cutoff on the occupation evolved by Foster and Rodd (arXiv:2611.18833), Eq. (S53)."""
                    return state[index]-log_cutoff
                depletion_event.direction=-1
                depletion_event.terminal=True
                events.append(depletion_event)
                event_indices.append(index)
        solution=solve_ivp(rhs,(current_time,evaluation_log_time[-1]),
            current_state,t_eval=remaining_times,method=solver_method,
            rtol=solver_rtol,atol=solver_atol,
            max_step=.03 if solver_method in {"BDF","Radau","LSODA"} else .004,
            events=events or None)
        if not solution.success:
            raise RuntimeError(solution.message)
        nfev+=solution.nfev
        if len(solution.t):
            pieces.append(solution.y)
        if solution.status!=1:
            break
        event_number=next(i for i,v in enumerate(solution.t_events) if len(v))
        index=event_indices[event_number]
        current_time=float(solution.t_events[event_number][0])
        current_state=solution.y_events[event_number][0].copy()
        dropped_modes[index]=True
        has_dropped=True
        drop_log_times[index]=current_time
        remaining_times=evaluation_log_time[evaluation_log_time>current_time]
    state_solution=np.concatenate(pieces,axis=1)
    occupation = np.exp(state_solution[:n_levels])
    for index,drop_log_time in enumerate(drop_log_times):
        if np.isfinite(drop_log_time):
            occupation[index,evaluation_log_time>=drop_log_time]=0.0
    mass_ratio = state_solution[n_levels]
    chi = state_solution[n_levels + 1] / mass_ratio**2
    return {
        "time_years": t_years,
        "occupation": occupation,
        "mass_ratio": mass_ratio,
        "chi": chi,
        "solver_nfev":np.array([nfev]),
        "211_drop_time_years":np.array([np.exp(drop_log_times[0])/yr_to_sec]),
        "mode_drop_time_years":np.exp(drop_log_times)/yr_to_sec,
        "levels": np.array([level.label for level in active_levels]),
        "n_saturation_322": np.array(
            [
                sequential_322_saturation(chi_initial, alpha_initial)
            ]
        ),
    }


def evolve_figure3_cached(
    channels: list[Channel],
    cache_directory: str | Path,
    *,
    levels: tuple[Level, ...] = LEVELS_33,
    mass_initial_msun: float = 10.0,
    chi_initial: float = 0.9,
    alpha_initial: float = 0.1,
    t_years: np.ndarray | None = None,
    include_scattering: bool = True,
    include_gw_transitions: bool = True,
    gw_transition_model: str = DEFAULT_GW_MODEL,
    two_level: bool = False,
    depleted_211_cutoff: float | None = None,
    depleted_mode_cutoff: float | None = None,
    progress: bool = True,
    solver_method: str = "LSODA",
    solver_rtol: float = 3.0e-6,
    solver_atol: float = 1.0e-8,
    prepared_rate_grid: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    prepared_rate_grid_is_prefactor: bool = False,
    force: bool = False,
) -> dict[str, np.ndarray]:
    r"""Load or compute $(n_i(t),M(t)/M_0,\chi(t))$ for the Figure 3 setup.

    The populations and rates are those of `evolve_figure3`, based on Foster and
    Rodd (arXiv:2611.18833), Eqs. (S51)–(S54). The versioned cache key
    includes physics parameters, requested ages, channels and the supplied
    absorption grid.
    """

    if t_years is None:
        t_years = np.geomspace(1.0e-2, 1.0e10, 1200)
    t_years = np.asarray(t_years, dtype=np.float64)
    digest = sha256()
    metadata = {
        "version": CHANNEL_CACHE_VERSION,
        "evolution_version": EVOLUTION_VERSION,
        "mass_initial_msun": mass_initial_msun,
        "chi_initial": chi_initial,
        "alpha_initial": alpha_initial,
        "include_scattering": include_scattering,
        "include_gw_transitions": include_gw_transitions,
        "gw_transition_model": gw_transition_model,
        "two_level": two_level,
        "solver_method": solver_method,
        "solver_rtol": solver_rtol,
        "solver_atol": solver_atol,
        "prepared_rate_grid_is_prefactor": prepared_rate_grid_is_prefactor,
        "levels": [(level.n, level.ell, level.m) for level in levels],
    }
    if depleted_211_cutoff is not None:
        metadata["depleted_211_cutoff"]=depleted_211_cutoff
    if depleted_mode_cutoff is not None:
        metadata["depleted_mode_cutoff"]=depleted_mode_cutoff
    digest.update(json.dumps(metadata, sort_keys=True).encode())
    digest.update(np.ascontiguousarray(t_years).tobytes())
    channel_core = np.asarray(
        [
            (
                channel.b,
                channel.c,
                channel.d,
                channel.epsilon,
                channel.m_x,
                channel.ell_x,
                channel.overlap,
                channel.remainder.real,
                channel.remainder.imag,
            )
            for channel in channels
        ],
        dtype=np.float64,
    )
    digest.update(channel_core.tobytes())
    digest.update(json.dumps([(channel.kind, len(channel.resonance_n), len(channel.residues))
                              for channel in channels]).encode())
    for channel in channels:
        if channel.resonance_n:
            digest.update(np.asarray(channel.resonance_n, dtype=np.int32).tobytes())
            digest.update(np.asarray(channel.residues, dtype=np.float64).tobytes())
    if prepared_rate_grid is not None:
        for array in prepared_rate_grid:
            contiguous = np.ascontiguousarray(array)
            digest.update(str(contiguous.shape).encode())
            digest.update(str(contiguous.dtype).encode())
            digest.update(contiguous.tobytes())
    cache_key = digest.hexdigest()
    cache_directory = Path(cache_directory)
    cache_directory.mkdir(parents=True, exist_ok=True)
    cache_path = cache_directory / f"evolution_{cache_key[:20]}.npz"
    result = None if force else _load_derived_npz(cache_path, cache_key)
    required = {"time_years", "occupation", "mass_ratio", "chi", "levels", "n_saturation_322"}
    if result is not None and required <= result.keys():
        if progress:
            print(f"evolution cache: hit {cache_path.name}", flush=True)
        return result

    result = evolve_figure3(
        channels,
        levels=levels,
        mass_initial_msun=mass_initial_msun,
        chi_initial=chi_initial,
        alpha_initial=alpha_initial,
        t_years=t_years,
        include_scattering=include_scattering,
        include_gw_transitions=include_gw_transitions,
        gw_transition_model=gw_transition_model,
        two_level=two_level,
        depleted_211_cutoff=depleted_211_cutoff,
        depleted_mode_cutoff=depleted_mode_cutoff,
        progress=progress,
        solver_method=solver_method,
        solver_rtol=solver_rtol,
        solver_atol=solver_atol,
        prepared_rate_grid=prepared_rate_grid,
        prepared_rate_grid_is_prefactor=prepared_rate_grid_is_prefactor,
    )
    _save_derived_npz(cache_path, cache_key, result)
    if progress:
        print(f"evolution cache: wrote {cache_path.name}", flush=True)
    return result



_CHANNEL_CACHE_CLASSES = {
    (module, cls.__name__): cls
    for module in ("qc_auger", "cloud_capture.qc_auger", "scripts.qc_auger",
                   "auger_figure3", "cloud_capture.auger_figure3")
    for cls in (Channel, Level)
}
_CHANNEL_CACHE_CLASSES.update({("builtins", "complex"): complex,
                               ("__builtin__", "complex"): complex})


class _ChannelCacheUnpickler(pickle.Unpickler):
    """Decode versioned overlap caches using only known data classes and complex scalars."""

    def __init__(self, payload):
        # Registered pickle extensions can resolve through a process-wide cache
        # without calling find_class. Auger channel caches have no extensions.
        for opcode, _, _ in genops(payload):
            if opcode.name in ("EXT1", "EXT2", "EXT4"):
                raise pickle.UnpicklingError("Pickle extensions are forbidden in Auger channel caches")
        super().__init__(BytesIO(payload))

    def find_class(self, module, name):
        """Resolve known data types directly without importing names from the input."""
        try:
            return _CHANNEL_CACHE_CLASSES[module, name]
        except KeyError:
            raise pickle.UnpicklingError(f"Unsupported Auger channel cache global: {module}.{name}") from None


def _check_channel_cache_sha256(path, digest, expected_sha256=None):
    """Require the reference digest or a caller-supplied trusted digest."""
    expected = RELEASED_CHANNEL_CACHE_SHA256 if expected_sha256 is None else expected_sha256
    if (not isinstance(expected, str) or len(expected) != 64
            or any(char not in "0123456789abcdefABCDEF" for char in expected)):
        raise ValueError("Expected a 64-digit hexadecimal Auger channel cache SHA-256")
    if digest != expected.lower():
        raise ValueError(f"Auger channel cache SHA-256 mismatch for {path}. "
                         "Use the reference v8 cache or supply a trusted digest for the custom cache.")


def load_channel_cache(path, *, expected_sha256=None):
    r"""Verify and load $c+d\to b+X$ entries, including historical module names.

    The saved quantities are $(\sum_\ell|I_\ell|^2)^{1/2}$ for emission
    or the remainder and pole residues for absorption. Foster and Rodd
    (arXiv:2611.18833), Eqs. (S11), (S26) and (S40).

    The default SHA-256 is the reference v8 cache fingerprint. Supply a trusted
    ``expected_sha256`` when intentionally loading a locally generated cache.
    """
    path = Path(path)
    payload = path.read_bytes()
    _check_channel_cache_sha256(path, sha256(payload).hexdigest(), expected_sha256)
    return _ChannelCacheUnpickler(payload).load()

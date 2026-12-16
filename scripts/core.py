"""
All heavy numerical kernels live here; higher-level
submodules (`physics`, `angular`, `b2b`, `b2f`) import from this
module instead of from `capture`.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from numba import njit, prange
from scipy.special import roots_laguerre


# CONSTANTS (physical)
GN_km_Msun = 1.47662         # km/Msun [-2]
c_km_sec   = 299792         
eV_to_Hz   = 1.51925e+15     
Hz_to_yr   = 3.15569e+7
yr_to_sec  = 3.15569e+7   
Msun_to_eV = 1.11543e+66    
Mpc_to_km  = 3.0856e+19    
PI = np.pi

# COLORS
CBLACK  = '\33[30m'
CEND      = '\33[0m'
CBOLD     = '\33[1m'
CBEIGE  = CBOLD+'\33[36m'
CYELLOW = CBOLD+'\33[93m'
CRED    = CBOLD+ '\33[91m'
CVIOLET = CBOLD+'\33[35m'
CGREEN  = CBOLD+'\33[32m'
CWHITEBG    = '\33[47m'
CCYANBG    = '\33[46m'
CREDBG    = '\33[41m'
CGREENBG  = '\33[42m'
CYELLOWBG = '\33[43m'
CBLUEBG   = '\33[44m'
CVIOLETBG = '\33[45m'


# NUMERICAL / INTEGRATION SETTINGS
RKL_ZMAX = 1000.0
GAUSS_LAGUERRE_N = 100
RADIAL_LUT_SIZE = 1024

FILON_NUM_PTS_DEFAULT = 2**12 + 1
FILON_NUM_PTS_FAST = 2**10 + 1
FILON_THETA_EPS = 1e-6

IKR_ZMAX_FACTOR = 40.0
IKR_NUM_PTS = 3000

B2F_POINTS_PER_WAVELENGTH = 15.0
B2F_MIN_ZPTS = 500

B2B_XMAX = 50.0
B2F_XMAX = 20.0

B2B_N_INITIAL = 6
B2B_REL_THRESHOLD = 0.001
B2B_MAX_N_LIMIT = 35
B2B_LOMAX_DEFAULT = 3

B2F_LOMAX_DEFAULT = 10
B2F_REL_THRESHOLD = 0.0001
B2F_MAX_RHO_PTS = 500
B2F_CONSECUTIVE_SMALL_L2 = 3

RHO_MIN_PTS = 100
RHO_MAX_PTS = B2F_MAX_RHO_PTS
RHO_MIN_DEFAULT = 1e-4
RHO_PTS_BASE = 100
RHO_PTS_SLOPE = 20.0


@dataclass(frozen=True)
class SaddleGridConfig:
	"""Configuration for sparse saddle-centered rho integration.

	Attributes:
		n_core_points: Number of points in the local saddle-centered stencil.
		spread_fraction: Relative half-width for the local stencil around rho_star.
		include_endpoints: Whether to force (rho_min, rho_max) in the grid.
		max_rho_pts_for_bounds: Upper cap used only for estimating rho bounds.
		n_global_points: Number of additional global geometric support points.
	"""

	n_core_points: int = 13
	spread_fraction: float = 1.00
	include_endpoints: bool = True
	max_rho_pts_for_bounds: int = 64
	n_global_points: int = 7


def _trapezoid_weights_nonuniform(xs: np.ndarray) -> np.ndarray:
	r"""Return trapezoidal weights for a nonuniform 1D grid.

	For ordered nodes x_i, use w_i=(x_{i+1}-x_{i-1})/2 in the
	interior, w_0=(x_1-x_0)/2 and w_N=(x_N-x_{N-1})/2.
	An empty grid returns no weights and a singleton gets unit weight.

	Args:
	    xs (np.ndarray): One-dimensional coordinate grid.

	Returns:
	    np.ndarray: Trapezoidal integration weights on the supplied grid.
	"""
	if xs.size == 0:
		return np.empty(0, dtype=np.float64)
	if xs.size == 1:
		return np.ones(1, dtype=np.float64)

	w = np.zeros_like(xs)
	w[0] = 0.5 * (xs[1] - xs[0])
	w[-1] = 0.5 * (xs[-1] - xs[-2])
	if xs.size > 2:
		w[1:-1] = 0.5 * (xs[2:] - xs[:-2])
	return w


@njit(fastmath=True, cache=not __package__)
def factorial(n):
	r"""definition of factorial for numba compatibility

	For nonnegative integers n, n! = \prod_{k=1}^n k.

	Args:
	    n (int): Integer order, index, or principal quantum number used by the calculation.

	Returns:
	    float: Factorial value represented as a floating-point number.
	"""
	res = 1.0
	for i in range(2, n + 1):
		res *= i
	return res


@njit(fastmath=True, cache=not __package__)
def genlaguerre(n, alpha, x):
	r"""Generator for Associated Laguerre Polynomials L_n^alpha(x)

	L_0^{(\alpha)}(x)=1 and L_{-1}^{(\alpha)}(x)=0, with
	(k+1)L_{k+1}^{(\alpha)}=(2k+1+\alpha-x)L_k^{(\alpha)}
	-(k+\alpha)L_{k-1}^{(\alpha)}.
	Here \alpha denotes the polynomial parameter. The radial application is
	Eq. (S8) of arXiv:2609.12052v1.

	Args:
	    n (int): Integer order, index, or principal quantum number used by the calculation.
	    alpha (float): Laguerre polynomial parameter.
	    x (float | np.ndarray): Evaluation or integration coordinate.

	Returns:
	    float | np.ndarray: Associated Laguerre polynomial evaluated at ``x``.
	"""
	last, current = 0.0, 1.0
	for k in range(n):
		# Recurrence: (k+1)L_{k+1} = (2k + 1 + alpha - x)L_k - (k + alpha)L_{k-1}
		next_val = ((2 * k + 1 + alpha - x) * current - (k + alpha) * last) / (k + 1)
		last, current = current, next_val
	return current


@njit(fastmath=True, cache=not __package__)
def Enlm_over_mu(st: tuple[int, int, int], alpha: float, chi: float) -> float:
	r"""NR energy level in units of mu

	E_{n\ell m}/\mu = 1-\alpha^2/(2n^2)-\alpha^4/(8n^4)
	+ (2\ell-3n+1)\alpha^4/[n^4(\ell+1/2)]
	+ 2m\chi\alpha^5/[n^3\ell(\ell+1/2)(\ell+1)].
	The last term is zero for \ell=0. See arXiv:1804.03208,
	Eqs. (2.8), (2.10), and the leading term in arXiv:2609.12052v1,
	Eq. (S2).

	Args:
	    st (tuple[int, int, int]): Hydrogenic state tuple ``(n, l, m)``.
	    alpha (float): Gravitational fine-structure constant.
	    chi (float): Dimensionless BH spin.

	Returns:
	    float: Hydrogenic level energy divided by the boson mass.
	"""
	n, l, m = st
	return (
		1
		- alpha**2 / (2.0 * n**2)
		- alpha**4 / (8.0 * n**4)
		+ (2 * l - 3 * n + 1) * alpha**4 / (n**4 * (l + 0.5))
		+ (
			2 * m * chi * alpha**5 / (n**3 * l * (l + 0.5) * (l + 1.0))
			if l > 0 else 0.0
		)
	)


@njit(fastmath=True, cache=not __package__)
def rg_f(M1: float) -> float:
	r"""gravitational radius in km, M1 is in Msun units

	r_g = GM_1/c^2 = (1.47662\,{\rm km})(M_1/M_\odot).
	The radius convention is defined after Eq. (2.6) of arXiv:1804.03208.

	Args:
	    M1 (float): Primary BH mass in solar masses.

	Returns:
	    float: BH gravitational radius in kilometres.
	"""
	return GN_km_Msun * M1


@njit(fastmath=True, cache=not __package__)
def alpha_f(mu: float, M1: float) -> float:
	r"""alpha as a function of mu and Mbh

	\alpha = r_g(\mu/\hbar)/c, with r_g=GM_1/c^2 and \mu given
	as a rest energy. This is Eq. (1) of arXiv:2609.12052v1 in units
	with \hbar=c=1.

	Args:
	    mu (float): Boson mass in electronvolts.
	    M1 (float): Primary BH mass in solar masses.

	Returns:
	    float: Gravitational fine-structure constant ``G M mu``.
	"""
	return rg_f(M1) * mu * eV_to_Hz / c_km_sec


@njit(fastmath=True, cache=not __package__)
def Mbh_f(alpha: float, mu: float) -> float:
	r"""BH mass as a function of alpha and scalar mass in Msun

	M_1/M_\odot = \alpha c/[(1.47662\,{\rm km})(\mu/\hbar)],
	by inverting Eq. (1) of arXiv:2609.12052v1.

	Args:
	    alpha (float): Gravitational fine-structure constant.
	    mu (float): Boson mass in electronvolts.

	Returns:
	    float: BH mass in solar masses corresponding to ``alpha`` and ``mu``.
	"""
	mu_Hz = mu * eV_to_Hz
	return alpha / mu_Hz / GN_km_Msun * c_km_sec


@njit(fastmath=True, cache=not __package__)
def mu_f(alpha: float, M1: float) -> float:
	r"""ultralight scalar mass as function of alpha and BH mass in eV

	\mu = \alpha\hbar c/r_g, the rest energy in eV obtained by
	inverting Eq. (1) of arXiv:2609.12052v1.

	Args:
	    alpha (float): Gravitational fine-structure constant.
	    M1 (float): Primary BH mass in solar masses.

	Returns:
	    float: Boson mass in electronvolts corresponding to ``alpha`` and BH mass.
	"""
	return alpha / rg_f(M1) * c_km_sec / eV_to_Hz


@njit(fastmath=True, cache=not __package__)
def chi_saturated(alpha: float, m: int) -> float:
	r"""saturated spin for a given alpha and m

	Set x=\alpha/m. Then \chi_{\rm sat} = 4x/(1+4x^2), from
	m\Omega_H \simeq \mu and \Omega_H =
	\chi c/[2r_g(1+\sqrt{1-\chi^2})]. This uses E_s/\mu\simeq1
	in the threshold of arXiv:2609.12052v1, Eq. (S3).
	The Kerr inversion applies on the physical branch |x|\le 1/2.

	Args:
	    alpha (float): Gravitational fine-structure constant.
	    m (int): Azimuthal quantum number or integer mode index.

	Returns:
	    float: BH spin at the superradiant saturation threshold.
	"""
	if m == 0:
		raise ValueError("chi_saturated: m must be non-zero")
	return alpha / m / (alpha**2 / m**2 + 0.25)


@njit(fastmath=True, cache=not __package__)
def Rnl(y: float, n: int, l: int):
	r"""Bound hydrogenic radial wave function in units of rBohr.

	With y=r/r_B, return r_B^{3/2} R_{n\ell}(r) =
	[(2/n)^3(n-\ell-1)!/(2n(n+\ell)!)]^{1/2}
	e^{-y/n}(2y/n)^\ell L_{n-\ell-1}^{(2\ell+1)}(2y/n).
	This is Eq. (S8) of arXiv:2609.12052v1.

	Args:
	    y (float): Radial or transformed integration coordinate.
	    n (int): Integer order, index, or principal quantum number used by the calculation.
	    l (int): Orbital angular-momentum quantum number or integer multipole order.

	Returns:
	    float | np.ndarray: Hydrogenic radial wavefunction at the requested radius.
	"""
	norm = np.sqrt((2.0 / n) ** 3 * factorial(n - l - 1) / (2.0 * n) / factorial(n + l))
	rho = 2.0 * y / n
	R = norm * np.exp(-y / n) * (rho**l)
	R *= genlaguerre(n - l - 1, 2 * l + 1, rho)
	return R


@njit(fastmath=True, cache=not __package__)
def Enlm(st: tuple[int, int, int], alpha: float, chi: float, mu: float) -> float:
	r"""Hydrogenic bound-state angular frequency.

	The returned angular frequency is \omega_{n\ell m}
	=(\mu/\hbar)(E_{n\ell m}/\mu), where the ratio follows
	arXiv:1804.03208, Eqs. (2.8) and (2.10).

	Args:
	    st (tuple[int, int, int]): Hydrogenic state tuple ``(n, l, m)``.
	    alpha (float): Gravitational fine-structure constant.
	    chi (float): Dimensionless BH spin.
	    mu (float): Boson mass in electronvolts.

	Returns:
	    float: Hydrogenic frequency in inverse seconds.
	"""
	n, l, m = st
	mu_Hz = mu * eV_to_Hz
	return mu_Hz * Enlm_over_mu(st, alpha, chi)


@njit(fastmath=True, cache=not __package__)
def Cnlm(st: tuple[int, int, int], alpha: float, chi: float) -> float:
	r"""Coefficients to compute the NR decay/SR rate

	Let \varrho_+=1+\sqrt{1-\chi^2} with \chi capped above at 1.
	C_{n\ell m} = 2^{4\ell+2}(n+\ell)!/[n^{2\ell+4}(n-\ell-1)!]
	[\ell!/((2\ell)!(2\ell+1)!)]^2
	\prod_{j=1}^{\ell}[j^2(1-\chi^2)
	+(m\chi-2\alpha\varrho_+ E_{n\ell m}/\mu)^2].
	This is twice the dimensionless coefficient multiplying the horizon
	factor in arXiv:2609.12052v1, Eq. (S3).

	Args:
	    st (tuple[int, int, int]): Hydrogenic state tuple ``(n, l, m)``.
	    alpha (float): Gravitational fine-structure constant.
	    chi (float): Dimensionless BH spin.

	Returns:
	    float: Small-alpha superradiant growth coefficient.
	"""
	n, l, m = st

	chi = min(1.0, chi)
	rptilde = 1.0 + np.sqrt(1.0 - chi**2)

	# Integer powers overflow int64 in the n44/n88 towers (e.g. 20**20).
	C = (2.0 ** (4 * l + 2) * factorial(n + l)) / (float(n) ** (2 * l + 4) * factorial(n - l - 1))

	term2 = factorial(l) / (factorial(2 * l) * factorial(2 * l + 1))
	C *= term2**2

	prod_term = 1.0
	enlm_val = Enlm(st, alpha, chi, 1.0) / eV_to_Hz

	for j in range(1, l + 1):
		prod_term *= j**2 * (1.0 - chi**2) + (m * chi - 2.0 * alpha * rptilde * enlm_val) ** 2

	C *= prod_term
	return C


@njit(fastmath=True, cache=not __package__)
def Gnlm(st: tuple[int, int, int], alpha: float, chi: float, mu: float) -> float:
	r"""Small-coupling superradiant growth or decay rate.

	Let \varrho_+=1+\sqrt{1-\chi^2}, \Omega_H=(\mu/\hbar)
	\chi/(2\alpha\varrho_+), and \omega=E_{n\ell m}/\hbar.
	The occupation-number rate is \Gamma_{\rm occ}
	=2\varrho_+ C_{n\ell m}(m\Omega_H-\omega)\alpha^{4\ell+5}.
	The implemented coefficient C_{n\ell m} includes the factor of two
	converting the amplitude rate in arXiv:2609.12052v1, Eq. (S3),
	to the occupation rate in Eqs. (S4a) and (S4b).

	Args:
	    st (tuple[int, int, int]): Hydrogenic state tuple ``(n, l, m)``.
	    alpha (float): Gravitational fine-structure constant.
	    chi (float): Dimensionless BH spin.
	    mu (float): Boson mass in electronvolts.

	Returns:
	    float: Occupation-number rate in inverse seconds.
	"""
	n, l, m = st

	muHz = mu * eV_to_Hz
	chi = min(1.0, chi)

	op = muHz * chi / (2.0 * alpha * (1.0 + np.sqrt(1.0 - chi**2)))

	# Keep the bound-state frequency in the horizon flux. Replacing it by
	# mu moves the SR threshold, inconsistent with the frequencies used for
	# resonant detunings and the saturation occupation.
	omega = muHz * Enlm_over_mu(st, alpha, chi)
	return 2.0 * (1.0 + np.sqrt(1.0 - chi**2)) * Cnlm(st, alpha, chi) * (m * op - omega) * alpha ** (4 * l + 5)


@njit(fastmath=True, cache=not __package__)
def G_annihil_211(alpha: float, mu: float, qc: float) -> float:
	r"""Annihilation rate in GW for 211 from Baryakhtar (Hz).

	\Gamma_{\rm ann,211}=10^{-2}q_c\alpha^{13}\mu/\hbar.
	This is the 211 coefficient \gamma_{211}^{\rm GW}/\mu
	from arXiv:2011.11646, Table IV, times the instantaneous normalized
	occupation q_c/\alpha, in inverse seconds. The factor of two for boson
	loss per annihilation event appears in arXiv:2609.12052v1, Eq. (S4a).

	Args:
	    alpha (float): Gravitational fine-structure constant.
	    mu (float): Boson mass in electronvolts.
	    qc (float): Cloud-to-primary mass ratio.

	Returns:
	    float: Annihilation rate of the 211 cloud in hertz.
	"""
	mu_Hz = mu * eV_to_Hz
	return qc * 1e-2 * alpha**13 * mu_Hz


@njit(fastmath=True, cache=not __package__)
def G_annihil_322(alpha: float, mu: float, qc: float) -> float:
	r"""Annihilation rate in GW for 322 from Baryakhtar (Hz).

	\Gamma_{\rm ann,322}=3\times10^{-8}q_c\alpha^{17}\mu/\hbar.
	This is the 322 coefficient \gamma_{322}^{\rm GW}/\mu
	from arXiv:2011.11646, Table IV, times the instantaneous normalized
	occupation q_c/\alpha, in inverse seconds.

	Args:
	    alpha (float): Gravitational fine-structure constant.
	    mu (float): Boson mass in electronvolts.
	    qc (float): Cloud-to-primary mass ratio.

	Returns:
	    float: Annihilation rate of the 322 cloud in hertz.
	"""
	mu_Hz = mu * eV_to_Hz
	return qc * 3e-8 * alpha**17 * mu_Hz


@njit(fastmath=True, cache=not __package__)
def lpmn(l: int, m: int, x: float):
	r"""Associated Legendre Polynomial P_l^m(x) using stable recurrence.

	P_\ell^m(x)=(-1)^m(1-x^2)^{m/2}(d/dx)^m P_\ell(x)
	for 0\le m\le\ell. This is the standard Condon–Shortley definition
	(NIST DLMF Eq. 14.7.8 for |x|\le1).

	Args:
	    l (int): Orbital angular-momentum quantum number or integer multipole order.
	    m (int): Azimuthal quantum number or integer mode index.
	    x (float): Evaluation or integration coordinate.

	Returns:
	    float: Associated Legendre polynomial value.
	"""
	pmm = 1.0
	if m > 0:
		somx2 = np.sqrt((1.0 - x) * (1.0 + x))
		fact = 1.0
		for _ in range(1, m + 1):
			pmm *= -fact * somx2
			fact += 2.0

	if l == m:
		return pmm

	pmmp1 = x * (2.0 * m + 1.0) * pmm
	if l == m + 1:
		return pmmp1

	pll = 0.0
	for ll in range(m + 2, l + 1):
		pll = (x * (2.0 * ll - 1.0) * pmmp1 - (ll + m - 1.0) * pmm) / (ll - m)
		pmm = pmmp1
		pmmp1 = pll
	return pll


@njit(fastmath=True, cache=not __package__)
def Ylm(theta: float, phi: float, l: int, m: int):
	r"""Numba-compatible Spherical Harmonic Y_l^m.

	With the Condon–Shortley P_\ell^{|m|} from lpmn, the returned
	harmonic is Y_{\ell m}^{\rm code} =
	[(2\ell+1)(\ell-|m|)!/(4\pi(\ell+|m|)!)]^{1/2}
	P_\ell^{|m|}(\cos\theta)e^{im\phi} times (-1)^m for m\ge0
	or 1 for m<0. Equivalently Y_{\ell m}^{\rm code}=(-1)^mY_{\ell m}
	relative to the standard harmonics in arXiv:2609.12052v1, Eqs. (S6)
	and (S7), with Y_{\ell m} defined by NIST DLMF Eq. 14.30.1.

	Args:
	    theta (float): Polar angle in radians.
	    phi (float): Azimuthal angle in radians.
	    l (int): Orbital angular-momentum quantum number or integer multipole order.
	    m (int): Azimuthal quantum number or integer mode index.

	Returns:
	    complex: Complex spherical harmonic value.
	"""
	m_abs = abs(m)

	num = (2.0 * l + 1.0) * factorial(l - m_abs)
	den = 4.0 * np.pi * factorial(l + m_abs)
	norm = np.sqrt(num / den)

	p_lm = lpmn(l, m_abs, np.cos(theta))
	phase = np.exp(1j * m * phi)

	res = norm * p_lm * phase * (-1.0) ** m
	if m < 0:
		return (-1.0) ** m_abs * res
	return res


@njit(fastmath=True, cache=not __package__)
def Wlm(l: int, m: int):
	r"""Return the equatorial tidal multipole coefficient.

	W_{\ell m}=4\pi Y_{\ell m}^*(\pi/2,0)/(2\ell+1),
	using the conventional spherical harmonic. It is zero for \ell+m odd
	and otherwise equals (-1)^{(\ell+m)/2}
	[4\pi(\ell-m)!(\ell+m)!/(2\ell+1)]^{1/2}/
	[2^\ell((\ell-m)/2)!((\ell+m)/2)!].
	This is the equatorial harmonic factor in arXiv:2609.12052v1, Eq. (S21).

	Args:
	    l (int): Orbital angular-momentum quantum number or integer multipole order.
	    m (int): Azimuthal quantum number or integer mode index.

	Returns:
	    float: Spherical-harmonic multipole coefficient.
	"""
	if (l + m) % 2 != 0:
		return 0.0

	num = factorial(l - m) * factorial(l + m)
	den = (2.0 ** l) * factorial((l - m) // 2) * factorial((l + m) // 2)

	pre = np.sqrt((4.0 * np.pi / (2.0 * l + 1.0)) * num)
	pre /= den

	sign = (-1.0) ** ((l + m) // 2)
	return sign * pre


@njit(fastmath=True, cache=not __package__)
def wigner_3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
	r"""Numerical Wigner 3j using Racah formula.

	Let \Delta=(j_1+j_2-j_3)!(j_1-j_2+j_3)!(-j_1+j_2+j_3)!/
	(j_1+j_2+j_3+1)!. The symbol is
	[\Delta\prod_i(j_i+m_i)!(j_i-m_i)!]^{1/2}
	\sum_k(-1)^{k+j_1-j_2-m_3}/[k!(j_1+j_2-j_3-k)!
	(j_1-m_1-k)!(j_2+m_2-k)!(j_3-j_2+m_1+k)!(j_3-j_1-m_2+k)!].
	The sum includes only nonnegative factorial arguments. The symbol
	vanishes outside the triangle and magnetic selection rules
	(NIST DLMF Eq. 34.2.4).
	It enters the Gaunt integral in arXiv:2305.15460v4, Eq. (2.19).

	Args:
	    j1 (int): First angular-momentum quantum number in the Wigner symbol.
	    j2 (int): Second angular-momentum quantum number in the Wigner symbol.
	    j3 (int): Third angular-momentum quantum number in the Wigner symbol.
	    m1 (int): First magnetic quantum number in the Wigner symbol.
	    m2 (int): Second magnetic quantum number in the Wigner symbol.
	    m3 (int): Third magnetic quantum number in the Wigner symbol.

	Returns:
	    float: Wigner 3-j symbol for the supplied angular momenta.
	"""
	if j1 < 0 or j2 < 0 or j3 < 0:
		return 0.0
	if abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
		return 0.0
	if (m1 + m2 + m3 != 0) or not (abs(j1 - j2) <= j3 <= j1 + j2):
		return 0.0

	if m1 == 0 and m2 == 0 and m3 == 0:
		J = j1 + j2 + j3
		if J % 2 != 0:
			return 0.0

	fact_val = (
		factorial(j1 + j2 - j3)
		* factorial(j1 - j2 + j3)
		* factorial(-j1 + j2 + j3)
		/ factorial(j1 + j2 + j3 + 1)
	)

	fact_val *= (
		factorial(j1 + m1)
		* factorial(j1 - m1)
		* factorial(j2 + m2)
		* factorial(j2 - m2)
		* factorial(j3 + m3)
		* factorial(j3 - m3)
	)

	prefactor = np.sqrt(fact_val)

	k_min = max(0, j2 - j3 - m1, j1 - j3 + m2)
	k_max = min(j1 + j2 - j3, j1 - m1, j2 + m2)

	sum_res = 0.0
	for k in range(int(k_min), int(k_max) + 1):
		den = (
			factorial(k)
			* factorial(j1 + j2 - j3 - k)
			* factorial(j1 - m1 - k)
			* factorial(j2 + m2 - k)
			* factorial(j3 - j2 + m1 + k)
			* factorial(j3 - j1 - m2 + k)
		)
		term = (-1.0) ** (k + j1 - j2 - m3) / den
		sum_res += term

	return prefactor * sum_res


@njit(fastmath=True, cache=not __package__)
def IOmega(li: int, mi: int, lj: int, mj: int, lo: int, mo: int):
	r"""Angular overlap integral.

	The implemented overlap is
	I^{\Omega}_{\rm code} =
	[(2\ell_i+1)(2\ell_j+1)(2\ell_o+1)/(4\pi)]^{1/2}
	(\ell_i~\ell_j~\ell_o;0~0~0)
	(\ell_i~\ell_j~\ell_o;-m_i~m_j~m_o), in 3j notation.
	It uses m_o=m_i-m_j in the kernels and differs from the standard
	Gaunt overlap of arXiv:2609.12052v1, Eq. (S15), by the reversed tidal
	magnetic index and an overall (-1)^{m_j} prior to the rotation.

	Args:
	    li (int): Initial-state angular-momentum quantum number.
	    mi (int): Initial-state magnetic quantum number.
	    lj (int): Final-state angular-momentum quantum number.
	    mj (int): Final-state magnetic quantum number.
	    lo (int): Tidal multipole order.
	    mo (int): Tidal multipole magnetic index.

	Returns:
	    float: Angular overlap integral for the specified multipole.
	"""
	w3j_1 = wigner_3j(li, lj, lo, 0, 0, 0)
	w3j_2 = wigner_3j(li, lj, lo, -mi, mj, mo)

	if w3j_1 == 0.0 or w3j_2 == 0.0:
		return 0.0

	res = w3j_1 * w3j_2
	res *= np.sqrt((1.0 / (4.0 * np.pi)) * (2 * li + 1) * (2 * lj + 1) * (2 * lo + 1))
	return res


x_q, w_q = roots_laguerre(GAUSS_LAGUERRE_N)


@njit(fastmath=True, cache=not __package__)
def Ir(ni: int, li: int, nj: int, lj: int, lo: int, x_quad, w_quad):
	r"""Radial integral for r << R_* using Gauss-Laguerre quadrature.

	I_r=\int_0^\infty dz\,z^{2+\ell_o}R_i(z)R_j(z),
	where z=r/r_B and both radial functions are dimensionless.
	For \ell_o\ge2 the large-separation overlap J^r_{\ell_o}(y)
	is I_r/y^{\ell_o+1}, from arXiv:2609.12052v1, Eqs. (S11), (S16).
	Quadrature uses u=(1/n_i+1/n_j)z.

	Args:
	    ni (int): Initial-state principal quantum number.
	    li (int): Initial-state angular-momentum quantum number.
	    nj (int): Final-state principal quantum number.
	    lj (int): Final-state angular-momentum quantum number.
	    lo (int): Tidal multipole order.
	    x_quad (Any): Quadrature nodes for the radial integral.
	    w_quad (Any): Quadrature weights for the radial integral.

	Returns:
	    float: Bound-bound radial overlap integral.
	"""
	lam = 1.0 / ni + 1.0 / nj
	res = 0.0

	for i in range(len(x_quad)):
		u = x_quad[i]
		z = u / lam

		r_part = Rnl(z, ni, li) * Rnl(z, nj, lj) * z ** (2 + lo)
		res += w_quad[i] * r_part * np.exp(u) / lam

	return res


@njit(fastmath=True, cache=not __package__)
def Irr(y: float, ni: int, li: int, nj: int, lj: int, lo: int, x_quad, w_quad):
	r"""Radial integral with potential-like term for two bound states.

	J^r_\ell(y;i,j)=\int_0^\infty dz\,z^2R_i(z)R_j(z)
	[\min(z,y)^\ell/\max(z,y)^{\ell+1}
	-\mathbf{1}_{\ell\le1}z^\ell/y^{\ell+1}],
	with z=r/r_B and y=r_*/r_B. This uses dimensionless radial
	functions and arXiv:2609.12052v1, Eqs. (S11), (S16).

	Args:
	    y (float): Radial or transformed integration coordinate.
	    ni (int): Initial-state principal quantum number.
	    li (int): Initial-state angular-momentum quantum number.
	    nj (int): Final-state principal quantum number.
	    lj (int): Final-state angular-momentum quantum number.
	    lo (int): Tidal multipole order.
	    x_quad (Any): Quadrature nodes for the radial integral.
	    w_quad (Any): Quadrature weights for the radial integral.

	Returns:
	    float: Scaled bound-bound radial overlap integral.
	"""
	lam = 1.0 / ni + 1.0 / nj
	res = 0.0

	y_lo = y ** lo

	for i in range(len(x_quad)):
		u = x_quad[i]
		z = u / lam

		if z >= y:
			term = y_lo / z ** (lo + 1)
		else:
			term = z ** lo / y ** (lo + 1)

		if lo <= 1:
			term -= z ** lo / y ** (lo + 1)

		r_part = z**2 * Rnl(z, ni, li) * Rnl(z, nj, lj) * term
		res += w_quad[i] * r_part * np.exp(u) / lam

	return res


@njit(fastmath=True, cache=not __package__)
def linear_interp(x: float, x_grid, y_grid):
	r"""Standard fast linear interpolation on a monotonic grid.

	Within the grid use f(x)=f_i+(x-x_i)(f_{i+1}-f_i)/(x_{i+1}-x_i)
	for x_i\le x\le x_{i+1}. Values beyond the grid are held at its ends.

	Args:
	    x (float): Evaluation or integration coordinate.
	    x_grid (Any): Tabulated independent-coordinate values.
	    y_grid (Any): Tabulated dependent-coordinate values.

	Returns:
	    float | complex: Linearly interpolated value.
	"""
	if x <= x_grid[0]:
		return y_grid[0]
	if x >= x_grid[-1]:
		return y_grid[-1]

	idx = np.searchsorted(x_grid, x) - 1
	x0, x1 = x_grid[idx], x_grid[idx + 1]
	y0, y1 = y_grid[idx], y_grid[idx + 1]
	return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


@njit(fastmath=True, cache=not __package__)
def radial_L_old(y: float, lo: int, ni: int, li: int, nj: int, lj: int,
				 x_quad_r, w_quad_r, x_max: float = B2B_XMAX):
	r"""Legacy radial LUT for bound-bound transitions (scaled Irr).

	Store U_i=y_i^{\ell_o+1}J^r_{\ell_o}(y_i) using Irr on a
	logarithmic grid y_i from y_p to y_p(1+x_{\rm max}^2).
	See arXiv:2609.12052v1, Eqs. (S16), (S17a).

	Args:
	    y (float): Radial or transformed integration coordinate.
	    lo (int): Tidal multipole order.
	    ni (int): Initial-state principal quantum number.
	    li (int): Initial-state angular-momentum quantum number.
	    nj (int): Final-state principal quantum number.
	    lj (int): Final-state angular-momentum quantum number.
	    x_quad_r (Any): Quadrature nodes for the radial integral.
	    w_quad_r (Any): Quadrature weights for the radial integral.
	    x_max (float): Upper integration limit of the transformed orbit coordinate.

	Returns:
	    tuple[Any, ...]: Directly integrated bound-bound radial overlap.
	"""
	lut_size = RADIAL_LUT_SIZE
	r_min = y
	r_max = y * (1.0 + x_max**2)

	lut_r = np.exp(np.linspace(np.log(r_min), np.log(r_max), lut_size))
	lut_val = np.zeros(lut_size)

	for i in range(lut_size):
		r_val = lut_r[i]
		raw_irr = Irr(r_val, ni, li, nj, lj, lo, x_quad_r, w_quad_r)
		lut_val[i] = raw_irr * r_val ** (lo + 1)

	return lut_r, lut_val


@njit(fastmath=True, cache=not __package__)
def radial_LUT_b2b(y: float, lo: int, ni: int, li: int, nj: int, lj: int,
				   x_quad, w_quad, x_max: float = B2B_XMAX):
	r"""Optimized radial LUT for bound-bound transitions.

	Store U_i=y_i^{\ell_o+1}J^r_{\ell_o}(y_i) with both states
	bound. The y_i are logarithmically spaced from y_p to
	y_p(1+x_{\rm max}^2). See arXiv:2609.12052v1, Eqs. (S16), (S17a).

	Args:
	    y (float): Radial or transformed integration coordinate.
	    lo (int): Tidal multipole order.
	    ni (int): Initial-state principal quantum number.
	    li (int): Initial-state angular-momentum quantum number.
	    nj (int): Final-state principal quantum number.
	    lj (int): Final-state angular-momentum quantum number.
	    x_quad (Any): Quadrature nodes for the radial integral.
	    w_quad (Any): Quadrature weights for the radial integral.
	    x_max (float): Upper integration limit of the transformed orbit coordinate.

	Returns:
	    tuple[Any, ...]: Radial grid and bound-bound overlap lookup values.
	"""
	lut_size = RADIAL_LUT_SIZE
	r_min = y
	r_max = y * (1.0 + x_max**2)

	lut_r = np.exp(np.linspace(np.log(r_min), np.log(r_max), lut_size))
	lut_val = np.zeros(lut_size, dtype=np.float64)

	num_pts = len(x_quad)
	lam = 1.0 / ni + 1.0 / nj

	base_integrand = np.zeros(num_pts, dtype=np.float64)
	z_grid = np.zeros(num_pts, dtype=np.float64)

	for j in range(num_pts):
		u = x_quad[j]
		z = u / lam
		z_grid[j] = z

		r_part = z**2 * Rnl(z, ni, li) * Rnl(z, nj, lj)
		base_integrand[j] = w_quad[j] * r_part * np.exp(u) / lam

	for i in range(lut_size):
		r_val = lut_r[i]
		y_lo = r_val ** lo

		res = 0.0
		for j in range(num_pts):
			z = z_grid[j]

			if z >= r_val:
				term = y_lo / z ** (lo + 1)
			else:
				term = z**lo / r_val ** (lo + 1)

			if lo <= 1:
				term -= z**lo / r_val ** (lo + 1)

			res += base_integrand[j] * term

		lut_val[i] = res * r_val ** (lo + 1)

	return lut_r, lut_val


@njit(fastmath=True)
def FF(y: float, zz: float, lo: int, mp: int, lut_r, lut_val, num_pts: int = 2**12 + 1):
	r"""Real part of the Filon-integrated orbital response.

	\mathcal F = \operatorname{Re}\int_0^{x_{\rm max}} dx\,
	(1+x^2)J^r_{\ell_o}(y_p(1+x^2))
	e^{i[z(x+x^3/3)-2m'\arctan x]}.
	The grid end sets x_{\rm max}=\sqrt{y_{\rm max}/y_p-1} and the
	stored overlap is divided by [y_p(1+x^2)]^{\ell_o+1}.
	When J^r is real this is the finite-range quadrature of the cosine
	integral in arXiv:2609.12052v1, Eq. (S22).

	Args:
	    y (float): Radial or transformed integration coordinate.
	    zz (float): Dimensionless transition phase entering the orbital integral.
	    lo (int): Tidal multipole order.
	    mp (int): Final-state magnetic quantum number or rotated multipole index.
	    lut_r (Any): Tabulated radial-coordinate values.
	    lut_val (Any): Tabulated radial-kernel values.
	    num_pts (int): Number of points used by the numerical quadrature.

	Returns:
	    float: Filon-integrated orbital response.
	"""
	x_max = np.sqrt(lut_r[-1]/y - 1.0)
	h = x_max / (num_pts - 1)
	k = zz 
	theta = k * h
	s, c = np.sin(theta), np.cos(theta)
	t3 = theta**3
	
	if np.abs(theta) < 1e-6:
		alpha, beta, gamma = 0.0, 2.0/3.0, 4.0/3.0
	else:
		alpha = (1.0/t3) * (theta**2 + theta*s*c - 2.0*s**2)
		beta  = (2.0/t3) * (theta*(1.0 + c**2) - 2.0*s*c)
		gamma = (4.0/t3) * (s - theta*c)

	f_real = np.zeros(num_pts)
	f_imag = np.zeros(num_pts)
	
	# O(1) Interpolation Setup
	r_min = lut_r[0]
	r_max = lut_r[-1]
	lut_size = len(lut_r)
	log_r_min = np.log(r_min)
	du = (np.log(r_max) - log_r_min) / (lut_size - 1)
	
	for i in range(num_pts):
		xi = i * h
		rp = y * (1.0 + xi**2)
		
		# 1. Analytical O(1) Interpolation
		if rp <= r_min:
			scaled_irr = lut_val[0]
		elif rp >= r_max:
			scaled_irr = lut_val[-1]
		else:
			idx = int((np.log(rp) - log_r_min) / du)
			if idx >= lut_size - 1:
				idx = lut_size - 2
				
			x0, x1 = lut_r[idx], lut_r[idx+1]
			y0, y1 = lut_val[idx], lut_val[idx+1]
			scaled_irr = y0 + (y1 - y0) * (rp - x0) / (x1 - x0)
		
		# 2. Un-scale to get the physical value
		irr_val = scaled_irr / (rp**(lo+1))
		
		# Envelope Phase
		env_ph = zz * (xi**3 / 3.0) - 2.0 * mp * np.arctan(xi)
		amp = (1.0 + xi**2) * irr_val

		a_re = np.real(amp)
		a_im = np.imag(amp)
		c_env = np.cos(env_ph)
		s_env = np.sin(env_ph)
		f_real[i] = a_re * c_env - a_im * s_env
		f_imag[i] = a_re * s_env + a_im * c_env

	C_even_re = 0.0; C_odd_re = 0.0
	S_even_im = 0.0; S_odd_im = 0.0
	
	for i in range(0, num_pts, 2):
		kx = k * i * h
		C_even_re += f_real[i] * np.cos(kx)
		S_even_im += f_imag[i] * np.sin(kx)

	C_even_re -= 0.5 * (f_real[0] + f_real[-1] * np.cos(k*x_max))
	S_even_im -= 0.5 * (f_imag[0]*0.0 + f_imag[-1] * np.sin(k*x_max))

	for i in range(1, num_pts, 2):
		kx = k * i * h
		C_odd_re += f_real[i] * np.cos(kx)
		S_odd_im += f_imag[i] * np.sin(kx)
		
	term_A = h * (alpha * (f_real[-1]*np.sin(k*x_max)) + beta * C_even_re + gamma * C_odd_re)
	term_B = h * (alpha * (f_imag[0] - f_imag[-1]*np.cos(k*x_max)) + beta * S_even_im + gamma * S_odd_im)
	
	return term_A - term_B


@njit(fastmath=True, cache=not __package__)
def DeltaE_times_tau(yp: float, alpha: float, q: float,
					 st1: tuple[int, int, int],
					 st2: tuple[int, int, int]):
	r"""Delta E * tau factor (dimensionless zz parameter).

	z=(E_s-E_f)\tau = [(E_s-E_f)/\mu]
	\sqrt{2y_p^3/(1+q)}/\alpha^2, from the parabolic time scale
	\tau=\sqrt{2r_p^3/(GM_{\rm tot})} with c=\hbar=1.
	The signs of z and m' are both reversed relative to the cosine
	phase in arXiv:2609.12052v1, Eq. (S22).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    st2 (tuple[int, int, int]): Final hydrogenic cloud state ``(n, l, m)``.

	Returns:
	    float: Dimensionless transition phase ``Delta E * tau``.
	"""
	chi = chi_saturated(alpha, st1[-1])
	delta_E_over_mu = Enlm_over_mu(st1, alpha, chi) - Enlm_over_mu(st2, alpha, chi)
	zz = np.sqrt(yp**3 / (1.0 + q)) * delta_E_over_mu * np.sqrt(2.0) / alpha**2
	return zz


@njit(fastmath=True, cache=not __package__)
def wigner_d_small(l: int, m: int, mp: int, beta: float) -> float:
	r"""Small-d Wigner matrix element d^l_{m,mp}(beta).

	With c=\cos(\beta/2), s=\sin(\beta/2),
	d^\ell_{m m'}(\beta)=\sqrt{(\ell+m)!(\ell-m)!(\ell+m')!(\ell-m')!}
	\sum_k(-1)^{k+m'-m}c^{2\ell+m-m'-2k}s^{m'-m+2k}/
	[(\ell+m-k)!k!(\ell-m'-k)!(m'-m+k)!],
	summing over k for which the factorial arguments are nonnegative.
	This rotation enters arXiv:2609.12052v1, Eqs. (S18), (S21).

	Args:
	    l (int): Orbital angular-momentum quantum number or integer multipole order.
	    m (int): Azimuthal quantum number or integer mode index.
	    mp (int): Final-state magnetic quantum number or rotated multipole index.
	    beta (float): Middle Euler rotation angle in radians.

	Returns:
	    float: Real small Wigner-d matrix element.
	"""
	pre = np.sqrt(
		factorial(l + m) * factorial(l - m) * factorial(l + mp) * factorial(l - mp)
	)
	sum_val = 0.0

	k_min = max(0, m - mp)
	k_max = min(l + m, l - mp)

	cos_b = np.cos(beta / 2.0)
	sin_b = np.sin(beta / 2.0)

	for k in range(int(k_min), int(k_max) + 1):
		den = (
			factorial(l + m - k)
			* factorial(k)
			* factorial(l - mp - k)
			* factorial(mp - m + k)
		)
		term = (-1.0) ** (k + mp - m) / den
		term *= cos_b ** (2 * l + m - mp - 2 * k) * sin_b ** (mp - m + 2 * k)
		sum_val += term

	return pre * sum_val


@njit(fastmath=True, cache=not __package__)
def wigner_D_element(l: int, m: int, mp: int,
					 alpha_angle: float, beta_angle: float, gamma_angle: float):
	r"""Full Wigner D-matrix element D^l_{m,mp}(alpha,beta,gamma).

	D^\ell_{m m'}(a,b,c)=e^{-i(ma+m'c)}d^\ell_{m m'}(b).
	The tidal rotation is evaluated at
	(a,b,c)=(\Omega-\pi/2,\iota,\omega+\pi/2) in
	arXiv:2609.12052v1, Eqs. (S18), (S21).

	Args:
	    l (int): Orbital angular-momentum quantum number or integer multipole order.
	    m (int): Azimuthal quantum number or integer mode index.
	    mp (int): Final-state magnetic quantum number or rotated multipole index.
	    alpha_angle (float): First Euler rotation angle in radians.
	    beta_angle (float): Second Euler rotation angle in radians.
	    gamma_angle (float): Third Euler rotation angle in radians.

	Returns:
	    complex: Complex Wigner-D matrix element.
	"""
	d_val = wigner_d_small(l, m, mp, beta_angle)
	phase = np.exp(-1j * (m * alpha_angle + mp * gamma_angle))
	return d_val * phase


@njit(fastmath=True, cache=not __package__)
def dE_b2b(yp: float, alpha: float, q: float, qc: float,
		   st1: tuple[int, int, int], st2: tuple[int, int, int],
		   incl: float = 0.0,
		   ascending: float = 0.0,
		   pericenter: float = 0.0,
		   lomax: int = B2B_LOMAX_DEFAULT,
		   x_q=x_q, w_q=w_q):
	r"""Energy transfer (bound-to-bound).

	\delta E_{sf}/M_1=q_c(E_s-E_f)P_{sf}/\mu.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    st2 (tuple[int, int, int]): Final hydrogenic cloud state ``(n, l, m)``.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    x_q (np.ndarray): Gauss-Laguerre quadrature nodes.
	    w_q (np.ndarray): Gauss-Laguerre quadrature weights.

	Returns:
	    float: Bound-bound cloud energy transfer.
	"""
	n1, l1, m1 = st1
	n2, l2, m2 = st2

	chi = chi_saturated(alpha, m1)
	delta_E_over_mu = Enlm_over_mu(st1, alpha, chi) - Enlm_over_mu(st2, alpha, chi)
	prefactor = 8.0 * qc * (q**2 / (1.0 + q)) * yp**3 * delta_E_over_mu

	zz = np.sqrt(yp**3 / (1.0 + q)) * delta_E_over_mu * np.sqrt(2.0) / alpha**2

	sum_out = 0.0 + 0.0j

	for lo in range(0, lomax + 1):
		if (lo + l1 + l2) % 2 != 0:
			continue
		if not (abs(l1 - l2) <= lo <= (l1 + l2)):
			continue

		ang_overlap = IOmega(l1, m1, l2, m2, lo, m1 - m2)
		if ang_overlap == 0.0:
			continue

		lut_r, lut_v = radial_LUT_b2b(yp, lo, n1, l1, n2, l2, x_q, w_q, x_max=B2B_XMAX)

		sum_in = 0.0 + 0.0j
		for mp in range(-lo, lo + 1):
			w_val = Wlm(lo, mp)
			if w_val == 0.0:
				continue

			D_elt = wigner_D_element(
				lo,
				m1 - m2,
				mp,
				ascending - PI / 2.0,
				incl,
				pericenter + PI / 2.0,
			)

			flm_val = FF(yp, zz, lo, mp, lut_r, lut_v, num_pts=FILON_NUM_PTS_FAST)
			sum_in += w_val * D_elt * flm_val

		sum_out += ang_overlap * sum_in

	return prefactor * np.abs(sum_out) ** 2


def generate_states_for_n(st1: tuple[int, int, int], n2: int,
						  lomax: int = B2B_LOMAX_DEFAULT):
	r"""Generate all valid (n2,l2,m2) states for a given n2 shell.

	Include (n_f,\ell_f,m_f) with
	0\le\ell_f<n_f and |m_f|\le\ell_f if there exists
	0\le\ell_o\le\ell_{o,\max} satisfying
	|\ell_s-\ell_f|\le\ell_o\le\ell_s+\ell_f and
	\ell_s+\ell_f+\ell_o even. These are the triangle and parity
	conditions of arXiv:2305.15460v4, Eqs. (2.21), (2.22).

	Args:
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    n2 (int): Final-state principal quantum number.
	    lomax (int): Maximum multipole offset included in the transition sum.

	Returns:
	    np.ndarray: Allowed final states for the requested principal quantum number.
	"""
	n1, l1, m1 = st1
	states = []

	l2_min = max(0, l1 - lomax)
	l2_max = min(n2 - 1, l1 + lomax)

	for l2 in range(l2_min, l2_max + 1):
		valid_l2 = False
		for lo in range(0, lomax + 1):
			if (lo + l1 + l2) % 2 == 0 and abs(l1 - l2) <= lo <= (l1 + l2):
				valid_l2 = True
				break

		if not valid_l2:
			continue

		for m2 in range(-l2, l2 + 1):
			states.append([n2, l2, m2])

	return np.array(states, dtype=np.int32)


def generate_states(st1: tuple[int, int, int], n_max: int,
					 lomax: int = B2B_LOMAX_DEFAULT):
	r"""Generate all valid (n2,l2,m2) states up to n_max.

	Use the union of generate_states_for_n(s,n_f,\ell_{o,\max})
	over 1\le n_f\le n_{\max}, based on the triangle and parity
	conditions of arXiv:2305.15460v4, Eqs. (2.21), (2.22).

	Args:
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    n_max (int): Largest principal quantum number allowed in the adaptive sum.
	    lomax (int): Maximum multipole offset included in the transition sum.

	Returns:
	    np.ndarray: Allowed final-state table through ``nmax``.
	"""
	n1, l1, m1 = st1
	states = []

	for n2 in range(1, n_max + 1):
		l2_min = max(0, l1 - lomax)
		l2_max = min(n2 - 1, l1 + lomax)

		for l2 in range(l2_min, l2_max + 1):
			valid_l2 = False
			for lo in range(0, lomax + 1):
				if (lo + l1 + l2) % 2 == 0 and abs(l1 - l2) <= lo <= (l1 + l2):
					valid_l2 = True
					break

			if not valid_l2:
				continue

			for m2 in range(-l2, l2 + 1):
				states.append([n2, l2, m2])

	return np.array(states, dtype=np.int32)


@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dE_b2b_batch(yp: float, alpha: float, q: float, qc: float,
						 st1: tuple[int, int, int],
						 batch_states,
						 incl: float = 0.0,
						 ascending: float = 0.0,
						 pericenter: float = 0.0,
						 lomax: int = B2B_LOMAX_DEFAULT,
						 x_q=x_q, w_q=w_q):
	r"""Parallel total dE for an array of bound states st2.

	\sum_{f\in\mathrm{batch}} \delta E_{sf}/M_1.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    batch_states (Any): Array of final bound states included in the current batch.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    x_q (np.ndarray): Gauss-Laguerre quadrature nodes.
	    w_q (np.ndarray): Gauss-Laguerre quadrature weights.

	Returns:
	    float: Energy transfer summed over the supplied final states.
	"""
	num_states = batch_states.shape[0]
	batch_total = 0.0

	for i in prange(num_states):
		st2 = (batch_states[i, 0], batch_states[i, 1], batch_states[i, 2])

		current_dE = dE_b2b(
			yp,
			alpha,
			q,
			qc,
			st1,
			st2,
			incl,
			ascending,
			pericenter,
			lomax,
			x_q,
			w_q,
		)

		batch_total += current_dE

	return batch_total


def compute_total_dE_b2b(yp: float, alpha: float, q: float, qc: float,
						 st1: tuple[int, int, int],
						 incl: float = 0.0,
						 ascending: float = 0.0,
						 pericenter: float = 0.0,
						 nmax_initial: int = B2B_N_INITIAL,
						 lomax: int = B2B_LOMAX_DEFAULT,
						 threshold: float = B2B_REL_THRESHOLD,
						 max_n_limit: int = B2B_MAX_N_LIMIT,
						 x_q=x_q, w_q=w_q,
						 verbose: bool = False):
	r"""Adaptive total bound-bound energy transfer.

	\sum_{\mathrm{included}\ f} \delta E_{sf}/M_1.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.
	    nmax_initial (int): Initial principal-quantum-number cutoff of the adaptive bound-state sum.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    threshold (float): Relative convergence threshold for terminating the adaptive sum.
	    max_n_limit (int): Largest principal quantum number allowed in the adaptive sum.
	    x_q (np.ndarray): Gauss-Laguerre quadrature nodes.
	    w_q (np.ndarray): Gauss-Laguerre quadrature weights.
	    verbose (bool): Print convergence diagnostics when true.

	Returns:
	    float: Converged total bound-bound energy transfer.
	"""

	first_states = generate_states(st1, nmax_initial, lomax)

	total_dE = compute_dE_b2b_batch(
		yp,
		alpha,
		q,
		qc,
		st1,
		first_states,
		incl,
		ascending,
		pericenter,
		lomax,
		x_q,
		w_q,
	)
	if verbose:
		print(f"Phase 1 complete (n up to {nmax_initial}). Base dE: {total_dE:.5e}")

	n_current = nmax_initial + 1
	rel_change = 101.0
	while n_current <= max_n_limit:
		batch_states = generate_states_for_n(st1, n_current, lomax)

		if batch_states.size == 0:
			n_current += 1
			continue

		batch_dE = compute_dE_b2b_batch(
			yp,
			alpha,
			q,
			qc,
			st1,
			batch_states,
			incl,
			ascending,
			pericenter,
			lomax,
			x_q,
			w_q,
		)

		total_dE += batch_dE

		if abs(total_dE) > 0.0:
			rel_change = abs(batch_dE / total_dE)
			if verbose:
				print(f"n={n_current} evaluated. Relative change: {rel_change*100:.4f}%")
			if rel_change < threshold:
				if verbose:
					print(CGREEN + f"Convergence reached at n={n_current}. Stopping." + CEND)
				break

		n_current += 1

	if n_current > max_n_limit and verbose:
		print(
			CYELLOW
			+ f"Warning: Reached max n limit ({max_n_limit}) without hitting the {threshold*100}% threshold. Precision: {rel_change:f}"
			+ CEND
		)

	return total_dE


# @njit(fastmath=True, cache=not __package__)
def dE_GW(yp: float, alpha: float, q: float):
	r"""Quadrupolar GW energy loss (Peters-Mathews). units of Mbh

	\delta E_{\rm GW}/M_1 =
	-[85\pi/(12\sqrt 2)]\,q^2\sqrt{1+q}\,\alpha^7y_p^{-7/2}.
	This is the parabolic quadrupole-energy loss of arXiv:1711.09989,
	Eq. (19), in the variables q=M_2/M_1, y_p=r_p/r_B,
	r_B=GM_1/\alpha^2 and c=1.

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.

	Returns:
	    float | np.ndarray: Gravitational-wave energy loss.
	"""
	return (
		-85.0
		* np.pi
		/ (12.0 * np.sqrt(2.0))
		* q**2
		* np.sqrt(1.0 + q)
		/ yp ** 3.5
		* alpha**7
	)


##################################################################
####################### BOUND-FREE MODULE ########################
##################################################################


@njit(fastmath=True, cache=not __package__)
def cgamma(z: complex) -> complex:
	r"""Lanczos approximation for the complex Gamma function.

	\Gamma(z)\simeq\sqrt{2\pi}(u+7.5)^{u+1/2}e^{-(u+7.5)}
	[p_0+\sum_{j=1}^8p_j/(u+j)], where u=z-1 and p_j are the
	Lanczos coefficients below. Use \Gamma(z)=\pi/[\sin(\pi z)\Gamma(1-z)]
	for \operatorname{Re}z<1/2 (NIST DLMF Eq. 5.5.3).

	Args:
	    z (complex): Complex or real special-function argument.

	Returns:
	    complex: Complex gamma-function value.
	"""
	if z.real < 0.5:
		return np.pi / (np.sin(np.pi * z) * cgamma(1.0 - z))

	p = [
		0.99999999999980993,
		676.5203681218851,
		-1259.1392167224028,
		771.32342877765313,
		-176.61502916214059,
		12.507343278686905,
		-0.13857109526572012,
		9.9843695780195716e-6,
		1.5056327351493116e-7,
	]

	z -= 1.0
	x = p[0] + 0.0j
	for i in range(1, 9):
		x += p[i] / (z + i)

	t = z + 7.5
	return np.sqrt(2.0 * np.pi) * t ** (z + 0.5) * np.exp(-t) * x


@njit(cache=not __package__)
def Rkl(y: float, rho: float, l: int) -> complex:
	r"""Return the real regular continuum radial wave in a complex scalar.

	For y=r/r_B and \rho=k r_B, r_B R_{k\ell}(r)=2F_\ell(-1/\rho,\rho y)/y.
	This form of Khalaf et al. (arXiv:2609.12052), Eq. (S9), avoids
	cancellation in the confluent hypergeometric series. At y=0 the limit
	is 2\rho C_0(-1/\rho) for \ell=0 and zero otherwise (DLMF 33.2.5).
	The scalar API retains its |2\rho y|>RKL_ZMAX truncation. For a radial
	integral, evaluate coulomb_f_grid once on the shared quadrature grid.
	"""
	if rho <= 0.0 or y < 0.0 or l < 0 or not np.isfinite(y) or not np.isfinite(rho):
		raise ValueError("Require finite y >= 0, rho > 0 and nonnegative ell")
	if 2.0 * rho * y > RKL_ZMAX:
		return 0.0j
	if y == 0.0:
		if l > 0:
			return 0.0j
		scale = 2.0 * PI / rho
		return complex(2.0 * rho * np.sqrt(scale / -np.expm1(-scale)))

	# Resolve the Coulomb phase near threshold (proportional to sqrt(y))
	# and the asymptotic phase rho*y, including the centrifugal barrier.
	count = max(1, int(np.ceil(max(50.0 * np.sqrt(y), 16.0 * rho * y))))
	radii = y * np.linspace(1.0 / count, 1.0, count)**2
	return complex(2.0 * coulomb_f_grid(radii, rho, l)[-1] / y)


@njit(cache=not __package__, inline="always")
def _coulomb_regular_origin(x: float, rho_squared: float, l: int):
	r"""Return the unit-normalized regular factor v(x) and v'(x) near the origin.

	Writing F_\ell(-1/\rho,\rho x) \propto x^{\ell+1}v(x), the
	coefficients of v(x)=\sum_n a_n x^n obey a_0=1, a_{-1}=0 and
	n(n+2\ell+1)a_n=-2a_{n-1}-\rho^2a_{n-2}. This follows from
	the Coulomb equation (NIST DLMF Eq. 33.2.1) used in the continuum
	wavefunction of arXiv:2609.12052v1, Eq. (S9).
	"""
	regular, slope = 1.0, 0.0
	previous_two, previous_one = 0.0, 1.0
	power = 1.0
	for order in range(1, 40):
		coefficient = -(2.0 * previous_one + rho_squared * previous_two) / (
			order * (order + 2 * l + 1)
		)
		slope += order * coefficient * power
		power *= x
		regular += coefficient * power
		previous_two, previous_one = previous_one, coefficient
	return regular, slope


@njit(cache=not __package__)
def coulomb_f_grid(x, rho: float, l: int):
	r"""Stable regular Coulomb ``F_l(-1/rho, rho*x)`` on an ordered grid.

	Let u(y)=F_\ell(-1/\rho,\rho y), so r_B R_{k\ell}(r)=2u(y)/y
	in arXiv:2609.12052v1, Eq. (S9). It obeys
	u''(y)+[\rho^2+2/y-\ell(\ell+1)/y^2]u(y)=0,
	with u(y)\sim C_\ell(-1/\rho)(\rho y)^{\ell+1}
	[1-y/(\ell+1)] near zero (NIST DLMF Eqs. 33.2.1, 33.2.5).
	Initialize u and u' from the regular power series
	at the last positive grid knot below min(1,4/\rho); for a grid starting
	above that radius, initialize at the radius itself. Then integrate u directly.

	The regular solution integrates through the
	moderate-argument region where the Taylor and asymptotic ``1F1`` series
	both suffer severe cancellation for large ``l``.  It remains entirely
	Numba-compatible and is intended for overlap integrals on a shared grid.
	"""
	values = np.empty_like(x)
	if x.size == 0:
		return values
	eta = 1.0 / rho
	base_gamma_exp = np.sqrt((2.0 * PI * eta) / -np.expm1(-2.0 * PI * eta))
	prod_term = 1.0
	for order in range(1, l + 1):
		prod_term *= np.sqrt(order**2 + eta**2)
	gamma_factor = base_gamma_exp * prod_term / factorial(2 * l + 1)
	leading = rho * gamma_factor * (2.0 * rho) ** l

	rho_squared = rho * rho
	# Bound both x and rho*x to keep the series well conditioned.
	origin_limit = min(1.0, 4.0 / rho)
	transition = np.searchsorted(x, origin_limit, side="right") - 1
	for index in range(transition + 1):
		radius = x[index]
		regular, slope = _coulomb_regular_origin(radius, rho_squared, l)
		values[index] = leading * radius ** (l + 1) * regular
	if transition < 0 or x[transition] == 0.0:
		radius = origin_limit
		regular, slope = _coulomb_regular_origin(radius, rho_squared, l)
	else:
		radius = x[transition]

	# Continue the physical Coulomb function directly; its solutions remain
	# oscillatory, avoiding amplification of errors in the regularized field.
	value = leading * radius ** (l + 1) * regular
	derivative = leading * (
		(l + 1.0) * radius**l * regular + radius ** (l + 1) * slope
	)
	centrifugal = l * (l + 1.0)
	for index in range(transition + 1, x.size):
		# Substeps are essential while tunnelling through the centrifugal
		# barrier; a single 0.5-Bohr RK4 step biases l=14--22 amplitudes.
		step = (x[index] - radius) / 16.0
		for _ in range(16):
			middle = radius + 0.5 * step
			k1v = derivative
			k1s = -(rho_squared + 2.0/radius - centrifugal/radius**2) * value
			v2 = value + 0.5 * step * k1v
			s2 = derivative + 0.5 * step * k1s
			k2v = s2
			k2s = -(rho_squared + 2.0/middle - centrifugal/middle**2) * v2
			v3 = value + 0.5 * step * k2v
			s3 = derivative + 0.5 * step * k2s
			k3v = s3
			k3s = -(rho_squared + 2.0/middle - centrifugal/middle**2) * v3
			end = radius + step
			v4 = value + step * k3v
			s4 = derivative + step * k3s
			k4v = s4
			k4s = -(rho_squared + 2.0/end - centrifugal/end**2) * v4
			value += step * (k1v + 2.0*k2v + 2.0*k3v + k4v) / 6.0
			derivative += step * (k1s + 2.0*k2s + 2.0*k3s + k4s) / 6.0
			radius = end
		values[index] = value
	return values


@njit(fastmath=True, cache=not __package__)
def radial_LUT_b2f(y: float, lo: int, ni: int, li: int,
				   rho: float, lj: int,
				   x_max: float = B2F_XMAX):
	r"""Optimized bound-free radial LUT with hoisted wave functions.

	Store U_i=y_i^{\ell_o+1}J^r_{\ell_o}(y_i) with Rnl and the real
	continuum radial factor 2F_{\ell_f}(-1/\rho,\rho z)/z in Bohr units.
	Use y_i logarithmically spaced from y_p to y_p(1+x_{\rm max}^2)
	and trapezoidal integration in z=r/r_B up to IKR_ZMAX_FACTOR*n_i.
	For weighted radial integrand b_j, accumulate
	S_<(r)=\sum_{z_j<r}b_j z_j^\ell and
	T_\ge(r)=\sum_{z_j\ge r}b_j/z_j^{\ell+1}.
	The scaled overlap is S_<(r)+r^{2\ell+1}T_\ge(r) for \ell>1,
	and r^{2\ell+1}T_\ge(r)-\sum_{z_j\ge r} b_j z_j^\ell otherwise.
	See arXiv:2609.12052v1, Eqs. (S8), (S9), (S11), (S16).

	Args:
	    y (float): Radial or transformed integration coordinate.
	    lo (int): Tidal multipole order.
	    ni (int): Initial-state principal quantum number.
	    li (int): Initial-state angular-momentum quantum number.
	    rho (float): Dimensionless continuum momentum or radial variable.
	    lj (int): Final-state angular-momentum quantum number.
	    x_max (float): Upper integration limit of the transformed orbit coordinate.

	Returns:
	    tuple[Any, ...]: Continuum radial grid and bound-free overlap lookup values.
	"""
	lut_size = RADIAL_LUT_SIZE
	r_min = y
	r_max = y * (1.0 + x_max**2)

	lut_r = np.exp(np.linspace(np.log(r_min), np.log(r_max), lut_size))
	lut_val = np.zeros(lut_size, dtype=np.complex128)

	z_max = IKR_ZMAX_FACTOR * ni

	required_pts = int((z_max * rho * B2F_POINTS_PER_WAVELENGTH) / (2.0 * PI))
	num_pts = max(B2F_MIN_ZPTS, required_pts)
	dz = z_max / (num_pts - 1)

	z_grid = np.arange(1, num_pts, dtype=np.float64) * dz
	continuum = coulomb_f_grid(z_grid, rho, lj)
	radial_moments = np.empty(num_pts - 1, dtype=np.float64)
	inverse_suffix = np.zeros(num_pts, dtype=np.float64)

	for j in range(num_pts - 2, -1, -1):
		z = z_grid[j]
		r_part = 2.0 * z * Rnl(z, ni, li) * continuum[j]
		base = r_part * (0.5 * dz if j == num_pts - 2 else dz)
		radial_moments[j] = base * z**lo
		inverse_suffix[j] = inverse_suffix[j + 1] + base / z ** (lo + 1)

	moment_sum = np.zeros(num_pts, dtype=np.float64)
	if lo <= 1:
		# The monopole and dipole subtractions cancel the entire inner moment.
		for j in range(num_pts - 2, -1, -1):
			moment_sum[j] = moment_sum[j + 1] - radial_moments[j]
	else:
		for j in range(num_pts - 1):
			moment_sum[j + 1] = moment_sum[j] + radial_moments[j]

	split = 0
	for i in range(lut_size):
		r_val = lut_r[i]
		while split < len(z_grid) and z_grid[split] < r_val:
			split += 1
		lut_val[i] = moment_sum[split] + inverse_suffix[split] * r_val ** (2 * lo + 1)

	return lut_r, lut_val


@njit(fastmath=True, cache=not __package__)
def rho_orbit_squared(x: float, yp: float, mp: int,
					  E1_over_mu: float, alpha: float, q: float):
	r"""Stationary-phase estimate for the classically allowed momentum.

	The stationary phase of arXiv:2609.12052v1, Eq. (S22),
	gives \rho_{\rm stat}^2=2(E_s/\mu-1)/\alpha^2
	-4m'\sqrt{(1+q)/(2y_p^3)}/(1+x^2)^2 in the code's energy
	and magnetic-index conventions, with E_\rho/\mu=1+\alpha^2\rho^2/2.
	A negative result means this phase has no real stationary momentum.

	Args:
	    x (float): Evaluation or integration coordinate.
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    mp (int): Final-state magnetic quantum number or rotated multipole index.
	    E1_over_mu (float): Initial bound-state energy divided by the boson mass.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.

	Returns:
	    float | np.ndarray: Squared dimensionless stationary momentum, which may be negative.
	"""
	return (
		2.0 * (E1_over_mu - 1.0) / alpha**2
		- 4.0 * mp / (1.0 + x**2) ** 2 * np.sqrt((1.0 + q) / (2.0 * yp**3))
	)


def rho_saddle_estimate(yp: float, alpha: float, q: float,
						st1: tuple[int, int, int], lomax: int,
						x_saddle: float = 0.0,
						mp_saddle: int | None = None) -> float:
	r"""Estimate saddle location in rho from the stationary orbit formula.

	\rho_*=\sqrt{\max(0,\rho_{\rm stat}^2(x_*,m'_*))},
	using rho_orbit_squared and the supplied saddle coordinates
	(default x_*=0, m'_*=-\ell_{o,\max}).
	It derives from the stationary-phase condition on Eq. (S22)
	of arXiv:2609.12052v1.

	By default this uses x=0 and mp=-lomax, which provides a robust
	envelope estimate for sparse-grid centering.

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    x_saddle (float): Estimated saddle-point location in the transformed coordinate.
	    mp_saddle (int | None): Magnetic multipole index at the saddle point.

	Returns:
	    float: Estimated continuum saddle momentum.
	"""
	n1, l1, m1 = st1
	chi = chi_saturated(alpha, m1)
	e1_over_mu = Enlm_over_mu(st1, alpha, chi)
	mp_eff = -lomax if mp_saddle is None else mp_saddle
	rho_sq = rho_orbit_squared(x_saddle, yp, mp_eff, e1_over_mu, alpha, q)
	return float(np.sqrt(max(0.0, rho_sq)))


def get_rho_grid_saddle(yp: float, alpha: float, q: float,
					st1: tuple[int, int, int], lomax: int,
					cfg: SaddleGridConfig | None = None,
					rho_min: float = RHO_MIN_DEFAULT,
					rho_max_cap: float | None = None) -> tuple[np.ndarray, np.ndarray]:
	r"""Construct sparse rho grid for saddle-point accelerated b2f integration.

	On [\rho_{\rm lo},\rho_{\rm hi}] the local grid uses clipped
	\rho_i=\rho_*[1+s\,\operatorname{linspace}(-1,1,N_{\rm core})_i]
	with s the spread fraction. If the saddle is outside the open interval
	or nonfinite, the core is geometric. Global points, when enabled, are
	also geometric. The sorted unique nodes get trapezoidal weights
	for the continuum integral in arXiv:2609.12052v1, Eq. (S24).

	Grid design combines:
	1) a local stencil centered near rho_star,
	2) optional global support points to avoid narrow-window misses,
	3) optional endpoints to guarantee coverage of integration bounds.

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    cfg (SaddleGridConfig | None): Saddle-grid configuration.
	    rho_min (float): Minimum continuum radial-grid value.
	    rho_max_cap (float | None): Optional upper cutoff of the continuum radial grid.

	Returns:
	    tuple[np.ndarray, np.ndarray]: Sparse continuum grid and quadrature weights centred on the saddle.
	"""
	grid_cfg = cfg or SaddleGridConfig()

	baseline_rhos, _ = get_rho_grid(
		yp,
		alpha,
		q,
		st1,
		lomax,
		min_pts=4,
		max_pts=grid_cfg.max_rho_pts_for_bounds,
		rho_max_cap=rho_max_cap,
		rho_min=rho_min,
	)
	if baseline_rhos.size == 0:
		return baseline_rhos, np.empty(0, dtype=np.float64)

	rho_lo = float(baseline_rhos[0])
	rho_hi = float(baseline_rhos[-1])
	rho_star = rho_saddle_estimate(yp, alpha, q, st1, lomax)

	if not np.isfinite(rho_star) or rho_star <= rho_lo or rho_star >= rho_hi:
		core = np.geomspace(max(rho_lo, 1e-12), rho_hi, grid_cfg.n_core_points)
	else:
		offsets = np.linspace(-1.0, 1.0, grid_cfg.n_core_points)
		core = rho_star * (1.0 + grid_cfg.spread_fraction * offsets)
		core = np.clip(core, rho_lo, rho_hi)

	support = np.empty(0, dtype=np.float64)
	if grid_cfg.n_global_points > 0:
		support = np.geomspace(max(rho_lo, 1e-12), rho_hi, grid_cfg.n_global_points)

	pieces = [core]
	if support.size > 0:
		pieces.append(support)
	if grid_cfg.include_endpoints:
		pieces.append(np.asarray([rho_lo, rho_hi], dtype=np.float64))

	rhos = np.unique(np.concatenate(pieces)).astype(np.float64)
	weights = _trapezoid_weights_nonuniform(rhos)
	return rhos, weights


def get_rho_grid(yp: float, alpha: float, q: float,
				 st1: tuple[int, int, int], lomax: int,
				 min_pts: int = RHO_MIN_PTS,
				 max_pts: int | None = RHO_MAX_PTS,
				 rho_max_cap: float | None = None,
				 rho_min: float = RHO_MIN_DEFAULT):
	r"""Build the rho grid and trapezoidal weights for bound-free spectra.

	\rho_{\rm hi} is the square root of \rho_{\rm stat}^2
	at x=0 and m'=-\ell_{o,\max}, optionally capped.
	The uniform trapezoidal grid samples [\rho_{\rm min},\rho_{\rm hi}].
	A nonpositive envelope or an empty integration interval returns empty
	arrays. The stationary
	cutoff is a numerical approximation derived from Eq. (S22) of
	arXiv:2609.12052v1 for the continuum integral in Eq. (S24).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    min_pts (int): Minimum number of points retained in an adaptive grid.
	    max_pts (int | None): Maximum number of continuum radial-grid points.
	    rho_max_cap (float | None): Optional upper cutoff of the continuum radial grid.
	    rho_min (float): Minimum continuum radial-grid value.

	Returns:
	    tuple[Any, ...]: Continuum momentum grid and quadrature weights.
	"""
	n1, l1, m1 = st1
	chi = chi_saturated(alpha, m1)
	E1_over_mu = Enlm_over_mu(st1, alpha, chi)

	base_term = 2.0 * (E1_over_mu - 1.0) / alpha**2
	dynamic_term_max = 4.0 * lomax * np.sqrt((1.0 + q) / (2.0 * yp**3))
	max_rho_sq = base_term + dynamic_term_max

	if max_rho_sq <= 0.0:
		return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

	rho_max = np.sqrt(max_rho_sq)

	if rho_max_cap is not None:
		rho_max = min(rho_max, rho_max_cap)

	if rho_max <= rho_min:
		return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

	required_pts = int(RHO_PTS_BASE + rho_max * RHO_PTS_SLOPE)

	n_pts = max(min_pts, required_pts)
	if max_pts is not None:
		n_pts = min(n_pts, max_pts)

	rhos = np.linspace(rho_min, rho_max, n_pts)
	drho = rhos[1] - rhos[0] if n_pts > 1 else 0.0

	weights = np.full_like(rhos, drho)
	if n_pts > 1:
		weights[0] = drho / 2.0
		weights[-1] = drho / 2.0

	return rhos, weights


@njit(fastmath=True, cache=not __package__)
def dE_b2f_m2shell(yp: float, alpha: float, q: float, qc: float,
				  st1: tuple[int, int, int], rho: float, l2: int,
				  lomax: int, ang_cache):
	r"""Total bound-free energy for a fixed (rho, l2) shell.

	dX_{\ell_f}/d\rho=\sum_{m_f} B_{sf}\,[q_c(E_s-E_\rho)/\mu], with B_{sf}=8q^2y_p^3|\mathcal A_{sf}|^2/[2\pi(1+q)].
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    rho (float): Dimensionless continuum momentum or radial variable.
	    l2 (int): Final-state angular-momentum quantum number.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    ang_cache (Any): Cached angular-overlap data.

	Returns:
	    float: Bound-free energy transfer into one magnetic shell.
	"""
	n1, l1, m1 = st1

	valid_los = np.zeros(lomax + 1, dtype=np.int32)
	num_valid = 0
	for lo in range(0, lomax + 1):
		if (lo + l1 + l2) % 2 == 0 and abs(l1 - l2) <= lo <= (l1 + l2):
			valid_los[num_valid] = lo
			num_valid += 1

	if num_valid == 0:
		return 0.0

	lut_size = RADIAL_LUT_SIZE
	lut_vs = np.zeros((num_valid, lut_size), dtype=np.complex128)
	lut_rs = np.zeros((num_valid, lut_size), dtype=np.float64)

	for i in range(num_valid):
		lo = valid_los[i]
		r_arr, v_arr = radial_LUT_b2f(yp, lo, n1, l1, rho, l2, x_max=B2F_XMAX)
		lut_rs[i, :] = r_arr
		lut_vs[i, :] = v_arr

	chi = chi_saturated(alpha, m1)
	E1_over_mu = Enlm_over_mu(st1, alpha, chi)
	E2_over_mu = 1.0 + rho**2 * alpha**2 / 2.0
	delta_E_over_mu = E1_over_mu - E2_over_mu

	if delta_E_over_mu >= 0.0:
		return 0.0

	prefactor = 8.0 * qc * (q**2 / (1.0 + q)) * yp**3 * delta_E_over_mu
	zz = np.sqrt(yp**3 / (1.0 + q)) * delta_E_over_mu * np.sqrt(2.0) / alpha**2

	total_shell_dE = 0.0

	for m2 in range(-l2, l2 + 1):
		m2_idx = m2 + l2
		sum_out = 0.0 + 0.0j

		for i in range(num_valid):
			lo = valid_los[i]
			lut_r = lut_rs[i, :]
			lut_v = lut_vs[i, :]

			sum_in = 0.0 + 0.0j
			for mp in range(-lo, lo + 1):
				coeff = ang_cache[m2_idx, lo, mp + lo]
				if coeff == 0.0 + 0.0j:
					continue

				flm_val = FF(yp, zz, lo, mp, lut_r, lut_v, num_pts=FILON_NUM_PTS_FAST)
				sum_in += coeff * flm_val

			sum_out += sum_in

		# rigorous normalization for dk/drho
		total_shell_dE += prefactor * np.abs(sum_out) ** 2 / (2.0 * PI)

	return total_shell_dE


@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dE_b2f_m2shell(yp: float, alpha: float, q: float, qc: float,
						   st1: tuple[int, int, int], l2: int, lomax: int,
						   rhos: np.ndarray, weights: np.ndarray,
						   incl: float, ascending: float, pericenter: float):
	r"""Parallelized bound-free contribution for one l2 shell.

	X_{\ell_f}\simeq\sum_i w_i[dX_{\ell_f}/d\rho]_{\rho_i},
	where X denotes \delta E_{s,\ell_f}/M_1.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    l2 (int): Final-state angular-momentum quantum number.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    rhos (np.ndarray): Continuum radial-grid values.
	    weights (np.ndarray): Numerical quadrature weights.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.

	Returns:
	    float: Bound-free transfer summed over one angular shell.
	"""
	n1, l1, m1 = st1

	# Angular cache shape: [m2 index, lo index, mp index]
	ang_cache = np.zeros((2 * l2 + 1, lomax + 1, 2 * lomax + 1), dtype=np.complex128)

	for m2 in range(-l2, l2 + 1):
		m2_idx = m2 + l2
		for lo in range(lomax + 1):
			ang_overlap = IOmega(l1, m1, l2, m2, lo, m1 - m2)
			if ang_overlap == 0.0:
				continue

			for mp in range(-lo, lo + 1):
				w_val = Wlm(lo, mp)
				if w_val == 0.0:
					continue

				D_elt = wigner_D_element(
					lo,
					m1 - m2,
					mp,
					ascending - PI / 2.0,
					incl,
					pericenter + PI / 2.0,
				)

				ang_cache[m2_idx, lo, mp + lo] = ang_overlap * w_val * D_elt

	num_rhos = len(rhos)
	batch_total = 0.0

	for i in prange(num_rhos):
		rho = rhos[i]
		weight = weights[i]

		current_dE = dE_b2f_m2shell(
								 yp,
								 alpha,
								 q,
								 qc,
								 st1,
								 rho,
								 l2,
								 lomax,
								 ang_cache,
						)
		batch_total += current_dE * weight

	return batch_total


def compute_total_dE_b2f(yp: float, alpha: float, q: float, qc: float,
						 st1: tuple[int, int, int],
						 incl: float = 0.0,
						 ascending: float = 0.0,
						 pericenter: float = 0.0,
						 lomax: int = B2F_LOMAX_DEFAULT,
						 threshold: float = B2F_REL_THRESHOLD,
						 max_rho_pts: int | None = B2F_MAX_RHO_PTS,
						 rho_max_cap: float | None = None,
						 verbose: bool = False):
	r"""Final optimized total bound-free energy transfer.

	\sum_{\mathrm{included}\ \ell_f}\sum_i w_i
	[dX_{\ell_f}/d\rho]_{\rho_i}, where X denotes \delta E_{s,\ell_f}/M_1.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    threshold (float): Relative convergence threshold for terminating the adaptive sum.
	    max_rho_pts (int | None): Maximum number of continuum radial-grid points.
	    rho_max_cap (float | None): Optional upper cutoff of the continuum radial grid.
	    verbose (bool): Print convergence diagnostics when true.

	Returns:
	    float: Converged total bound-free energy transfer.
	"""
	n1, l1, m1 = st1
	total_dE = 0.0

	rhos, weights = get_rho_grid(yp, alpha, q, st1, lomax,
									 max_pts=max_rho_pts,
									 rho_max_cap=rho_max_cap)
	if verbose and len(rhos) > 0:
		rho_max = rhos[-1]
		n_pts = len(rhos)
		drho = rhos[1] - rhos[0] if n_pts > 1 else 0.0
		print(f"rho_max = {rho_max:.5e}, n_pts = {n_pts}, drho = {drho:.5e}")

	l2_min = max(0, l1 - lomax)
	l2_max = l1 + lomax

	consecutive_small = 0
	for l2 in range(l2_min, l2_max + 1):
		batch_dE = compute_dE_b2f_m2shell(
					 yp,
					 alpha,
					 q,
					 qc,
					 st1,
					 l2,
					 lomax,
					 rhos,
					 weights,
					 incl,
					 ascending,
					 pericenter,
				 )

		total_dE += batch_dE
		rel_change = 101.0
		if abs(total_dE) > 0.0:
			rel_change = abs(batch_dE / total_dE)

			if verbose:
				print(f"l2={l2} evaluated. Relative change: {rel_change*100:.4f}%, dE: {total_dE:.5e}")

			if rel_change < threshold:
				consecutive_small += 1
				if consecutive_small >= B2F_CONSECUTIVE_SMALL_L2 \
					or (l2>2 and consecutive_small >= (B2F_CONSECUTIVE_SMALL_L2/5)):
					if verbose:
						print(CGREEN + f"-> Convergence reached strictly at l2={l2}. Stopping." + CEND)
					break
			else:
				consecutive_small = 0

	else:
		if verbose:
			if rel_change < threshold:
				print(CGREEN + f"-> Convergence reached l2={l2}." + CEND)
			else:
				print(
					CYELLOW
					+ f"Warning: Reached max l2 limit ({l2_max}) without hitting {threshold*100}% threshold."
					+ CEND
				)

	return total_dE


def compute_total_dE_b2f_saddle(yp: float, alpha: float, q: float, qc: float,
							st1: tuple[int, int, int],
							incl: float = 0.0,
							ascending: float = 0.0,
							pericenter: float = 0.0,
							lomax: int = B2F_LOMAX_DEFAULT,
							threshold: float = B2F_REL_THRESHOLD,
							rho_max_cap: float | None = None,
							saddle_cfg: SaddleGridConfig | None = None,
							verbose: bool = False):
	r"""Saddle-point accelerated total bound-free energy transfer.

	\delta E_{\rm u}/M_1\simeq\sum_{\ell_f}\sum_i w_i
	[d(\delta E_{\ell_f}/M_1)/d\rho]_{\rho_i}. The sparse grid is
	centered using Eq. (S22) of arXiv:2609.12052v1 and integrates the
	transfer in Eq. (S28). The shell sum can stop early.

	This function mirrors :func:`compute_total_dE_b2f` but replaces the dense,
	uniform ``rho`` integration with a sparse nonuniform grid centered near a
	stationary-phase estimate. This benchmark path retains its historical early-stop test on angular shells.

	Args:
	        yp (float): Dimensionless pericenter ``rp/rB``.
	        alpha (float): Gravitational fine-structure constant.
	        q (float): Binary mass ratio ``M2/M1``.
	        qc (float): Cloud-to-primary mass ratio.
	        st1 (tuple[int, int, int]): Initial bound state ``(n, l, m)``.
	        incl (float): Encounter inclination in radians.
	        ascending (float): Longitude of the ascending node in radians.
	        pericenter (float): Argument of pericenter in radians.
	        lomax (int): Maximum multipole offset included in the transition sum.
	        threshold (float): Relative shell-convergence threshold.
	        rho_max_cap (float | None): Optional upper cutoff of the continuum grid.
	        saddle_cfg (SaddleGridConfig | None): Optional sparse-grid controls.
	        verbose (bool): Print convergence diagnostics when true.

	Returns:
	        float: Total bound-free energy transfer from the saddle-grid calculation.
	"""
	n1, l1, m1 = st1
	total_dE = 0.0

	rhos, weights = get_rho_grid_saddle(
		yp,
		alpha,
		q,
		st1,
		lomax,
		cfg=saddle_cfg,
		rho_max_cap=rho_max_cap,
	)
	if rhos.size == 0:
		return 0.0

	if verbose and len(rhos) > 0:
		print(f"saddle rho-grid: n_pts={len(rhos)}, rho_min={rhos[0]:.5e}, rho_max={rhos[-1]:.5e}")

	l2_min = max(0, l1 - lomax)
	l2_max = l1 + lomax

	consecutive_small = 0
	for l2 in range(l2_min, l2_max + 1):
		batch_dE = compute_dE_b2f_m2shell(
					 yp,
					 alpha,
					 q,
					 qc,
					 st1,
					 l2,
					 lomax,
					 rhos,
					 weights,
					 incl,
					 ascending,
					 pericenter,
				 )

		total_dE += batch_dE
		rel_change = 101.0
		if abs(total_dE) > 0.0:
			rel_change = abs(batch_dE / total_dE)

			if verbose:
				print(f"[saddle] l2={l2} evaluated. Relative change: {rel_change*100:.4f}%, dE: {total_dE:.5e}")

			if rel_change < threshold:
				consecutive_small += 1
				if consecutive_small >= B2F_CONSECUTIVE_SMALL_L2\
					or (l2>2 and consecutive_small >= (B2F_CONSECUTIVE_SMALL_L2/5)):
					if verbose:
						print(CGREEN + f"-> [saddle] Convergence reached strictly at l2={l2}. Stopping." + CEND)
					break
			else:
				consecutive_small = 0

	else:
		if verbose:
			if rel_change < threshold:
				print(CGREEN + f"-> [saddle] Convergence reached l2={l2}." + CEND)
			else:
				print(
					CYELLOW
					+ f"Warning: [saddle] Reached max l2 limit ({l2_max}) without hitting {threshold*100}% threshold."
					+ CEND
				)

	return float(total_dE)




@njit(fastmath=True, cache=not __package__)
def dP_b2f_m2shell(yp: float, alpha: float, q: float,
				  st1: tuple[int, int, int], rho: float, l2: int,
				  lomax: int, ang_cache):
	r"""Total transition probability for a fixed (rho, l2) shell.

	dX_{\ell_f}/d\rho=\sum_{m_f} B_{sf}\,[1], with B_{sf}=8q^2y_p^3|\mathcal A_{sf}|^2/[2\pi(1+q)].
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    rho (float): Dimensionless continuum momentum or radial variable.
	    l2 (int): Final-state angular-momentum quantum number.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    ang_cache (Any): Cached angular-overlap data.

	Returns:
	    float: Bound-free energy transfer into one magnetic shell.
	"""
	n1, l1, m1 = st1

	valid_los = np.zeros(lomax + 1, dtype=np.int32)
	num_valid = 0
	for lo in range(0, lomax + 1):
		if (lo + l1 + l2) % 2 == 0 and abs(l1 - l2) <= lo <= (l1 + l2):
			valid_los[num_valid] = lo
			num_valid += 1

	if num_valid == 0:
		return 0.0

	lut_size = RADIAL_LUT_SIZE
	lut_vs = np.zeros((num_valid, lut_size), dtype=np.complex128)
	lut_rs = np.zeros((num_valid, lut_size), dtype=np.float64)

	for i in range(num_valid):
		lo = valid_los[i]
		r_arr, v_arr = radial_LUT_b2f(yp, lo, n1, l1, rho, l2, x_max=B2F_XMAX)
		lut_rs[i, :] = r_arr
		lut_vs[i, :] = v_arr

	chi = chi_saturated(alpha, m1)
	E1_over_mu = Enlm_over_mu(st1, alpha, chi)
	E2_over_mu = 1.0 + rho**2 * alpha**2 / 2.0
	delta_E_over_mu = E1_over_mu - E2_over_mu
	prefactor = 8.0 * (q**2 / (1.0 + q)) * yp**3 
	zz = np.sqrt(yp**3 / (1.0 + q)) * np.sqrt(2.0) / alpha**2 * delta_E_over_mu

	total_shell_dP = 0.0

	for m2 in range(-l2, l2 + 1):
		m2_idx = m2 + l2
		sum_out = 0.0 + 0.0j

		for i in range(num_valid):
			lo = valid_los[i]
			lut_r = lut_rs[i, :]
			lut_v = lut_vs[i, :]

			sum_in = 0.0 + 0.0j
			for mp in range(-lo, lo + 1):
				coeff = ang_cache[m2_idx, lo, mp + lo]
				if coeff == 0.0 + 0.0j:
					continue

				flm_val = FF(yp, zz, lo, mp, lut_r, lut_v, num_pts=FILON_NUM_PTS_FAST)
				sum_in += coeff * flm_val

			sum_out += sum_in

		# rigorous normalization for dk/drho
		total_shell_dP += prefactor * np.abs(sum_out) ** 2 / (2.0 * PI)

	return total_shell_dP



@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dP_b2f_m2shell(yp: float, alpha: float, q: float, 
						   st1: tuple[int, int, int], l2: int, lomax: int,
						   rhos: np.ndarray, weights: np.ndarray,
						   incl: float, ascending: float, pericenter: float):
	r"""Parallelized bound-free contribution for one l2 shell.

	X_{\ell_f}\simeq\sum_i w_i[dX_{\ell_f}/d\rho]_{\rho_i},
	where X denotes P_{s,\ell_f}.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    l2 (int): Final-state angular-momentum quantum number.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    rhos (np.ndarray): Continuum radial-grid values.
	    weights (np.ndarray): Numerical quadrature weights.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.

	Returns:
	    float: Bound-free probability summed over one angular shell.
	"""
	n1, l1, m1 = st1

	# Angular cache shape: [m2 index, lo index, mp index]
	ang_cache = np.zeros((2 * l2 + 1, lomax + 1, 2 * lomax + 1), dtype=np.complex128)

	for m2 in range(-l2, l2 + 1):
		m2_idx = m2 + l2
		for lo in range(lomax + 1):
			ang_overlap = IOmega(l1, m1, l2, m2, lo, m1 - m2)
			if ang_overlap == 0.0:
				continue

			for mp in range(-lo, lo + 1):
				w_val = Wlm(lo, mp)
				if w_val == 0.0:
					continue

				D_elt = wigner_D_element(
					lo,
					m1 - m2,
					mp,
					ascending - PI / 2.0,
					incl,
					pericenter + PI / 2.0,
				)

				ang_cache[m2_idx, lo, mp + lo] = ang_overlap * w_val * D_elt

	num_rhos = len(rhos)
	batch_total = 0.0

	for i in prange(num_rhos):
		rho = rhos[i]
		weight = weights[i]

		current_dP = dP_b2f_m2shell(
								 yp,
								 alpha,
								 q,
								 st1,
								 rho,
								 l2,
								 lomax,
								 ang_cache,
						)
		batch_total += current_dP * weight

	return batch_total


def compute_total_dP_b2f(yp: float, alpha: float, q: float,
						 st1: tuple[int, int, int],
						 incl: float = 0.0,
						 ascending: float = 0.0,
						 pericenter: float = 0.0,
						 lomax: int = B2F_LOMAX_DEFAULT,
						 threshold: float = B2F_REL_THRESHOLD,
						 max_rho_pts: int | None = B2F_MAX_RHO_PTS,
						 rho_max_cap: float | None = None,
						 verbose: bool = False):
	r"""Final optimized total bound-free transition probability.

	\sum_{\mathrm{included}\ \ell_f}\sum_i w_i
	[dX_{\ell_f}/d\rho]_{\rho_i}, where X denotes P_{s,\ell_f}.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    threshold (float): Relative convergence threshold for terminating the adaptive sum.
	    max_rho_pts (int | None): Maximum number of continuum radial-grid points.
	    rho_max_cap (float | None): Optional upper cutoff of the continuum radial grid.
	    verbose (bool): Print convergence diagnostics when true.

	Returns:
	    float: Converged total bound-free transition probability.
	"""
	n1, l1, m1 = st1
	total_dP = 0.0

	rhos, weights = get_rho_grid(yp, alpha, q, st1, lomax,
									 max_pts=max_rho_pts,
									 rho_max_cap=rho_max_cap)
	if verbose and len(rhos) > 0:
		rho_max = rhos[-1]
		n_pts = len(rhos)
		drho = rhos[1] - rhos[0] if n_pts > 1 else 0.0
		print(f"rho_max = {rho_max:.5e}, n_pts = {n_pts}, drho = {drho:.5e}")

	l2_min = max(0, l1 - lomax)
	l2_max = l1 + lomax

	consecutive_small = 0
	for l2 in range(l2_min, l2_max + 1):
		batch_dP = compute_dP_b2f_m2shell(
					 yp,
					 alpha,
					 q,
					 st1,
					 l2,
					 lomax,
					 rhos,
					 weights,
					 incl,
					 ascending,
					 pericenter,
				 )

		total_dP += batch_dP
		rel_change = 101.0
		if abs(total_dP) > 0.0:
			rel_change = abs(batch_dP / total_dP)

			if verbose:
				print(f"l2={l2} evaluated. Relative change: {rel_change*100:.4f}%, dP: {total_dP:.5e}")

			if rel_change < threshold:
				consecutive_small += 1
				if consecutive_small >= B2F_CONSECUTIVE_SMALL_L2 \
					or (l2>2 and consecutive_small >= (B2F_CONSECUTIVE_SMALL_L2/5)):
					if verbose:
						print(CGREEN + f"-> Convergence reached strictly at l2={l2}. Stopping." + CEND)
					break
			else:
				consecutive_small = 0

	else:
		if verbose:
			if rel_change < threshold:
				print(CGREEN + f"-> Convergence reached l2={l2}." + CEND)
			else:
				print(
					CYELLOW
					+ f"Warning: Reached max l2 limit ({l2_max}) without hitting {threshold*100}% threshold."
					+ CEND
				)

	return total_dP



def compute_total_dP_b2b(yp: float, alpha: float, q: float,
						 st1: tuple[int, int, int],
						 incl: float = 0.0,
						 ascending: float = 0.0,
						 pericenter: float = 0.0,
						 nmax_initial: int = B2B_N_INITIAL,
						 lomax: int = B2B_LOMAX_DEFAULT,
						 threshold: float = B2B_REL_THRESHOLD,
						 max_n_limit: int = B2B_MAX_N_LIMIT,
						 x_q=x_q, w_q=w_q,
						 verbose: bool = False):
	r"""Adaptive total bound-bound transition probability.

	\sum_{\mathrm{included}\ f} P_{sf}.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.
	    nmax_initial (int): Initial principal-quantum-number cutoff of the adaptive bound-state sum.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    threshold (float): Relative convergence threshold for terminating the adaptive sum.
	    max_n_limit (int): Largest principal quantum number allowed in the adaptive sum.
	    x_q (np.ndarray): Gauss-Laguerre quadrature nodes.
	    w_q (np.ndarray): Gauss-Laguerre quadrature weights.
	    verbose (bool): Print convergence diagnostics when true.

	Returns:
	    float: Converged total bound-bound transition probability.
	"""

	first_states = generate_states(st1, nmax_initial, lomax)

	total_dP = compute_dP_b2b_batch(
		yp,
		alpha,
		q,
		st1,
		first_states,
		incl,
		ascending,
		pericenter,
		lomax,
		x_q,
		w_q,
	)
	if verbose:
		print(f"Phase 1 complete (n up to {nmax_initial}). Base dP: {total_dP:.5e}")

	n_current = nmax_initial + 1
	rel_change = 101.0
	while n_current <= max_n_limit:
		batch_states = generate_states_for_n(st1, n_current, lomax)

		if batch_states.size == 0:
			n_current += 1
			continue

		batch_dP = compute_dP_b2b_batch(
			yp,
			alpha,
			q,
			st1,
			batch_states,
			incl,
			ascending,
			pericenter,
			lomax,
			x_q,
			w_q,
		)

		total_dP += batch_dP

		if abs(total_dP) > 0.0:
			rel_change = abs(batch_dP / total_dP)
			if verbose:
				print(f"n={n_current} evaluated. Relative change: {rel_change*100:.4f}%")
			if rel_change < threshold:
				if verbose:
					print(CGREEN + f"Convergence reached at n={n_current}. Stopping." + CEND)
				break

		n_current += 1

	if n_current > max_n_limit and verbose:
		print(
			CYELLOW
			+ f"Warning: Reached max n limit ({max_n_limit}) without hitting the {threshold*100}% threshold. Precision: {rel_change:f}"
			+ CEND
		)

	return total_dP



@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dP_b2b_batch(yp: float, alpha: float, q: float, 
						 st1: tuple[int, int, int],
						 batch_states,
						 incl: float = 0.0,
						 ascending: float = 0.0,
						 pericenter: float = 0.0,
						 lomax: int = B2B_LOMAX_DEFAULT,
						 x_q=x_q, w_q=w_q):
	r"""Parallel total dP for an array of bound states st2.

	\sum_{f\in\mathrm{batch}} P_{sf}.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    batch_states (Any): Array of final bound states included in the current batch.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    x_q (np.ndarray): Gauss-Laguerre quadrature nodes.
	    w_q (np.ndarray): Gauss-Laguerre quadrature weights.

	Returns:
	    float: Transition probability summed over the supplied final states.
	"""
	num_states = batch_states.shape[0]
	batch_total = 0.0

	for i in prange(num_states):
		st2 = (batch_states[i, 0], batch_states[i, 1], batch_states[i, 2])

		current_dP = dP_b2b(
			yp,
			alpha,
			q,
			st1,
			st2,
			incl,
			ascending,
			pericenter,
			lomax,
			x_q,
			w_q,
		)

		batch_total += current_dP

	return batch_total


@njit(fastmath=True, cache=not __package__)
def dP_b2b(yp: float, alpha: float, q: float,
		   st1: tuple[int, int, int], st2: tuple[int, int, int],
		   incl: float = 0.0,
		   ascending: float = 0.0,
		   pericenter: float = 0.0,
		   lomax: int = B2B_LOMAX_DEFAULT,
		   x_q=x_q, w_q=w_q):
	r"""Transition probability (bound-to-bound).

	P_{sf}=[8q^2y_p^3/(1+q)]|\mathcal A_{sf}|^2.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	Args:
	    yp (float): Dimensionless pericenter ``rp/rB``.
	    alpha (float): Gravitational fine-structure constant.
	    q (float): Binary mass ratio ``M2/M1``.
	    qc (float): Cloud-to-primary mass ratio.
	    st1 (tuple[int, int, int]): Initial hydrogenic cloud state ``(n, l, m)``.
	    st2 (tuple[int, int, int]): Final hydrogenic cloud state ``(n, l, m)``.
	    incl (float): Encounter inclination in radians.
	    ascending (float): Longitude of the ascending node in radians.
	    pericenter (float): Argument of pericenter in radians.
	    lomax (int): Maximum multipole offset included in the transition sum.
	    x_q (np.ndarray): Gauss-Laguerre quadrature nodes.
	    w_q (np.ndarray): Gauss-Laguerre quadrature weights.

	Returns:
	    float: Bound-bound cloud transition probability.
	"""
	n1, l1, m1 = st1
	n2, l2, m2 = st2

	# A diagonal first-order amplitude changes the phase of the initial state;
	# it is not probability transferred to a different bound state.
	if n1 == n2 and l1 == l2 and m1 == m2:
		return 0.0

	chi = chi_saturated(alpha, m1)
	delta_E_over_mu = Enlm_over_mu(st1, alpha, chi) - Enlm_over_mu(st2, alpha, chi)
	prefactor = 8.0 * (q**2 / (1.0 + q)) * yp**3 
	zz = np.sqrt(yp**3 / (1.0 + q)) * np.sqrt(2.0) / alpha**2 * delta_E_over_mu

	sum_out = 0.0 + 0.0j

	for lo in range(0, lomax + 1):
		if (lo + l1 + l2) % 2 != 0:
			continue
		if not (abs(l1 - l2) <= lo <= (l1 + l2)):
			continue

		ang_overlap = IOmega(l1, m1, l2, m2, lo, m1 - m2)
		if ang_overlap == 0.0:
			continue

		lut_r, lut_v = radial_LUT_b2b(yp, lo, n1, l1, n2, l2, x_q, w_q, x_max=B2B_XMAX)

		sum_in = 0.0 + 0.0j
		for mp in range(-lo, lo + 1):
			w_val = Wlm(lo, mp)
			if w_val == 0.0:
				continue

			D_elt = wigner_D_element(
				lo,
				m1 - m2,
				mp,
				ascending - PI / 2.0,
				incl,
				pericenter + PI / 2.0,
			)

			flm_val = FF(yp, zz, lo, mp, lut_r, lut_v, num_pts=FILON_NUM_PTS_FAST)
			sum_in += w_val * D_elt * flm_val

		sum_out += ang_overlap * sum_in

	return prefactor * np.abs(sum_out) ** 2


# ---------------------------------------------------------------------------
# Shared-amplitude transfer kernels
# ---------------------------------------------------------------------------
#
# These definitions intentionally replace the historical component-by-component
# implementations above.  A transition amplitude is expensive; probability,
# energy transfer, and z-angular-momentum transfer differ only by their final-
# state weights and therefore must be accumulated from the same amplitude.


@njit(fastmath=True, cache=not __package__)
def transfer_components_b2b(
	yp: float,
	alpha: float,
	q: float,
	qc: float,
	st1: tuple[int, int, int],
	st2: tuple[int, int, int],
	incl: float = 0.0,
	ascending: float = 0.0,
	pericenter: float = 0.0,
	lomax: int = B2B_LOMAX_DEFAULT,
	x_q=x_q,
	w_q=w_q,
):
	r"""Return ``(dP, dE/M, dLz/(G M^2))`` for one bound state.

	P_{sf}=[8q^2y_p^3/(1+q)]|\mathcal A_{sf}|^2, where
	\mathcal A_{sf}=\sum_{\ell_o,m'} I^\Omega_{\rm code} W_{\ell_om'}
	D^{\ell_o}_{m_s-m_f,m'}\,\mathcal F_{\ell_om'}.
	Here \mathcal F uses z=(E_s-E_f)\tau. For a distinct final
	state, the returned triplet is \big(P_{sf},
	q_c(E_s-E_f)P_{sf}/\mu,\ q_c(m_s-m_f)P_{sf}/\alpha\big).
	Energy and angular momentum are signed orbital changes in M_1
	and GM_1^2 units, respectively. See arXiv:2609.12052v1,
	Eqs. (S20)–(S22), (S25), (S33).

	The diagonal first-order amplitude only changes the phase of the initial
	state and is not a transition.  Distinct degenerate states remain included.
	"""
	n1, l1, m1 = st1
	n2, l2, m2 = st2
	if n1 == n2 and l1 == l2 and m1 == m2:
		return 0.0, 0.0, 0.0

	chi = chi_saturated(alpha, m1)
	delta_E_over_mu = Enlm_over_mu(st1, alpha, chi) - Enlm_over_mu(
		st2, alpha, chi
	)
	zz = (
		np.sqrt(yp**3 / (1.0 + q))
		* delta_E_over_mu
		* np.sqrt(2.0)
		/ alpha**2
	)
	sum_out = 0.0 + 0.0j

	for lo in range(0, lomax + 1):
		if (lo + l1 + l2) % 2 != 0:
			continue
		if not (abs(l1 - l2) <= lo <= (l1 + l2)):
			continue
		ang_overlap = IOmega(l1, m1, l2, m2, lo, m1 - m2)
		if ang_overlap == 0.0:
			continue
		lut_r, lut_v = radial_LUT_b2b(
			yp, lo, n1, l1, n2, l2, x_q, w_q, x_max=B2B_XMAX
		)
		sum_in = 0.0 + 0.0j
		for mp in range(-lo, lo + 1):
			w_val = Wlm(lo, mp)
			if w_val == 0.0:
				continue
			D_elt = wigner_D_element(
				lo,
				m1 - m2,
				mp,
				ascending - PI / 2.0,
				incl,
				pericenter + PI / 2.0,
			)
			flm_val = FF(
				yp,
				zz,
				lo,
				mp,
				lut_r,
				lut_v,
				num_pts=FILON_NUM_PTS_FAST,
			)
			sum_in += w_val * D_elt * flm_val
		sum_out += ang_overlap * sum_in

	probability = (
		8.0 * (q**2 / (1.0 + q)) * yp**3 * np.abs(sum_out) ** 2
	)
	energy = qc * delta_E_over_mu * probability
	angular_momentum = qc * (m1 - m2) / alpha * probability
	return probability, energy, angular_momentum


@njit(parallel=True, fastmath=True, cache=not __package__)
def _transfer_batch_b2b_with_scales(
	yp: float,
	alpha: float,
	q: float,
	qc: float,
	st1: tuple[int, int, int],
	batch_states,
	incl: float = 0.0,
	ascending: float = 0.0,
	pericenter: float = 0.0,
	lomax: int = B2B_LOMAX_DEFAULT,
	x_q=x_q,
	w_q=w_q,
):
	r"""Sum bound probabilities and signed orbital changes with convergence scales.

	For X_f=(P_{sf},\delta E_{sf}/M_1,\delta L^z_{sf}/(GM_1^2)),
	return (\sum_f X_f,\ \sum_f|X_{f,E}|,\ \sum_f|X_{f,L}|),
	with the triplet unbundled. See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).
	"""
	total_probability = 0.0
	total_energy = 0.0
	total_angular_momentum = 0.0
	total_abs_energy = 0.0
	total_abs_angular_momentum = 0.0
	for i in prange(batch_states.shape[0]):
		st2 = (
			batch_states[i, 0],
			batch_states[i, 1],
			batch_states[i, 2],
		)
		probability, energy, angular_momentum = transfer_components_b2b(
			yp,
			alpha,
			q,
			qc,
			st1,
			st2,
			incl,
			ascending,
			pericenter,
			lomax,
			x_q,
			w_q,
		)
		total_probability += probability
		total_energy += energy
		total_angular_momentum += angular_momentum
		total_abs_energy += abs(energy)
		total_abs_angular_momentum += abs(angular_momentum)
	return (
		total_probability,
		total_energy,
		total_angular_momentum,
		total_abs_energy,
		total_abs_angular_momentum,
	)


def compute_transfer_components_b2b_batch(
	yp: float,
	alpha: float,
	q: float,
	qc: float,
	st1: tuple[int, int, int],
	batch_states,
	incl: float = 0.0,
	ascending: float = 0.0,
	pericenter: float = 0.0,
	lomax: int = B2B_LOMAX_DEFAULT,
	x_q=x_q,
	w_q=w_q,
):
	r"""Return all three transfers summed over supplied bound states.

	Return \sum_{f\in{\cal B}}(P_{sf},\delta E_{sf}/M_1,
	\delta L^z_{sf}/(GM_1^2)) for the supplied batch {\cal B}.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).
	"""
	return _transfer_batch_b2b_with_scales(
		yp,
		alpha,
		q,
		qc,
		st1,
		batch_states,
		incl,
		ascending,
		pericenter,
		lomax,
		x_q,
		w_q,
	)[:3]


def _relative_shell_contribution(shell: float, total: float) -> float:
	r"""Relative shell size r=|S_{\rm shell}|/S_{\rm total} for
	S_{\rm total}>0. For S_{\rm total}\le0, return zero when the
	shell is zero and +\infty otherwise.
	"""
	if total > 0.0:
		return abs(shell) / total
	return 0.0 if shell == 0.0 else float("inf")


def compute_total_transfers_b2b(
	yp: float,
	alpha: float,
	q: float,
	qc: float,
	st1: tuple[int, int, int],
	incl: float = 0.0,
	ascending: float = 0.0,
	pericenter: float = 0.0,
	nmax_initial: int = B2B_N_INITIAL,
	lomax: int = B2B_LOMAX_DEFAULT,
	threshold: float = B2B_REL_THRESHOLD,
	max_n_limit: int = B2B_MAX_N_LIMIT,
	x_q=x_q,
	w_q=w_q,
	verbose: bool = False,
	return_diagnostics: bool = False,
):
	r"""Compute all bound-bound transfers with shared amplitudes.

	Let X_f=(P_{sf},\delta E_{sf}/M_1,\delta L^z_{sf}/(GM_1^2)).
	Return \sum_f X_f across included bound final modes. At each principal
	shell n, the stopping ratios are \sum_{f:n_f=n}|X_{f,i}|/
	\sum_{f:n_f\le n}|X_{f,i}| for each of the three observables.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	Convergence requires three consecutive shells to be small in probability
	and in the absolute energy/angular-momentum weighted sums.  This avoids a
	false convergence decision caused by a single anomalously small shell or by
	cancellation in either signed observable.
	"""
	if nmax_initial < 1:
		raise ValueError("nmax_initial must be positive")
	if max_n_limit < nmax_initial:
		raise ValueError("max_n_limit must be >= nmax_initial")
	if threshold <= 0.0:
		raise ValueError("threshold must be positive")

	initial_states = generate_states(st1, nmax_initial, lomax)
	base = _transfer_batch_b2b_with_scales(
		yp,
		alpha,
		q,
		qc,
		st1,
		initial_states,
		incl,
		ascending,
		pericenter,
		lomax,
		x_q,
		w_q,
	)
	probability, energy, angular_momentum, abs_energy, abs_angular = base
	history = []
	consecutive_small = 0
	converged = False
	n_reached = nmax_initial

	for n_current in range(nmax_initial + 1, max_n_limit + 1):
		states = generate_states_for_n(st1, n_current, lomax)
		if states.size == 0:
			continue
		shell = _transfer_batch_b2b_with_scales(
			yp,
			alpha,
			q,
			qc,
			st1,
			states,
			incl,
			ascending,
			pericenter,
			lomax,
			x_q,
			w_q,
		)
		shell_probability, shell_energy, shell_angular, shell_abs_e, shell_abs_l = shell
		probability += shell_probability
		energy += shell_energy
		angular_momentum += shell_angular
		abs_energy += shell_abs_e
		abs_angular += shell_abs_l
		n_reached = n_current

		rel_probability = _relative_shell_contribution(
			shell_probability, probability
		)
		rel_energy = _relative_shell_contribution(shell_abs_e, abs_energy)
		rel_angular = _relative_shell_contribution(
			shell_abs_l, abs_angular
		)
		shell_small = max(rel_probability, rel_energy, rel_angular) < threshold
		consecutive_small = consecutive_small + 1 if shell_small else 0
		history.append({
			"n": n_current,
			"probability": shell_probability,
			"energy": shell_energy,
			"angular_momentum": shell_angular,
			"relative_probability": rel_probability,
			"relative_abs_energy": rel_energy,
			"relative_abs_angular_momentum": rel_angular,
			"consecutive_small": consecutive_small,
		})
		if verbose:
			print(
				f"n={n_current} rel(P,|E|,|Lz|)="
				f"({rel_probability:.3e}, {rel_energy:.3e}, {rel_angular:.3e})"
			)
		if consecutive_small >= 3:
			converged = True
			break

	diagnostics = {
		"converged": converged,
		"n_reached": n_reached,
		"nmax_initial": nmax_initial,
		"max_n_limit": max_n_limit,
		"threshold": threshold,
		"required_consecutive_small_shells": 3,
		"absolute_energy_sum": abs_energy,
		"absolute_angular_momentum_sum": abs_angular,
		"shell_history": history,
	}
	if verbose and not converged:
		print(
			CYELLOW
			+ f"Warning: reached max n={max_n_limit} without three-shell convergence."
			+ CEND
		)
	result = (probability, energy, angular_momentum)
	if return_diagnostics:
		return (*result, diagnostics)
	return result


@njit(fastmath=True, cache=not __package__)
def transfer_components_b2f_m2shell(
	yp: float,
	alpha: float,
	q: float,
	qc: float,
	st1: tuple[int, int, int],
	rho: float,
	l2: int,
	lomax: int,
	ang_cache,
):
	r"""Return all transfer densities at fixed ``(rho, l2)``.

	At fixed \rho,\ell_f, define B_{sf}=[8q^2y_p^3/(1+q)]
	|\mathcal A_{sf}|^2/(2\pi) for f=(\rho,\ell_f,m_f).
	The amplitude \mathcal A_{sf}=\sum_{\ell_o,m'}C_{\ell_o m'}\mathcal F_{\ell_om'}
	uses coefficients C_{\ell_o m'} in ang_cache and the continuum energy
	E_\rho/\mu=1+\alpha^2\rho^2/2. The returned density per d\rho is
	\sum_{m_f}B_{sf}\big(1,\ q_c(E_s-E_\rho)/\mu,\
	q_c(m_s-m_f)/\alpha\big). The last weight uses angular momentum
	conservation as in the bound case. See arXiv:2609.12052v1,
	Eqs. (S20)–(S24), (S28), (S33)–(S34).
	"""
	n1, l1, m1 = st1
	valid_los = np.zeros(lomax + 1, dtype=np.int32)
	num_valid = 0
	for lo in range(0, lomax + 1):
		if (lo + l1 + l2) % 2 == 0 and abs(l1 - l2) <= lo <= l1 + l2:
			valid_los[num_valid] = lo
			num_valid += 1
	if num_valid == 0:
		return 0.0, 0.0, 0.0

	lut_size = RADIAL_LUT_SIZE
	lut_values = np.zeros((num_valid, lut_size), dtype=np.complex128)
	lut_radii = np.zeros((num_valid, lut_size), dtype=np.float64)
	for i in range(num_valid):
		lo = valid_los[i]
		r_arr, v_arr = radial_LUT_b2f(
			yp, lo, n1, l1, rho, l2, x_max=B2F_XMAX
		)
		lut_radii[i, :] = r_arr
		lut_values[i, :] = v_arr

	chi = chi_saturated(alpha, m1)
	delta_E_over_mu = Enlm_over_mu(st1, alpha, chi) - (
		1.0 + rho**2 * alpha**2 / 2.0
	)
	if delta_E_over_mu >= 0.0:
		return 0.0, 0.0, 0.0
	zz = (
		np.sqrt(yp**3 / (1.0 + q))
		* delta_E_over_mu
		* np.sqrt(2.0)
		/ alpha**2
	)
	prefactor = 8.0 * (q**2 / (1.0 + q)) * yp**3 / (2.0 * PI)
	total_probability = 0.0
	total_energy = 0.0
	total_angular_momentum = 0.0

	for m2 in range(-l2, l2 + 1):
		m2_index = m2 + l2
		sum_out = 0.0 + 0.0j
		for i in range(num_valid):
			lo = valid_los[i]
			sum_in = 0.0 + 0.0j
			for mp in range(-lo, lo + 1):
				coefficient = ang_cache[m2_index, lo, mp + lo]
				if coefficient == 0.0 + 0.0j:
					continue
				flm_value = FF(
					yp,
					zz,
					lo,
					mp,
					lut_radii[i, :],
					lut_values[i, :],
					num_pts=FILON_NUM_PTS_FAST,
				)
				sum_in += coefficient * flm_value
			sum_out += sum_in
		probability = prefactor * np.abs(sum_out) ** 2
		total_probability += probability
		total_energy += qc * delta_E_over_mu * probability
		total_angular_momentum += qc * (m1 - m2) / alpha * probability
	return total_probability, total_energy, total_angular_momentum


@njit(parallel=True, fastmath=True, cache=not __package__)
def _transfer_batch_b2f_with_scales(
	yp: float,
	alpha: float,
	q: float,
	qc: float,
	st1: tuple[int, int, int],
	l2: int,
	lomax: int,
	rhos: np.ndarray,
	weights: np.ndarray,
	incl: float,
	ascending: float,
	pericenter: float,
):
	r"""Integrate one continuum angular shell and return convergence scales.

	Let X_\ell(\rho)=d(P_\ell,\delta E_\ell/M_1,\delta L^z_\ell/(GM_1^2))/d\rho.
	Return (\sum_i w_i X_\ell(\rho_i),\ \sum_i |w_i X_{\ell,E}(\rho_i)|,\
	\sum_i |w_i X_{\ell,L}(\rho_i)|) with the triplet unbundled.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).
	"""
	n1, l1, m1 = st1
	ang_cache = np.zeros(
		(2 * l2 + 1, lomax + 1, 2 * lomax + 1), dtype=np.complex128
	)
	for m2 in range(-l2, l2 + 1):
		m2_index = m2 + l2
		for lo in range(lomax + 1):
			ang_overlap = IOmega(l1, m1, l2, m2, lo, m1 - m2)
			if ang_overlap == 0.0:
				continue
			for mp in range(-lo, lo + 1):
				w_val = Wlm(lo, mp)
				if w_val == 0.0:
					continue
				D_elt = wigner_D_element(
					lo,
					m1 - m2,
					mp,
					ascending - PI / 2.0,
					incl,
					pericenter + PI / 2.0,
				)
				ang_cache[m2_index, lo, mp + lo] = ang_overlap * w_val * D_elt

	total_probability = 0.0
	total_energy = 0.0
	total_angular_momentum = 0.0
	total_abs_energy = 0.0
	total_abs_angular_momentum = 0.0
	for i in prange(rhos.size):
		probability, energy, angular_momentum = transfer_components_b2f_m2shell(
			yp, alpha, q, qc, st1, rhos[i], l2, lomax, ang_cache
		)
		weighted_probability = probability * weights[i]
		weighted_energy = energy * weights[i]
		weighted_angular = angular_momentum * weights[i]
		total_probability += weighted_probability
		total_energy += weighted_energy
		total_angular_momentum += weighted_angular
		total_abs_energy += abs(weighted_energy)
		total_abs_angular_momentum += abs(weighted_angular)
	return (
		total_probability,
		total_energy,
		total_angular_momentum,
		total_abs_energy,
		total_abs_angular_momentum,
	)


def compute_transfer_components_b2f_m2shell(
	yp: float,
	alpha: float,
	q: float,
	qc: float,
	st1: tuple[int, int, int],
	l2: int,
	lomax: int,
	rhos: np.ndarray,
	weights: np.ndarray,
	incl: float,
	ascending: float,
	pericenter: float,
):
	r"""Return all transfers integrated over rho for one continuum shell.

	For X_\ell(\rho)=d(P_\ell,\delta E_\ell/M_1,\delta L^z_\ell/(GM_1^2))/d\rho,
	return the quadrature \sum_i w_i X_\ell(\rho_i).
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).
	"""
	return _transfer_batch_b2f_with_scales(
		yp,
		alpha,
		q,
		qc,
		st1,
		l2,
		lomax,
		rhos,
		weights,
		incl,
		ascending,
		pericenter,
	)[:3]


def compute_total_transfers_b2f(
	yp: float,
	alpha: float,
	q: float,
	qc: float,
	st1: tuple[int, int, int],
	incl: float = 0.0,
	ascending: float = 0.0,
	pericenter: float = 0.0,
	lomax: int = B2F_LOMAX_DEFAULT,
	threshold: float = B2F_REL_THRESHOLD,
	max_rho_pts: int | None = B2F_MAX_RHO_PTS,
	rho_max_cap: float | None = None,
	verbose: bool = False,
	return_diagnostics: bool = False,
):
	r"""Compute all bound-free transfers over the complete finite l2 range.

	With X_\ell(\rho)=d(P_\ell,\delta E_\ell/M_1,\delta L^z_\ell/(GM_1^2))/d\rho,
	return \sum_{\ell=\max(0,\ell_s-\ell_{o,\max})}^{\ell_s+\ell_{o,\max}}
	\sum_i w_i X_\ell(\rho_i), including every shell allowed by the
	multipole cutoff. The continuum grid and cutoff are from get_rho_grid.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).
	"""
	rhos, weights = get_rho_grid(
		yp,
		alpha,
		q,
		st1,
		lomax,
		max_pts=max_rho_pts,
		rho_max_cap=rho_max_cap,
	)
	l1 = st1[1]
	l2_min = max(0, l1 - lomax)
	l2_max = l1 + lomax
	probability = 0.0
	energy = 0.0
	angular_momentum = 0.0
	abs_energy = 0.0
	abs_angular = 0.0
	history = []
	for l2 in range(l2_min, l2_max + 1):
		shell = _transfer_batch_b2f_with_scales(
			yp,
			alpha,
			q,
			qc,
			st1,
			l2,
			lomax,
			rhos,
			weights,
			incl,
			ascending,
			pericenter,
		)
		shell_probability, shell_energy, shell_angular, shell_abs_e, shell_abs_l = shell
		probability += shell_probability
		energy += shell_energy
		angular_momentum += shell_angular
		abs_energy += shell_abs_e
		abs_angular += shell_abs_l
		history.append({
			"l2": l2,
			"probability": shell_probability,
			"energy": shell_energy,
			"angular_momentum": shell_angular,
		})
		if verbose:
			print(
				f"l2={l2} d(P,E,Lz)=({shell_probability:.5e}, "
				f"{shell_energy:.5e}, {shell_angular:.5e})"
			)

	diagnostics = {
		"converged": True,
		"evaluated_full_l2_range": True,
		"l2_min": l2_min,
		"l2_max": l2_max,
		"n_l2_shells": l2_max - l2_min + 1,
		"n_rho_points": int(rhos.size),
		"rho_min": float(rhos[0]) if rhos.size else None,
		"rho_max": float(rhos[-1]) if rhos.size else None,
		"threshold_accepted_for_compatibility": threshold,
		"absolute_energy_sum": abs_energy,
		"absolute_angular_momentum_sum": abs_angular,
		"shell_history": history,
	}
	result = (probability, energy, angular_momentum)
	if return_diagnostics:
		return (*result, diagnostics)
	return result


# Public component APIs retained for compatibility.  Each is a lightweight
# view of the shared-amplitude implementation.


@njit(fastmath=True, cache=not __package__)
def dP_b2b(
	yp,
	alpha,
	q,
	st1,
	st2,
	incl=0.0,
	ascending=0.0,
	pericenter=0.0,
	lomax=B2B_LOMAX_DEFAULT,
	x_q=x_q,
	w_q=w_q,
):
	r"""Return probability for one final bound state.

	P_{sf}=[8q^2y_p^3/(1+q)]|\mathcal A_{sf}|^2.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is dimensionless probability.
	Arguments follow transfer_components_b2b; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians.
	"""
	return transfer_components_b2b(
		yp, alpha, q, 1.0, st1, st2, incl, ascending, pericenter, lomax, x_q, w_q
	)[0]


@njit(fastmath=True, cache=not __package__)
def dE_b2b(
	yp,
	alpha,
	q,
	qc,
	st1,
	st2,
	incl=0.0,
	ascending=0.0,
	pericenter=0.0,
	lomax=B2B_LOMAX_DEFAULT,
	x_q=x_q,
	w_q=w_q,
):
	r"""Return energy for one final bound state.

	\delta E_{sf}/M_1=q_c(E_s-E_f)P_{sf}/\mu.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is signed orbital energy change divided by cloud-host BH mass.
	Arguments follow transfer_components_b2b; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return transfer_components_b2b(
		yp, alpha, q, qc, st1, st2, incl, ascending, pericenter, lomax, x_q, w_q
	)[1]


@njit(fastmath=True, cache=not __package__)
def dLz_b2b(
	yp,
	alpha,
	q,
	qc,
	st1,
	st2,
	incl=0.0,
	ascending=0.0,
	pericenter=0.0,
	lomax=B2B_LOMAX_DEFAULT,
	x_q=x_q,
	w_q=w_q,
):
	r"""Return angular momentum for one final bound state.

	\delta L^z_{sf}/(GM_1^2)=q_c(m_s-m_f)P_{sf}/\alpha.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is signed orbital angular-momentum change in G M_BH**2 units.
	Arguments follow transfer_components_b2b; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return transfer_components_b2b(
		yp, alpha, q, qc, st1, st2, incl, ascending, pericenter, lomax, x_q, w_q
	)[2]


@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dP_b2b_batch(
	yp, alpha, q, st1, batch_states, incl=0.0, ascending=0.0,
	pericenter=0.0, lomax=B2B_LOMAX_DEFAULT, x_q=x_q, w_q=w_q,
):
	r"""Return probability summed over the supplied bound states.

	\sum_{f\in\mathrm{batch}} P_{sf}.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is dimensionless probability.
	Arguments follow _transfer_batch_b2b_with_scales; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians.
	"""
	return _transfer_batch_b2b_with_scales(
		yp, alpha, q, 1.0, st1, batch_states, incl, ascending,
		pericenter, lomax, x_q, w_q,
	)[0]


@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dE_b2b_batch(
	yp, alpha, q, qc, st1, batch_states, incl=0.0, ascending=0.0,
	pericenter=0.0, lomax=B2B_LOMAX_DEFAULT, x_q=x_q, w_q=w_q,
):
	r"""Return energy summed over the supplied bound states.

	\sum_{f\in\mathrm{batch}} \delta E_{sf}/M_1.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is signed orbital energy change divided by cloud-host BH mass.
	Arguments follow _transfer_batch_b2b_with_scales; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return _transfer_batch_b2b_with_scales(
		yp, alpha, q, qc, st1, batch_states, incl, ascending,
		pericenter, lomax, x_q, w_q,
	)[1]


@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dLz_b2b_batch(
	yp, alpha, q, qc, st1, batch_states, incl=0.0, ascending=0.0,
	pericenter=0.0, lomax=B2B_LOMAX_DEFAULT, x_q=x_q, w_q=w_q,
):
	r"""Return angular momentum summed over the supplied bound states.

	\sum_{f\in\mathrm{batch}} \delta L^z_{sf}/(GM_1^2).
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is signed orbital angular-momentum change in G M_BH**2 units.
	Arguments follow _transfer_batch_b2b_with_scales; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return _transfer_batch_b2b_with_scales(
		yp, alpha, q, qc, st1, batch_states, incl, ascending,
		pericenter, lomax, x_q, w_q,
	)[2]


def compute_total_dP_b2b(
	yp, alpha, q, st1, incl=0.0, ascending=0.0, pericenter=0.0,
	nmax_initial=B2B_N_INITIAL, lomax=B2B_LOMAX_DEFAULT,
	threshold=B2B_REL_THRESHOLD, max_n_limit=B2B_MAX_N_LIMIT,
	x_q=x_q, w_q=w_q, verbose=False,
):
	r"""Return probability summed over final modes.

	\sum_{\mathrm{included}\ f} P_{sf}.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is dimensionless probability.
	Arguments follow compute_total_transfers_b2b; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians.
	"""
	return compute_total_transfers_b2b(
		yp, alpha, q, 1.0, st1, incl, ascending, pericenter,
		nmax_initial, lomax, threshold, max_n_limit, x_q, w_q, verbose,
	)[0]


def compute_total_dE_b2b(
	yp, alpha, q, qc, st1, incl=0.0, ascending=0.0, pericenter=0.0,
	nmax_initial=B2B_N_INITIAL, lomax=B2B_LOMAX_DEFAULT,
	threshold=B2B_REL_THRESHOLD, max_n_limit=B2B_MAX_N_LIMIT,
	x_q=x_q, w_q=w_q, verbose=False,
):
	r"""Return energy summed over final modes.

	\sum_{\mathrm{included}\ f} \delta E_{sf}/M_1.
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is signed orbital energy change divided by cloud-host BH mass.
	Arguments follow compute_total_transfers_b2b; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return compute_total_transfers_b2b(
		yp, alpha, q, qc, st1, incl, ascending, pericenter,
		nmax_initial, lomax, threshold, max_n_limit, x_q, w_q, verbose,
	)[1]


def compute_total_dLz_b2b(
	yp, alpha, q, qc, st1, incl=0.0, ascending=0.0, pericenter=0.0,
	nmax_initial=B2B_N_INITIAL, lomax=B2B_LOMAX_DEFAULT,
	threshold=B2B_REL_THRESHOLD, max_n_limit=B2B_MAX_N_LIMIT,
	x_q=x_q, w_q=w_q, verbose=False,
):
	r"""Return angular momentum summed over final modes.

	\sum_{\mathrm{included}\ f} \delta L^z_{sf}/(GM_1^2).
	See arXiv:2609.12052v1, Eqs. (S20), (S24), (S25), (S33).

	The result is signed orbital angular-momentum change in G M_BH**2 units.
	Arguments follow compute_total_transfers_b2b; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return compute_total_transfers_b2b(
		yp, alpha, q, qc, st1, incl, ascending, pericenter,
		nmax_initial, lomax, threshold, max_n_limit, x_q, w_q, verbose,
	)[2]


@njit(fastmath=True, cache=not __package__)
def dP_b2f_m2shell(yp, alpha, q, st1, rho, l2, lomax, ang_cache):
	r"""Return probability per unit continuum rho in one l2 shell.

	dX_{\ell_f}/d\rho=\sum_{m_f} B_{sf}\,[1], with B_{sf}=8q^2y_p^3|\mathcal A_{sf}|^2/[2\pi(1+q)].
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is dimensionless probability per unit continuum rho.
	Arguments follow transfer_components_b2f_m2shell; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians.
	"""
	return transfer_components_b2f_m2shell(
		yp, alpha, q, 1.0, st1, rho, l2, lomax, ang_cache
	)[0]


@njit(fastmath=True, cache=not __package__)
def dE_b2f_m2shell(yp, alpha, q, qc, st1, rho, l2, lomax, ang_cache):
	r"""Return energy per unit continuum rho in one l2 shell.

	dX_{\ell_f}/d\rho=\sum_{m_f} B_{sf}\,[q_c(E_s-E_\rho)/\mu], with B_{sf}=8q^2y_p^3|\mathcal A_{sf}|^2/[2\pi(1+q)].
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is signed orbital energy change divided by cloud-host BH mass per unit
	continuum rho.
	Arguments follow transfer_components_b2f_m2shell; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return transfer_components_b2f_m2shell(
		yp, alpha, q, qc, st1, rho, l2, lomax, ang_cache
	)[1]


@njit(fastmath=True, cache=not __package__)
def dLz_b2f_m2shell(yp, alpha, q, qc, st1, rho, l2, lomax, ang_cache):
	r"""Return angular momentum per unit continuum rho in one l2 shell.

	dX_{\ell_f}/d\rho=\sum_{m_f} B_{sf}\,[q_c(m_s-m_f)/\alpha], with B_{sf}=8q^2y_p^3|\mathcal A_{sf}|^2/[2\pi(1+q)].
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is signed orbital angular-momentum change in G M_BH**2 units per unit
	continuum rho.
	Arguments follow transfer_components_b2f_m2shell; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return transfer_components_b2f_m2shell(
		yp, alpha, q, qc, st1, rho, l2, lomax, ang_cache
	)[2]


@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dP_b2f_m2shell(
	yp, alpha, q, st1, l2, lomax, rhos, weights, incl, ascending, pericenter,
):
	r"""Return probability integrated over the supplied continuum grid.

	X_{\ell_f}\simeq\sum_i w_i[dX_{\ell_f}/d\rho]_{\rho_i},
	where X denotes P_{s,\ell_f}.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is dimensionless probability.
	Arguments follow _transfer_batch_b2f_with_scales; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians.
	"""
	return _transfer_batch_b2f_with_scales(
		yp, alpha, q, 1.0, st1, l2, lomax, rhos, weights,
		incl, ascending, pericenter,
	)[0]


@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dE_b2f_m2shell(
	yp, alpha, q, qc, st1, l2, lomax, rhos, weights,
	incl, ascending, pericenter,
):
	r"""Return energy integrated over the supplied continuum grid.

	X_{\ell_f}\simeq\sum_i w_i[dX_{\ell_f}/d\rho]_{\rho_i},
	where X denotes \delta E_{s,\ell_f}/M_1.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is signed orbital energy change divided by cloud-host BH mass.
	Arguments follow _transfer_batch_b2f_with_scales; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return _transfer_batch_b2f_with_scales(
		yp, alpha, q, qc, st1, l2, lomax, rhos, weights,
		incl, ascending, pericenter,
	)[1]


@njit(parallel=True, fastmath=True, cache=not __package__)
def compute_dLz_b2f_m2shell(
	yp, alpha, q, qc, st1, l2, lomax, rhos, weights,
	incl, ascending, pericenter,
):
	r"""Return angular momentum integrated over the supplied continuum grid.

	X_{\ell_f}\simeq\sum_i w_i[dX_{\ell_f}/d\rho]_{\rho_i},
	where X denotes \delta L^z_{s,\ell_f}/(GM_1^2).
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is signed orbital angular-momentum change in G M_BH**2 units.
	Arguments follow _transfer_batch_b2f_with_scales; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return _transfer_batch_b2f_with_scales(
		yp, alpha, q, qc, st1, l2, lomax, rhos, weights,
		incl, ascending, pericenter,
	)[2]


def compute_total_dP_b2f(
	yp, alpha, q, st1, incl=0.0, ascending=0.0, pericenter=0.0,
	lomax=B2F_LOMAX_DEFAULT, threshold=B2F_REL_THRESHOLD,
	max_rho_pts=B2F_MAX_RHO_PTS, rho_max_cap=None, verbose=False,
):
	r"""Return probability summed over final modes.

	\sum_{\mathrm{included}\ \ell_f}\sum_i w_i
	[dX_{\ell_f}/d\rho]_{\rho_i}, where X denotes P_{s,\ell_f}.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is dimensionless probability.
	Arguments follow compute_total_transfers_b2f; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians.
	"""
	return compute_total_transfers_b2f(
		yp, alpha, q, 1.0, st1, incl, ascending, pericenter, lomax,
		threshold, max_rho_pts, rho_max_cap, verbose,
	)[0]


def compute_total_dE_b2f(
	yp, alpha, q, qc, st1, incl=0.0, ascending=0.0, pericenter=0.0,
	lomax=B2F_LOMAX_DEFAULT, threshold=B2F_REL_THRESHOLD,
	max_rho_pts=B2F_MAX_RHO_PTS, rho_max_cap=None, verbose=False,
):
	r"""Return energy summed over final modes.

	\sum_{\mathrm{included}\ \ell_f}\sum_i w_i
	[dX_{\ell_f}/d\rho]_{\rho_i}, where X denotes \delta E_{s,\ell_f}/M_1.
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is signed orbital energy change divided by cloud-host BH mass.
	Arguments follow compute_total_transfers_b2f; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return compute_total_transfers_b2f(
		yp, alpha, q, qc, st1, incl, ascending, pericenter, lomax,
		threshold, max_rho_pts, rho_max_cap, verbose,
	)[1]


def compute_total_dLz_b2f(
	yp, alpha, q, qc, st1, incl=0.0, ascending=0.0, pericenter=0.0,
	lomax=B2F_LOMAX_DEFAULT, threshold=B2F_REL_THRESHOLD,
	max_rho_pts=B2F_MAX_RHO_PTS, rho_max_cap=None, verbose=False,
):
	r"""Return angular momentum summed over final modes.

	\sum_{\mathrm{included}\ \ell_f}\sum_i w_i
	[dX_{\ell_f}/d\rho]_{\rho_i}, where X denotes \delta L^z_{s,\ell_f}/(GM_1^2).
	See arXiv:2609.12052v1, Eqs. (S24), (S28), (S33)–(S34).

	The result is signed orbital angular-momentum change in G M_BH**2 units.
	Arguments follow compute_total_transfers_b2f; this wrapper selects
	one component of its shared-amplitude result. yp=rp/rB, alpha and q
	are dimensionless, and Euler angles are in radians. Negative energy
	or angular momentum denotes orbital loss to the cloud.
	"""
	return compute_total_transfers_b2f(
		yp, alpha, q, qc, st1, incl, ascending, pericenter, lomax,
		threshold, max_rho_pts, rho_max_cap, verbose,
	)[2]


def dL_GW(yp: float, alpha: float, q: float):
	r"""Quadrupolar GW angular-momentum loss in ``G M_BH**2`` units.

	\delta L_{\rm GW}/(GM_1^2)=-6\pi q^2\alpha^4y_p^{-2}.
	This follows by multiplying the orbit-averaged GW torque of
	arXiv:2305.15460v4, Eq. (2.14), by a Kepler period and taking
	e\to1 at fixed r_p=a(1-e), with c=1.
	"""
	return -6.0 * np.pi * q**2 * alpha**4 / yp**2

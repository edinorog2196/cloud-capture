"""Capture boundaries and gravitational-focusing cross sections.

Used by generate_S to turn tabulated cloud energy losses into speed-dependent
capture responses, with a separate analytic GW-only reference."""

import numpy as np
from scipy.optimize import brentq

if __package__:
    from .encounter_analysis import _sign_change_brackets, read_and_interpolate_cloud
    from .core import dE_GW
else:
    from encounter_analysis import _sign_change_brackets, read_and_interpolate_cloud
    from core import dE_GW

def yp_capture_GW(alpha, q, v):
    r"""Return the dimensionless pericenter at the GW capture boundary.

    For y_p=r_p/r_B and v in units of c,
    y_{p,{\rm GW}}=[(85\pi/(6\sqrt2))\,q(1+q)^{3/2}\alpha^7/v^2]^{2/7}.
    This equates the quadrupole loss in arXiv:1711.09989, Eq. (19),
    to the kinetic term in arXiv:2305.15460v4, Eq. (3.10).

    Parameters:
    alpha (float): Gravitational fine structure constant (GMbh * mu).
    q (float): Mass ratio of the binary.
    v (float): Relative velocity at infinity.

    Returns:
        float | np.ndarray: GW capture pericenter ``yp_GW``.
    """
    return ( 
        (85.0
	* np.pi
	/ (12.0 * np.sqrt(2.0))
	* q**2
	* np.sqrt(1.0 + q)
	* alpha**7)/ (0.5 * q/(1+q) * v**2) )**(2./7.) 

def dE_yp_capture_GW(alpha, q, v):
    r"""Calculate the GW energy dissipated at the GW capture pericenter.

    \delta E_{\rm GW}(y_{p,{\rm GW}})/M_1=-qv^2/[2(1+q)].
    This is the equality in arXiv:2305.15460v4, Eq. (3.10),
    with the signed parabolic loss of arXiv:1711.09989, Eq. (19).

    Parameters:
    alpha (float): Gravitational fine structure constant (GMbh * mu).
    q (float): Mass ratio.
    v (float): Relative velocity.

    Returns:
        float | np.ndarray: GW energy loss evaluated at ``yp_GW``.
    """
    yp_cap = yp_capture_GW(alpha, q, v)
    return dE_GW(yp_cap, alpha, q)

def sigma_capture_over_rg2(yp_capt, v, alpha, q):
    r"""Convert a dimensionless pericenter to a focusing cross section.

    \sigma/r_g^2 = \pi b^2/r_g^2
    =2\pi(1+q)y_{p,{\rm capt}}/(\alpha^2 v^2),
    using the focusing limit in arXiv:2609.12052v1, Eq. (2),
    and treating the supplied boundary as a disk radius in b-space.

    Parameters:
    yp_capt (float): The dimensionless pericenter at capture.
    v (float): Relative velocity.
    alpha (float): Gravitational fine structure constant (GMbh * mu).
    q (float): Mass ratio.

    Returns:
        float | np.ndarray: Capture cross section divided by ``rg^2``.
    """
    rp_over_rg = yp_capt/alpha**2
    b2_over_rg2 = 2 * (1+q) * rp_over_rg / v**2
    return np.pi * b2_over_rg2

def sigma_GW_over_rg2(alpha, q, v):
    r"""Calculate the GW-only capture cross section normalized by rg^2.

    \sigma_{\rm GW}/r_g^2=2\pi[85\pi/(6\sqrt2)]^{2/7}
    q^{2/7}(1+q)^{10/7}v^{-18/7}, with r_g=GM_1 and c=1.
    See arXiv:2305.15460v4, Eq. (3.1).

    Args:
        alpha (float): Gravitational fine-structure constant.
        q (float | np.ndarray): Binary mass ratio ``M2/M1``.
        v (float): Relative velocity in units of the speed of light.

    Returns:
        float | np.ndarray: GW-only capture cross section divided by the primary gravitational radius squared.
    """
    return sigma_capture_over_rg2(yp_capture_GW(alpha, q, v), v, alpha, q)

def _captured_pericenter_width(cloud_energy, alpha, q, v):
    r"""Return \int_0^\infty dy_p\,\boldsymbol{1}_{F(y_p)<0} for one orientation.

    F=qv^2/[2(1+q)]+(\delta E_{\rm GW}+\delta E_c)/M_1.
    Bracket on a logarithmic mesh, refine every sign-changing boundary and
    sum the lengths of the negative-energy intervals. At the inner end GW
    focusing gives a captured disk, while the outer end is unbound.
    This is the pericenter integral of arXiv:2609.12052v1, Eq. (4).
    """
    kinetic = q * v**2 / (2 * (1 + q))

    def balance(yp):
        r"""Return F(y_p)=qv^2/[2(1+q)]+(\delta E_{\rm GW}+\delta E_c)/M_1.

        The capture condition F<0 is arXiv:2305.15460v4, Eq. (3.10).
        """
        return kinetic + dE_GW(yp, alpha, q) + cloud_energy(yp)

    gw_boundary = yp_capture_GW(alpha, q, v)
    lo, hi = min(1e-3, gw_boundary / 2.0), max(1e3, 2.0 * gw_boundary)
    for _ in range(64):
        if balance(lo) < 0.0 < balance(hi):
            break
        if balance(lo) >= 0.0:
            lo /= 2.0
        if balance(hi) <= 0.0:
            hi *= 2.0
    else:
        raise ValueError("Could not bracket the inner captured and outer unbound limits.")

    grid = np.geomspace(lo, hi, 1000)
    values = balance(grid)
    if not np.all(np.isfinite(values)):
        raise ValueError("Nonfinite capture energy on the pericenter grid.")
    roots = [brentq(balance, left, right) for left, right in _sign_change_brackets(values, grid)]
    boundaries = [0.0, *roots, hi]
    return sum(
        right - left
        for left, right in zip(boundaries, boundaries[1:])
        if right > left and balance((left + right) / 2) < 0.0
    )


def find_sigma_capture_over_rg2(
    q,
    alpha,
    v,
    results_dir_name=None,
    cloud_state=(2, 1, 1),
):
    r"""Return the total gravitational-focusing capture area per inclination.

    The captured intervals [a_i,b_i] satisfy F(y_p)<0, for
    F=qv^2/[2(1+q)]+[\delta E_{\rm GW}(y_p)+\delta E_c(y_p)]/M_1.
    Integrating arXiv:2609.12052v1, Eq. (4), gives
    \sigma/r_g^2=[2\pi(1+q)/(\alpha^2v^2)]\sum_i(b_i-a_i).
    For angular bundles, average the resolved areas with equal weight
    over the stored pericenter angles at each inclination. The effect
    of disconnected intervals is discussed after Eq. (3.12) of
    arXiv:2305.15460v4.

    Parameters:
    q (float): Mass ratio.
    alpha (float): Gravitational fine structure constant (GMbh * mu).
    v (float): Relative velocity.
    results_dir_name (str, optional): Name of the results directory.
    cloud_state (tuple, optional): Initial hydrogenic cloud state.

    Returns:
        list[float]: Capture cross section divided by ``rg^2`` for each
        available inclination.
    """
    if not all(np.isfinite(value) and value > 0.0 for value in (q, alpha, v)):
        raise ValueError("q, alpha, and v must be finite and strictly positive.")
    cloud_curves = read_and_interpolate_cloud(
        q,
        alpha,
        cloud_state=cloud_state,
        results_dir_name=results_dir_name,
    )
    sigmas = []
    for row in cloud_curves:
        angles = (row,) if callable(row) else row
        widths = [_captured_pericenter_width(curve, alpha, q, v) for curve in angles]
        sigmas.append(float(sigma_capture_over_rg2(np.mean(widths), v, alpha, q)))
    return sigmas

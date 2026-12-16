"""User-facing high-level API built on :mod:`cloud_capture.core`.

These helpers are intentionally light: they convert typed configuration
objects into calls to the low-level implementation exposed via the
submodules :mod:`cloud_capture.encounter_api.b2b` and
:mod:`cloud_capture.encounter_api.b2f`, which delegate to
:mod:`cloud_capture.core`.
"""

from __future__ import annotations

from typing import Dict, Any

import numpy as np

from .config import EncounterConfig
from .settings import get_settings
from . import b2b, b2f


def run_b2b_capture(cfg: EncounterConfig) -> float:
    r"""Compute total bound-bound energy transfer for a single encounter.

    \delta E_{\rm b}/M_1 = q_c\sum_f (E_s-E_f)P_{sf}/\mu
    over the retained bound states. See arXiv:2609.12052v1, Eq. (S25).

    Parameters
    ----------
    cfg
        Encounter configuration including physical parameters, orientation
        angles, multipole truncation and numerical mode.

    Returns
    -------
    float
        Signed orbital energy change :math:`\Delta E/M_{\rm BH}` from
        bound-state transitions; negative values correspond to orbital loss.
    """

    st1 = cfg.state.as_tuple()
    lomax = cfg.lomax if cfg.lomax is not None else b2b.B2B_LOMAX_DEFAULT
    num = get_settings(cfg.mode)

    return b2b.compute_total_dE_b2b(
        yp=cfg.yp,
        alpha=cfg.alpha,
        q=cfg.q,
        qc=cfg.qc,
        st1=st1,
        incl=cfg.incl,
        ascending=cfg.ascending,
        pericenter=cfg.pericenter,
        nmax_initial=num.b2b_n_initial,
        lomax=lomax,
        threshold=num.b2b_rel_threshold,
        max_n_limit=num.b2b_max_n_limit,
        x_q=b2b.x_q,
        w_q=b2b.w_q,
        verbose=cfg.verbose,
    )


def run_b2f_capture(cfg: EncounterConfig) -> float:
    r"""Compute total bound-free (ionization) energy transfer.

    \delta E_{\rm u}/M_1 =
    q_c\int d\rho/(2\pi)\sum_{\ell_f,m_f}
    [(E_s-E_\rho)/\mu]P_{s,\rho\ell_fm_f},
    where \rho=kr_B, E_\rho/\mu=1+\alpha^2\rho^2/2 and
    P_{s,\rho\ell_fm_f} is the dimensionless continuum probability density
    with measure d\rho/(2\pi). The output is the signed orbital energy
    change per cloud-host BH mass M_1, with negative values denoting
    orbital loss. The quadrature uses the configured finite continuum grid.
    See arXiv:2609.12052v1, Eq. (S28).
    """

    st1 = cfg.state.as_tuple()
    lomax = cfg.lomax if cfg.lomax is not None else b2f.B2F_LOMAX_DEFAULT
    num = get_settings(cfg.mode)

    return b2f.compute_total_dE_b2f(
        yp=cfg.yp,
        alpha=cfg.alpha,
        q=cfg.q,
        qc=cfg.qc,
        st1=st1,
        incl=cfg.incl,
        ascending=cfg.ascending,
        pericenter=cfg.pericenter,
        lomax=lomax,
        threshold=num.b2f_rel_threshold,
        max_rho_pts=num.b2f_max_rho_pts,
        rho_max_cap=num.b2f_rho_max_cap,
        verbose=cfg.verbose,
    )


def summarize_run(yp_grid, energies, kind: str) -> Dict[str, Any]:
    r"""Small helper to package results for plotting/analysis.

    Parameters
    ----------
    yp_grid
        1D array of pericenter values.
    energies
        1D array of corresponding :math:`\Delta E` values.
    kind
        Label describing the run (e.g. "b2b" or "b2f").
    """

    yp_arr = np.asarray(yp_grid)
    e_arr = np.asarray(energies)

    return {
        "kind": kind,
        "yp_min": float(yp_arr.min()),
        "yp_max": float(yp_arr.max()),
        "n_points": int(yp_arr.size),
        "E_min": float(e_arr.min()),
        "E_max": float(e_arr.max()),
    }

"""Saddle-point accelerated bound-free benchmarking helpers."""

from __future__ import annotations

from time import perf_counter
from typing import Iterable

import numpy as np
import pandas as pd

from . import b2f


SaddleGridConfig = b2f.SaddleGridConfig
rho_saddle_estimate = b2f.rho_saddle_estimate
get_rho_grid_saddle = b2f.get_rho_grid_saddle
compute_total_dE_b2f_saddle = b2f.compute_total_dE_b2f_saddle


def benchmark_b2f_curve(
    yp_values: Iterable[float],
    *,
    alpha: float,
    q: float,
    qc: float,
    st1: tuple[int, int, int],
    lomax: int = b2f.B2F_LOMAX_DEFAULT,
    baseline_max_rho_pts: int | None = b2f.B2F_MAX_RHO_PTS,
    saddle_cfg: SaddleGridConfig | None = None,
) -> pd.DataFrame:
    r"""Compute baseline vs saddle curves and timing diagnostics.

    Compare two quadratures of \delta E_{\rm u}/M_1 =
    q_c\int d\rho/(2\pi)\sum_{\ell_f,m_f}(E_s-E_\rho)P_{sf}/\mu
    from arXiv:2609.12052v1, Eq. (S28). For each pericenter the
    relative error is |\delta E_{\rm saddle}/\delta E_{\rm ref}-1|
    when the reference is nonzero, and the speedup is
    t_{\rm ref}/\max(t_{\rm saddle},10^{-12}\,{\rm s}).
    """

    rows: list[dict[str, float]] = []

    for yp in yp_values:
        t0 = perf_counter()
        dE_ref = b2f.compute_total_dE_b2f(
            yp=yp,
            alpha=alpha,
            q=q,
            qc=qc,
            st1=st1,
            lomax=lomax,
            max_rho_pts=baseline_max_rho_pts,
            verbose=False,
        )
        t1 = perf_counter()

        dE_fast = compute_total_dE_b2f_saddle(
            yp=yp,
            alpha=alpha,
            q=q,
            qc=qc,
            st1=st1,
            lomax=lomax,
            saddle_cfg=saddle_cfg,
            verbose=False,
        )
        t2 = perf_counter()

        rp_over_rg = yp / alpha**2
        rel_err = np.nan
        if abs(dE_ref) > 0.0:
            rel_err = abs((dE_fast - dE_ref) / dE_ref)

        speedup = (t1 - t0) / max(t2 - t1, 1e-12)

        rows.append(
            {
                "yp": float(yp),
                "rp_over_Rg": float(rp_over_rg),
                "dE_b2f_baseline": float(dE_ref),
                "dE_b2f_saddle": float(dE_fast),
                "rel_err": float(rel_err),
                "time_baseline_s": float(t1 - t0),
                "time_saddle_s": float(t2 - t1),
                "speedup": float(speedup),
            }
        )

    return pd.DataFrame(rows)


def benchmark_curve_b2f(
    rp_over_Rg_values: Iterable[float],
    *,
    alpha: float,
    q: float,
    qc: float,
    st1: tuple[int, int, int],
    lomax: int = b2f.B2F_LOMAX_DEFAULT,
    baseline_max_rho_pts: int | None = b2f.B2F_MAX_RHO_PTS,
    saddle_cfg: SaddleGridConfig | None = None,
) -> pd.DataFrame:
    r"""Compatibility wrapper: benchmark using rp/Rg inputs directly.

    y_p=r_p/r_B=\alpha^2(r_p/R_g), with R_g=GM_1 and
    r_B=R_g/\alpha^2 in geometric units. These scales are defined
    around Eq. (1) of arXiv:2609.12052v1.
    Compare two quadratures of \delta E_{\rm u}/M_1 =
    q_c\int d\rho/(2\pi)\sum_{\ell_f,m_f}(E_s-E_\rho)P_{sf}/\mu
    from arXiv:2609.12052v1, Eq. (S28). For each pericenter the
    relative error is |\delta E_{\rm saddle}/\delta E_{\rm ref}-1|
    when the reference is nonzero, and the speedup is
    t_{\rm ref}/\max(t_{\rm saddle},10^{-12}\,{\rm s}).
    """

    rp_grid = np.asarray(list(rp_over_Rg_values), dtype=float)
    yp_grid = rp_grid * alpha**2
    df = benchmark_b2f_curve(
        yp_grid,
        alpha=alpha,
        q=q,
        qc=qc,
        st1=st1,
        lomax=lomax,
        baseline_max_rho_pts=baseline_max_rho_pts,
        saddle_cfg=saddle_cfg,
    )
    return df


def benchmark_b2f_curve_adaptive(
    yp_values: Iterable[float],
    *,
    alpha: float,
    q: float,
    qc: float,
    st1: tuple[int, int, int],
    lomax: int = b2f.B2F_LOMAX_DEFAULT,
    baseline_max_rho_pts: int | None = b2f.B2F_MAX_RHO_PTS,
    default_cfg: SaddleGridConfig | None = None,
    spike_cfg: SaddleGridConfig | None = None,
    rp_center: float = 200.0,
    rp_halfwidth: float = 15.0,
) -> pd.DataFrame:
    r"""Compute baseline vs saddle curve with adaptive saddle config switching.

    Compare two quadratures of \delta E_{\rm u}/M_1 =
    q_c\int d\rho/(2\pi)\sum_{\ell_f,m_f}(E_s-E_\rho)P_{sf}/\mu
    from arXiv:2609.12052v1, Eq. (S28). For each pericenter the
    relative error is |\delta E_{\rm saddle}/\delta E_{\rm ref}-1|
    when the reference is nonzero, and the speedup is
    t_{\rm ref}/\max(t_{\rm saddle},10^{-12}\,{\rm s}).

    Uses ``default_cfg`` globally and switches to ``spike_cfg`` when
    ``abs(rp_over_Rg - rp_center) <= rp_halfwidth``.
    """

    default_cfg = default_cfg if default_cfg is not None else SaddleGridConfig()
    spike_cfg = (
        spike_cfg
        if spike_cfg is not None
        else SaddleGridConfig(
            n_core_points=17,
            spread_fraction=0.85,
            include_endpoints=True,
            n_global_points=9,
        )
    )

    rows: list[dict[str, float | str]] = []

    for yp in yp_values:
        rp_over_rg = float(yp) / alpha**2
        use_spike = abs(rp_over_rg - rp_center) <= rp_halfwidth
        cfg = spike_cfg if use_spike else default_cfg
        cfg_label = (
            f"n{cfg.n_core_points}-s{cfg.spread_fraction:.2f}-g{cfg.n_global_points}"
        )

        t0 = perf_counter()
        dE_ref = b2f.compute_total_dE_b2f(
            yp=yp,
            alpha=alpha,
            q=q,
            qc=qc,
            st1=st1,
            lomax=lomax,
            max_rho_pts=baseline_max_rho_pts,
            verbose=False,
        )
        t1 = perf_counter()

        dE_fast = compute_total_dE_b2f_saddle(
            yp=yp,
            alpha=alpha,
            q=q,
            qc=qc,
            st1=st1,
            lomax=lomax,
            saddle_cfg=cfg,
            verbose=False,
        )
        t2 = perf_counter()

        rel_err = np.nan
        if abs(dE_ref) > 0.0:
            rel_err = abs((dE_fast - dE_ref) / dE_ref)

        speedup = (t1 - t0) / max(t2 - t1, 1e-12)

        rows.append(
            {
                "yp": float(yp),
                "rp_over_Rg": float(rp_over_rg),
                "dE_b2f_baseline": float(dE_ref),
                "dE_b2f_saddle": float(dE_fast),
                "rel_err": float(rel_err),
                "time_baseline_s": float(t1 - t0),
                "time_saddle_s": float(t2 - t1),
                "speedup": float(speedup),
                "cfg_label": cfg_label,
                "cfg_region": "spike" if use_spike else "default",
            }
        )

    return pd.DataFrame(rows)

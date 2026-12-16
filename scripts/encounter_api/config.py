"""Configuration objects and enums for high-level capture APIs.

These are thin, typed frontends on top of the low-level functions in
:mod:`cloud_capture.core`, designed so that notebooks and scripts can pass a
single config object rather than many positional arguments.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Tuple, Any


class Mode(Enum):
    """Numerical mode controlling speed/accuracy tradeoffs."""

    FAST = auto()
    ACCURATE = auto()


@dataclass(frozen=True)
class State:
    r"""Quantum numbers of a hydrogenic bound state.

    \psi_{n\ell m}(r,\theta,\phi)=R_{n\ell}(r)Y_{\ell m}(\theta,\phi)
    for n\ge1, 0\le\ell<n and |m|\le\ell.
    See arXiv:2609.12052v1, Eqs. (S6) and (S8).
    """

    n: int
    l: int
    m: int

    def as_tuple(self) -> Tuple[int, int, int]:
        r"""Return (n,\ell,m) in the order used for \psi_{n\ell m}.

        See arXiv:2609.12052v1, Eq. (S6).
        """
        return (self.n, self.l, self.m)


@dataclass
class EncounterConfig:
    r"""High-level configuration for a tidal encounter.

    Specify the pericenter as y_p=r_p/r_B or r_p/R_g=y_p/\alpha^2.
    The radius definitions and \alpha=GM_1\mu use arXiv:2609.12052v1,
    Eq. (1) and its surrounding text. The orbit uses q=M_2/M_1,
    q_c=M_c/M_1 and the angles (\Omega,\iota,\omega) of Eq. (S18).
    """

    alpha: float
    q: float
    qc: float
    state: State

    # Pericenter: specify exactly one of these
    yp: float | None = None
    rp_over_Rg: float | None = None

    incl: float = 0.0
    ascending: float = 0.0
    pericenter: float = 0.0

    lomax: int | None = None
    mode: Mode = Mode.ACCURATE
    verbose: bool = False

    def __post_init__(self) -> None:
        r"""Resolve yp / rp_over_Rg and enforce that one (and only one) is set.

        y_p=r_p/r_B=\alpha^2(r_p/R_g), with R_g=GM_1 and
        r_B=R_g/\alpha^2 in geometric units. These scales are defined
        around Eq. (1) of arXiv:2609.12052v1.
        """

        has_yp = self.yp is not None
        has_rp = self.rp_over_Rg is not None

        if has_yp == has_rp:
            # Either both provided or neither provided
            raise ValueError("EncounterConfig: provide exactly one of yp or rp_over_Rg.")

        if not has_yp:
            # Compute yp from rp_over_Rg
            self.yp = float(self.rp_over_Rg) * self.alpha**2
        elif not has_rp:
            # Compute rp_over_Rg from yp
            self.rp_over_Rg = self.yp / self.alpha**2

    @classmethod
    def from_rp_over_Rg(
        cls,
        rp_over_Rg: float,
        *,
        alpha: float,
        **kwargs: Any,
    ) -> "EncounterConfig":
        r"""Build a config from `r_p / R_g` instead of `y_p`.

        y_p=r_p/r_B=\alpha^2(r_p/R_g), with R_g=GM_1 and
        r_B=R_g/\alpha^2 in geometric units. These scales are defined
        around Eq. (1) of arXiv:2609.12052v1.

        This is a small convenience wrapper around the main constructor,
        filling the ``rp_over_Rg`` keyword and letting ``__post_init__``
        derive ``yp``.
        """

        return cls(yp=None, alpha=alpha, rp_over_Rg=rp_over_Rg, **kwargs)

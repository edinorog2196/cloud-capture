"""Read the optional empirical spin and detector-noise inputs to rate calculations."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np


def load_gwtc5_spin_distribution(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Return the spin grid, normalized PDF, CDF and SHA-256 of the source bytes.

    The empirical prior is used in Khalaf et al. (arXiv:2609.12052v1),
    Sec. V.4 and Eq. (S54). Each CSV row gives a spin and its differential
    rate. Trapezoids integrate the linearly interpolated rate exactly.
    """
    payload = Path(path).read_bytes()
    data = np.loadtxt(BytesIO(payload), delimiter=",")
    if data.ndim != 2 or data.shape[1] != 2 or data.shape[0] < 2:
        raise ValueError(f"GWTC-5 spin table needs at least two x,p(x) rows: {path}")
    spin = np.ascontiguousarray(data[:, 0])
    density = np.ascontiguousarray(data[:, 1])
    widths = np.diff(spin)
    if (
        not np.all(np.isfinite(spin))
        or not np.all(np.isfinite(density))
        or np.any(widths <= 0.0)
        or np.any(density < 0.0)
    ):
        raise ValueError(
            f"GWTC-5 spin table needs finite, increasing spins and nonnegative densities: {path}"
        )
    trapezoid = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    normalization = trapezoid(density, spin)
    if not np.isfinite(normalization) or normalization <= 0.0:
        raise ValueError(f"GWTC-5 spin table has nonpositive normalization: {path}")
    density = density / normalization
    cdf = np.zeros_like(spin)
    cdf[1:] = np.cumsum(0.5 * (density[:-1] + density[1:]) * widths)
    cdf[-1] = 1.0
    return spin, density, cdf, sha256(payload).hexdigest()


def load_detector_asd(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read valid frequency [Hz] and amplitude [Hz^-1/2] from an ASD file."""
    delimiter = "," if path.suffix.lower() == ".csv" else None
    data = np.loadtxt(path, delimiter=delimiter)
    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(f"Unexpected detector sensitivity table shape in {path}: {data.shape}")
    frequency = np.asarray(data[:, 0], dtype=np.float64)
    strain_asd = np.asarray(data[:, 1], dtype=np.float64)
    mask = (
        np.isfinite(frequency)
        & np.isfinite(strain_asd)
        & (frequency > 0.0)
        & (strain_asd > 0.0)
    )
    frequency = frequency[mask]
    strain_asd = strain_asd[mask]
    order = np.argsort(frequency)
    frequency = frequency[order]
    if len(frequency) < 2 or np.any(np.diff(frequency) <= 0.0):
        raise ValueError(f"Detector sensitivity table needs at least two distinct frequencies: {path}")
    return np.ascontiguousarray(frequency), np.ascontiguousarray(strain_asd[order])

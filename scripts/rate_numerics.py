"""Normalized population factors and relative-speed integration for capture rates."""

import math

import numpy as np
from numba import njit


# A symmetric fourth-power map removes the fractional-power endpoint cusps.
# Precompute its Jacobian so each velocity evaluation only does weighted sums.
_nodes, _weights = np.polynomial.legendre.leggauss(64)
_t = (_nodes + 1.0) / 2.0
_denominator = _t**4 + (1.0 - _t)**4
_VELOCITY_NODES = _t**4 / _denominator
_VELOCITY_WEIGHTS = (_weights / 2.0 * 4.0 * _t**3 * (1.0 - _t)**3
                     / _denominator**2)


@njit(cache=not __package__)
def _log_exprel(value):
    """log(expm1(value)/value), continuously defined at zero."""
    if abs(value) < 1e-5:
        return value / 2.0 + value**2 / 24.0 - value**4 / 2880.0
    if value > 50.0:
        return value + math.log1p(-math.exp(-value)) - math.log(value)
    return math.log(math.expm1(value) / value)


@njit(cache=not __package__)
def bh_mass_pdf(mass, beta, mass_min, mass_max):
    """Truncated unit mass PDF, stable through beta=1; masses share one unit.

    On [a,b], F(m) = m^(-beta) / integral_a^b x^(-beta) dx; F = 0 outside.
    At beta = 1 this gives 1 / [m ln(b/a)], the normalized limit of
    Khalaf et al. (arXiv:2609.12052v1), Eq. (S44).
    """
    if not (math.isfinite(beta) and 0.0 < mass_min < mass_max
            and math.isfinite(mass_min) and math.isfinite(mass_max)):
        raise ValueError("Require finite beta and 0 < mass_min < mass_max")
    if not math.isfinite(mass) or mass < mass_min or mass > mass_max:
        return 0.0
    log_range = math.log(mass_max / mass_min)
    return math.exp(-math.log(mass_min) - math.log(log_range)
                    - _log_exprel((1.0 - beta) * log_range)
                    - beta * math.log(mass / mass_min))


@njit(cache=not __package__)
def velocity_normalization(alpha):
    """Normalize (1-vbar^2)^(alpha-3/2) with the measure d^3 vbar.

    C_v = Gamma(alpha+1) / [pi^(3/2) Gamma(alpha-1/2)] for alpha > 1/2.
    Then integral_(|u|<1) C_v (1-u^2)^(alpha-3/2) d^3u = 1, with u = v/v_esc.
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S42), (S46).
    """
    if not math.isfinite(alpha) or alpha <= 0.5:
        raise ValueError("The velocity density requires finite alpha > 1/2")
    return math.exp(math.lgamma(alpha + 1.0)
                    - 1.5 * math.log(math.pi) - math.lgamma(alpha - 0.5))


@njit(cache=not __package__)
def radial_normalization(alpha, radius_min, radius_max):
    """Normalize r^-alpha on its own spherical shell, including alpha=3.

    C_r^(-1) = 4 pi integral_(r_min)^(r_max) r^(2-alpha) dr.
    At alpha = 3, C_r = 1/[4 pi ln(r_max/r_min)]. Each mass species uses its
    own inner cutoff. Khalaf et al. (arXiv:2609.12052v1), Eqs. (S41), (S45).
    """
    if not (math.isfinite(alpha) and 0.0 < radius_min < radius_max
            and math.isfinite(radius_min) and math.isfinite(radius_max)):
        raise ValueError("Require finite alpha and 0 < radius_min < radius_max")
    exponent = 3.0 - alpha
    log_range = math.log(radius_max / radius_min)
    return math.exp(-math.log(4.0 * math.pi) - exponent * math.log(radius_min)
                    - math.log(log_range) - _log_exprel(exponent * log_range))


@njit(cache=not __package__)
def relative_speed_kernel(speed, p1, p2):
    """Unnormalized relative-speed convolution on [0,2] for p1,p2 >= 0.

    For 0 < u < 2, U(u) = 4 pi^2 u/(1+p2) times the integral from
    u-1 to 1 of x (1-x^2)^p1 [1-(x-u)^2]^(1+p2) dx; U = 0 outside.
    Here u = w/v_esc. Khalaf et al. (arXiv:2609.12052v1), Eqs. (S48)-(S49).

    The signed-x convolution is split into two positive-domain integrals.
    expm1/log1p evaluate the difference of nearby powers without losing the
    small-speed limit. The symmetric canonical order makes exchanging the two
    populations use identical quadrature, rather than two approximate results.
    """
    if not (math.isfinite(p1) and math.isfinite(p2) and p1 >= 0.0 and p2 >= 0.0):
        raise ValueError("The capture velocity convolution requires p1,p2 >= 0")
    if not math.isfinite(speed) or speed <= 0.0 or speed >= 2.0:
        return 0.0
    if p1 < p2:
        p1, p2 = p2, p1
    power = p2 + 1.0
    integral = 0.0
    if speed < 1.0:
        split = 1.0 - speed
        for index in range(len(_VELOCITY_NODES)):
            x = split * (1.0 - _VELOCITY_NODES[index])
            a = (1.0 - x + speed) * (1.0 + x - speed)
            fraction = min(1.0, 4.0 * x * speed / a)
            difference = a**power
            if fraction < 1.0:
                difference *= -math.expm1(power * math.log1p(-fraction))
            integral += (_VELOCITY_WEIGHTS[index] * split
                         * x * ((1.0 - x) * (1.0 + x))**p1 * difference)
        width = speed
    else:
        width = 2.0 - speed
    for index in range(len(_VELOCITY_NODES)):
        delta = width * _VELOCITY_NODES[index]
        x = 1.0 - delta
        a = (delta + speed) * ((2.0 - speed) - delta)
        integral += (_VELOCITY_WEIGHTS[index] * width
                     * x * (delta * (2.0 - delta))**p1
                     * max(0.0, a)**power)
    return 4.0 * math.pi**2 * speed / power * integral


@njit(cache=not __package__)
def relative_speed_pdf(speed, p1, p2):
    """Unit relative-speed PDF for two independent isotropic velocity vectors.

    P(u) = C_v(3/2+p1) C_v(3/2+p2) U(u), u = |v1-v2|/v_esc.
    U is the convolution on [0,2] in Khalaf et al. (arXiv:2609.12052v1),
    Eqs. (S48)-(S49); the unit normalization uses Eq. (S46).
    """
    return (velocity_normalization(1.5 + p1) * velocity_normalization(1.5 + p2)
            * relative_speed_kernel(speed, p1, p2))


from numba import prange
@njit(parallel=True)
def seed_monte_carlo(seed):
    # Seed the worker that runs the parallel Monte Carlo kernel.
    r"""Seed NumPy RNG state on the Numba worker used by the benchmark kernels.

    Use with a single Numba thread for reproducible timing/comparison runs;
    this helper does not promise reproducibility across arbitrary thread counts."""
    for _ in prange(1):
        np.random.seed(seed)


def histogram_sampling_diagnostics(samples, quantity, edges, weight_field="merger_weight"):
    """Per-bin MC errors and weight concentration, for equal independent batches.

    In bin j of width Delta Q_j, dR/dQ = mean_b [sum_(i in b,j) w_i
    / (N_b Delta Q_j)], where N_b is the full draw count in batch b.
    N_eff,j = (sum_i w_i)^2/sum_i w_i^2 for positive, valid bin weights.
    These are catalog diagnostics. The intrinsic and detected weights
    estimate the rate integrals of Khalaf et al. (arXiv:2609.12052v1),
    Eqs. (S58) and (S65), respectively.

    Weights are integral contributions before division by the total draw count.
    The batch estimator also applies to stratified draws when each batch contains
    a complete independent stratification. ESS is a weight-concentration
    diagnostic, not a replacement for that batch error estimator.
    """
    values = np.asarray(samples[quantity])
    weights = np.asarray(samples[weight_field])
    batch_id = np.asarray(samples["batch_id"])
    ids, sizes = np.unique(batch_id, return_counts=True)
    if len(ids) < 2 or np.any(sizes != sizes[0]):
        raise ValueError("At least two equally sized batches are required")
    valid = (np.asarray(samples["valid"], dtype=bool) & np.isfinite(values)
             & np.isfinite(weights) & (weights > 0))
    edges = np.asarray(edges, dtype=float)
    if np.any(np.diff(edges) <= 0):
        raise ValueError("Histogram edges must increase")
    batch_rates = np.array([
        np.histogram(values[valid & (batch_id == bid)], edges,
                     weights=weights[valid & (batch_id == bid)])[0] / sizes[0]
        for bid in ids
    ]) / np.diff(edges)
    rate = batch_rates.mean(axis=0)
    stderr = batch_rates.std(axis=0, ddof=1) / np.sqrt(len(ids))
    sumw = np.histogram(values[valid], edges, weights=weights[valid])[0]
    sumw2 = np.histogram(values[valid], edges, weights=weights[valid]**2)[0]
    return dict(
        edges=edges, rate=rate, stderr=stderr,
        relative_stderr=np.divide(stderr, rate, out=np.full_like(rate, np.nan), where=rate > 0),
        effective_samples=np.divide(sumw**2, sumw2, out=np.zeros_like(sumw), where=sumw2 > 0),
    )


def benchmark_detection_samplers(
    parameters, tables, output_dir, *,
    methods=(("original", 1_000_000, 0), ("importance4", 1_000_000, 4),
             ("importance8", 240_000, 8)),
    seeds=(12345, 23456), n_batches=20,
):
    """Compare warmed single-thread detector estimators and verify catalog sums.

    Each method is (name, total draws, velocity nodes); zero nodes selects the
    legacy sampler. Pass loaded tables separately from JSON-safe physical
    parameters. First-seed catalogs and a compact JSON report are saved for
    plotting with plot_sample_distributions. Timing excludes compilation, disk
    writes and diagnostics, but includes returning the catalog. Methods are
    sequential so they do not compete for CPU during the timing comparison.
    """
    import json
    from pathlib import Path
    from time import perf_counter
    from numba import get_num_threads, set_num_threads
    if __package__:
        from .fast_rates import detection_rate_tot_legacy, detection_rate_tot
    else:
        from fast_rates import detection_rate_tot_legacy, detection_rate_tot

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    fields = ("rate", "rate_merger", "q_lt03_rate", "m1_gt50_rate",
              "m1_gt50_q_lt03_rate", "eccentric_rate")
    report = dict(parameters=parameters, n_batches=n_batches, threads=1, rows=[])
    previous_threads = get_num_threads()
    try:
        set_num_threads(1)
        for name, draws, nodes in methods:
            evaluator = detection_rate_tot_legacy if nodes == 0 else detection_rate_tot
            controls = {} if nodes == 0 else dict(velocity_nodes=nodes)
            evaluator(n=200, n_batches=2, return_samples=True,
                      **parameters, **tables, **controls)
            for seed in seeds:
                seed_monte_carlo(seed)
                start = perf_counter()
                estimate, samples = evaluator(
                    n=draws, n_batches=n_batches, return_samples=True,
                    **parameters, **tables, **controls)
                elapsed = perf_counter() - start
                row = dict(method=name, n=draws, nodes=nodes, seed=seed, seconds=elapsed,
                           mean={f: getattr(estimate.mean, f) for f in fields},
                           stderr={f: getattr(estimate.stderr, f) for f in fields})
                valid = samples["valid"]
                weight = np.where(valid, samples["detection_weight"], 0.)
                np.testing.assert_allclose(
                    weight, np.where(valid, samples["merger_weight"]
                                     * samples["detection_volume_Mpc3"], 0.), rtol=2e-12)
                selections = (
                    ("rate", weight, valid),
                    ("rate_merger", samples["merger_weight"], valid),
                    ("q_lt03_rate", weight, samples["q"] < .3),
                    ("m1_gt50_rate", weight, samples["M1"] > 50),
                    ("m1_gt50_q_lt03_rate", weight,
                     (samples["M1"] > 50) & (samples["q"] < .3)),
                    ("eccentric_rate", samples["eccentric_detection_weight"], valid),
                )
                for field, values, mask in selections:
                    batches = np.bincount(
                        samples["batch_id"], weights=np.where(valid & mask, values, 0.),
                        minlength=n_batches) / (draws // n_batches)
                    np.testing.assert_allclose(batches.mean(), getattr(estimate.mean, field),
                                               rtol=2e-12, atol=0.)
                    np.testing.assert_allclose(
                        batches.std(ddof=1) / np.sqrt(n_batches),
                        getattr(estimate.stderr, field), rtol=2e-12, atol=0.)
                for quantity, edges in (("M1", np.linspace(5, 100, 10)),
                                        ("q", np.linspace(.05, 1, 10))):
                    diagnostics = histogram_sampling_diagnostics(
                        samples, quantity, edges, weight_field="detection_weight")
                    row[quantity] = {k: np.asarray(v).tolist() for k, v in diagnostics.items()}
                report["rows"].append(row)
                print(name, seed, draws, f"{elapsed:.2f} s",
                      f"Rdet={estimate.mean.rate:.5g} +/- {estimate.stderr.rate:.3g} yr^-1",
                      flush=True)
                if seed == seeds[0]:
                    np.savez_compressed(output_dir / f"{name}_catalog.npz", **samples)
                (output_dir / "results.json").write_text(json.dumps(report, indent=2))
    finally:
        set_num_threads(previous_threads)
    return report

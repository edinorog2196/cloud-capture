"""Local estimates of candidate BH passages before a cloud-bearing capture.

The calculation conditions on the same captures as the rate notebook. It
neither evolves an orbit through the nucleus nor predicts cloud survival.
"""

import numpy as np
from numba import njit
from scipy.special import gammainc, roots_legendre

from . import fast_rates as rates
from .cloud_qc import YR_GEV_INV, cloud_qc_physical_from_table
from .cloud_sampling import ONSET_Q
from .rate_numerics import relative_speed_pdf
from .third_body import _POPULATION, _capture_draws, _fraction, _volumes


@njit
def _growth_times(ages, alphas, spins, mu, qc):
    r"""Return t_SR [yr] at the rising 211 front in the fiducial grid.

    Solve q_211(t_SR) = mu N_211(t_SR)/M(t_SR) = ONSET_Q in log age.
    This uses the two-level evolution of Khalaf et al. (arXiv:2609.12052v1),
    Eqs. (S4a-d), (S5), with the grid's own onset convention. A weakly
    interacting 211 cloud at these masses has one initial rise. The clock
    measures growth to a macroscopic occupation, not one e-folding.
    """
    times = np.empty_like(ages)
    for i in range(ages.size):
        # One year is within the grid and precedes growth at both benchmarks.
        lo, hi = 1., ages[i]
        for j in range(25):
            t = lo if j == 0 else hi if j == 1 else np.sqrt(lo*hi)
            frac, ok = cloud_qc_physical_from_table(
                t, mu, alphas[i], 1.e19, spins[i], 211, qc[0], qc[1], qc[2],
                qc[8], qc[4], qc[6], qc[7],
            )
            if not ok or not np.isfinite(frac):
                raise ValueError("Missing evolution during 211 growth")
            if (j == 0 and frac >= ONSET_Q) or (j == 1 and frac < ONSET_Q):
                raise ValueError("211 growth is not bracketed by one year and the BH age")
            if frac >= ONSET_Q:
                hi = t
            else:
                lo = t
        times[i] = np.sqrt(lo*hi)
    return times


@njit
def _speed_weights(speeds, weights, p_grid, p3):
    r"""Tabulate normalized f_13(u) du, u=w/v_esc, including both C_v.

    The encounters are with a fresh member of the cusp. The relative
    speed law is the convolution in Khalaf et al. (arXiv:2609.12052v1),
    Eqs. (S42), (S46), (S49), without conditioning on binary capture.
    """
    values = np.empty((p_grid.size, speeds.size))
    for i, p in enumerate(p_grid):
        for k, u in enumerate(speeds):
            values[i, k] = weights[k] * relative_speed_pdf(u, p, p3)
    return values


@njit
def _accumulate_passages(out, density, m3, mass, radius, p1, vesc,
                         factors, speeds, pdf, p_max):
    r"""Add n_3 <w [sigma(R) - sigma(r_lo)]_+> in yr^-1 for one mass bin.

    sigma(R) = pi [R^2 + 2 G (M + m_3) R / w^2] (Oh & Kroupa,
    arXiv:1809.04596, Eq. 8). In units c=1, let r_g=G(M+m_3),
    eta=M m_3/(M+m_3)^2. Take r_lo/r_g = max(8, (340 pi eta/3w^2)^(2/7)/2)
    from the GW capture and direct-plunge cuts (O'Leary et al.,
    arXiv:0807.2638v2, Eqs. 17-18 and the production lower cutoff).
    Subtracting the two areas at each speed excludes GW captures before
    averaging. A further cloud-assisted capture is possible.
    """
    for i in range(mass.size):
        if density[i] <= 0.:
            continue
        rg = rates.GN_PC_MSUN * (mass[i] + m3)
        scale = np.pi * rg**2 * density[i] / rates.PC_TO_YR
        coeff = rates.c_eta(m3/mass[i])
        x = p1[i] / p_max * (pdf.shape[0]-1)
        j = min(int(x), pdf.shape[0]-2)
        a = x-j
        for k in range(speeds.size):
            w = speeds[k] * vesc[i]
            lo = max(8., .5*(coeff/w**2)**(2./7.))
            weight = scale * ((1.-a)*pdf[j, k] + a*pdf[j+1, k])
            for h, factor in enumerate(factors):
                hi = factor * radius[i] / rg
                if hi > lo:
                    out[h, i] += weight * (hi-lo) * ((hi+lo)*w + 2./w)


def _flyby_rates(sample, factors, *, n_mass=129, n_speed=12, n_slope=33):
    r"""Potential BH flybys inside R = factor GM/(alpha^2 c^2).

    Use the gravitational Bohr radius (Khalaf et al., arXiv:2609.12052v1,
    Eqs. (S6)-(S7)). Hold the host and cusp at their sampled
    values. The mass bins integrate the one-body density of Eqs. (S41-S45)
    with the migration enhancement. There is no pair factor or xi here.
    This fixed-radius diagnostic does not model cloud stripping.
    """
    pop = _POPULATION
    mass = sample["cloud_host_mass"]
    radius = rates.GN_PC_MSUN * mass / sample["cloud_alpha1_current"]**2
    # The evolved cloud host can be the lighter member of the final pair.
    p1 = pop["p0"] * mass / pop["MBH_MAX"]
    factors = np.asarray(factors, dtype=float)
    if (factors.ndim != 1 or not factors.size or np.unique(factors).size != factors.size
            or not np.all(np.isfinite(factors) & (factors > 0))
            or min(n_mass, n_speed, n_slope) < 2):
        raise ValueError("Use distinct positive radius factors and at least two quadrature nodes")
    if not np.all(np.isfinite(p1) & (p1 >= 0.) & (p1 <= pop["p0"])):
        raise ValueError("Host cusp slope outside the velocity grid")
    result = np.zeros((len(factors), len(mass)))
    for m3, density, speeds, pdf in _passage_quadrature(sample, n_mass, n_speed, n_slope):
        _accumulate_passages(result, density, m3, mass, radius, p1, sample["vmax"],
                             factors, speeds, pdf, pop["p0"])
    if not np.all(np.isfinite(result) & (result >= 0.)):
        raise ArithmeticError("Invalid flyby rate")
    return result


def _passage_quadrature(sample, n_mass=129, n_speed=12, n_slope=33):
    """Yield the same per-mass density and speed weights for counts and histories."""
    pop = _POPULATION
    # Same mass bins and radial support as bh_perturber_number_density.
    m0, m1 = pop["MBH_MIN"], pop["MBH_MAX"]
    masses = np.geomspace(m0, m1, n_mass)
    dm = np.diff(masses)
    weights = np.r_[dm[0], dm[1:]+dm[:-1], dm[-1]] / 2.
    weights *= [rates.bh_mass_pdf(m, pop["beta"], m0, m1) for m in masses]
    weights /= weights.sum()
    _, model, A, B = rates._prepare_r_max_model_parameters(
        pop["r_max_model"], pop["r_infl_A"], pop["r_infl_B"])
    age, abundance = pop["population_age_gyr"], pop["population_k"]
    population = rates.prepare_population(pop["population_model"], age, abundance)
    z, w = roots_legendre(n_speed)
    speeds = np.r_[1.+z, 3.+z]/2.
    speed_weights = np.tile(w/2., 2)
    slopes = np.linspace(0., pop["p0"], n_slope)
    for j, m3 in enumerate(masses):
        density = rates._bh_perturber_density(
            sample["r_over_rG"], sample["MSMBH"], masses[j:j+1], weights[j:j+1],
            pop["p0"], m1, model, A, B, population, age, abundance)
        pdf = _speed_weights(speeds, speed_weights, slopes, pop["p0"]*m3/m1)
        yield m3, density, speeds, pdf


def _regrowth_time(mu, alpha, chi):
    r"""Estimate 180/(2 Gamma_211) [yr] at fixed initial mass and spin.

    For d = chi - 2 alpha (1 + sqrt(1-chi^2)) (1-alpha^2/8),
    2 Gamma_211/mu = alpha^8 d (1-chi^2+d^2)/24. This is the small-alpha
    approximation of Khalaf et al. (arXiv:2609.12052v1), Eqs. (S2)-(S3),
    with the 180 occupation e-folds used for the regrowth estimate in
    the revised supplement. A non-growing mode has infinite growth time.
    """
    d = chi - 2.*alpha*(1.+np.sqrt(1.-chi**2))*(1.-alpha**2/8.)
    rate = alpha**8*d*(1.-chi**2+d**2)/24. * (mu*1.e-9*YR_GEV_INV)
    return np.divide(180., rate, out=np.full_like(rate, np.inf), where=rate > 0.)


def _joint_weights(draws, volume):
    """W = W_merger V_O4 for both final mass cuts, including GW-only captures."""
    v = _volumes(draws["Mtot"], draws["q"], draws["rho_p0"], volume)
    if not np.all(np.isfinite(v) & (v >= 0)):
        raise ValueError("O4 volume outside its table")
    return draws["merger_weight"]*v*(draws["M1"] > 50.)*(draws["q"] < .3)


def flyby_sample(mu, tab, qc, *, radii=(4., 10., 20., 30.), n=200_000, batches=8, xi=7.5):
    """Return per-host clocks in years, rates in yr^-1 and two sets of weights.

    Use the fiducial two-level grid and the two weak-interaction benchmarks
    with a single growing 211 front. The same hosts enter every radius cut.
    The O4 joint weight includes the detection volume and both mass cuts.
    """
    if mu not in (1.e-13, 5.e-14) or batches < 2 or n < batches or n % batches:
        raise ValueError("Use a 211 benchmark and at least two equal, nonempty batches")
    fields = ("cloud_host_mass", "cloud_alpha1_current", "cloud_alpha1", "Xi_1",
              "BH_age_1_yr", "cloud_mode_1", "qc1", "inclination_index")
    draws = _capture_draws(mu, n, batches, tab, qc, xi, fields)
    keep = draws["qc1"] >= ONSET_Q
    if not np.any(keep) or np.any(draws["cloud_mode_1"][keep] != 211):
        raise ValueError("Expected a nonempty sample of resolved 211 clouds")
    s = {key: value[keep] for key, value in draws.items()}
    age = s["BH_age_1_yr"]
    onset = _growth_times(age, s["cloud_alpha1"], s["Xi_1"], mu, qc)
    t180 = _regrowth_time(mu, s["cloud_alpha1"], s["Xi_1"])
    volume = rates.get_Vdet_cosmo_tabulation(detector="aLIGO_O4", e0=.99, allow_generate=False)
    joint_all = _joint_weights(draws, volume)
    # Preserve the full denominator and the individual capture-speed integrals.
    joint = joint_all[keep]
    background = np.bincount(draws["batch_id"][~keep].astype(int),
                             weights=joint_all[~keep], minlength=batches)
    hosts = {key: value[joint > 0] for key, value in s.items()}
    wt = s["merger_weight"]
    return dict(mu=mu, draws=n, batches=batches, batch=s["batch_id"].astype(int),
                intrinsic=wt, joint=joint, age=age, onset=onset, t180=t180,
                hosts=hosts, background=background,
                radii=np.asarray(radii), rates=_flyby_rates(s, radii))


def flyby_summary(sample, selection, radius):
    r"""Average P(N>=k | T) = gammainc(k, T/t_flyby) over individual hosts.

    N is Poisson at the fixed local rate t_flyby^-1 for the chosen cutoff
    in Bohr radii. For k=1 this gives 1-exp(-T/t_flyby). The batch errors
    measure Monte Carlo precision only. For the alternate clock a host
    with t_180 > t_age contributes zero post-growth time at unchanged weight.
    """
    if selection not in ("intrinsic", "joint"):
        raise ValueError("Use intrinsic or joint weights")
    weight = sample[selection]
    batch, batches = sample["batch"], sample["batches"]
    den = np.bincount(batch, weights=weight, minlength=batches)
    if radius not in sample["radii"]:
        raise ValueError("Requested cutoff was not calculated")
    index, = np.flatnonzero(sample["radii"] == radius)
    rate = sample["rates"][index]
    age, onset = sample["age"], sample["onset"]
    after = rate*(age-onset)
    summary = {}
    for key, value in (
        ("since_birth", -np.expm1(-rate*age)),
        ("during_growth", -np.expm1(-rate*onset)),
        ("since_onset", -np.expm1(-after)),
        ("two_or_more", gammainc(2, after)),
        ("since_180", -np.expm1(-rate*np.maximum(0., age-sample["t180"]))),
    ):
        num = np.bincount(batch, weights=weight*value, minlength=batches)
        summary[key], summary[key+"_se"] = _fraction(den, num)
    return summary


def flyby_counts(sample, selection, radius):
    """Return the weighted Poisson mixture in disjoint post-onset count bins.

    For a bin [a,b) use P(N>=a) - P(N>=b) before summing over hosts.
    The open last bin retains the long tail of inner-cusp encounters.
    """
    index, = np.flatnonzero(sample["radii"] == radius)
    expected = sample["rates"][index]*(sample["age"]-sample["onset"])
    tails = [np.average(gammainc(k, expected), weights=sample[selection])
             for k in (1, 2, 5, 10, 100)]
    return -np.diff([1., *tails, 0.])

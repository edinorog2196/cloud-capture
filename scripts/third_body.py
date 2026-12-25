"""Post-capture encounter diagnostic used by rate_analysis.ipynb.

The geometric timescale ratio is a sensitivity test, not a disruption
probability. The incoming pericenter labels a draw. The reconstructed orbit
sets the inspiral time, while both O4 rate estimates use the same e0=0.99
detector table. No event is removed from the production rate summaries.
"""

import json
from functools import lru_cache

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.interpolate import CubicSpline, RectBivariateSpline
from scipy.special import roots_legendre

from . import fast_rates as rates
from .detection_scan_summary import detection_summary_xi_rescale
from .rate_numerics import seed_monte_carlo


_POPULATION = dict(
    MBH_MIN=5., MBH_MAX=100., beta=1., p0=.5, population_model="rasskazov",
    population_age_gyr=12., population_k=.00286, r_max_model="power_law",
    r_infl_A=.75, r_infl_B=1.601,
)
_FIELDS = dict(total="rate", M1="m1_gt50_rate", q="q_lt03_rate", joint="m1_gt50_q_lt03_rate")
# Zero-based indices in the sorted production grid. Resolve both joint crossings.
_INDICES = (0, 5, 9, 11, *range(13, 28), 29, 32, 35, 38, 41, 45, 50, 56, 63)
# Four crossing neighbors and three controls selected in the pilot comparison.
_REFINED = (14, 15, 20, 25, 26, 32, 35)
_MIN_SPEED = 1.e-7


@njit
def _peters_grid(rhos, ds):
    """Tabulate H = t_GW(rho_post,e,1,1)/(rho^4 d^2) in seconds.

    d = r_p,in/a. In the parabolic limit, conserved angular momentum gives
    e^2 = 1 - 2d and rho_post = 2 rho_in/(1+e). Integrate to the LSO as in
    O'Leary et al. (arXiv:0807.2638v2), Eqs. (20), (23) and (24).
    """
    h = np.empty((len(rhos), len(ds)))
    for i, rho in enumerate(rhos):
        for k, d in enumerate(ds):
            e = np.sqrt(1 - 2*d)
            h[i, k] = rates.t_merge_peters(2*rho/(1+e), e, 1., 1.) / rho**4 / d**2
    return h


@lru_cache(maxsize=1)
def _inverse_peters_grid():
    """Invert the monotone H(d) once for all draws and histogram edges."""
    ds = np.geomspace(1.e-10, .23, 720)
    rs = np.geomspace(8., 1.e4, 180)
    h = _peters_grid(rs, ds)
    if not np.all(np.diff(h, axis=1) < 0):
        raise ArithmeticError("Peters time grid is not invertible")
    axis = np.linspace(np.log(h[:, -1]).max(), np.log(h[:, 0]).min(), 1400)
    inv = [CubicSpline(np.log(row[::-1]), np.log(ds[::-1]))(axis) for row in h]
    return RectBivariateSpline(np.log(rs), axis, np.array(inv)), axis[0], axis[-1]


@njit(parallel=True)
def _speed_integral(lo, hi, p1, p2, nodes, weights):
    """Integrate U_12(u) du/u as in Khalaf et al. (arXiv:2609.12052v1), Eq. (S53)."""
    out = np.empty(len(hi))
    for i in prange(len(hi)):
        out[i] = rates._integrated_capture_speed(lo[i], hi[i], p1[i], p2[i], nodes, weights)
    return out


class _OrbitCDF:
    """Conditional P(t_3/t_GW < x) at fixed capture parameters, in units c=1.

    With u=w/v_esc, d=r_p,in/a=rho v_esc^2 (u_cap^2-u^2). Use the physical
    binding limit here, but integrate only to min(2,u_cap). For the geometric
    estimate t_3^{-1}=n_BH pi a^2 v_K, t_GW/t_3 = amplitude H(d). See
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S46), (S49), (S53) and (S66).
    Reconstructing d inside this integral is the additional sensitivity test.
    """

    def __init__(self, sample):
        self.rho = sample["rho_p0"]
        self.uc = sample["wbar_max_phys"]
        self.um = sample["wbar_max"]
        self.binding_scale = self.rho * sample["vmax"]**2
        if not np.all((self.rho >= 8.) & (self.rho <= 1.e4)
                      & (self.binding_scale * self.uc**2 < .1)):
            raise ValueError("Capture outside the near-parabolic Peters grid")
        if not np.allclose(self.um, np.minimum(2., self.uc)) or np.any(self.um <= _MIN_SPEED):
            raise ValueError("Invalid capture-speed support")
        m, q = sample["Mtot"], sample["q"]
        eta = q/(1+q)**2
        vk = sample["r_over_rG"]**(-.5)
        rp_pc = rates.GN_PC_MSUN*m*self.rho
        g = sample["bh_density"]*np.pi*rp_pc**2*vk/rates.PC_TO_YR
        self.amp = g*m/eta/rates.YR_TO_SEC*self.rho**4
        if not np.all(np.isfinite(self.amp) & (self.amp > 0)):
            raise ValueError("Expected positive local perturber density")
        self.p1 = sample["alpha_bh_density_1"] - 1.5
        self.p2 = sample["alpha_bh_density_2"] - 1.5
        z, w = roots_legendre(12)
        self.quad = ((z+1.)/2., w/2.)
        self.den = _speed_integral(np.full_like(self.um, _MIN_SPEED), self.um,
                                   self.p1, self.p2, *self.quad)
        if not np.all(self.den > 0):
            raise ArithmeticError("Empty conditional speed distribution")

    def __call__(self, x):
        # t_3/t_GW < x selects d < dcrit, i.e. the upper speed tail.
        spline, lower, upper = _inverse_peters_grid()
        y = -np.log(self.amp*x)
        log_d = spline.ev(np.log(self.rho), np.clip(y, lower, upper))
        # Below the grid H scales as d^(-5/2). Above d_max all speeds qualify.
        dcrit = np.exp(log_d - .4*np.maximum(0., y-upper))
        cut = np.sqrt(np.maximum(0., self.uc**2 - dcrit/self.binding_scale))
        inside = (cut > _MIN_SPEED) & (cut < self.um)
        p = (cut <= _MIN_SPEED).astype(float)
        p[inside] = _speed_integral(cut[inside], self.um[inside], self.p1[inside],
                                    self.p2[inside], *self.quad)/self.den[inside]
        if not np.all((p >= 0.) & (p <= 1.00001)):
            raise ArithmeticError("Invalid conditional cumulative probability")
        return np.minimum(p, 1.)


def _capture_draws(mu, n, batches, tab, qc, xi, extra_fields=()):
    """Draw seeded captures for either side of the encounter, retaining requested fields."""
    threads = get_num_threads()
    try:
        set_num_threads(1)
        seed_monte_carlo(12345 if mu else 12346)
        estimate, raw = rates.detection_rate_tot(
            n=n, n_batches=batches, return_samples=True, detection_volume=False,
            cloud=bool(mu), mu=mu or 1.e-13, cloud_f_GeV=1.e19,
            cloud_tab_data=tab, cloud_qc_tab_data=qc, integrate_spins=bool(mu),
            spin_distribution="uniform", BH_age_distribution=rates.BH_AGE_LOG_UNIFORM,
            BH_age_min_yr=1.e8, BH_age_max_yr=1.e10, require_p_low=True,
            probability_threshold=.1, invalid_cloud_state_policy="gw_only",
            cloud_response_q_policy="nearest", xi=xi, e0=.99, velocity_nodes=4,
            **_POPULATION,
        )
    finally:
        set_num_threads(threads)
    valid = raw["valid"] & (raw["merger_weight"] > 0)
    keys = ("M1 Mtot q MSMBH rho_p0 r_over_rG wbar_max wbar_max_phys vmax "
            "merger_weight alpha_bh_density_1 alpha_bh_density_2 batch_id").split()
    sample = {k: raw[k][valid] for k in (*keys, *extra_fields)}
    np.testing.assert_allclose(sample["merger_weight"].sum()/n, estimate.mean.rate_merger,
                               rtol=2.e-12, atol=0.)
    return sample


def _draw(mu, n, batches, tab, qc, xi):
    """Attach the local perturber density for the post-capture diagnostic."""
    sample = _capture_draws(mu, n, batches, tab, qc, xi)
    sample["bh_density"] = rates.bh_perturber_number_density(
        sample["r_over_rG"], sample["MSMBH"], n_mass=129, **_POPULATION)
    return sample


def _fraction(den, num):
    """Return sum(num)/sum(den) and its paired batch standard error."""
    if den.sum() <= 0:
        raise ValueError("No rate for this selection")
    avg = num.sum()/den.sum()
    err = np.std(num-avg*den, ddof=1)/np.sqrt(len(den))/den.mean()
    return avg, err


def encounter_distribution(tab, qc, *, xi):
    """Intrinsic rate per dex of t_3/t_GW for 200,000 draws per capture model.

    Bin weights are differences of speed-marginalized CDFs. Both curves
    integrate to unity over log10(t_3/t_GW), including the unplotted tails.
    """
    edges = np.arange(-25, 41, dtype=float)*.8
    result = {"edges": edges}
    for name, mu in (("SC", 1.e-13), ("GW", 0.)):
        sample = _draw(mu, 200_000, 8, tab, qc, xi)
        cdf = _OrbitCDF(sample)
        w = sample["merger_weight"]
        batch = sample["batch_id"].astype(int)
        values = np.empty(len(edges))
        for k, edge in enumerate(edges):
            p = cdf(10.**edge)
            values[k] = np.sum(w*p)/w.sum()
            if edge == 0:
                fraction, se = _fraction(np.bincount(batch, w, minlength=8),
                                         np.bincount(batch, w*p, minlength=8))
        pdf = np.diff(values)/np.diff(edges)
        if pdf.min() < -1.e-12 or values[0] > 1.e-6 or 1-values[-1] > 1.e-6:
            raise ArithmeticError("Check the timescale distribution and its tails")
        result[name] = dict(per_dex=pdf, fraction=fraction, se=se)
    return result


def encounter_fractions(tab, qc, *, xi):
    """Yield (mu in eV, intrinsic fraction with t_3 < t_GW, batch SE) at fixed cutoff."""
    for mu in (4.e-14, 5.e-14, 6.e-14):
        sample = _draw(mu, 200_000, 8, tab, qc, xi)
        p = _OrbitCDF(sample)(1.)
        w = sample["merger_weight"]
        batch = sample["batch_id"].astype(int)
        yield mu, *_fraction(np.bincount(batch, w, minlength=8),
                             np.bincount(batch, w*p, minlength=8))


@njit
def _volumes(m, q, rho, table):
    """Look up V_eff(M_tot,q,rho) for the same incoming pericenter as production."""
    v = np.empty_like(rho)
    for i in range(len(v)):
        v[i] = rates.interp_vdet_cosmo_table(m[i], q[i], rho[i], *table)[0]
    return v


def _reference(path, xi):
    """Extract the 64 fiducial O4 masses and rescale the reference rates once."""
    scale = detection_summary_xi_rescale(path, xi)
    with np.load(path) as data:
        grid = json.loads(str(data["scan_grid_json"]))
        expected = dict(detector="aLIGO_O4", e0=.99, probability_threshold=.1,
                        require_p_low=True, spin_distribution="uniform")
        if any(grid["parameters"][k] != v for k, v in expected.items()):
            raise ValueError("Expected the fiducial O4 scan at e0=0.99")
        fields = list(data["rate_fields"])
        means = data["mean"]
        indices, masses = [], []
        for i, record in enumerate(data["metadata_json"]):
            p = json.loads(record)["parameters"]
            if p["cloud_f_GeV"] == 1.e19 and p["beta"] == 1. and p["MBH_MAX"] == 100:
                indices.append(i)
                masses.append(p["mu"])
        if len(masses) != 64 or not np.all(data["n_samples"][indices] == 1_000_000):
            raise ValueError("Expected 64 fiducial masses with one million draws each")
    order = np.argsort(masses)
    ref = {"mu_eV": np.array(masses)[order]}
    np.testing.assert_allclose(ref["mu_eV"], grid["mu"], rtol=1.e-12, atol=0.)
    for key, field in _FIELDS.items():
        ref[key] = means[indices, fields.index(field)][order]*scale
    return ref


def _paired_rates(w, probability, batch, n, batches):
    """Estimate sum(W)/N and sum(W (1-p))/N without reweighting the survivors."""
    a = np.bincount(batch, weights=w, minlength=batches)*(batches/n)
    b = np.bincount(batch, weights=w*(1.-probability), minlength=batches)*(batches/n)
    frac, frac_se = _fraction(a, a-b)
    return dict(rate=a.mean(), rate_se=a.std(ddof=1)/np.sqrt(batches),
                veto_rate=b.mean(), veto_se=b.std(ddof=1)/np.sqrt(batches),
                flagged_pct=100*frac, flagged_se_pp=100*frac_se)


def encounter_scan(tab, qc, summary, *, xi):
    """Compare paired O4 rates in yr^-1 at 28 masses with the full reference scan.

    W = merger_weight V_eff 1_selection. The veto multiplies W by
    1-P(t_3 < t_GW | capture). Both use V_eff at e0=0.99, as in Khalaf
    et al. (arXiv:2609.12052v1), Eqs. (S59)--(S62). The same draws are
    used for both rates and all four selections at a given scalar mass.
    """
    ref = _reference(summary, xi)
    volume = rates.get_Vdet_cosmo_tabulation(detector="aLIGO_O4", e0=.99, allow_generate=False)
    rows = {key: [] for key in _FIELDS}
    for i in _INDICES:
        mu = ref["mu_eV"][i]
        n, batches = (500_000, 20) if i in _REFINED else (100_000, 10)
        sample = _draw(mu, n, batches, tab, qc, xi)
        prob = _OrbitCDF(sample)(1.)
        v = _volumes(sample["Mtot"], sample["q"], sample["rho_p0"], volume)
        weight = sample["merger_weight"]*v
        hi, lo = sample["M1"] > 50., sample["q"] < .3
        batch = sample["batch_id"].astype(int)
        for key, cut in (("total", True), ("M1", hi), ("q", lo), ("joint", hi & lo)):
            paired = _paired_rates(weight*cut, prob, batch, n, batches)
            rows[key].append(dict(mu_eV=mu, draws=n, **paired))
    scan = {key: {k: np.array([row[k] for row in values]) for k in values[0]}
            for key, values in rows.items()}
    return scan, ref

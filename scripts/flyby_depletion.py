"""Sensitivity of the joint O4 selection to unbound passages before capture.

Each history starts on the isolated two-level grid. A previous encounter
can remove 211 occupation permanently and seed 322. No encounter gives
the primary its initial spin back. This is a local, fixed-orbit diagnostic.
"""

import numpy as np
from numba import njit
from scipy.special import roots_legendre

from . import fast_rates as rates
from .cloud_qc import YR_GEV_INV, cloud_qc_physical_from_table
from .core import dP_b2b
from .data_io import (encounter_bundle_path, enhancement_table_path, file_sha256,
                      load_encounter_bundle, load_enhancement_table)
from .flyby import _passage_quadrature
from .third_body import _fraction


def _transfer_bundle(directory, state, alpha, q):
    """Read the per-channel probabilities behind the installed rate kernel."""
    path = encounter_bundle_path(directory, state, alpha, q)
    table = load_enhancement_table(enhancement_table_path(directory, state, q))
    if table.metadata.get("encounter_sha256", {}).get(path.name) != file_sha256(path):
        raise ValueError(f"Encounter bundle and rate kernel do not match for {path.name}")
    bundle = load_encounter_bundle(path)
    if (tuple(bundle.state) != state or bundle.alpha != alpha or bundle.q != q or
            bundle.metadata.get("continuum_version") != "regular-coulomb-v1" or
            not np.array_equal(bundle.inclinations, table.inclinations) or
            not np.array_equal(bundle.pericenters, table.pericenters)):
        raise ValueError(f"Unexpected response grid in {path.name}")
    return bundle


def _seed_probability(bundle):
    r"""Resolve P_211->322 inside the bound sum using the same matrix element.

    P_if = 8 q^2 y^3 |A_if|^2/(1+q), Khalaf et al. (arXiv:2609.12052),
    Eqs. (S20)-(S24). The archived bound probability sums over final states.
    Only the 322 component seeds the secondary. Evaluate once per table knot.
    """
    seed = np.zeros_like(bundle.probability_b2b)
    for i, inc in enumerate(bundle.inclinations):
        for j, omega in enumerate(bundle.pericenters):
            if not bundle.pericenter_evaluated_mask[i, j]:
                seed[i, j] = seed[i, 0]
                continue
            for k in np.flatnonzero(bundle.perturbative_valid_mask[i, j]):
                seed[i, j, k] = dP_b2b(
                    bundle.yp[k], bundle.alpha, bundle.q, (2, 1, 1), (3, 2, 2),
                    inc, bundle.ascending, omega, bundle.metadata["b2b_lomax"])
    if np.any(seed > bundle.probability_b2b*(1.+1.e-7)+1.e-12):
        raise ValueError("322 seeding exceeds the total bound probability")
    return seed


def passage_kernels(directory, tab):
    r"""Pack raw component kernels at y=r_p/r_B for the two initial states.

    Divide probabilities by q^2 and the signed orbital energy by q_c q^2
    alpha^2 as in the rate tables. Keep missing knots distinct from zero
    response. See Khalaf et al. (arXiv:2609.12052), Eqs. (S20)-(S24), (S31).
    """
    if not np.array_equal(tab[0], tab[4]) or not np.array_equal(tab[2], tab[6]):
        raise ValueError("Different angle or mass-ratio grids")
    grids = []
    for state, alpha in (((2, 1, 1), tab[3]), ((3, 2, 2), tab[7])):
        rows = []
        for q in tab[0]:
            b = _transfer_bundle(directory, state, alpha, q)
            if not np.array_equal(np.repeat(b.inclinations, len(b.pericenters)), tab[2]):
                raise ValueError("Mismatched inclination rows")
            if rows and not np.array_equal(y, b.yp):
                raise ValueError("Mismatched pericenter rows")
            y = b.yp
            seed = _seed_probability(b) if state[0] == 2 else np.zeros_like(b.probability_b2b)
            values = np.stack((b.probability_b2f, b.probability_b2b, seed,
                               (b.energy_b2b+b.energy_b2f)/(b.qc*alpha**2)), axis=-1)
            values[~b.perturbative_valid_mask] = np.nan
            rows.append(values.reshape(len(tab[2]), len(y), 4)/q**2)
        order = np.argsort(y)
        grids.extend((np.log(y[order]), np.ascontiguousarray(np.stack(rows)[:, :, order, :])))
    # The rate sampler selects the nearest row in cos(i), then a uniform omega.
    cosines, multiplicity = np.unique(np.cos(tab[2]), return_counts=True)
    edges = np.r_[-1., (cosines[1:]+cosines[:-1])/2., 1.]
    area = np.diff(edges)/(2.*multiplicity)
    cdf = np.cumsum(area[np.searchsorted(cosines, np.cos(tab[2]))])
    cdf[-1] = 1.
    return (tab[0], cdf, *grids)


def _mark_grid(host):
    """Reuse the mass bins, local densities and relative-speed law of the histograms."""
    m, n, u, pdf = zip(*_passage_quadrature(host))
    return np.array(m), np.ascontiguousarray(np.array(n).T), u[0], np.array(pdf)


@njit
def _mark_cdf(mass, alpha, vesc, masses, density, speeds, pdf, cuts, emax, q_max=1.):
    r"""Rate in each mass/speed cell, in yr^-1, for sampling earlier passages.

    dGamma = dn_3 f(u) du w 2 pi (r_p + r_g/w^2) dr_p in c=1 units.
    Use r_g=G(M+M_3), u=w/v_esc and truncate the prior at
    e-1 = w^2 r_p/r_g <= emax. The focusing law is Oh & Kroupa
    (arXiv:1809.04596), Eq. (8). Use the GW and plunge cuts of flyby.py.
    """
    n = speeds.size
    cdf = np.empty(masses.size*n)
    lo = np.empty_like(cdf)
    hi = np.empty_like(cdf)
    sums = np.zeros(len(cuts))
    # p_1 / p_max for the *cloud host* (which need not be the heavier BH).
    z = mass / masses[-1] * (pdf.shape[1]-1)
    j = min(int(z), pdf.shape[1]-2)
    f = z-j
    for a in range(masses.size):
        q = masses[a]/mass
        rg = rates.GN_PC_MSUN*(mass+masses[a])
        b = np.pi*rg**2*density[a]/rates.PC_TO_YR
        for k in range(n):
            l = a*n+k
            w = speeds[k]*vesc
            floor = max(8., .5*(rates.c_eta(q)/w**2)**(2./7.))
            coeff = b*((1.-f)*pdf[a, j, k]+f*pdf[a, j+1, k])
            lo[l] = floor
            for c in range(len(cuts)):
                top = min(cuts[c]/(alpha**2*(1.+q)), emax/w**2)
                if top > floor and q <= q_max:
                    sums[c] += coeff*(top-floor)*((top+floor)*w+2./w)
                hi[l] = top
            cdf[l] = sums[-1]
    return cdf, lo, hi, sums


@njit
def _sample_rho(lower, upper, w2, uniform):
    r"""Invert b^2/r_g^2 = rho^2 + 2 rho/w^2 uniformly in focused area."""
    area = lower*(lower*w2+2.) + uniform*(upper-lower)*((upper+lower)*w2+2.)
    return area/(1.+np.sqrt(1.+w2*area))


@njit
def _lookup(y, q, row, iq, axis, grid):
    """Interpolate the two P components, P_322 and signed K in ln(r_p/r_B)."""
    x = np.log(y)
    k = np.searchsorted(axis, x)
    if k == 0 or k == axis.size:
        return np.nan, np.nan, np.nan, np.nan
    t = (x-axis[k-1])/(axis[k]-axis[k-1])
    l = grid[iq, row, k-1]
    r = grid[iq, row, k]
    return (q*q*((1.-t)*l[0]+t*r[0]), q*q*((1.-t)*l[1]+t*r[1]),
            q*q*((1.-t)*l[2]+t*r[2]), (1.-t)*l[3]+t*r[3])


@njit
def _probability_scale(p, extend):
    """Keep P<=0.1 unchanged. Above the cut, either skip or test a smooth cap.

    The optional continuation P_eff=1-0.9 exp[-(P-0.1)/0.9] matches P
    and its slope at 0.1. It rescales both probabilities and energy. This
    is a diagnostic for strong encounters, without a nonperturbative model.
    """
    if not np.isfinite(p) or p < 0.:
        return 0.
    if p <= .1:
        return 1.
    return (1.-.9*np.exp(-((p-.1)/.9)))/p if extend else 0.


@njit
def _velocity_weight(upper, p1, p2, nodes, weights):
    """Production speed integral Q = integral U_12(u) du/u (Eq. S53)."""
    return rates._integrated_capture_speed(1.e-7, min(2., upper), p1, p2, nodes, weights)


@njit
def _capture_ratio(frac, gw, bound, p1, p2, nodes, weights, den):
    r"""Q_new/Q_old for unaltered masses, positions and O4 volumes.

    At fixed state, u_cap^2 = u_GW^2 + frac (u_full^2-u_GW^2) before
    clipping to the escape range. See Khalaf et al. (arXiv:2609.12052),
    Eqs. (S36), (S53). Use the stored direction and probability cut.
    """
    if frac == 1. or bound == gw:
        return 1.
    u = np.sqrt(gw*gw + frac*(bound*bound-gw*gw))
    return _velocity_weight(u, p1, p2, nodes, weights)/den


@njit
def _isolated_history(alpha, spin, onset, age, mu, qc, n=48):
    """Tabulate the original 211 history on log age, from onset to capture."""
    from_table = cloud_qc_physical_from_table
    curve = np.empty((len(age), n))
    for i in range(len(age)):
        for k in range(n):
            t = onset[i] * (age[i]/onset[i])**(k/(n-1))
            value, ok = from_table(t, mu, alpha[i], 1.e19, spin[i], 211,
                                   qc[0], qc[1], qc[2], qc[8], qc[4], qc[6], qc[7])
            if not ok or not np.isfinite(value):
                raise ValueError("Missing isolated trajectory before capture")
            curve[i, k] = value
    return curve


@njit
def _grow_secondary(q2, left, exponent):
    r"""Grow a flyby seed with a finite remaining BH spin budget.

    Use d q_322/dt = g_322 q_322 (1 - Delta q_SR / B), with
    g_322 = 8e-5 mu alpha^12 (chi - alpha r_+) at chi_sat,211 and
    B = alpha (chi_sat,211 - chi_sat,322)/2 at fixed mass. The linear
    rate is the 322 term of the two-level grid (Khalaf et al.,
    arXiv:2609.12052, Eqs. S3-S4). The logistic cap approximates the
    declining spin excess. left = B - Delta q_SR is not replenished on loss.
    """
    if q2 <= 0. or left <= 0. or exponent <= 0.:
        return q2, left
    extra = q2*left*(-np.expm1(-exponent))/(q2+left*np.exp(-exponent))
    return q2+extra, max(0., left-extra)


@njit
def _secondary_bound(alpha, vmax, q, rho, orientation, tables):
    """Return u_cap^2(322,q_c=1) with the original final orientation and P cut."""
    grid, kernels, angles, ref = tables
    k = kernels[rates._nearest_response_index(q, grid)]
    if orientation < 0 or orientation >= len(angles):
        raise ValueError("Missing final capture orientation")
    gw = 2.**(-7./4.)*rho**(-7./4.)*np.sqrt(rates.c_eta(q))
    return rates.cloud_wbar_max_phys(
        vmax, gw, q, alpha, 1., rho, k[0], k, True, angles, ref,
        orientation, True, True, .1)**2


@njit
def _apply_history(rng, duration, onset, curve, mass, alpha, vesc, mu,
                   grid, cdf, lo, hi, marks, cuts, extend, allow_growth):
    r"""Evolve one marked Poisson history on nested pericenter intervals.

    Before each passage q_211(t) = q_iso(t) prod_j(1-P_j). The factors
    are permanent. The separate 322 population is seeded by q_211 P_211->322.
    Reject cloud captures using Eq. (S36) of Khalaf et al. (arXiv:2609.12052),
    w_cap^2 = w_GW^2 + 2 q (1+q) alpha^2 q_c max(0,-K).
    """
    mq, orient, y1, table1, y2, table2 = grid
    masses, speeds = marks
    # Retained 211, ionization survival, 322, remaining spin fuel,
    # last update, unsupported passage, accepted encounter, prior capture,
    # and the share of the original 211 directly ionized.
    state = np.zeros((len(cuts), 9))
    chi = 4.*alpha/(1.+4.*alpha**2)
    budget = .5*alpha*(chi-2.*alpha/(1.+alpha**2))
    g = 8.e-5*mu*1.e-9*YR_GEV_INV*alpha**12*(chi-alpha*(1.+np.sqrt(1.-chi**2)))
    if not allow_growth:
        g = 0.
    for s in state:
        s[0], s[1], s[3] = 1., 1., budget
    if cdf[-1] <= 0.:
        return state
    time = rng.exponential()/cdf[-1]
    while time < duration:
        l = np.searchsorted(cdf, rng.random()*cdf[-1], side='right')
        a, k = divmod(l, len(speeds))
        q = masses[a]/mass
        w2 = (speeds[k]*vesc)**2
        rho = _sample_rho(lo[l], hi[l], w2, rng.random())
        y = rho*alpha**2*(1.+q)
        row = np.searchsorted(orient, rng.random())
        iq = rates._nearest_response_index(q, mq)
        ion, bound, seed, K = _lookup(y, q, row, iq, y1, table1)
        scale = _probability_scale(ion+bound, extend)
        ion, bound, seed, K = scale*ion, scale*bound, scale*seed, scale*K
        wg2 = rates.c_eta(q)/(2.*rho)**3.5
        strength = 2.*q*(1.+q)*alpha**2
        z = (len(curve)-1)*np.log1p(time/onset)/np.log1p(duration/onset)
        j = min(int(z), len(curve)-2)
        iso = curve[j]+(z-j)*(curve[j+1]-curve[j])
        for i, limit in enumerate(cuts):
            if y > limit:
                continue
            s = state[i]
            if scale == 0. or not np.isfinite(seed+K):
                s[5] = 1.
                continue
            s[2], s[3] = _grow_secondary(s[2], s[3], (time-s[4])*g*s[3]/budget)
            s[4] = time
            first = iso*s[0]
            p2, impact = 0., first*max(0., -K)
            if s[2] > rates.CLOUD_EXISTENCE_QC_THRESHOLD:
                ion2, bound2, _, K2 = _lookup(y, q, row, iq, y2, table2)
                scale2 = _probability_scale(ion2+bound2, extend)
                if scale2 == 0. or not np.isfinite(K2):
                    s[5] = 1.
                    if s[2] > first:
                        continue
                else:
                    p2 = scale2*(ion2+bound2)
                    if s[2] > first:
                        impact = s[2]*max(0., -scale2*K2)
            if w2 <= wg2+strength*impact:
                s[7] = 1.
                continue
            s[8] += s[0]*ion
            s[0] *= 1.-ion-bound
            s[1] *= 1.-ion
            s[2] = s[2]*(1.-p2) + first*seed
            s[6] = 1.
        time += rng.exponential()/cdf[-1]
    for s in state:
        s[2], s[3] = _grow_secondary(s[2], s[3], (duration-s[4])*g*s[3]/budget)
    return state


_METRICS = ("loss211", "ionized", "supported", "unresolved", "assisted", "dominant322",
            "ion_only", "no322", "depleted", "stress", "gw_only", "growth322")


@njit
def _simulate(rng, repeats, batch, inputs, clocks, grid, secondary, marks,
              cuts, total, emax, q_max, nodes, weights, batches, extend, allow_growth):
    """Accumulate matched history averages separately for each input MC batch."""
    mass, alpha, vesc, rho, q, angle, u0, p1, p2 = inputs
    mu, age, onset, curves = clocks
    masses, density, speeds, pdf = marks
    out = np.zeros((len(cuts), batches, len(_METRICS)))
    for i in range(len(repeats)):
        if repeats[i] == 0:
            continue
        duration = age[i]-onset[i]
        cdf, lo, hi, inside = _mark_cdf(mass[i], alpha[i], vesc[i], masses,
                                         density[i], speeds, pdf, cuts, emax, q_max)
        if np.any(inside > total[:, i]*(1.+1.e-10)):
            raise ValueError("Accepted intensity exceeds total candidate intensity")
        # The complementary Poisson process is independent of sampled marks.
        outside = -np.expm1(-duration*np.maximum(0., total[:, i]-inside))
        gw = np.sqrt(rates.c_eta(q[i])/(2.*rho[i])**3.5)/vesc[i]
        den = _velocity_weight(u0[i], p1[i], p2[i], nodes, weights)
        if den <= 0. or gw > u0[i]*(1.+1.e-10):
            raise ValueError("Invalid fiducial speed integral")
        floor = _capture_ratio(0., gw, u0[i], p1[i], p2[i], nodes, weights, den)
        bound2 = _secondary_bound(alpha[i], vesc[i], q[i], rho[i], angle[i], secondary)
        first0 = curves[i, -1]
        budget = .5*alpha[i]*(4.*alpha[i]/(1.+4.*alpha[i]**2)-2.*alpha[i]/(1.+alpha[i]**2))
        for _ in range(repeats[i]):
            history = _apply_history(rng, duration, onset[i], curves[i], mass[i], alpha[i],
                                     vesc[i], mu, grid, cdf, lo, hi, (masses, speeds), cuts,
                                     extend, allow_growth)
            for j, state in enumerate(history):
                rem, ion_only, second = state[0], state[1], state[2]
                dominant = second > max(rem*first0, rates.CLOUD_EXISTENCE_QC_THRESHOLD)
                uncertain = 1. if state[5] else outside[j]
                if rem*first0 <= rates.CLOUD_EXISTENCE_QC_THRESHOLD:
                    rem = 0.
                if ion_only*first0 <= rates.CLOUD_EXISTENCE_QC_THRESHOLD:
                    ion_only = 0.
                r1 = _capture_ratio(rem, gw, u0[i], p1[i], p2[i], nodes, weights, den)
                ri = _capture_ratio(ion_only, gw, u0[i], p1[i], p2[i], nodes, weights, den)
                full = r1
                if dominant:
                    full = _capture_ratio(second, gw, np.sqrt(bound2),
                                          p1[i], p2[i], nodes, weights, den)
                result = out[j, batch[i]]
                result[0] += 1.-state[0]
                result[1] += state[8]
                result[2] += state[6]
                result[3] += uncertain
                result[4] += state[7]
                result[5] += dominant
                result[6] += 1.-ri
                result[7] += 1.-r1
                result[8] += 1.-full
                result[9] += 1.-full + uncertain*(full-floor)
                result[10] += 1.-floor
                result[11] += (budget-state[3])/first0
    return out


def _replicas(weights, batch, batches, per_batch, rng):
    """Systematic resampling proportional to joint O4 weight inside each batch."""
    count = np.zeros(len(weights), dtype=int)
    norm = np.bincount(batch, weights=weights, minlength=batches)
    if np.any(norm <= 0) or per_batch < 1:
        raise ValueError("Each batch needs joint detections and at least one history")
    for b in range(batches):
        idx = np.flatnonzero(batch == b)
        cdf = np.cumsum(weights[idx])
        points = (np.arange(per_batch)+rng.random())*(cdf[-1]/per_batch)
        count[idx] = np.bincount(np.searchsorted(cdf, points), minlength=len(idx))
    return count, norm


def _evaluate(sample, tab, kernels, curves, marks, *, radii=(10., 30.), histories=16_384,
              seed=12492, emax=.1, nearest=False, extend=False, allow_growth=True):
    r"""Obtain absolute rates and paired changes with original, uncut normalization.

    R' = R - sum_b W_b mean_h(1-Q'_h/Q_h)/N, with W_b the joint detection
    weight in resolved hosts in batch b. Unresolved clouds and GW-only
    detections remain in R. Quoted uncertainties are paired batch errors.
    """
    cuts = np.asarray(radii, dtype=float)
    if (cuts.ndim != 1 or not len(cuts) or np.any(np.diff(cuts) <= 0.) or
            cuts[-1] > 30. or not np.all(np.isin(cuts, sample["radii"])) or
            not 0. < emax <= 1.):
        raise ValueError("Use increasing sampled cutoffs up to 30 r_B and 0 < emax <= 1")
    use = sample["joint"] > 0
    s = sample["hosts"]
    batch = sample["batch"][use]
    n_batch = int(sample["batches"])
    rng = np.random.default_rng(seed)
    repeats, norm = _replicas(sample["joint"][use], batch, n_batch, histories, rng)
    whole = norm+sample["background"]
    intensity = np.array([sample["rates"][sample["radii"] == c][0][use] for c in cuts])
    args = (s["cloud_host_mass"], s["cloud_alpha1_current"], s["vmax"], s["rho_p0"],
            s["q"], s["inclination_index"].astype(int), s["wbar_max_phys"],
            s["alpha_bh_density_1"]-1.5, s["alpha_bh_density_2"]-1.5)
    clocks = (float(sample["mu"]), sample["age"][use], sample["onset"][use], curves)
    z, w = roots_legendre(4)
    secondary = tab[4], np.stack(tab[5]), tab[6], tab[7]
    values = _simulate(rng, repeats, batch, args, clocks, kernels, secondary, marks,
                       cuts, intensity, emax, np.inf if nearest else 1.,
                       (1.+z)/2., w/2., int(n_batch), extend, allow_growth)
    rows = []
    for radius, block in zip(cuts, values, strict=True):
        rate = whole.sum()/sample["draws"]
        row = dict(mu=float(sample["mu"]), radius=radius, rate=rate, emax=emax,
                   nearest=nearest, extend=extend, growth=allow_growth, histories=n_batch*histories)
        for k, key in enumerate(_METRICS):
            denom = whole if key in ("ion_only", "no322", "depleted", "stress", "gw_only") else norm
            row[key], row[key+"_se"] = _fraction(denom, norm*block[:, k]/histories)
        row["rate_after"] = rate*(1.-row["depleted"])
        rows.append(row)
    return rows


def depletion_scan(samples, tab, qc, kernels, *, histories=16_384, seed=12492):
    """Run paired O4 checks at 10 and 30 r_B with one set of kernels per host.

    Histories are resampled per batch of original capture draws. Variants
    change only the *earlier* passages and subsequent secondary growth.
    Every final capture uses the original probability cut and GW floor.
    """
    settings = {
        "fiducial": {},
        "no_growth": dict(allow_growth=False),
        "nearest": dict(nearest=True),
        "wider": dict(emax=.3),
        "strong": dict(extend=True),
        "combined": dict(extend=True, nearest=True, emax=.3),
    }
    scan = {key: [] for key in settings}
    for sample in samples:
        s = sample["hosts"]
        use = sample["joint"] > 0
        if (not np.array_equal(kernels[0], tab[0]) or np.any(s["cloud_mode_1"] != 211)
                or np.any(s["M1"] != s["cloud_host_mass"])):
            raise ValueError("Expected the fiducial 211 joint sample and matching responses")
        curves = _isolated_history(s["cloud_alpha1"], s["Xi_1"], sample["onset"][use],
                                   sample["age"][use], float(sample["mu"]), qc)
        np.testing.assert_allclose(curves[:, -1], s["qc1"], rtol=1.e-8, atol=0.)
        marks = _mark_grid(s)
        for key, options in settings.items():
            rows = _evaluate(sample, tab, kernels, curves, marks, histories=histories,
                             seed=seed, **options)
            scan[key].extend(rows)
    return scan

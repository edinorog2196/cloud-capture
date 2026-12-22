"""Additional time samples for the versioned, physical cloud tables."""
import numpy as np
from numba import njit

if __package__:
    from .core import Enlm_over_mu
else:
    from core import Enlm_over_mu

# Keep the common notebook axis. Only these extra, irregular samples are
# retained for the rate reader, never the full dense integration output.
ONSET_Q = 1.e-5
DEFAULT_QC_MAX_AGE_YR = 15.e9
SUBDIVISIONS = 32
SAMPLING = dict(version=2, subdivisions=SUBDIVISIONS, accepted_steps=True, onset_q=ONSET_Q,
                columns=['mu_time', 'eps211', 'eps322', 'a_st', 'alpha'])
# Prepared clock fields: valid length, horizon, two first crossings, data
# offset, sustained 322 recovery, solver family, reference mass, initial
# spin, dominant SR branch, its log growth factor, excess spin and the
# subsequent legacy 322 growth factor. Only
# the prepared, in-memory layout changes. The on-disk samples are unaltered.
PHASE_HEADER_WIDTH = 13


@njit(cache=not __package__)
def growth_branch(alpha, spin, first_mode=1, corrected=False):
    r"""Return the initial SR branch, log growth factor and spin excess.

    Define $d_m=m\chi-2\alpha(1+\sqrt{1-\chi^2})w_m$ and
    $b=2\alpha w_m/m$. The sign of $d_m$ equals that of
    $\chi-2b/(1+b^2)$. For 211 and 322 respectively, use $m=1,2$ and
    $w_m=\omega_{m+1,m,m}/\mu$ from Foster and Rodd (arXiv:2611.18833),
    Eq. (S38), or unity for the two-level approximation. Within a branch
    $\Gamma_m/\mu\propto\alpha^{4m+4}d_m$ times the horizon product in
    their Eq. (S31), omitted for the rounded two-level rates. Only ratios
    within the same branch enter the initial growth time interpolation.
    """
    rp = 1. + np.sqrt(max(0., 1.-spin*spin))
    for m in range(first_mode,3):
        w = Enlm_over_mu((m+1,m,m), alpha, spin) if corrected else 1.
        b = 2.*alpha*w/m
        excess = spin - 2.*b/(1.+b*b)
        d = m*spin-2.*alpha*rp*w
        if excess > 0. and d > 0.:
            log_rate = (4*m+4)*np.log(alpha)+np.log(d)
            if corrected:
                for j in range(1,m+1):
                    log_rate += np.log(j*j*(1.-spin*spin)+d*d)
            return m, log_rate, excess
    return 0, 0., 0.


@njit(cache=not __package__)
def legacy_secondary_growth(alpha, spin, excess):
    r"""Approximate the log of the late 322 growth factor after 211 saturation.

    For the separated two-level stages let $r=1-\alpha_i\Delta\chi/
    (1-2\alpha_i\chi_{*,211})$, $a=\alpha_i r$. At the 211 threshold
    $\chi_*=4a/(1+4a^2)$, so $\Gamma_{322}/\mu\propto a^{12}\chi_*$.
    These are the leading spin balance and rounded growth law from
    Foster and Rodd (arXiv:2611.18833), Eq. (S54), and Khalaf et al.
    (arXiv:2609.12052), Eq. (S4b). Only ratios between trajectories
    enter the time interpolation. This estimate assumes weak scattering.
    """
    a = alpha*(1.-alpha*excess/(1.-2.*alpha*(spin-excess)))
    return 12.*np.log(a) + np.log(4.*a/(1.+4.*a*a))


def dense_times(times):
    r"""Evaluate the ODE at $\tau_i(\tau_{i+1}/\tau_i)^{j/s}$.

    This local sampling rule preserves the original knots and time domain.
    The independent variable is $\tau=\mu t$ in the evolution equations
    of Khalaf et al. (arXiv:2609.12052), Eqs. (S4a–d).
    """
    # Two physical cutoffs can coincide within a few ulps of a base knot.
    # Interpolating across such gaps would give duplicate log times.
    steps = np.where(np.diff(np.log(times)) > 1.e-8, SUBDIVISIONS, 1)
    base = np.r_[0, np.cumsum(steps)]
    dense = np.exp(np.interp(np.arange(base[-1]+1), base, np.log(times)))
    dense[base] = times
    return dense, base


def retain_samples(times, base, curve, adaptive=None):
    r"""Add knots where log interpolation misses $q_s=\alpha_i^2\varepsilon_s/\alpha$.

    Use peak-normalized absolute errors in the 211 and 322 fractions of
    Khalaf et al. (arXiv:2609.12052), Eq. (S5), and absolute errors in
    $\chi$ and $M/M_i$. Check all interior samples, retaining the worst in
    each interval until tolerances are met. Also preserve the last valid
    point before a physical stop. Never replace a solved state with a fit.
    """
    n = len(curve)
    if adaptive is not None and len(adaptive):
        # Retain accepted-step structure even for pulses narrower than
        # the regular sampling grid. Shared knots win at roundoff ties.
        adaptive = np.asarray(adaptive)
        if (adaptive.ndim != 2 or adaptive.shape[1] != 5
                or not np.all(np.isfinite(adaptive)) or np.any(np.diff(adaptive[:,0]) <= 0)
                or np.any(adaptive[:,1:3] < 0) or np.any(adaptive[:,4] <= 0)):
            raise ValueError('Invalid accepted-step cloud samples')
        t = adaptive[:,0]
        idx = np.searchsorted(times,t)
        distance = np.minimum(abs(times[np.maximum(idx-1,0)]-t),
                              abs(times[np.minimum(idx,len(times)-1)]-t))
        take = (distance > 1.e-12*t) & (t > times[0]) & (t < times[-1])
        t, eps1, eps2, chi, alpha = adaptive[take].T
        factor = curve[0,4]**2/alpha
        added = np.column_stack((eps1*factor,eps2*factor,(eps1+eps2)*factor,chi,alpha,eps1,eps2))
        merged = np.r_[times[:n], t]
        order = np.argsort(merged, kind='stable')
        curve = np.vstack((curve,added))[order]
        merged = merged[order]
        base = np.searchsorted(merged, times[base[base<n]])
        times = merged
        n = len(merged)
    if n < 2:
        return np.empty((0,5))
    logt = np.log(times[:n])
    q = np.maximum(curve[:, :2].T, 1.e-30, order='C')
    state = np.vstack((np.log(q), curve[:, 3], curve[:, 4] / curve[0, 4]))
    if np.all(np.ptp(state, axis=1) == 0):
        return np.empty((0,5))
    scale = np.r_[np.maximum(.0015*q.max(axis=1), 1.e-10), .00075, .00008]
    keep = np.zeros(n, bool)
    keep[base[base < n]] = True
    original = keep.copy()
    keep[-1] = True
    for col in q:
        rising = np.flatnonzero(col >= ONSET_Q)
        if len(rising) and rising[0] > 0:
            keep[rising[0]-1:rising[0]+1] = True
    # A split changes interpolation only inside its original interval.
    # If distinct times round to equal logarithms, retain the full pass
    # because a new knot can also change an adjacent interval's endpoint.
    strict = np.all(np.diff(logt) > 0)
    work = slice(None)
    score = np.empty(n)
    while True:
        index = np.flatnonzero(keep)
        knots, query = logt[index], logt[work]
        approx = np.array([np.interp(query, knots, col[index]) for col in state])
        approx[:2] = np.abs(np.exp(approx[:2]) - q[:, work])
        approx[2:] = np.abs(approx[2:] - state[2:, work])
        score[work] = (approx / scale[:,None]).max(axis=0)
        score[keep] = 0.
        maxima = np.maximum.reduceat(score, index)
        bad = np.flatnonzero(maxima > 1.)
        if not len(bad):
            break
        if strict:
            if len(bad) == 1:
                work = slice(index[bad[0]], index[bad[0]+1])
            else:
                work = index[0] + np.flatnonzero(np.repeat(maxima[:-1] > 1., np.diff(index)))
        for k in bad:
            i, j = index[k:k+2]
            keep[i + np.argmax(score[i:j])] = True
    mask = keep & ~original
    return np.column_stack((times[:n][mask], curve[mask][:, [5,6,3,4]]))


def merge_samples(tau, results, extra):
    """Merge a block of shared and irregular knots, sorted per trajectory.

    Padding uses positive infinity for search and NaN for missing state.
    The common grid, including NaN tails at stops, stays in the file.
    """
    if extra.ndim != 3 or extra.shape[0] != len(results) or extra.shape[2] != 5:
        raise ValueError('Inconsistent extra cloud samples')
    used = np.isfinite(extra[:, :, 0])
    if (np.any(~np.isfinite(extra[used])) or np.any(~np.isnan(extra[~used]))
            or np.any(extra[:, :, 0][used] <= 0.)):
        raise ValueError('Invalid extra cloud samples')
    times = np.concatenate((np.broadcast_to(tau, results.shape[:2]),
                            np.where(used, extra[:, :, 0], np.inf)), axis=1)
    order = np.argsort(times, axis=1)
    times = np.take_along_axis(times, order, axis=1)
    if np.any((times[:, 1:] <= times[:, :-1]) & np.isfinite(times[:, 1:])):
        raise ValueError('Duplicate time in cloud samples')
    curves = np.concatenate((results, extra[:, :, 1:]), axis=1)
    return times, np.take_along_axis(curves, order[:, :, None], axis=1)


def validate_offsets(offsets, extra, rows):
    """Check the boundaries of a ragged [time, populations, spin, alpha] array."""
    if (offsets is None or offsets.dtype.kind != 'i' or offsets.shape != (rows+1,)
            or offsets[0] != 0 or np.any(np.diff(offsets)<0) or offsets[-1] != len(extra)
            or extra.shape != (len(extra),5)):
        raise ValueError('Inconsistent offsets for extra cloud samples')


def _crossing_time(times, logq, index, threshold):
    fraction = (threshold-logq[index-1])/(logq[index]-logq[index-1])
    return times[index-1] + fraction*(times[index]-times[index-1])


def _regrowth_crossing(times, logq):
    """Locate the first sustained 322 recovery after a resolved depletion."""
    onset = np.log(ONSET_Q)
    above = logq >= onset
    if above[0]:
        return np.nan
    rising = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    falling = np.flatnonzero(~above[1:] & above[:-1]) + 1
    depleted = False
    for start, previous_fall, next_fall in zip(rising[1:], falling, np.r_[falling[1:], len(times)]):
        # Suppress threshold chatter by requiring depth, recovery amplitude
        # and persistence in log time, independently of the knot density.
        recovery = _crossing_time(times, logq, start, onset)
        if not depleted:
            drop = _crossing_time(times, logq, previous_fall, onset)
            depleted = (recovery-drop >= .35
                        and np.min(logq[previous_fall:start]) <= onset+np.log(.85))
        if depleted and np.max(logq[start:next_fall]) >= onset+np.log(2.):
            stop = times[-1]
            if next_fall < len(times):
                stop = _crossing_time(times, logq, next_fall, onset)
            if stop-recovery >= .06:
                return recovery
    return np.nan


def _precursor_peak(times, logq, crossing):
    """Locate a resolved 322 burst below the usual alignment threshold.

    A pulse can exceed the rate cut (1e-6) without reaching the 1e-5
    marker. Require a separate depletion below 85% of the cut for a
    resolved interval and a subsequent sustained crossing of the usual
    marker. Use the actual peak time for this first pulse. Mixing the
    late rise in one row with the early burst in another can move the
    transition by orders of magnitude.
    """
    if crossing < 3:
        return np.nan
    cut = np.log(1.e-6)
    below = np.flatnonzero(logq[:crossing] < cut+np.log(.85))
    if not len(below) or below[-1] < 2:
        return np.nan
    peak = np.argmax(logq[:below[-1]])
    if logq[peak] < cut or times[below[-1]]-times[peak] < .35:
        return np.nan
    stop = np.searchsorted(times,times[crossing]+.06)
    if (stop >= len(times) or np.min(logq[crossing:stop+1]) < np.log(ONSET_Q)
            or np.max(logq[crossing:]) < np.log(2.*ONSET_Q)):
        return np.nan
    return times[peak]


def physical_payload(tau, parameters, results, extra, offsets, order, cutoffs, floor,
                     model=None, reference_mass=5.):
    r"""Pack row-specific time axes and states for the compiled rate reader.

    $q_s=\alpha_i\varepsilon_s/r$, $r=\alpha(t)/\alpha_i$ as in Khalaf et al.
    (arXiv:2609.12052), Eq. (S5). Each header holds the valid
    length, log horizon, log first crossings of $q_{211}, q_{322}=10^{-5}$
    and offset in the flat data, plus a sustained second $322$ crossing
    inferred from the saved knots. For a resolved early 322 pulse between
    1e-6 and 1e-5, the first 322 marker is its peak and the later crossing
    is the recovery. A missing crossing is NaN. Ordinarily
    short curves need no padding to the longest oscillatory trajectory.
    """
    validate_offsets(offsets, extra, len(results))
    if cutoffs is None:
        raise ValueError('Missing time cutoffs for refined trajectories')
    width = len(tau) + np.diff(offsets)[order]
    starts = np.r_[0, np.cumsum(width)]
    header_size = PHASE_HEADER_WIDTH*len(order)
    axes = np.empty(header_size+starts[-1])
    header = axes[:header_size].reshape(-1,PHASE_HEADER_WIDTH)
    header[:,4] = starts[:-1]
    header[:,6] = {'legacy': 1, 'corrected': 2}.get(model, 0)
    header[:,7] = reference_mass
    header[:,8] = parameters[order,2]
    for row, index in enumerate(order):
        alpha, _, spin = parameters[index]
        header[row,9:12] = growth_branch(alpha, spin, corrected=model == 'corrected')
        header[row,12] = legacy_secondary_growth(alpha,spin,header[row,11]) if model == 'legacy' else 0.
    clock = axes[header_size:]
    grids = [np.empty(starts[-1],dtype=np.float32) for _ in range(4)]
    # Bound temporary padding even for a row with many resolved oscillations.
    first = 0
    while first < len(order):
        last = min(first+256,len(order))
        while (last-first)>1 and (last-first)*width[first:last].max() > 300000:
            last = first + (last-first)//2
        sl = slice(first,last)
        target = slice(starts[first],starts[last])
        idx = order[sl]
        count = width[sl]-len(tau)
        add = np.full((len(idx),count.max(),5),np.nan)
        mask = np.arange(count.max())[None,:] < count[:,None]
        add[mask] = extra[(offsets[idx,None]+np.arange(count.max()))[mask]]
        t, values = merge_samples(tau,results[idx],add)
        ratio = values[:,:,3] / parameters[idx,0,None]
        chi = values[:,:,2]
        with np.errstate(invalid='ignore',divide='ignore'):
            q = values[:,:,:2] * (parameters[idx,0,None]/ratio)[:,:,None]
        valid = (np.all(np.isfinite(values),axis=2) & (t<=cutoffs[idx,None])
                 & (ratio>0) & (chi>=0) & (chi<1) & np.all(q>=0,axis=2)
                 & (q.sum(axis=2)<=.1*(1+1.e-7)))
        n = valid.sum(axis=1)
        if np.any(n==0) or np.any(valid != (np.arange(t.shape[1]) < n[:,None])):
            raise ValueError('Invalid or discontinuous refined cloud trajectory')
        rec = header[sl]
        rec[:,0] = n
        rec[:,1] = np.log(cutoffs[idx])
        present = np.isfinite(t)
        logt = np.log(t)
        clock[target] = logt[present]
        rec[:,5] = np.nan
        for mode in range(2):
            logq = np.log(np.maximum(q[:,:,mode],floor))
            grids[mode][target] = np.where(valid,logq,np.nan)[present]
            if floor >= ONSET_Q*.85:
                logq = np.log(np.maximum(q[:,:,mode], ONSET_Q*.1))
            crossings = valid & (q[:,:,mode]>=ONSET_Q)
            rec[:,2+mode] = np.nan
            rows = np.flatnonzero(crossings.any(axis=1) & ~crossings[:,0])
            j = crossings[rows].argmax(axis=1)
            y0,y1 = logq[rows,j-1],logq[rows,j]
            u = (np.log(ONSET_Q)-y0)/(y1-y0)
            rec[rows,2+mode] = logt[rows,j-1]+u*(logt[rows,j]-logt[rows,j-1])
            if mode == 1:
                rises = np.count_nonzero(crossings[:,1:] & ~crossings[:,:-1], axis=1)
                for row in rows[rises[rows]>1]:
                    rec[row,5] = _regrowth_crossing(logt[row,:n[row]], logq[row,:n[row]])
                if model == 'corrected':
                    # Identify the same physical stage across adjacent spins,
                    # even if only one early pulse reaches the usual marker.
                    candidates = ((rec[rows,9] == 1) & np.isfinite(rec[rows,2])
                                  & ~np.isfinite(rec[rows,5]) & (rec[rows,3] > rec[rows,2]+.35))
                    for row, crossing in zip(rows[candidates], j[candidates]):
                        peak = _precursor_peak(logt[row,:n[row]], logq[row,:n[row]], crossing)
                        if rec[row,2] < peak < rec[row,3]:
                            rec[row,5], rec[row,3] = rec[row,3], peak
        grids[2][target] = np.where(valid,ratio,np.nan)[present]
        grids[3][target] = np.where(valid,chi,np.nan)[present]
        first = last
    # Keep the 4-D Numba signatures shared with archived rectangular grids.
    return axes, [g.reshape(1,1,1,-1) for g in grids]

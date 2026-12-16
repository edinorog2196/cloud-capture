"""Compile DOP853 stages for the conservative legacy solver.

The stage equations and embedded error estimator use the DOP853 tableau
supplied by SciPy. SciPy still locates physical events and constructs the
dense interpolant. The conservative flux comes from cloud_evolution.
"""

from math import inf, isfinite, nextafter
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.integrate import DenseOutput, DOP853, solve_ivp


@njit(cache=not __package__)
def _dense_vector(times, t_old, h, y_old, coefficients):
    """Evaluate SciPy's DOP853 polynomial in its original nested order."""
    result = np.empty((len(y_old), len(times)))
    for index, time in enumerate(times):
        x = (time - t_old) / h
        for axis in range(len(y_old)):
            value = 0.
            for i in range(len(coefficients)):
                value += coefficients[-1 - i, axis]
                value *= x if i % 2 == 0 else 1. - x
            result[axis, index] = value + y_old[axis]
    return result


class _LegacyDenseOutput(DenseOutput):
    """Evaluate float64 verification knots and keep SciPy's scalar event path."""

    def __init__(self, source):
        super().__init__(source.t_old, source.t)
        self.source = source

    def _call_impl(self, t):
        source = self.source
        if t.ndim == 1 and t.dtype == np.float64:
            return _dense_vector(t, source.t_old, source.h, source.y_old, source.F)
        return source(t)


@njit(cache=not __package__, inline="always")
def _weighted_component(stages, coefficients, axis):
    """Sum in tableau order, without allocating a stage vector."""
    value = 0.
    for stage in range(len(coefficients)):
        value += stages[stage, axis] * coefficients[stage]
    return value


@njit(inline="always", error_model="numpy")
def _attempt(rhs, args, t, state, slope, step, atol, rtol, a, b, c, e3, e5, stages):
    # Reuse the endpoint buffer for the intermediate states of this attempt.
    # Each new attempt still owns its endpoint for SciPy's dense output.
    endpoint = np.empty_like(state)
    stages[0] = slope
    for slot in range(1, len(c)):
        for axis in range(len(state)):
            endpoint[axis] = state[axis] + step * _weighted_component(stages, a[slot, :slot], axis)
        stages[slot] = rhs(t + c[slot] * step, endpoint, *args)
    for axis in range(len(state)):
        endpoint[axis] = state[axis] + step * _weighted_component(stages, b, axis)
    next_slope = rhs(t + step, endpoint, *args)
    stages[-1] = next_slope
    error5 = np.empty_like(state)
    error3 = np.empty_like(state)
    for axis in range(len(state)):
        scale = atol[axis] + np.maximum(abs(state[axis]), abs(endpoint[axis])) * rtol
        error5[axis] = _weighted_component(stages, e5, axis) / scale
        error3[axis] = _weighted_component(stages, e3, axis) / scale
    norm5 = np.dot(error5, error5)
    norm3 = np.dot(error3, error3)
    denominator = norm5 + .01 * norm3
    error = 0. if denominator == 0. else abs(step) * norm5 / np.sqrt(len(state) * denominator)
    return endpoint, next_slope, error


def compiled_dop853(attempt, arguments, consume_evaluations):
    """Bind a specialized Numba stage evaluator to a trajectory and budget."""

    class CompiledLegacyDOP853(DOP853):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.atol = np.broadcast_to(self.atol, self.y.shape)

        def _dense_output_impl(self):
            source = super()._dense_output_impl()
            # F, h and y_old follow SciPy 1.17's Dop853DenseOutput layout.
            if not (hasattr(source, "F") and hasattr(source, "h") and hasattr(source, "y_old")):
                return source
            return _LegacyDenseOutput(source)

        def _step_impl(self):
            t, state = self.t, self.y
            min_step = 10. * abs(nextafter(t, self.direction * inf) - t)
            h_abs = min(max(self.h_abs, min_step), self.max_step)
            rejected = False
            while h_abs >= min_step:
                t_new = t + h_abs * self.direction
                if self.direction * (t_new - self.t_bound) > 0.:
                    t_new = self.t_bound
                step = t_new - t
                consume_evaluations(self.n_stages)
                new_state, new_slope, error = attempt(
                    arguments, t, state, self.f, step, self.atol, self.rtol,
                    self.A, self.B, self.C, self.E3, self.E5, self.K,
                )
                self.nfev += self.n_stages
                # DOP853 uses the eighth-root controller for the embedded error.
                factor = .9 * error**self.error_exponent if error > 0. else 10.
                if isfinite(error) and error < 1.:
                    self.h_previous, self.y_old = step, state
                    self.t, self.y = t_new, new_state
                    self.h_abs = abs(step) * min(1. if rejected else 10., factor)
                    self.f = new_slope
                    return True, None
                h_abs = abs(step) * (max(.2, factor) if isfinite(error) else .2)
                rejected = True
            return False, self.TOO_SMALL_STEP

    return CompiledLegacyDOP853


def solve_legacy_dop853(fun, t_span, y0, *, method, events, t_eval, event_values, record=None, **options):
    """Drive the forward two-level DOP853 grid without per-step array searches.

    Check the four physical boundaries at every accepted endpoint. Only a
    possible crossing needs SciPy's event direction and root calculations.
    Fill the requested knots in order using the same dense interpolant.
    """
    # Only the grid's four downward terminal boundaries and optional trace
    # callback have this layout. Keep SciPy's driver for other contracts.
    try:
        from scipy.integrate._ivp.ivp import find_active_events, handle_events, prepare_events
    except ImportError:
        handle_events = None
    if (handle_events is None or t_span[0] >= t_span[1] or not isinstance(t_eval, np.ndarray)
            or not isinstance(events, tuple) or len(events) != (4 if record is None else 5)
            or (record is not None and events[4] is not record)
            or any(getattr(e, "terminal", False) is not True or getattr(e, "direction", 0) != -1
                   for e in events[:4])):
        return solve_ivp(fun, t_span, y0, method=method, events=events, t_eval=t_eval, **options)
    solver = method(fun, float(t_span[0]), y0, float(t_span[1]), **options)
    physical, limits, directions = prepare_events(events[:4])
    roots = [[] for _ in physical]
    before = event_values(*solver.y)
    if record is not None:
        record(solver.t, solver.y)
    values = np.empty((len(y0), len(t_eval)))
    status = 0
    start = 0
    while solver.status == "running":
        message = solver.step()
        if solver.status == "failed":
            status = -1
            break
        t, y = solver.t, solver.y
        if record is not None:
            record(t, y)
        dense = None
        after = event_values(*y)
        if not (after[0] > 0. and after[1] > 0. and after[2] > 0. and after[3] > 0.):
            active = find_active_events(before, after, directions)
            if active.size:
                dense = solver.dense_output()
                # All physical events terminate at their first crossing.
                indices, times, _ = handle_events(dense, physical, active, np.ones(4),
                                                  limits, solver.t_old, t)
                t = times[0]
                roots[indices[0]].append(t)
                status = 1
        before = after
        if start < len(t_eval) and t_eval[start] <= t:
            end = start + 1
            if end < len(t_eval) and t_eval[end] <= t:
                end = t_eval.searchsorted(t, side="right")
            if dense is None:
                dense = solver.dense_output()
            values[:, start:end] = dense(t_eval[start:end])
            start = end
        if status == 1:
            break
    return SimpleNamespace(t=t_eval[:start], y=values[:, :start], t_events=roots,
                           status=status, success=status >= 0, message=message,
                           nfev=solver.nfev, njev=solver.njev)

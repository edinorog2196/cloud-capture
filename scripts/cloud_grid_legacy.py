"""Generate repaired or historical two-level tables without a notebook.

Both models retain the archived coefficients, seed exp(-100), and initial
superradiance switches. The historical option reproduces the original cloud
proxy and solver settings. The repaired legacy option uses physical mass and
spin balance and the evolving-mass cloud fraction.
Run ``python scripts/cloud_grid_legacy.py --help`` from the checkout root.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4
import warnings

import numpy as np

if __package__:
    from .cloud_evolution import (
        CONSERVATIVE_TWO_LEVEL_RTOL,
        CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F,
        CONSERVATIVE_TWO_LEVEL_VERSION,
        solve_draft_two_level,
        solve_verified_two_level,
    )
    from .core import chi_saturated, mu_f
    from .cloud_qc import YR_GEV_INV
    from .cloud_sampling import DEFAULT_QC_MAX_AGE_YR
else:
    from cloud_evolution import (
        CONSERVATIVE_TWO_LEVEL_RTOL,
        CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F,
        CONSERVATIVE_TWO_LEVEL_VERSION,
        solve_draft_two_level,
        solve_verified_two_level,
    )
    from core import chi_saturated, mu_f
    from cloud_qc import YR_GEV_INV
    from cloud_sampling import DEFAULT_QC_MAX_AGE_YR

# Keep the original rounded conversion shared with the legacy table reader.
yr = YR_GEV_INV
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / "data/output/cloud_tables/qc_table_alpha_f_chi.npz"
DEFAULT_LEGACY_OUTPUT = DEFAULT_OUTPUT.with_name(
    f"qc_table_alpha_f_chi_legacy_v{CONSERVATIVE_TWO_LEVEL_VERSION}.npz"
)
PARAMETER_COLUMNS = np.array(["alpha_initial", "f_GeV", "chi_initial"])
RESULT_COLUMNS = np.array(["eps211", "eps322", "a_st", "alpha"])


# Batch solve directly in dimensionless time tau = mu * t.
# results[case, time, quantity], with quantities listed in result_columns.
def solve_parameter_table(parameter_table, mu_times, method="auto", max_step=0.1,
                          progress=True, return_diagnostics=False, qc_max=0.1,
                          Mbh_initial_reference=5.0, t_max_yr=DEFAULT_QC_MAX_AGE_YR,
                          model="historical", *, extended_work=False,
                          return_adaptive_samples=False):
    r"""Integrate a two-level model on a shared $\tau=\mu t$ grid.

    Each row holds $(\alpha_i,f,\chi_i)$ and returns
    $(\varepsilon_{211},\varepsilon_{322},\chi,\alpha)$. The implemented
    ODE adapts Khalaf et al. (arXiv:2609.12052), Eqs. (S3) and (S4a–d).
    The event cutoff uses $q_c^{\rm legacy}=\alpha_i
     (\varepsilon_{211}+\varepsilon_{322})$, the fixed-mass approximation to
    Eq. (S5), and the horizon gate uses Eq. (S3) with $\omega\simeq\mu$.
    The common grid is truncated per row at
    $\tau_{\rm max}=[\alpha_i/(GM_{i,\rm ref})]t_{\rm max}$.

    Choose model="legacy" to evolve the conserved mass and spin and
    stop at the physical fraction in Eq. (S5). Its saved knots must
    agree between two stiff-solver settings before a row is accepted.
    Inactive modes are zero and unavailable samples remain NaN.
    Auto uses Radau for $f\le10^{17}$ GeV and LSODA otherwise. Repaired
    rows use a complex-step Jacobian. The strong-coupling check uses an
    independent Radau run with tighter tolerances and a smaller step limit.
    Extended work increases the work budget and can check a further
    Radau refinement or a compiled DOP853 pair. Historical failures use
    the notebook's looser Radau retry.
    Optionally return solver diagnostics with adaptive legacy samples
    $(\mu t,\varepsilon_{211},\varepsilon_{322},\chi,\alpha)$.
    """
    parameter_table = np.asarray(parameter_table, dtype=float)
    mu_times = np.asarray(mu_times, dtype=float)
    if model not in ("historical", "legacy"):
        raise ValueError("model must be historical or legacy")
    conservative = model == "legacy"
    if conservative and not 0 < qc_max < 1:
        raise ValueError("legacy physical qc_max must lie between zero and one")

    if parameter_table.ndim != 2 or parameter_table.shape[1] != 3 or len(parameter_table) == 0:
        raise ValueError("parameter_table must have columns [alpha_initial, f_GeV, chi_initial].")
    if mu_times.ndim != 1 or len(mu_times) < 2:
        raise ValueError("mu_times must be a one-dimensional array with at least two entries.")
    if np.any(~np.isfinite(parameter_table)) or np.any(~np.isfinite(mu_times)):
        raise ValueError("Parameters and times must be finite.")
    if np.any(parameter_table[:, 0] > 0.2):
        raise ValueError("Legacy model requires alpha_initial <= 0.2.")
    if np.any(mu_times <= 0) or np.any(np.diff(mu_times) <= 0):
        raise ValueError("mu_times must be positive and strictly increasing.")
    if np.any(parameter_table[:, :2] <= 0):
        raise ValueError("alpha_initial and f must be positive.")
    if np.any((parameter_table[:, 2] <= 0) | (parameter_table[:, 2] >= 1)):
        raise ValueError("Each initial spin must satisfy 0 < chi_initial < 1.")
    if not (0 < Mbh_initial_reference < np.inf and 0 < t_max_yr < np.inf
            and 0 < qc_max < np.inf):
        raise ValueError("Reference mass, age cutoff and qc_max must be finite and positive.")

    n_cases = len(parameter_table)
    method_values = np.broadcast_to(np.asarray(method, dtype="U16"), (n_cases,))
    auto_methods = np.where(parameter_table[:, 1] <= CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F,
                            "Radau", "LSODA")
    method_values = np.where(method_values == "auto", auto_methods, method_values)
    if not np.all(np.isin(method_values, ("LSODA", "Radau", "BDF"))):
        raise ValueError("method must be auto, LSODA, Radau or BDF.")
    max_step_values = np.broadcast_to(np.asarray(max_step, dtype=float), (n_cases,))
    if np.any(~np.isfinite(max_step_values)) or np.any(max_step_values <= 0):
        raise ValueError("max_step must be positive.")
    # Check all cutoffs before starting any expensive trajectories.
    if any(np.count_nonzero(mu_times <= mu_f(row[0], Mbh_initial_reference)
                           * 1e-9 * yr * t_max_yr) < 2 for row in parameter_table):
        raise ValueError("Each row needs at least two time samples below its age cutoff.")
    results = np.full((n_cases, len(mu_times), 4), np.nan, dtype=float)
    diagnostics = {
        "runtime_s": np.empty(n_cases),
        "steps": np.empty(n_cases, dtype=int),
        "function_evaluations": np.empty(n_cases, dtype=int),
        "jacobian_evaluations": np.empty(n_cases, dtype=int),
        "message": np.empty(n_cases, dtype="U80"),
        "backend": np.empty(n_cases, dtype="U40"),
        "warning_count": np.empty(n_cases, dtype=int),
        "warnings": np.empty(n_cases, dtype="U500"),
        "valid_case": np.zeros(n_cases, dtype=bool),
        "physical_limit_reached": np.zeros(n_cases, dtype=bool),
        "superradiant_211": np.zeros(n_cases, dtype=bool),
        "superradiant_322": np.zeros(n_cases, dtype=bool),
        "skipped_no_superradiance": np.zeros(n_cases, dtype=bool),
        "solver_retried": np.zeros(n_cases, dtype=bool),
        "mu_eV": np.empty(n_cases),
        "tau_max": np.empty(n_cases),
        "last_time_index": np.empty(n_cases, dtype=int),
    }
    diagnostics["stop_reason"] = np.full(n_cases, "", dtype="U80")
    if return_adaptive_samples:
        diagnostics["adaptive_samples"] = [np.empty((0, 5)) for _ in range(n_cases)]
    grid_start = perf_counter()
    if progress:
        print(f"Starting {n_cases} trajectories...", flush=True)

    for i, ((alpha_initial, f_GeV, chi_initial), method_i, max_step_i) in enumerate(
        zip(parameter_table, method_values, max_step_values)
    ):
        if progress:
            print(
                f"[{i + 1:3d}/{n_cases}] alpha_i={alpha_initial:.5g}, "
                f"f={f_GeV:.3e} GeV, chi_i={chi_initial:.5g}",
                flush=True,
            )
        sr_211 = chi_saturated(alpha_initial, 1) < chi_initial
        sr_322 = chi_saturated(alpha_initial, 2) < chi_initial
        mu_case_eV = mu_f(alpha_initial, Mbh_initial_reference)
        tau_max_case = mu_case_eV * 1e-9 * yr * t_max_yr
        case_indices = np.flatnonzero(mu_times <= tau_max_case)
        if len(case_indices) < 2:
            raise ValueError(
                f"mu_times has fewer than two samples below the cutoff for alpha={alpha_initial}."
            )
        last_index = case_indices[-1]
        log_mu_times_case = np.log(mu_times[:last_index + 1])
        diagnostics["mu_eV"][i] = mu_case_eV
        diagnostics["tau_max"][i] = tau_max_case
        diagnostics["last_time_index"][i] = last_index
        diagnostics["superradiant_211"][i] = sr_211
        diagnostics["superradiant_322"][i] = sr_322
        if not (sr_211 or sr_322):
            # Valid no-cloud solution: qc = alpha_i * eps = 0 for both modes.
            results[i, :last_index + 1, 0] = 0.0
            results[i, :last_index + 1, 1] = 0.0
            results[i, :last_index + 1, 2] = chi_initial
            results[i, :last_index + 1, 3] = alpha_initial
            diagnostics["runtime_s"][i] = 0.0
            diagnostics["steps"][i] = 0
            diagnostics["function_evaluations"][i] = 0
            diagnostics["jacobian_evaluations"][i] = 0
            diagnostics["message"][i] = "Skipped: no superradiant mode."
            diagnostics["backend"][i] = "skipped"
            diagnostics["warning_count"][i] = 0
            diagnostics["warnings"][i] = ""
            diagnostics["valid_case"][i] = True
            diagnostics["skipped_no_superradiance"][i] = True
            diagnostics["stop_reason"][i] = "no superradiant mode"
            if progress:
                print("    skipped: neither 211 nor 322 is superradiant; qc=0",
                      flush=True)
            continue
        initial_i = [-100.0, -100.0, np.log(alpha_initial), np.log(chi_initial)]

        case_start = perf_counter()
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            warnings.simplefilter("once", RuntimeWarning)
            try:
                solver = solve_verified_two_level if conservative else solve_draft_two_level
                work_options = {"extended_work": True} if conservative and extended_work else {}
                diagnostics["solver_retried"][i] = conservative and extended_work
                if conservative and return_adaptive_samples:
                    work_options["return_adaptive_samples"] = True
                methods = [method_i]
                if conservative and extended_work:
                    methods.append("refined_radau")
                    if sr_211 and sr_322:
                        # Resolve the fast oscillations at intermediate
                        # coupling with a verified high-order explicit pair.
                        if 1.e16 <= f_GeV <= CONSERVATIVE_TWO_LEVEL_STRONG_COUPLING_F:
                            methods.insert(0, "DOP853")
                        else:
                            methods.append("DOP853")
                for attempt, selected in enumerate(methods):
                    try:
                        log_solution, solver_info = solver(
                            initial_i, log_mu_times_case, f_GeV,
                            active_211=sr_211, active_322=sr_322, method=selected,
                            max_step=max_step_i, qc_max=qc_max, **work_options,
                        )
                    except (FloatingPointError, RuntimeError):
                        if attempt+1 == len(methods):
                            raise
                        continue
                    if solver_info["message"] == "Integration successful.":
                        break
            except (ValueError, FloatingPointError, RuntimeError) as error:
                log_solution = np.full((len(log_mu_times_case), 4), np.nan)
                solver_info = {
                    "message": f"{type(error).__name__}: {error}",
                    "backend": f"conservative/{selected}" if conservative else f"solve_ivp/{selected}",
                    "nst": np.array([0]), "nfe": np.array([0]),
                    "nje": np.array([0]), "valid_output_count": 0,
                    "terminated_by_event": False, "stop_reason": "exception",
                }
            if not conservative and solver_info["message"] != "Integration successful.":
                diagnostics["solver_retried"][i] = True
                if progress:
                    print(f"    retrying with looser Radau after: {solver_info['message']}",
                          flush=True)
                try:
                    log_solution, solver_info = solve_draft_two_level(
                        initial_i, log_mu_times_case, f_GeV,
                        active_211=sr_211, active_322=sr_322, method="Radau",
                        max_step=max_step_i, rtol=1e-3,
                        atol=(1e-3, 1e-3, 1e-6, 1e-6), qc_max=qc_max,
                    )
                    solver_info["backend"] = "solve_ivp/Radau retry"
                except (ValueError, FloatingPointError, RuntimeError) as error:
                    log_solution = np.full((len(log_mu_times_case), 4), np.nan)
                    solver_info = {
                        "message": f"retry {type(error).__name__}: {error}",
                        "backend": "solve_ivp/Radau retry",
                        "nst": np.array([0]), "nfe": np.array([0]),
                        "nje": np.array([0]), "valid_output_count": 0,
                        "terminated_by_event": False, "stop_reason": "exception",
                    }
        case_runtime = perf_counter() - case_start
        diagnostics["runtime_s"][i] = case_runtime
        diagnostics["steps"][i] = solver_info["nst"][-1]
        diagnostics["function_evaluations"][i] = solver_info["nfe"][-1]
        diagnostics["jacobian_evaluations"][i] = solver_info["nje"][-1]
        diagnostics["message"][i] = solver_info["message"]
        diagnostics["backend"][i] = solver_info["backend"]
        diagnostics["warning_count"][i] = len(caught_warnings)
        diagnostics["warnings"][i] = " | ".join(str(w.message) for w in caught_warnings)
        diagnostics["stop_reason"][i] = solver_info["stop_reason"]
        n_valid = solver_info["valid_output_count"]
        solver_succeeded = (solver_info["message"] == "Integration successful."
                            and n_valid > 0
                            and np.all(np.isfinite(log_solution[:n_valid])))
        if not solver_succeeded:
            if progress:
                print(f"    FAILED: {solver_info['message']} (stored as NaN)", flush=True)
            continue
        try:
            with np.errstate(over="raise", invalid="raise"):
                physical_solution = np.exp(log_solution[:n_valid])
        except FloatingPointError as error:
            diagnostics["message"][i] = "Accepted solution overflowed."
            if progress:
                print(f"    FAILED: accepted solution overflowed (stored as NaN)", flush=True)
            continue
        # Reorder solver columns to: eps211, eps322, a_st (spin), alpha.
        case_result = physical_solution[:, [0, 1, 3, 2]]
        if not sr_211:
            case_result[:, 0] = 0.0
        if not sr_322:
            case_result[:, 1] = 0.0
        if (np.any(case_result[:, 2] <= 0) or np.any(case_result[:, 2] > 1)
                or np.any(case_result[:, 3] <= 0) or np.any(case_result[:, 3] > 1)):
            diagnostics["message"][i] = "Alpha or spin left its physical domain."
            if progress:
                print("    FAILED: alpha or spin left its physical domain (stored as NaN)",
                      flush=True)
            continue

        qc_total = alpha_initial * (case_result[:, 0] + case_result[:, 1])
        if conservative:
            qc_total *= alpha_initial / case_result[:, 3]
        limit_indices = np.flatnonzero(qc_total > qc_max * (1 + 1e-8))
        if len(limit_indices):
            first_invalid = limit_indices[0]
            case_result[first_invalid:] = np.nan
            diagnostics["physical_limit_reached"][i] = True
        if solver_info["terminated_by_event"]:
            diagnostics["physical_limit_reached"][i] = True
        results[i, :n_valid] = case_result
        diagnostics["valid_case"][i] = np.any(np.all(np.isfinite(case_result), axis=1))
        if conservative and return_adaptive_samples and diagnostics["valid_case"][i]:
            samples = solver_info["adaptive_samples"]
            if len(limit_indices):
                samples = samples[samples[:, 0] < mu_times[first_invalid]]
            diagnostics["adaptive_samples"][i] = samples

        if progress:
            total_runtime = perf_counter() - grid_start
            eta = total_runtime / (i + 1) * (n_cases - i - 1)
            print(
                f"    done in {case_runtime:.2f} s | steps={diagnostics['steps'][i]} | "
                f"nfe={diagnostics['function_evaluations'][i]} | "
                f"nje={diagnostics['jacobian_evaluations'][i]} | "
                f"solver={diagnostics['backend'][i]} | "
                f"warnings={diagnostics['warning_count'][i]} | "
                f"t_max={mu_times[last_index] / (mu_case_eV * 1e-9 * yr):.3e} yr | "
                f"total={total_runtime:.1f} s | ETA={eta:.1f} s | "
                f"{diagnostics['message'][i]}",
                flush=True,
            )

    total_runtime = perf_counter() - grid_start
    if progress:
        print(f"Grid computation complete in {total_runtime:.2f} s.", flush=True)
    diagnostics["total_runtime_s"] = total_runtime
    if return_diagnostics:
        return results, diagnostics
    return results


def generate_table(output=None, *, alpha=None, f_GeV=None, chi=None,
                   Mbh_initial_reference=5., t_range_yr=(1e-2, DEFAULT_QC_MAX_AGE_YR),
                   time_points=512, method="auto", max_step=0.1, qc_max=0.1,
                   progress=True, overwrite=False, model="historical"):
    r"""Save the selected two-level Cartesian cloud table and solver diagnostics.

    For each $\alpha_i$, set $\mu=\alpha_i/(GM_{i,\rm ref})$ and include
    $\tau_{\rm max}=\mu t_{\rm max}$ among the shared $\tau=\mu t$ knots.
    The stored $(\varepsilon_{211},\varepsilon_{322},\chi,\alpha)$ follow the
    historical coefficients from Khalaf et al. (arXiv:2609.12052), Eqs.
    (S4a,b). The repaired model uses $q_{c,s}=\alpha_i^2\varepsilon_s/\alpha(t)$
    from Eq. (S5). The historical model retains $q_c=\alpha_i\varepsilon_s$.

    Default axes match the notebook. Failed rows retain their diagnostics.
    The output is published atomically and existing files require overwrite=True.
    """
    if model not in ("historical", "legacy"):
        raise ValueError("model must be historical or legacy")
    output = Path(output) if output is not None else (
        DEFAULT_LEGACY_OUTPUT if model == "legacy" else DEFAULT_OUTPUT
    )
    if output.suffix != ".npz":
        raise ValueError("Output filename must end in .npz")
    if output.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {output}; use --force explicitly")
    axes = [np.geomspace(.005, .2, 60) if alpha is None else alpha,
            np.logspace(19, 15, 25) if f_GeV is None else f_GeV,
            np.linspace(.998, .01, 50) if chi is None else chi]
    axes = [np.asarray(axis, dtype=float) for axis in axes]
    for axis in axes:
        if (axis.ndim != 1 or len(axis) < 2 or np.any(~np.isfinite(axis))
                or np.any(axis <= 0)
                or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))):
            raise ValueError("Each axis needs at least two finite, positive, strictly monotonic values")
    if max(axes[0]) > .2 or max(axes[2]) >= 1:
        raise ValueError("Require alpha <= 0.2 and chi < 1")
    tmin, tmax = map(float, t_range_yr)
    if (not 0 < tmin < tmax < np.inf or not 0 < Mbh_initial_reference < np.inf
            or not isinstance(time_points, (int, np.integer)) or time_points < 2):
        raise ValueError("Require positive reference mass, 0 < t_min < t_max and at least two time points")
    parameters = np.array([[al, f, spin] for al in axes[0] for f in axes[1] for spin in axes[2]])
    mus = np.array([mu_f(al, Mbh_initial_reference) for al in axes[0]])
    cutoffs = mus * 1e-9 * yr * tmax
    tau = np.unique(np.r_[np.geomspace(mus.min() * 1e-9 * yr * tmin,
                                     cutoffs.max(), time_points), cutoffs])
    results, diagnostics = solve_parameter_table(
        parameters, tau, method=method, max_step=max_step, qc_max=qc_max,
        Mbh_initial_reference=Mbh_initial_reference, t_max_yr=tmax,
        progress=progress, return_diagnostics=True, model=model)
    # Preserve every original NPZ key, including diagnostic names.
    names = dict(mu_eV="case_mu_eV", tau_max="case_tau_max",
                 last_time_index="case_last_time_index", steps="ode_steps",
                 function_evaluations="ode_function_evaluations",
                 jacobian_evaluations="ode_jacobian_evaluations",
                 message="ode_messages", backend="ode_backend",
                 warning_count="ode_warning_count", warnings="ode_warnings",
                 valid_case="valid_cases")
    payload = {names.get(key, key): value for key, value in diagnostics.items()}
    payload.update(parameter_table=parameters, parameter_columns=PARAMETER_COLUMNS,
                   result_columns=RESULT_COLUMNS, results=results, mu_times=tau,
                   Mbh_initial_reference=np.array(Mbh_initial_reference),
                   t_range_yr=np.array([tmin, tmax]))
    # Do not invent an eps normalization for the physical qc reader. This
    # reproduces the historical alpha_initial*eps convention used by MC.
    payload["legacy_metadata_json"] = np.array(json.dumps(dict(
        model="legacy_two_level", generator_version=1,
        qc_convention="alpha_initial*eps", initial_log_occupation=-100.,
        method=np.asarray(method).tolist(), max_step=np.asarray(max_step).tolist(),
        qc_max=qc_max, year_GeV_inverse=yr,
        rtol=1e-4, atol=[1e-4, 1e-4, 1e-7, 1e-7],
        retry_rtol=1e-3, retry_atol=[1e-3, 1e-3, 1e-6, 1e-6]), sort_keys=True))
    if model == "legacy":
        del payload["legacy_metadata_json"]
        payload.update(
            cloud_model=np.array("legacy"),
            cloud_model_version=np.array(CONSERVATIVE_TWO_LEVEL_VERSION),
            incomplete=np.array(not np.all(diagnostics["valid_case"])),
            eps_convention=np.array("N/(G*M_initial^2)"),
            physical_qc_formula=np.array("alpha_initial**2 * eps / alpha(t)"),
            manifest_json=np.array(json.dumps(dict(
                cloud_model="legacy", cloud_model_version=CONSERVATIVE_TWO_LEVEL_VERSION,
                occupation_model="legacy_two_level_conservative_fluxes",
                method=np.asarray(method).tolist(), max_step=np.asarray(max_step).tolist(),
                rtol=CONSERVATIVE_TWO_LEVEL_RTOL, qc_max=qc_max,
                year_GeV_inverse=yr, initial_log_occupation=-100.), sort_keys=True)),
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.stem}.{uuid4().hex}.tmp.npz")
    try:
        np.savez_compressed(temporary, **payload)
        if overwrite:
            temporary.replace(output)
        else:
            # Atomic publication without clobbering a file created mid-run.
            output.hardlink_to(temporary)
    finally:
        temporary.unlink(missing_ok=True)
    if progress:
        failed = int(np.count_nonzero(~diagnostics["valid_case"]))
        print(f"Saved {output}: {len(parameters)} cases, {failed} failed, "
              f"{int(diagnostics['physical_limit_reached'].sum())} physical stops", flush=True)
    return diagnostics


def main(argv=None):
    """CLI for full or custom legacy grids; exit nonzero if any row failed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--model", choices=("legacy", "historical"), default="historical",
                        help="Conservative two-level model or archived notebook evolution")
    parser.add_argument("--alpha", type=float, nargs="+", help="Custom initial-alpha axis (default: 60 points, .005 to .2)")
    parser.add_argument("--f-gev", type=float, nargs="+", help="Custom f axis in GeV (default: 25 points, 1e19 to 1e15)")
    parser.add_argument("--chi", type=float, nargs="+", help="Custom initial-spin axis (default: 50 points, .998 to .01)")
    parser.add_argument("--time-points", type=int, default=512, help="Logarithmic tau knots before adding age cutoffs")
    parser.add_argument("--t-min-yr", type=float, default=1e-2)
    parser.add_argument("--t-max-yr", type=float, default=DEFAULT_QC_MAX_AGE_YR)
    parser.add_argument("--reference-mass-msun", type=float, default=5.)
    parser.add_argument("--method", choices=("auto", "LSODA", "Radau", "BDF"), default="auto")
    parser.add_argument("--max-step", type=float, default=.1, help="Maximum step in log(tau)")
    parser.add_argument("--qc-max", type=float, default=.1,
                        help="Stop when the selected model's total cloud fraction reaches this value")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--force", action="store_true", help="Explicitly allow replacing the output file")
    args = parser.parse_args(argv)
    diagnostics = generate_table(
        args.output, alpha=args.alpha, f_GeV=args.f_gev, chi=args.chi,
        Mbh_initial_reference=args.reference_mass_msun,
        t_range_yr=(args.t_min_yr, args.t_max_yr), time_points=args.time_points,
        method=args.method, max_step=args.max_step, qc_max=args.qc_max,
        progress=not args.quiet, overwrite=args.force, model=args.model)
    return int(np.any(~diagnostics["valid_case"]))


if __name__ == "__main__":
    raise SystemExit(main())

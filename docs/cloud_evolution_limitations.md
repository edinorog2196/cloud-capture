# Cloud evolution and numerical validation

## Production grid

The [two-level grid](data.md#rebuild-the-cloud-tables) spans 15 Gyr at a
reference mass of 5 solar masses. Each trajectory uses 604 shared time
coordinates and adaptive samples. Grid dimensions are initial coupling,
decay constant and spin, in that order.

| Model | Grid shape | Valid rows | Physical stops | Failed rows |
|---|---|---:|---:|---:|
| Conservative two-level v2 | 93 × 64 × 51 | 303,552 | 170 | 0 |

Physical stops are included in the valid count.

The table stores `eps_s = N_s/(G M_i^2)`. The physical fraction used in rates
is `q_s = mu N_s/M(t) = alpha_i^2 eps_s/alpha(t)`.
A physical stop preserves only the valid prefix. A numerical failure blocks
publication of the table. A complete grid alone does not establish the
accuracy of the [rate and exclusion calculations](model.md).

## Optional corrected v5 network

The corrected solver evolves 33 levels with one initial quantum per level,
self-gravity and multipole GW transitions. The finite-f approximation
includes coherent contact terms in the two dominant 211/322 reactions.
The other levels retain their gravitational interactions. See
[Foster and Rodd, Eqs. (6), (8), (S48)–(S54)](https://arxiv.org/html/2611.18833).
The direct plot shows two occupations. The mass and spin include the
whole network. The rate model still uses only the 211 and 322 encounter
responses. A corrected grid therefore changes the cloud histories without
adding encounter kernels for the other levels.

## Two-level balance

`legacy` v2 uses rounded 211/322 coefficients, initial mode
gates and log-occupation seeds. The solver reconstructs the black-hole
mass and spin from total energy and angular momentum after subtracting cloud
and escaped contributions. It uses `omega_s = omega_X = mu` for the energy
budget, and retains the angular momentum carried by scalar emission,
annihilation and the 322→211 GW transition. At this order the transition's
binding-energy difference is omitted. [Khalaf et al., arXiv:2609.12052,
Eqs. (S4a,b) and (S5)](https://arxiv.org/html/2609.12052v1)
[Foster and Rodd, arXiv:2611.18833, Eq. (S54)](https://arxiv.org/html/2611.18833)

Writing `B` for the net particle-number flux into the horizon in units of
`mu*G*M_i^2`, the mass equation is `d ln(alpha)/d(mu*t) = alpha_i^2*B/alpha`.
The corresponding spin equation includes the changing-mass contribution
`-2*chi*d ln(alpha)/d(mu*t)`.

The solver compares two integrations at the saved times. Each mode fraction
must agree within 2% relative plus 1e−7 absolute, and coupling and spin
within 1e−4 relative plus 1e−7 absolute. Terminal events must agree to 1e−3
in log age and yield the same valid prefix. The default cloud stop is
`sum(q_s) = 0.1`. Stiff trajectories can use logarithmic variables and
further step refinement under the same acceptance criteria.

## Interpolation limits

For rates the quantity is `q_s = mu N_s / M(t)` from
[Khalaf et al., Eq. (S5)](https://arxiv.org/html/2609.12052v1).
The reader compares the larger mode to 1e−6. In cells crossing the initial
superradiance boundary it interpolates on the corresponding growth branch
and retains both evolved occupations. It adjusts the first growth time for
the one-particle seed and uses the available spin to limit early extraction.
For a resolved secondary burst, it estimates the transfer time from measured
delays and the quadratic 211 dependence of the stimulated growth rate.
An early 322 pulse can exceed 1e−6 while staying below the 1e−5
alignment marker. If it depletes before a sustained later rise, use its
measured peak for the early pulse and the crossing for the later rise.
These are local interpolation rules motivated by
[Foster and Rodd, Eqs. (S51)–(S54)](https://arxiv.org/html/2611.18833v1).
They do not replace the ODE for resolving short transitions.

A comparison at `alpha_i = 0.15`, `chi_i = 0.300`, `M_i = 9.59775 M_sun`
and `f = 1e19 GeV` gave the same cloud selection as direct integration at
408 ages from 100 Myr through 10 Gyr. At `alpha_i = 0.097`, `chi_i = 0.384`
and `M_i = 9.760 M_sun`, the high-f control disagreed at two of 408 ages
near 154 Myr. Interpolation errors near threshold can change a rate
decision. Resolve narrow features with a direct integration.

## Reproduce selected checks

```bash
python -m pytest --with-data --with-slow tests/test_cloud_evolution.py tests/test_cloud_grid_legacy.py tests/test_cloud_table_plots.py -q
python scripts/cloud_grid.py --help
```

Use the [cloud notebook](notebooks.md#rerun-with-rebuilt-tables) for direct
evolution and saved-table inspection. Its fixed-μ view
rescales time at fixed reference seeds. Choose `GRID_MU_EV=None` to plot
native ages. Resolve individual narrow pulses with direct integration.

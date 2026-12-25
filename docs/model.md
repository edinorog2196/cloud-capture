# Model and numerical conventions

Physical-function docstrings give the implemented formulas and paper equation
numbers. For example, `help(core.Rnl)` shows the bound radial wavefunction and
its normalization, and `help(rate_numerics.relative_speed_pdf)` gives the
dimensionless relative-speed density. The module overview collects the rate
measures and units. [Rate equations](../scripts/fast_rates.py) ·
[Cloud evolution and validation](cloud_evolution_limitations.md)

## Rate measure and population

- Velocity densities use the normalized three-dimensional measure, with separate
  radial normalization for each species. Each unordered initial BH pair is counted once.
- Cloud calculations integrate **initial masses**. Evolved encounter masses set
  observed mass and mass-ratio cuts; cloud-host identity survives a mass-order flip.
- The production default is `population_model="rasskazov"`:
  `dN/dm = 2 k M_SMBH F_initial(m) zeta(m, M_SMBH)`, with k=0.00286/M☉ and
  T=12 Gyr. Both initial masses receive zeta weights, without renormalizing F.
- Production zeta uses one universal orbital-decay ODE table per Python process,
  followed by interpolation with the selected physical radius. T is distinct
  from the sampled cloud age. `population_model="fixed"` retains fixed abundance.
- GN/paper reproduction uses explicitly labeled **fitted zeta** and its own paper
  inputs. Agreement there does not make every production model identical to the paper.

## Radius, xi and units

Production uses `log10(r0/pc) = A log10(M_SMBH/1e8 M☉) + B`, with A=0.75,
B=1.601 and segregation p0=0.5. Named radius comparisons read
`R_INFL_PRESCRIPTIONS` in `fast_rates.py`, including the Thomas fit.

For empirical radii defined by `M_star(<r_SOI)=M_SMBH`, we consistently
assume `rho_star ~ r^-3/2` to convert to `M_star(<r0)=2*M_SMBH`:
`r0=2^(2/3)*r_SOI`, or `delta B=log10(2)/1.5=0.200686664`.
This is our model approximation, consistent with the Rasskazov migration
background, not a universal stellar slope measured by Hannah or Thomas.
The shared conversion lives in `R_INFL_MASS_CONVERSION_DEX`.

| Prescription | A | B used in code |
|---|---:|---:|
| Hannah dynamical sample (default) | 0.75 | 1.601 |
| Hannah full sample (alternative) | 0.62 | 1.711 |
| Thomas | 0.811965812 | 1.347524271 |
| Rasskazov | 0.543 | 1.256 |

[Hannah Eq. 16](https://arxiv.org/html/2407.10911v1#S6.SS1) gives the
unconverted intercepts 1.40 and 1.51; we add the shared conversion and round
both to three decimals. Hannah fits individual galaxy density profiles;
an empirical conversion would require recomputing individual radii and refitting.
[Thomas Figs. 3–4](https://arxiv.org/pdf/1604.01400) additionally requires
eliminating the core radius and converting kpc to pc. Our converted Thomas
radius is 1.63097 pc at 4e6 solar masses.
[Rasskazov Eqs. 10–11 and 33](https://arxiv.org/pdf/1902.03242) already uses
2*M_SMBH in stars: its 3.14 pc law gives B=1.256011, rounded to 1.256;
no additional mass-convention shift is applied.

The radius coefficients enter the rate integral. Compare the stored A and B
values with the prescription before combining runs.

**xi multiplies both intrinsic and detection rates.** API/cluster default is 3.
The standard paper rescaling is an additional 2.5, giving 7.5 for a stored-xi=3
run. Radius comparisons instead use the registry's associated xi: 7.5 for the
Hannah prescriptions and 3 for Thomas, Rasskazov and M–sigma. Check each cell's
explicit settings and metadata before applying an extra plot multiplier.

| Quantity | Units |
|---|---|
| Intrinsic fast-rate archive | Mpc^-3 yr^-1 |
| Intrinsic analysis plots and GN outputs | Gpc^-3 yr^-1; fast archives need ×1e9 |
| Detection rate | yr^-1 |

## Sampler and detector

`detection_rate_tot` and `merger_rate_tot` use log-uniform host-mass importance
sampling, randomized strata in the ordered initial-mass coordinates, and
conditional velocity quadrature split at wbar=1. Defaults: **1M draws,
20 batches, 10×10 strata, 4 nodes per velocity subinterval**. Each batch must
contain a multiple of 100 draws at the default stratification.

Errors are independent-batch standard errors and exclude quadrature bias.
Catalog `wbar` is NaN after marginalization; use `merger_weight` for intrinsic
histograms and `detection_weight` for detector histograms. ESS diagnoses weight
concentration, not the uncertainty by itself. Rare bins can remain noisy.

The `_legacy` APIs retain the earlier estimator. The shared low-level total
kernel supports both branches; `detection_rate_Mtot_q` remains the fixed-binary
estimator. Cluster jobs call the canonical improved total-rate API.

The standard O4 scans use an SNR threshold of 8 and an initial eccentricity
of 0.99. Distance tables store squared luminosity reach in Mpc² at equal
mass. The harmonic sum weights each term by `1/(n² ASD(f_n)²)` and uses
the Peters factor `(1+e0)²`. The tag `snr4` identifies the detector model
version. Tables record the noise-curve hash and eccentricity.
See [ET-D setup](data.md#optional-et-d-detector) for the optional detector.

The public rate functions pass frequency and amplitude spectral density
arrays into both compiled population kernels. An unnamed primary detector
uses the active curve unless the supplied tables identify a detector.
`set_detector_noise` compares both arrays on each reload. Only a changed
curve requires refreshing the compiled direct-distance and horizon routines.
If you defer this with `recompile=False`, call `set_detector_noise` with the
default options for that detector before using direct evaluators.
For a distinct secondary detector, set `detector_et` or use the tables returned
by its named loaders. Raw unnamed secondary tables support interpolation only.
If a draw requires a direct calculation beyond them, the batch fails instead
of reporting a partial rate.

Use the sampling checks in the rate notebook to compare velocity quadrature
and mass sampling at fixed seed, sample count and physical parameters.

## Encounter-kernel integration

The encounter example imports `PRODUCTION_TRANSFER_NUMERICS` from
`compute_transfer.py`: b2b/b2f multipole limits 6/10, initial/max bound levels
6/35, threshold 1e-4, and at most 1000 continuum momentum points. These match
the combined cluster launcher. Only angular and mass-ratio coverage are reduced.

For a 211 encounter at `rp/rB=10`, alpha=0.05, q=0.1, qc=0.01 and both
angles zero, the production settings give `P_b2f=8.49318940027e-4` and
`DeltaE_orb/M1=-3.65461931467e-9`.

Both 211 and 322 use the regular attractive Coulomb function
`F_l(-1/rho,rho*y)`, with initial data from the regular power series and
outward integration on the radial grid. The overlap uses the same trapezoid
rule with cumulative inner and outer integrals. Each orbital integral is
shared across the angular tracks before the Wigner rotations are applied.
[Khalaf et al., arXiv:2609.12052, Eqs. (S9), (S20)–(S24)](https://arxiv.org/html/2609.12052v1)
[NIST DLMF, Eqs. 33.2.1 and 33.2.5](https://dlmf.nist.gov/33.2)

At the 322 knot `rp/rB=10.01438398754`, alpha=q=0.1, qc=0.01 and zero angles,
the total orbital loss magnitudes in units of the primary mass are
`3.4523363e-7`, `3.4565506e-7` and `3.4570012e-7` at multipole limits 10,
12 and 14. The production limit is 10. These spot checks probe the
multipole truncation at individual pericenters.

## Approximations and coverage

Default `invalid_cloud_state_policy="gw_only"` uses unevolved GW-only capture
for uncovered evolution states. `cloud_response_q_policy="nearest"` uses the
nearest available response boundary. Both are recorded in metadata; use `error`
for strict coverage checks and inspect affected contributions before interpretation.

Detection plots compare model predictions with posterior-derived rate bounds.
Such crossings are conditional consistency tests, not a full posterior inference
of the cloud-model parameters.

### Post-capture encounters

The geometric third-body diagnostic uses Rasskazov for both capture weights and
perturber density. `bh_perturber_number_density` integrates the same initial-mass
cusp with one zeta factor per perturber; xi is not a local-density multiplier.
It remains a geometric cross-section proxy, without gravitational focusing,
binary hardness, ordinary stars or separate cloud evolution of the perturbers.

For [Fig. S7](paper_figures.md#reproducing-fig-s7), use $c=1$ and neglect angular
momentum transfer. The incoming parabolic pericenter fixes the angular momentum.
With the physical binding ceiling including the GW floor, the post-capture orbit is

$$
a=\frac{GM_{\rm tot}}{w_{\max}^2-w^2},\qquad
1-e_0^2=\frac{2r_{\rm p,in}}{a},\qquad
r_{\rm p,post}=\frac{2r_{\rm p,in}}{1+e_0}.
$$

The geometric estimate uses the initial binary size throughout,
$\tau_3^{-1}=n_{\rm BH}\pi a^2 v_K$. The GW time integrates Peters evolution
from the reconstructed orbit to the last stable orbit. At fixed draw, the
ratio $\tau_3/\tau_{\rm GW}$ decreases with speed. Invert it for the speed
corresponding to each histogram edge. Integrate $U_{12}(u)\,du/u$ above that
speed and divide by the integral over the entire capture interval
$10^{-7}<u<\min(2,w_{\max}/v_{\rm esc})$. The kinematic cap applies only to
the integral. Replacing the binding ceiling by the cap would change the energy.

For each detector selection use the same O4 volume at the incoming pericenter
and fixed $e_0=0.99$ before and after the veto. With $p_i$ the conditional
fraction below unity and $W_i$ the detector-weighted contribution, the paired
rates are $\sum_i W_i/N$ and $\sum_i W_i(1-p_i)/N$. Both divide by the original
draw count. The time comparison alone gives no disruption probability. It also
omits the effects of flybys before capture.

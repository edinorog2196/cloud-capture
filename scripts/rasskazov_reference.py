"""Direct quadrature of Rasskazov \\& Kocsis (2019) printed Eq.43.

Includes instantaneous 12-Gyr dynamical-friction accumulation (Eqs.23,34),
SMBH mass function (Eq.42), and printed rmin/r0 (Eq.43f). Integrates the
unordered mass triangle once, with dm1 dm2 (the Eq.43a Jacobian removed).
This reference uses their approximate capture formula, not fast_rates.py.
"""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from numba import njit
from numpy.polynomial.legendre import leggauss

if __package__:
    from .plot_fonts import use_roman_fonts
    from .data_io import INPUT_DIR, OUTPUT_DIR, FIGURES_DIR
    from .gn_model import normalized_mass_pdf
    from .rate_numerics import relative_speed_pdf, radial_normalization, bh_mass_pdf, velocity_normalization
else:
    from plot_fonts import use_roman_fonts
    from data_io import INPUT_DIR, OUTPUT_DIR, FIGURES_DIR
    from gn_model import normalized_mass_pdf
    from rate_numerics import relative_speed_pdf, radial_normalization, bh_mass_pdf, velocity_normalization

OUT=Path(__file__).resolve().parents[1]/'data/output/msigma_comparison'

def zeta(m,M):
    r"""Evaluate the published fitted migration enhancement at T=12 Gyr.

    zeta = 1+7.5 [1-(1+1.016 (12 Gyr/t_DF)^0.740)^(-0.1308)],
    t_DF/Gyr = 4.1 (m/10 Msun)^(-1) (M/4e6 Msun)^1.31, for SMBH mass M.
    Rasskazov & Kocsis (arXiv:1902.03242v2), Eqs. (21)-(23), (34).

    Args:
        m: Initial stellar BH mass in Msun; scalar or broadcastable array.
        M: SMBH mass in Msun, using the paper's embedded radius scaling.

    Returns:
        float or ndarray: Dimensionless enhancement of dN/dm. This reference
            fit is distinct from the production direct-ODE interpolation.
    """
    tdf=4.1*(m/10.)**-1*(M/4e6)**1.31
    return 1+7.5*(-np.expm1(-.2*.654*np.log1p(1.016*(12./tdf)**.740)))

def rate(beta,n=64,mmax=40.,host_max=1e7,xi=3.,df=True,method='43',
         host_min=1e5,q_max=1.,primary_min=5.):
    r"""Integrate the paper's approximate intrinsic GW rate over unordered pairs.

    R = xi integral dH (dn_gal/dH) integral_(m2<=m1) dm1 dm2
    [d^2 Gamma_0/(dm1 dm2)] zeta_1 zeta_2, in Gpc^-3 yr^-1.
    Here H is the SMBH mass. Rasskazov & Kocsis (arXiv:1902.03242v2),
    Eqs. (24), (30), (35), (42)-(43); Eq. (43a) converts the mass coordinates.
    The cuts impose m1 >= primary_min and m2/m1 <= q_max. With df=False
    both enhancements are set to one.

    Args:
        beta: Initial mass-PDF exponent, F(m) proportional to m**(-beta).
        n: Gauss--Legendre nodes per mass/host dimension.
        mmax: Upper stellar BH mass [Msun]; the lower bound is 5 Msun.
        host_max, host_min: SMBH integration bounds [Msun].
        xi: Multiplicative rate scatter correction, applied once.
        df: Include the published fitted migration enhancement when true.
        method: "43" for the printed approximation, "24" for its alternate
            assembly with the stated influence radius.
        q_max: Upper secondary/primary mass ratio in (0,1].
        primary_min: Lower primary BH mass [Msun].

    Returns:
        float: Intrinsic merger rate in Gpc^-3 yr^-1 for p0=0.5 and T=12 Gyr.
            No detector volume is applied.
    """
    if method not in ('24','43') or not 0<q_max<=1:
        raise ValueError('Require method 24 or 43 and 0<q_max<=1')
    if not 0<host_min<host_max or mmax<=5 or xi<=0:
        raise ValueError('Invalid mass bounds or xi')
    lower=max(5.,primary_min,5./q_max)
    if lower>=mmax:return 0.0
    x,w=leggauss(n);u=(x+1)/2;w=w/2
    a=(lower+(mmax-lower)*u)[:,None,None]
    b=5+(q_max*a-5)*u[None,:,None]
    M=np.exp(np.log(host_min)+np.log(host_max/host_min)*u)[None,None,:]
    measure=(mmax-lower)*(q_max*a-5)*M*np.log(host_max/host_min)*w[:,None,None]*w[None,:,None]*w[None,None,:]
    mt=a+b;eta=a*b/mt**2;p0=.5
    polynomial=9-6*p0*mt/mmax+4*p0**2*a*b/mmax**2
    pdf=normalized_mass_pdf(a,beta,5.,mmax)*normalized_mass_pdf(b,beta,5.,mmax)
    eta_factor=(340*np.pi/3*eta)**(2/7)
    exponent=11/14-p0*mt/mmax
    if method == '24':
        G=1.47662/3.0856e13
        sigma=200*(M/3.097e8)**(1/4.384)
        r0=G*M*(299792/sigma)**2
        log_inner=np.log(6.9e-5*(M/4e6)**.69*(r0/3)**.31*(a/20)**.28/r0)
    else:
        log_inner=np.log(2.6e-5*(M/4e6)**.35*(a/20)**.28)
    radial=-log_inner*np.where(np.abs(exponent*log_inner)<1e-8,1+exponent*log_inner/2,np.expm1(exponent*log_inner)/np.where(exponent*log_inner==0,1,exponent*log_inner))
    host=7.7e-3/(M*np.log(10))*(M/6.4e7)**(-.11)*np.exp(-(M/6.4e7)**.49)
    enhancement=zeta(a,M)*zeta(b,M) if df else 1.
    if method=='43':prefactor=8.4e-16*(xi/1.4)*(M/4e6)**(3/28)
    else:
        # Independently assemble Eq.24 with physical constants and exact Eq.31.
        G=1.47662/3.0856e13;c=299792*31556900/3.0856e13
        sigma=200*(M/3.097e8)**(1/4.384);r0=G*M*(299792/sigma)**2
        prefactor=xi*G**(17/14)*c*(2*.00286*M)**2/(16*M**(11/14)*r0**(31/14))
    val=prefactor*polynomial*mt**2*pdf*eta_factor*radial*host*enhancement
    return float(np.sum(val*measure)*1e9)

def run():
    r"""Check mass quadrature convergence and save the beta-scan reference JSON.

    Uses the explicitly configured 5--40 Msun reference population and
    prints rates in Gpc^-3 yr^-1; it does not launch cluster jobs."""
    rows=[]
    for beta in (.5,1.,1.5,2.,2.5):
        lo=rate(beta,48);hi=rate(beta,96)
        assert abs(hi/lo-1)<1e-5
        row=dict(beta=beta,eq43_xi3=hi,quadrature_relative_change=abs(hi/lo-1),eq43_no_df_xi3=rate(beta,96,df=False),eq24_xi3=rate(beta,96,method='24'),eq43_hostmax1e9_xi3=rate(beta,96,host_max=1e9),picture_eq46=.02*np.exp(1.06*(1-beta)))
        rows.append(row);print(row)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/'rasskazov_reference.json').write_text(json.dumps(dict(source='https://arxiv.org/html/1902.03242v2',mass_range=[5,40],host_range=[1e5,1e7],xi=3,p0=.5,pair_measure='ordered m1>=m2 triangle, no extra factor two',rows=rows),indent=2)+'\n')



# Matched paper reproductions, migrated from the original comparison notebook.
REFERENCE_SCRIPT_DIR = Path(__file__).resolve().parent
FIGURE5_OUT = OUTPUT_DIR / 'gn_model/rasskazov_figure5'
FULL_VELOCITY_OUT = OUTPUT_DIR / 'gn_model/rasskazov_full_velocity'
FIGURE5_POINTS = INPUT_DIR / 'population/rasskazov_figure5_points.json'
FIGURE5_PDF = FIGURES_DIR / 'gn_model/rasskazov_figure5_reproduction.pdf'
FULL_VELOCITY_PDF = FIGURES_DIR / 'gn_model/rasskazov_full_velocity_comparison.pdf'


def figure5_rate(beta, p0=0.5, mmax=50.0, host_min=100000.0, host_max=1000000000.0, xi=1.4, method='43', n=64, coordinates='triangle'):
    """Integrate dm_primary dm_secondary dM_host, each unordered pair once.

    R = xi integral dH (dn_gal/dH) integral_(m2<=m1) dm1 dm2
    [d^2 Gamma_0/(dm1 dm2)] zeta_1 zeta_2, in Gpc^-3 yr^-1.
    Here H is the SMBH mass. Rasskazov & Kocsis (arXiv:1902.03242v2),
    Eqs. (24), (30), (35), (42)-(43); Eq. (43a) converts the mass coordinates.

    Eq.43's dln(Mtot)dq Jacobian Mtot^2/(1+q)^2 cancels upon
    conversion to dm_primary dm_secondary. The remaining Mtot^2 is physical.
    No detector, cloud, probability, or finite-pericenter cuts are imposed.
    """
    assert method in ('43', '24', '24_old_radius')
    x, w = leggauss(n)
    u = (x + 1) / 2
    w = w / 2
    a = (5 + (mmax - 5) * u)[:, None, None]
    b = 5 + (a - 5) * u[None, :, None]
    M = np.exp(np.log(host_min) + np.log(host_max / host_min) * u)[None, None, :]
    measure = (mmax - 5) * (a - 5) * M * np.log(host_max / host_min) * w[:, None, None] * w[None, :, None] * w[None, None, :]
    if coordinates == 'total_q':
        mt_nodes = np.concatenate((10 + (mmax - 5) * u, mmax + 5 + (mmax - 5) * u))
        mt_weights = np.tile((mmax - 5) * w, 2)
        mt_grid = mt_nodes[:, None, None]
        qmin = np.maximum(5 / (mt_grid - 5), mt_grid / mmax - 1)
        q = qmin + (1 - qmin) * u[None, :, None]
        a = mt_grid / (1 + q)
        b = q * a
        measure = mt_weights[:, None, None] * (1 - qmin) * w[None, :, None] * mt_grid / (1 + q) ** 2 * M * np.log(host_max / host_min) * w[None, None, :]
    elif coordinates != 'triangle':
        raise ValueError(coordinates)
    mt = a + b
    eta = a * b / mt ** 2
    polynomial = (3 - 2 * p0 * a / mmax) * (3 - 2 * p0 * b / mmax)
    pdf = normalized_mass_pdf(a, beta, 5.0, mmax) * normalized_mass_pdf(b, beta, 5.0, mmax)
    exponent = 11 / 14 - p0 * mt / mmax
    G = 1.47662 / 30856000000000.0
    c = 299792 * 31556900 / 30856000000000.0
    if method == '43':
        prefactor = 8.4e-16 * (xi / 1.4) * (M / 4000000.0) ** (3 / 28)
        inner = 2.6e-05 * (M / 4000000.0) ** 0.35 * (a / 20) ** 0.28
    else:
        sigma = 200 * (M / 309700000.0) ** (1 / 4.384) if method == '24' else 200 * (M / 130000000.0) ** 0.25
        r0 = G * M * (299792 / sigma) ** 2
        prefactor = xi * G ** (17 / 14) * c * (2 * 0.00286 * M) ** 2 / (16 * M ** (11 / 14) * r0 ** (31 / 14))
        inner = 6.9e-05 * (M / 4000000.0) ** 0.69 * (r0 / 3) ** 0.31 * (a / 20) ** 0.28 / r0
    log_inner = np.log(inner)
    y = exponent * log_inner
    ratio = np.ones_like(y)
    np.divide(np.expm1(y), y, out=ratio, where=y != 0)
    radial = -log_inner * ratio
    host = 0.0077 / (M * np.log(10)) * (M / 64000000.0) ** (-0.11) * np.exp(-(M / 64000000.0) ** 0.49)
    integrand = prefactor * polynomial * mt ** 2 * pdf * (340 * np.pi / 3 * eta) ** (2 / 7) * radial * host * zeta(a, M) * zeta(b, M)
    return float(np.sum(measure * integrand) * 1000000000.0)

def reproduce_figure5():
    r"""Compute Figure 5 reference curves and save convergence/provenance JSON.

    Compares 40/50 Msun upper masses, radius formulas, and equivalent mass
    coordinates against the tracked paper points. Assertion failures stop
    acceptance of unconverged results; this uses the published fitted zeta."""
    FIGURE5_OUT.mkdir(parents=True, exist_ok=True)
    paper = json.loads((FIGURE5_POINTS).read_text())
    rows = []
    for panel in ('left', 'right'):
        for curve in paper[panel]:
            for x, published in zip(curve['x'], curve['rate']):
                kw = dict(beta=curve['beta'])
                kw.update(host_min=x) if panel == 'left' else kw.update(p0=x)
                values = {f'eq43_mmax{m}': figure5_rate(**kw, mmax=m) for m in (40, 50)}
                values['eq24_mmax50'] = figure5_rate(**kw, method='24')
                high = figure5_rate(**kw, n=96)
                change = abs(high / values['eq43_mmax50'] - 1)
                assert change < 2e-05, (kw, change)
                rows.append(dict(panel=panel, beta=curve['beta'], x=x, published=published, **values, quadrature_relative_change=change, relative_residual=values['eq43_mmax50'] / published - 1))
    sensitivity = []
    for beta in (1.0, 2.35, 3.0):
        sensitivity.append(dict(beta=beta, **{f'{method}_mmax{m}': figure5_rate(beta, method=method, mmax=m, n=96) for method in ('43', '24', '24_old_radius') for m in (40, 50)}, hostmax_1e8=figure5_rate(beta, host_max=100000000.0), hostmax_1e10=figure5_rate(beta, host_max=10000000000.0)))
    coordinate_checks = []
    for beta, p0 in ((1.0, 0.5), (2.35, 0.5), (1.0, 1.3)):
        triangle = figure5_rate(beta, p0=p0, n=96)
        total_q = figure5_rate(beta, p0=p0, n=96, coordinates='total_q')
        relative_difference = abs(total_q / triangle - 1)
        assert relative_difference < 1e-06
        coordinate_checks.append(dict(beta=beta, p0=p0, relative_difference=relative_difference))
    result = dict(units='Gpc^-3 yr^-1', source='refs/Rasskazov_2019_ApJ_881_20.pdf', settings=dict(mmin=5, mmax=50, p0=0.5, xi=1.4, T_Gyr=12, host_min=100000.0, host_max=1000000000.0, k=0.00286, pair_counting='unordered triangle once'), caveats=['50 Msun agrees with introduction and Fig6 endpoint, but Eq24 text says 40.', 'Host upper bound 1e9 is an explicit choice; tested 1e8 and 1e10.', 'Eq43 embeds the older radius scaling, unlike Eqs31-33.', 'This reproduces the approximate paper formula, not the full velocity calculation.'], rows=rows, sensitivity=sensitivity, coordinate_checks=coordinate_checks)
    (FIGURE5_OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print('beta | Figure5 | Eq43, 50 | Eq43, 40 | Eq24 stated radius, 50')
    for b in (1.0, 2.35, 3.0):
        r = next((r for r in rows if r['panel'] == 'right' and r['beta'] == b and (abs(r['x'] - 0.5) < 1e-05)))
        print(b, *(f'{r[k]:.7g}' for k in ('published', 'eq43_mmax50', 'eq43_mmax40', 'eq24_mmax50')))
    for p in ('left', 'right'):
        res = [abs(r['relative_residual']) for r in rows if r['panel'] == p]
        print(p, 'maximum fractional residual:', max(res))
    return plot_figure5()

def plot_figure5():
    r"""Read the saved Figure 5 comparison, save its PDF, and return the figure.

    Run reproduce_figure5 first. Rates are in Gpc^-3 yr^-1; no numerical
    integration is triggered by this plotting function."""
    FIGURE5_PDF.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    result = json.loads((FIGURE5_OUT / 'results.json').read_text())
    use_roman_fonts()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
    colors = {1.0: '#255b9b', 2.35: '#d17620', 3.0: '#24866d'}
    for ax, panel in zip(axes, ('left', 'right')):
        for beta, color in colors.items():
            rows = [r for r in result['rows'] if r['panel'] == panel and r['beta'] == beta]
            x = [r['x'] for r in rows]
            ax.plot(x, [r['published'] for r in rows], 'o', color=color, ms=4, mfc='white', label=f'$\\beta={beta:g}$')
            for key, style in [('eq43_mmax50', '-'), ('eq43_mmax40', ':'), ('eq24_mmax50', '--')]:
                ax.plot(x, [r[key] for r in rows], style, color=color, lw=1.5)
        ax.set_yscale('log')
        ax.grid(alpha=0.18)
        ax.set_ylabel('$\\mathcal{R}\\;[\\mathrm{Gpc}^{-3}\\,\\mathrm{yr}^{-1}]$')
        ax.set_xlabel('$M_{\\mathrm{SMBH,min}}\\;[M_\\odot]$' if panel == 'left' else '$p_0$')
        ax.set_title('$p_0=0.5$' if panel == 'left' else '$M_{\\mathrm{SMBH,min}}=10^5\\,M_\\odot$')
    axes[0].set_xscale('log')
    axes[0].legend(fontsize=9)
    handles = [Line2D([], [], color='black', marker='o', mfc='white', ls='', label='Published Figure 5'), Line2D([], [], color='black', ls='-', label='Eq.43, $m_{\\max}=50$'), Line2D([], [], color='black', ls=':', label='Eq.43, $m_{\\max}=40$'), Line2D([], [], color='black', ls='--', label='Eqs.24+31, $m_{\\max}=50$')]
    fig.legend(handles=handles, loc='lower center', ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.03))
    fig.suptitle(r'Rasskazov and Kocsis (2019), GW-only reproduction, $\xi=1.4$, $T=12$ Gyr')
    fig.text(0.5, 0.015, 'Host upper bound $10^9\\,M_\\odot$; each unordered pair counted once; no fitted amplitude.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 0.94))
    fig.savefig(FIGURE5_PDF)
    return fig

REFERENCE_G = 1.47662 / 30856000000000.0
REFERENCE_C = 299792 * 31556900 / 30856000000000.0

@njit(cache=not __package__)
def _velocity_moments(p1, p2, nodes, weights):
    """Integrate the relative-speed PDF and its GW capture moment.

    For u = w/v_esc, the two integrals are integral_0^2 P(u) du = 1
    and integral_0^2 u^(-11/7) P(u) du. The power follows from
    sigma_GW w ~ w^(-11/7) in O'Leary et al. (arXiv:0807.2638v2),
    Eq. (17); P uses Khalaf et al. (arXiv:2609.12052v1), Eqs. (S46), (S49)."""
    normalization = 0.0
    capture = 0.0
    for i in range(len(nodes)):
        t = nodes[i]
        for u, jac in ((t * t, 2 * t), (1 + t, 1.0)):
            pdf = relative_speed_pdf(u, p1, p2)
            normalization += weights[i] * jac * pdf
            capture += weights[i] * jac * pdf * u ** (-11 / 7)
    return (normalization, capture)

@njit(cache=not __package__)
def _compiled_reference_zeta(m, M):
    """Return the fitted enhancement used by the compiled reference integrator.

    zeta = 1+7.5 [1-(1+1.016 (12 Gyr/t_DF)^0.740)^(-0.1308)],
    t_DF/Gyr = 4.1 (m/10 Msun)^(-1) (M/4e6 Msun)^1.31, for SMBH mass M.
    Rasskazov & Kocsis (arXiv:1902.03242v2), Eqs. (21)-(23), (34)."""
    tdf = 4.1 * (m / 10) ** (-1) * (M / 4000000.0) ** 1.31
    return 1 + 7.5 * -math.expm1(-0.1308 * math.log1p(1.016 * (12 / tdf) ** 0.74))

@njit(cache=not __package__)
def _integrate_full_velocity(betas, nodes, weights, vn, vw, radius):
    """Compare circular and distributed relative velocities in the intrinsic GW rate.

    The radial kernel for one mass pair is proportional to
    r^(2-alpha1-alpha2) v_esc^(-11/7) <u^(-11/7)>, u = w/v_esc.
    Columns use (circular, approximate cusp), (full, approximate cusp),
    (full, normalized cusp), and (full, normalized cusp, no accumulation).
    The circular case sets u = 1/sqrt(2). This comparison combines
    Rasskazov & Kocsis (arXiv:1902.03242v2), Eqs. (23)-(24), (42), with the
    relative-speed integral in Khalaf et al. (arXiv:2609.12052v1), Eq. (S49)."""
    out = np.zeros((len(betas), 4))
    norm_error = 0.0
    for i in range(len(nodes)):
        a = 5 + 45 * nodes[i]
        for j in range(len(nodes)):
            b = 5 + (a - 5) * nodes[j]
            p1 = 0.5 * a / 50
            p2 = 0.5 * b / 50
            alpha1 = 1.5 + p1
            alpha2 = 1.5 + p2
            pdf_norm, moment = _velocity_moments(p1, p2, vn, vw)
            norm_error = max(norm_error, abs(pdf_norm - 1))
            mass_measure = 45 * (a - 5) * weights[i] * weights[j]
            mt = a + b
            eta = a * b / mt ** 2
            for k in range(len(nodes)):
                M = 100000.0 * math.exp(math.log(10000.0) * nodes[k])
                if radius == 0:
                    sigma = 200 * (M / 130000000.0) ** 0.25
                else:
                    sigma = 200 * (M / 309700000.0) ** (1 / 4.384)
                r0 = REFERENCE_G * M * (299792 / sigma) ** 2
                if radius == 0:
                    r1 = r0 * 2.6e-05 * (M / 4000000.0) ** 0.35 * (a / 20) ** 0.28
                    r2 = r0 * 2.6e-05 * (M / 4000000.0) ** 0.35 * (b / 20) ** 0.28
                else:
                    r1 = 6.9e-05 * (M / 4000000.0) ** 0.69 * (r0 / 3) ** 0.31 * (a / 20) ** 0.28
                    r2 = 6.9e-05 * (M / 4000000.0) ** 0.69 * (r0 / 3) ** 0.31 * (b / 20) ** 0.28
                cr1 = radial_normalization(alpha1, r1, r0)
                cr2 = radial_normalization(alpha2, r2, r0)
                approx1 = (3 - alpha1) / (4 * math.pi * r0 ** (3 - alpha1))
                approx2 = (3 - alpha2) / (4 * math.pi * r0 ** (3 - alpha2))
                exponent = 3 - alpha1 - alpha2 + 11 / 14
                logrange = math.log(r0 / r1)
                radial = r1 ** exponent * math.expm1(exponent * logrange) / exponent
                radial *= (2 * REFERENCE_G * M) ** (-11 / 14)
                host_pdf = 0.0077 / (M * math.log(10)) * (M / 64000000.0) ** (-0.11) * math.exp(-(M / 64000000.0) ** 0.49)
                host_measure = M * math.log(10000.0) * weights[k]
                common = 4 * math.pi ** 2 * (REFERENCE_G * mt) ** 2 * (340 * math.pi / 3 * eta) ** (2 / 7) * REFERENCE_C * (2 * 0.00286 * M) ** 2 * radial * 1.4 * host_pdf * mass_measure * host_measure * 1000000000.0
                zz = _compiled_reference_zeta(a, M) * _compiled_reference_zeta(b, M)
                for ib in range(len(betas)):
                    val = common * bh_mass_pdf(a, betas[ib], 5.0, 50.0) * bh_mass_pdf(b, betas[ib], 5.0, 50.0)
                    out[ib, 0] += val * zz * approx1 * approx2 * 2 ** (11 / 14)
                    out[ib, 1] += val * zz * approx1 * approx2 * moment
                    out[ib, 2] += val * zz * cr1 * cr2 * moment
                    out[ib, 3] += val * cr1 * cr2 * moment
    return (out, norm_error)

def _angular_moment(p1, p2, n=256):
    """Independent 6D velocity integral: analytic relative angle, two speeds.

    For speeds a,b in units of v_esc, the isotropic angular average of
    u^(-11/7) is [(a+b)^(3/7)-|a-b|^(3/7)] / [2ab(3/7)],
    u^2 = a^2+b^2-2ab cos(theta). The speed measures are
    4 pi a^2 C_1(1-a^2)^p1 da and the analogous b measure. This derives
    from Khalaf et al. (arXiv:2609.12052v1), Eqs. (S42), (S46), (S48), and the
    capture cross section of O'Leary et al. (arXiv:0807.2638v2), Eq. (17).

    Split the speed square along v1=v2 and map endpoints with fourth powers.
    This does not use the relative-speed convolution from rate_numerics.
    """
    x, w = leggauss(n)
    t = (x + 1) / 2
    w = w / 2
    den = t ** 4 + (1 - t) ** 4
    s = t ** 4 / den
    sw = w * 4 * t ** 3 * (1 - t) ** 3 / den ** 2
    a = s[:, None]
    b = a * s[None, :]
    power = 3 / 7
    angular = ((a + b) ** power - (a - b) ** power) / (2 * a * b * power)
    densities = (1 - a * a) ** p1 * (1 - b * b) ** p2 + (1 - a * a) ** p2 * (1 - b * b) ** p1
    return float(np.sum(sw[:, None] * sw[None, :] * a * a * b * b * a * angular * densities) * (4 * np.pi) ** 2 * velocity_normalization(1.5 + p1) * velocity_normalization(1.5 + p2))

@njit(cache=not __package__)
def _direct_five_dimensional(points, betas, radius):
    """Independent integration of fast_rates' local kernel in physical pc.

    R = xi integral dH (dn_gal/dH) dm1 dm2 dr du 4 pi r^2 n_1 n_2
    P(u) [2 pi (G M_tot)^2 rho_cap/(u v_esc)], in c=1 units, with
    rho_cap = (340 pi eta/3)^(2/7) (u v_esc)^(-4/7)/2.
    This comparison integrates rho from 0 to rho_cap and uses the host law
    in Rasskazov & Kocsis (arXiv:1902.03242v2), Eq. (42), with
    Khalaf et al. (arXiv:2609.12052v1), Eqs. (S49)-(S53).

    Sample both masses, host mass, radius and relative speed. Only the
    pericenter integral is analytic; its cross section is linear in rho.
    """
    total = np.zeros(len(betas))
    for point in points:
        a = 5 * math.exp(math.log(10) * point[0])
        b = 5 * math.exp(math.log(a / 5) * point[1])
        M = 100000.0 * math.exp(math.log(10000.0) * point[2])
        sigma = 200 * (M / 130000000.0) ** 0.25 if radius == 0 else 200 * (M / 309700000.0) ** (1 / 4.384)
        r0 = REFERENCE_G * M * (299792 / sigma) ** 2
        if radius == 0:
            r1 = r0 * 2.6e-05 * (M / 4000000.0) ** 0.35 * (a / 20) ** 0.28
            r2 = r0 * 2.6e-05 * (M / 4000000.0) ** 0.35 * (b / 20) ** 0.28
        else:
            r1 = 6.9e-05 * (M / 4000000.0) ** 0.69 * (r0 / 3) ** 0.31 * (a / 20) ** 0.28
            r2 = 6.9e-05 * (M / 4000000.0) ** 0.69 * (r0 / 3) ** 0.31 * (b / 20) ** 0.28
        r = r1 * math.exp(math.log(r0 / r1) * point[3])
        u = 2 * point[4] ** 2
        vmax = math.sqrt(2 * REFERENCE_G * M / r)
        eta = a * b / (a + b) ** 2
        rho_cap = 0.5 * (340 * math.pi / 3 * eta) ** (2 / 7) * (vmax * u) ** (-4 / 7)
        p1 = 0.5 * a / 50
        p2 = 0.5 * b / 50
        cr1 = radial_normalization(1.5 + p1, r1, r0)
        cr2 = radial_normalization(1.5 + p2, r2, r0)
        host = 0.0077 / (M * math.log(10)) * (M / 64000000.0) ** (-0.11) * math.exp(-(M / 64000000.0) ** 0.49)
        local = 8 * math.pi ** 2 * (REFERENCE_G * (a + b)) ** 2 * cr1 * cr2 * r ** (-1 - p1 - p2) * (2 * 0.00286 * M) ** 2 * _compiled_reference_zeta(a, M) * _compiled_reference_zeta(b, M) * host * 1.4 * REFERENCE_C * relative_speed_pdf(u, p1, p2) * rho_cap / (vmax * u)
        jac = a * math.log(10) * b * math.log(a / 5) * M * math.log(10000.0) * r * math.log(r0 / r1) * 4 * point[4]
        for ib in range(len(betas)):
            total[ib] += local * jac * bh_mass_pdf(a, betas[ib], 5.0, 50.0) * bh_mass_pdf(b, betas[ib], 5.0, 50.0) * 1000000000.0
    return total / len(points)

def compare_full_velocity():
    r"""Validate full relative-speed integration against matched paper inputs.

    Checks quadrature, an independent angular integral, and scrambled Sobol
    estimates before saving the reference comparison JSON. Both influence
    radius conventions use the stated fitted-zeta comparison population."""
    FULL_VELOCITY_OUT.mkdir(parents=True, exist_ok=True)
    betas = np.array([0.5, 1.0, 1.5, 2.0, 2.35, 2.5, 3.0])
    rows = []
    checks = []
    for radius, label in enumerate(('eq43_radius', 'eq31_radius')):
        estimates = []
        for n, nv in ((32, 64), (64, 128)):
            x, w = leggauss(n)
            v, vw = leggauss(nv)
            values, err = _integrate_full_velocity(betas, (x + 1) / 2, w / 2, (v + 1) / 2, vw / 2, radius)
            estimates.append(values)
            checks.append(dict(radius=label, n=n, velocity_n=nv, max_velocity_pdf_error=err))
            assert err < 2e-06, err
        relative = np.max(abs(estimates[1] / estimates[0] - 1))
        assert relative < 2e-05, relative
        checks.append(dict(radius=label, quadrature_relative_change=float(relative)))
        for beta, val in zip(betas, estimates[-1]):
            rows.append(dict(radius=label, beta=float(beta), circular_paper_norm=val[0], full_velocity_paper_norm=val[1], full_velocity_corrected=val[2], full_velocity_without_zeta=val[3], velocity_ratio=val[1] / val[0], zeta_rate_ratio=val[2] / val[3], printed_eq43=figure5_rate(beta), stated_eq24=figure5_rate(beta, method='24')))
            if radius == 1:
                assert abs(val[0] / figure5_rate(beta, method='24') - 1) < 1e-09
    angular_checks = []
    v, vw = leggauss(192)
    for p1, p2 in ((0.05, 0.05), (0.5, 0.05), (0.5, 0.5)):
        norm, conv = _velocity_moments(p1, p2, (v + 1) / 2, vw / 2)
        direct = _angular_moment(p1, p2)
        delta = abs(direct / conv - 1)
        assert delta < 2e-06, delta
        angular_checks.append(dict(p1=p1, p2=p2, convolution=conv, independent_angular=direct, relative_difference=delta))
    from scipy.stats import qmc
    mc_checks = []
    mc_betas = np.array([1.0, 2.35, 3.0])
    for radius, label in enumerate(('eq43_radius', 'eq31_radius')):
        batches = []
        for seed in range(8):
            points = qmc.Sobol(5, scramble=True, seed=20261126 + seed).random_base2(17)
            batches.append(_direct_five_dimensional(points, mc_betas, radius))
        batches = np.array(batches)
        for j, beta in enumerate(mc_betas):
            target = next((r['full_velocity_corrected'] for r in rows if r['radius'] == label and r['beta'] == beta))
            mean = float(batches[:, j].mean())
            se = float(batches[:, j].std(ddof=1) / np.sqrt(8))
            assert abs(mean - target) < max(5 * se, 1e-05 * target), (label, beta, mean, target, se)
            mc_checks.append(dict(radius=label, beta=float(beta), samples=2 ** 20, scrambles=8, mean=mean, stderr=se, quadrature=target, relative_difference=mean / target - 1))
    result = dict(units='Gpc^-3 yr^-1', settings=dict(mmin=5, mmax=50, p0=0.5, xi=1.4, host_min=100000.0, host_max=1000000000.0, T_Gyr=12, k=0.00286, host_mass_function='Eq42', accumulation='Eqs23/34', capture='quadrupole, rho from 0 to GW bound', unordered_pairs='triangle once', velocity='actual rate_numerics kernels used by fast_rates.py'), hashes={name: hashlib.sha256((REFERENCE_SCRIPT_DIR / name).read_bytes()).hexdigest() for name in ('rate_numerics.py', 'fast_rates.py', 'rasskazov_reference.py')}, rows=rows, checks=checks, independent_angular_checks=angular_checks, direct_five_dimensional_checks=mc_checks)
    (FULL_VELOCITY_OUT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    for r in rows:
        print(r['radius'], r['beta'], 'Eq43', f"{r['printed_eq43']:.8g}", 'full', f"{r['full_velocity_corrected']:.8g}", 'velocity factor', f"{r['velocity_ratio']:.6f}")
    return plot_full_velocity()

def plot_full_velocity():
    r"""Plot the saved full-speed versus circular-speed reference comparison.

    Requires compare_full_velocity outputs, saves a PDF, and returns the
    figure. Absolute rates are in Gpc^-3 yr^-1; the lower panel is a ratio."""
    FULL_VELOCITY_PDF.parent.mkdir(parents=True, exist_ok=True)
    import matplotlib.pyplot as plt
    result = json.loads((FULL_VELOCITY_OUT / 'results.json').read_text())
    paper = json.loads((FIGURE5_POINTS).read_text())
    use_roman_fonts()
    fig, (ax, ratio) = plt.subplots(2, 1, figsize=(8.6, 7), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
    for label, color, title in [('eq43_radius', '#245b9b', 'Eq.43 radius'), ('eq31_radius', '#c06b20', 'Stated Eq.31 radius')]:
        rows = [r for r in result['rows'] if r['radius'] == label]
        b = [r['beta'] for r in rows]
        ax.plot(b, [r['full_velocity_corrected'] for r in rows], '-o', color=color, label='Full velocity, ' + title, ms=4)
        ax.plot(b, [r['circular_paper_norm'] for r in rows], '--', color=color, label='Circular-speed approximation, ' + title)
        ratio.plot(b, [r['velocity_ratio'] for r in rows], '-o', color=color, ms=4, label=title)
    ax.plot([c['beta'] for c in paper['right']], [c['rate'][0] for c in paper['right']], 'ks', mfc='white', ms=7, label='Published Figure 5, $p_0=0.5$')
    ax.set_yscale('log')
    ax.set_ylabel('$\\mathcal{R}$ [Gpc$^{-3}$ yr$^{-1}$]')
    ax.legend(fontsize=9)
    ax.grid(alpha=0.2)
    ratio.axhline(1, color='gray', ls=':')
    ratio.set_xlabel('Initial mass-function slope $\\beta$')
    ratio.set_ylabel('Full / circular\n(same radial normalization)')
    ratio.grid(alpha=0.2)
    fig.suptitle('Matched Rasskazov population: corrected full velocity integral')
    ax.set_title(r'$m=5$ to $50\,M_\odot$, $p_0=0.5$, $\xi=1.4$, $T=12$ Gyr with $\zeta$', fontsize=10)
    fig.text(0.5, 0.015, 'Shared fast_rates velocity kernels; unordered pairs once; no benchmark pericenter cuts.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(FULL_VELOCITY_PDF)
    return fig


if __name__ == "__main__":
    run()

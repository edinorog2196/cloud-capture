"""Post-capture orbit, rate normalization and Fig. S7 regression tests."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

from cloud_capture import fast_rates as rates, plot_third_body as plots, third_body as tb


def test_cdf_matches_direct_peters_times_and_speed_integrals():
    # Choose the crossing speed first, including systems with u_cap > 2.
    rng = np.random.default_rng(257)
    n = 144
    rho = np.geomspace(8.1, 9970., n)
    uc = np.geomspace(.02, 4., n)
    um = np.minimum(uc, 2.)
    v = rng.uniform(8.e-5, 1.e-3, n)/np.sqrt(uc)
    m, q = rng.uniform(24., 112., n), rng.uniform(.09, 1., n)
    sample = dict(rho_p0=rho, Mtot=m, q=q, vmax=v, r_over_rG=2./v**2,
                  wbar_max_phys=uc, wbar_max=um, bh_density=np.geomspace(1.e4, 1.e9, n),
                  alpha_bh_density_1=1.5+m/(200*(1+q)),
                  alpha_bh_density_2=1.5+m*q/(200*(1+q)))
    u0 = rng.uniform(.17, .84, n)*um
    binding = (uc**2-u0**2)*v**2
    a_pc = rates.GN_PC_MSUN*m/binding
    e = np.sqrt(1-2*rho*binding)
    post = a_pc*(1-e)/(rates.GN_PC_MSUN*m)
    tgw = np.array([rates.t_merge_peters(*vals)
                    for vals in zip(post, e, m, q/(1+q)**2)])/rates.YR_TO_SEC
    t3 = rates.PC_TO_YR/(sample['bh_density']*np.pi*a_pc**2*(v/np.sqrt(2.)))
    # Direct quadrature doubles the production diagnostic's order.
    z, w = np.polynomial.legendre.leggauss(24)

    def integral(i, lower):
        return rates._integrated_capture_speed(
            lower, um[i], sample["alpha_bh_density_1"][i]-1.5,
            sample["alpha_bh_density_2"][i]-1.5, (1+z)/2, w/2,
        )

    direct = [integral(i, u0[i])/integral(i, 1.e-7) for i in range(n)]
    cdf = tb._OrbitCDF(sample)
    np.testing.assert_allclose(cdf(t3/tgw), direct, atol=1.e-6, rtol=0.)
    np.testing.assert_allclose(cdf(1.e-30), 0., atol=1.e-7)
    np.testing.assert_allclose(cdf(1.e40), 1.)
    with pytest.raises(ValueError, match="support"):
        tb._OrbitCDF(dict(sample, wbar_max=uc))


def test_veto_counts_all_draws_and_keeps_batch_covariance():
    # Three nonzero weights out of six draws. The zero-weight batch still counts.
    w = np.array([1., 5., 3.])
    batch = np.array([0, 0, 2])
    for p in (0., .25, 1.):
        row = tb._paired_rates(w, np.full_like(w, p), batch, 6, 3)
        assert row["rate"] == pytest.approx(1.5)
        assert row["veto_rate"] == pytest.approx(1.5*(1-p))
        assert row["veto_se"] == pytest.approx(row["rate_se"]*(1-p))
        assert row["flagged_pct"] == pytest.approx(100*p)
        assert row["flagged_se_pp"] == pytest.approx(0.)
    with pytest.raises(ValueError, match="No rate"):
        tb._paired_rates(w*0, w*0, batch, 6, 3)


def test_distribution_and_four_selection_plots():
    edges = np.array([-2., 0., 2.])
    distribution = {"edges": edges}
    for key, fraction in (("GW", .01), ("SC", .12)):
        distribution[key] = dict(per_dex=np.array([fraction, 1-fraction])/2, fraction=fraction)
    mu = np.geomspace(1.e-14, 3.e-12, 5)
    nominal = np.arange(5., 10.)
    limits = dict(total=100., M1=19., q=9., joint=6.2)
    reference = dict(mu_eV=mu, **{key: nominal for key in limits})
    data = dict(mu_eV=mu, rate=nominal, veto_rate=nominal*.9, rate_se=nominal*.01,
                veto_se=nominal*.01, flagged_pct=nominal*0+10, flagged_se_pp=nominal*.1)
    scan = dict.fromkeys(limits, data)
    figures = [plots.plot_encounter_distribution(distribution),
               plots.plot_joint_veto(scan, limits),
               plots.plot_selection_veto(scan, limits, reference)]
    try:
        assert [len(fig.axes) for fig in figures] == [1, 2, 4]
        for fig in figures:
            fig.canvas.draw()
        assert "6.20" in figures[1].axes[0].texts[0].get_text()
        for ax, key in zip(figures[-1].axes, limits, strict=True):
            assert any(f"{limits[key]:.2f}" in t.get_text() for t in ax.texts)
    finally:
        for fig in figures:
            plt.close(fig)


def test_scan_weights_same_draws_and_strict_cuts(monkeypatch):
    """The two cuts must pass on the same binary, also after applying the veto."""
    sample = dict(
        M1=np.array([51., 50., 51., 50.]), q=np.array([.29, .29, .30, .30]),
        Mtot=np.full(4, 65.), rho_p0=np.full(4, 40.), merger_weight=np.array([1., 2., 4., 8.]),
        batch_id=np.arange(4),
    )
    probability = np.array([.25, .5, 1., 0.])
    ref = {"mu_eV": np.array([1.e-13])}
    monkeypatch.setattr(tb, "_INDICES", (0,))
    monkeypatch.setattr(tb, "_reference", lambda path, xi: ref)
    monkeypatch.setattr(tb, "_draw", lambda *args: sample)
    monkeypatch.setattr(tb, "_OrbitCDF", lambda draw: lambda edge: probability)
    monkeypatch.setattr(tb, "_volumes", lambda *args: np.full(4, 2.))
    monkeypatch.setattr(rates, "get_Vdet_cosmo_tabulation", lambda **kwargs: None)
    result, _ = tb.encounter_scan(None, None, None, xi=7.5)
    for label, original, vetoed in (("total", 15., 9.75), ("M1", 5., .75),
                                    ("q", 3., 1.75), ("joint", 1., .75)):
        row = result[label]
        assert row["rate"][0] == pytest.approx(2*original/100_000)
        assert row["veto_rate"][0] == pytest.approx(2*vetoed/100_000)

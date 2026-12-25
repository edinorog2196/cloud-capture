"""Posterior-limit adapter shares the established exclusion-plane renderer."""
import contextlib
import io
import json
from pathlib import Path
from statistics import NormalDist
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest

from plot_rates import (
    annotate_lvk_exclusion,
    _poisson_limits_from_row,
    _poisson_rate_limits,
    plot_lvk_exclusion_plane_summary,
    plot_lvk_exclusion_plane_summary_posterior,
)

FIELD = 'q_lt03_rate'
FIELDS = ((FIELD, r'$q<0.3$', 'C2'),)


@pytest.mark.parametrize('level', [0.68, 0.90])
def test_annotation_uses_requested_probability_and_channel_position(level):
    fig, ax = plt.subplots()
    artists = annotate_lvk_exclusion(ax, FIELDS[0][1], level, color='C2', field_y=5e-17/3)
    assert len(artists) == 7
    assert f'{100*level:g}' in artists[1].get_text()
    assert artists[3].get_text() == FIELDS[0][1]
    assert ax.get_title() == FIELDS[0][1]
    assert all(artist.get_color() == 'C2' for artist in artists[:4])
    assert [artist.get_text() for artist in artists[4:]] == [
        r'$\rm GW231123$', r'$\rm X\ rays$', r'$\rm \bf QCD\ axion$']


@pytest.mark.parametrize('level', [0., 1., np.nan])
def test_annotation_rejects_invalid_probability(level):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match='probability'):
        annotate_lvk_exclusion(ax, FIELDS[0][1], level)


@pytest.mark.parametrize('level', [.68, .90])
def test_annotation_reads_the_plotted_posterior_limits(data, limits, level):
    limits = {key: dict(row, confidence_level=level) for key, row in limits.items()}
    options = dict(plot_options(), lvk_poisson_confidence_level=(level,))
    result = plot_lvk_exclusion_plane_summary_posterior(
        data, posterior_limits=limits, **options)
    artists = annotate_lvk_exclusion(
        result.axes[0, 0], FIELDS[0][1], posterior_limits=limits)
    assert rf'{100*level:g}\%\ CL' in artists[1].get_text()
    with pytest.raises(ValueError, match='does not match'):
        annotate_lvk_exclusion(result.axes[0, 0], FIELDS[0][1],
                               .9 if level == .68 else .68, posterior_limits=limits)


def test_annotation_rejects_ambiguous_posterior_levels():
    fig, ax = plt.subplots()
    for limits in ({}, {'q': {'confidence_level': .68}, 'joint': {'confidence_level': .9}}):
        with pytest.raises(ValueError, match='share one confidence level'):
            annotate_lvk_exclusion(ax, FIELDS[0][1], posterior_limits=limits)


@pytest.mark.parametrize("level", [0.68, 0.90])
def test_maximum_mass_panels_keep_their_cuts_and_add_matched_comparisons(level, tmp_path):
    """Check the notebook's curve, annotation and filename together without scan data."""
    path = Path(__file__).resolve().parents[1] / "notebooks/rate_analysis.ipynb"
    source = next("".join(c["source"]) for c in json.loads(path.read_text())["cells"]
                  if c["cell_type"] == "code" and "lvk_exclusion_plane_spin_Mmax_80.pdf" in "".join(c["source"]))
    plot = Mock()
    plot.return_value.axes = {(0, 0): Mock()}
    annotate = Mock()
    limits = {p: {"level": p} for p in (0.68, 0.90)}
    exec(compile(source, str(path), "exec"), {
        "RUN_SCAN_PLOTS": True, "RUN_ROBUSTNESS_SCAN_PLOTS": True,
        "ROBUSTNESS_POSTERIOR_LEVEL": level, "DETECTION_POSTERIOR_LIMITS": limits,
        "summary_for": str, "exclusion_style": Mock(return_value={}),
        "plot_lvk_exclusion_plane_summary_posterior": plot, "annotate_lvk_exclusion": annotate,
        "FIGURE_DIR": tmp_path, "set_ylogticks": Mock(),
    })
    saved = plot.return_value.figure.savefig.call_args_list
    actual = {}
    for call, label, pdf in zip(plot.call_args_list, annotate.call_args_list, saved, strict=True):
        kwargs = call.kwargs
        field, = kwargs["fields"]
        confidence, = kwargs["lvk_poisson_confidence_level"]
        assert kwargs["posterior_limits"] is label.kwargs["posterior_limits"] is limits[confidence]
        assert field[1] in label.args[1]
        assert kwargs["mbh_max_values"] == [int(call.args[0].removeprefix("mmax"))]
        actual[pdf.args[0].name] = (call.args[0], field[0], confidence)
    assert actual == {
        "lvk_exclusion_plane_spin_Mmax_80.pdf": ("mmax80", "m1_gt50_q_lt03_rate", 0.68),
        "lvk_exclusion_plane_spin_Mmax_50.pdf": ("mmax50", FIELD, 0.68),
        f"lvk_exclusion_plane_spin_Mmax_80_q_0.3_R{100*level:.0f}.pdf": ("mmax80", FIELD, level),
        f"lvk_exclusion_plane_spin_Mmax_50_q_0.3_R{100*level:.0f}.pdf": ("mmax50", FIELD, level),
    }


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close('all')


@pytest.fixture
def data():
    return {'beta=1': dict(
        mus=np.array([1e-14, 2e-14, 3e-14]),
        fs_GeV=np.array([1e15, 1e16, 1e17]),
        beta=1.0,
        q_lt03_rate=np.array([[2., 8., 12.], [4., 9., 15.], [1., 7., 10.]]),
        q_lt03_rate_stderr=np.full((3, 3), 1.0),
    )}


@pytest.fixture
def limits():
    return {FIELD: dict(confidence_level=.9, upper_limit_yr=8.807202,
                        rate_yr=4., rate_lower_yr=1., rate_upper_yr=10.,
                        expected_count=1.47, count_sd=.72, tobs_yr=.545675564681725)}


def plot_options():
    return dict(fields=FIELDS, lvk_detector='L', fill_contours=False,
                inv_f_limits=(1e-18, 1e-14), extend_to_lower_inv_f=False,
                lvk_poisson_confidence_level=(.9,))


def test_posterior_masks_and_print_do_not_invoke_integer_poisson(data, limits):
    captured = io.StringIO()
    with (patch('plot_rates.load_lvk_detection_rates', side_effect=AssertionError('CSV read')),
          patch('plot_rates._poisson_rate_limits', side_effect=AssertionError('Poisson recomputation'))):
        with contextlib.redirect_stdout(captured):
            result = plot_lvk_exclusion_plane_summary_posterior(
                data, posterior_limits=limits, print_LVK_limits=True, **plot_options())
    summary = result.exclusions['beta=1'][FIELD]
    rates = data['beta=1'][FIELD]
    np.testing.assert_array_equal(summary['excluded'], rates > 8.807202)
    np.testing.assert_array_equal(summary['excluded_conservative'],
                                  rates - NormalDist().inv_cdf(.9) > 8.807202)
    assert summary['lvk_count'] is None
    assert summary['lvk_expected_count'] == 1.47
    assert summary['lvk_count_sd'] == .72
    assert 'CI contained' not in captured.getvalue()
    assert 'E[N]=1.47' in captured.getvalue()
    assert 'one-sided upper=8.8072/yr' in captured.getvalue()
    result.figure.canvas.draw()


def test_legend_tracks_contours_after_smoothing(data, limits):
    # One isolated excluded point draws a boundary only before smoothing.
    data['beta=1'][FIELD][:] = 0.
    data['beta=1'][FIELD][1, 1] = 20.
    for sigma, expected in ((0., True), (2., False)):
        result = plot_lvk_exclusion_plane_summary_posterior(
            data, posterior_limits=limits, smooth_sigma=sigma, **plot_options())
        summary = result.exclusions['beta=1'][FIELD]
        assert summary['beta'] == 1.
        assert summary['excluded_conservative'].sum() == 1
        assert summary['has_contour'] is expected


def test_same_threshold_preserves_legacy_contour_geometry_and_style(data, limits):
    # Both paths must produce identical geometry when their supplied limits agree.
    legacy = dict(count=0, tobs_yr=1., rate_yr=4., poisson_confidence_level=.9,
                  poisson_rate_lower_yr=1., poisson_rate_upper_yr=10.,
                  poisson_rate_upper_limit_yr=8.807202)
    with patch('plot_rates.load_lvk_detection_rates', return_value={FIELD: legacy}):
        original = plot_lvk_exclusion_plane_summary(data, **plot_options())
    posterior = plot_lvk_exclusion_plane_summary_posterior(
        data, posterior_limits=limits, **plot_options())
    old_ax, new_ax = original.axes[0, 0], posterior.axes[0, 0]
    assert old_ax.get_xlabel() == new_ax.get_xlabel()
    assert old_ax.get_ylabel() == new_ax.get_ylabel()
    assert old_ax.get_xscale() == new_ax.get_xscale()
    np.testing.assert_allclose(old_ax.get_ylim(), new_ax.get_ylim())
    assert len(old_ax.collections) == len(new_ax.collections) > 0
    for old, new in zip(old_ax.collections, new_ax.collections):
        np.testing.assert_array_equal(old.get_edgecolors(), new.get_edgecolors())
        np.testing.assert_array_equal(old.get_linewidths(), new.get_linewidths())
        assert len(old.get_paths()) == len(new.get_paths())
        for old_path, new_path in zip(old.get_paths(), new.get_paths()):
            np.testing.assert_array_equal(old_path.vertices, new_path.vertices)


def test_legacy_integer_poisson_limits_are_unchanged():
    row = dict(count=2, tobs_yr=.5)
    for level in (.68, .9, .95):
        expected = _poisson_rate_limits(2, .5, level)
        actual = _poisson_limits_from_row(row, level)
        for key, value in expected.items():
            assert actual[key] == pytest.approx(value)


def test_model_reference_curves_have_no_invented_posterior_bounds(limits):
    from plot_rates import plot_detection_rate_comparison_posterior
    mus = np.array([1e-14, 2e-14, 3e-14])
    series = {'case': {FIELD: np.array([2., 8., 12.]),
                       'rate': np.array([100., 120., 140.]),
                       'e_rate': np.array([20., 25., 30.])}}
    for field in (FIELD, 'rate', 'e_rate'):
        series['case'][field + '_stderr'] = np.full(3, .1)
    fields = ((FIELD, 'low q', 'C3', ':'), ('rate', 'total', 'C0', '-'),
              ('e_rate', 'eccentric', 'C2', '--'))
    with (patch('plot_rates.load_lvk_detection_rates', side_effect=AssertionError('CSV read')),
          patch('plot_rates._poisson_rate_limits', side_effect=AssertionError('integer count'))):
        result = plot_detection_rate_comparison_posterior(
            mus, series, fields=fields, posterior_limits=limits,
            model_only_fields=('rate', 'e_rate'), smooth_sigma=0., print_LVK_limits=False)
    assert set(result.lvk_limits) == {FIELD}
    assert set(result.exclusions['case']) == {FIELD}
    plotted = result.axes[0, 0].lines
    for field in ('rate', 'e_rate'):
        assert any(np.array_equal(line.get_ydata(), series['case'][field]) for line in plotted)
    with pytest.raises(ValueError, match='missing posterior limits'):
        plot_detection_rate_comparison_posterior(mus, series, fields=fields, posterior_limits=limits)
    with pytest.raises(ValueError, match='absent from plotted fields'):
        plot_detection_rate_comparison_posterior(
            mus, series, fields=fields, posterior_limits=limits, model_only_fields=('typo',))


@pytest.mark.parametrize('level', [.68, .90])
def test_mixed_posterior_and_explicit_poisson_counts(limits, level):
    """Preserve posterior bounds and show a zero-count eccentric upper limit."""
    from plot_rates import plot_detection_rate_comparison_posterior
    limits[FIELD]['confidence_level'] = level
    mus = np.array([1e-14, 2e-14, 3e-14])
    fields = ((FIELD, 'low q', 'C3', ':'), ('rate', 'total', 'C0', '-'),
              ('e_rate', 'eccentric', 'C2', '--'))
    series = {'case': {name: np.array([2., 8., 12.]) for name, *_ in fields}}
    captured = io.StringIO()
    with patch('plot_rates.load_lvk_detection_rates', side_effect=AssertionError('CSV read')):
        with contextlib.redirect_stdout(captured):
            result = plot_detection_rate_comparison_posterior(
                mus, series, fields=fields, posterior_limits=limits,
                poisson_counts={'rate': 45, 'e_rate': 0},
                lvk_poisson_confidence_level=level, smooth_sigma=0.)
    exposure = limits[FIELD]['tobs_yr']
    assert result.exclusions['case'][FIELD]['lvk_rate_upper_limit_yr'] == limits[FIELD]['upper_limit_yr']
    upper = -np.log1p(-level) / exposure
    assert result.exclusions['case']['e_rate']['lvk_rate_upper_limit_yr'] == pytest.approx(upper)
    assert result.exclusions['case']['rate']['lvk_rate_upper_limit_yr'] == pytest.approx(
        _poisson_rate_limits(45, exposure, level)['poisson_rate_upper_limit_yr'])
    assert any(np.allclose(line.get_ydata(), [upper, upper]) for line in result.axes[0, 0].lines
               if len(line.get_ydata()) == 2)
    labels = [text.get_text() for text in result.figure.legends[0].get_texts()]
    assert any('eccentric' in label for label in labels)
    assert 'e_rate [e_rate]: N=0' in captured.getvalue()
    assert 'Posterior count-mixture' in captured.getvalue()
    assert 'CI contained' not in captured.getvalue()
    result.figure.canvas.draw()


@pytest.mark.parametrize('count', [-1, 1.5, np.nan, True])
def test_mixed_plot_rejects_invalid_poisson_count(limits, count):
    """A missing or fractional classification count cannot become a Poisson count."""
    from plot_rates import plot_detection_rate_comparison_posterior
    with pytest.raises(ValueError, match='nonnegative integer'):
        plot_detection_rate_comparison_posterior(
            np.array([1., 2.]), {}, posterior_limits=limits,
            fields=((FIELD, 'q', 'C0', '-'), ('rate', 'total', 'C1', '-')),
            poisson_counts={'rate': count})


def test_total_count_with_eccentric_reference_only(limits):
    """Only total gets a count bound; the eccentric curve has no observation."""
    from plot_rates import plot_detection_rate_comparison_posterior
    fields = ((FIELD, 'low q', 'C3', ':'), ('rate', 'total', 'C0', '-'),
              ('e_rate', 'eccentric', 'C2', '--'))
    series = {'case': {name: np.array([2., 8., 12.]) for name, *_ in fields}}
    series['case'].update({name + '_stderr': np.full(3, .1) for name, *_ in fields})
    result = plot_detection_rate_comparison_posterior(
        np.array([1e-14, 2e-14, 3e-14]), series, fields=fields,
        posterior_limits=limits, poisson_counts={'rate': 45},
        model_only_fields=('e_rate',), print_LVK_limits=False, smooth_sigma=0.)
    assert set(result.lvk_limits) == {FIELD, 'rate'}
    assert set(result.exclusions['case']) == {FIELD, 'rate'}
    labels = [text.get_text() for text in result.figure.legends[0].get_texts()]
    assert any('Poisson' in label and 'total' in label for label in labels)
    assert not any('LVK' in label and 'eccentric' in label for label in labels)
    assert any(len(line.get_ydata()) == 3 and np.allclose(line.get_ydata(), series['case']['e_rate'])
               for line in result.axes[0, 0].lines)


def test_upper_limits_only_hide_median_and_count_rate(limits):
    """Keep labeled upper boundaries, with neither median nor N/T lines."""
    from plot_rates import plot_detection_rate_comparison_posterior
    series = {'case': {FIELD: np.array([2., 8., 12.]), 'rate': np.array([20., 80., 120.])}}
    result = plot_detection_rate_comparison_posterior(
        np.array([1e-14, 2e-14, 3e-14]), series, posterior_limits=limits,
        fields=((FIELD, 'low q', 'C3', ':'), ('rate', 'total', 'C0', '-')),
        poisson_counts={'rate': 45}, lvk_show_rate_line=False,
        lvk_poisson_interval_kind='upper_limit', print_LVK_limits=False)
    horizontal = [line.get_ydata()[0] for line in result.axes[0, 0].lines
                  if len(line.get_ydata()) == 2]
    expected = [row['lvk_rate_upper_limit_yr'] for row in result.exclusions['case'].values()]
    np.testing.assert_allclose(sorted(horizontal), sorted(expected))
    labels = [text.get_text() for text in result.figure.legends[0].get_texts()]
    assert sum('UL' in label and r'90\%' in label for label in labels) == 2
    assert all(line.get_linewidth() == 2.0 for line in result.axes[0, 0].lines
               if 'UL' in line.get_label())
    assert not any('median' in label for label in labels)


@pytest.mark.parametrize('level', [.68, .90])
def test_inside_model_legend_and_direct_limit_labels(limits, level):
    """Separate marker legends from direct bound labels in every panel."""
    from plot_rates import plot_detection_rate_comparison_posterior
    limits[FIELD]['confidence_level'] = level
    fields = ((FIELD, '$q<0.3$', 'C3', ':'), ('rate', 'total', 'C0', '-'),
              ('e_rate', 'eccentric', 'C2', '--'))
    data = {name: np.array([2., 8., 12.]) for name, *_ in fields}
    data.update({name + '_stderr': np.full(3, .1) for name, *_ in fields})
    result = plot_detection_rate_comparison_posterior(
        np.array([1e-14, 2e-14, 3e-14]), {'a': data, 'b': data}, fields=fields,
        posterior_limits=limits, poisson_counts={'rate': 45}, model_only_fields=('e_rate',),
        lvk_show_rate_line=False, model_legend_inside=True, lvk_label_on_lines=True,
        lvk_line_label_x=.95, lvk_line_label_kwargs={'fontsize': 9},
        print_LVK_limits=False)
    assert not result.figure.legends
    for ax, case in zip(result.axes.flat, result.exclusions.values()):
        assert [t.get_text() for t in ax.get_legend().get_texts()] == [f[1] for f in fields]
        assert len(ax.texts) == 2  # No observational annotation for eccentricity.
        for annotation, field in zip(ax.texts, (FIELD, 'rate')):
            assert annotation.xy == (.95, case[field]['lvk_rate_upper_limit_yr'])
            assert f'{100*level:g}' in annotation.get_text()
            assert 'CL' in annotation.get_text()
            assert annotation.get_fontsize() == 9
            assert annotation.get_color() == ('C3' if field == FIELD else 'C0')
    result.figure.canvas.draw()


@pytest.mark.parametrize('requested', [1e19, [1e19, 1e18]])
def test_f_slice_titles_and_multiple_panels(limits, requested):
    """Each panel uses the correct f slice and labels the saved, not requested, f."""
    from plot_rates import plot_detection_rate_comparison_posterior
    scan = {'population': dict(mus=np.array([1e-14, 2e-14, 3e-14]),
                              fs_GeV=np.array([8e17, 1e19]),
                              q_lt03_rate=np.array([[2., 3., 4.], [5., 6., 7.]]),
                              q_lt03_rate_stderr=np.full((2, 3), .1))}
    with patch('plot_rates.load_detection_run_f_scan_cases', return_value=scan):
        result = plot_detection_rate_comparison_posterior(
            'summary.npz', posterior_limits=limits, f_GeV=requested,
            fields=((FIELD, 'low q', 'C3', ':'),), smooth_sigma=0.,
            print_LVK_limits=False)
    expected = [[5., 6., 7.]] if np.isscalar(requested) else [[5., 6., 7.], [2., 3., 4.]]
    assert len(result.exclusions) == len(expected)
    for case, values in zip(result.exclusions.values(), expected):
        np.testing.assert_array_equal(case[FIELD]['model_rate_yr'], values)
    titles = [ax.get_title() for ax in result.axes.flat if ax.get_visible()]
    assert all('f=' in title and 'GeV' in title for title in titles)
    assert '19' in titles[0]
    if len(expected) == 2:
        assert '17' in titles[1] and '18' not in titles[1]
    result.figure.canvas.draw()


@pytest.mark.parametrize('requested', [[], [0], [np.nan], [[1e19]]])
def test_f_slice_rejects_invalid_requests(requested):
    from plot_rates import _comparison_cases_from_f_scan_source
    with pytest.raises(ValueError, match='positive finite'):
        _comparison_cases_from_f_scan_source('summary.npz', (), requested)


@pytest.mark.parametrize('problem', ['confidence', 'detector', 'multi_detector',
                                     'missing_field', 'missing_value', 'nonfinite'])
def test_bad_posterior_metadata_is_rejected_before_plotting(data, limits, problem):
    options = plot_options()
    if problem == 'confidence': options['lvk_poisson_confidence_level'] = (.68,)
    elif problem == 'detector': options['lvk_detector'] = 'H'
    elif problem == 'multi_detector': options['lvk_detector'] = ('H', 'L')
    elif problem == 'missing_field': limits = {}
    elif problem == 'missing_value': del limits[FIELD]['count_sd']
    elif problem == 'nonfinite': limits[FIELD]['upper_limit_yr'] = np.nan
    with pytest.raises(ValueError):
        plot_lvk_exclusion_plane_summary_posterior(data, posterior_limits=limits, **options)


@pytest.mark.parametrize('explicit_title', [None, 'Custom title'])
def test_posterior_confidence_legend_uses_correct_semantics(data, limits, explicit_title):
    options = plot_options()
    options.update(lvk_poisson_confidence_colors=('C4',), show_case_legend=False)
    if explicit_title is not None:
        options['legend_kwargs'] = {'title': explicit_title}
    result = plot_lvk_exclusion_plane_summary_posterior(
        data, posterior_limits=limits, **options)
    assert result.axes[0, 0].get_legend().get_title().get_text() == (
        'Posterior quantile' if explicit_title is None else explicit_title)


@pytest.fixture
def joint_archive(tmp_path):
    """Pack a small schema-5 cluster-style grid with joint means and errors."""
    import json
    from fast_rates import DetectionRateResult, DETECTION_RUN_SCHEMA_VERSION
    from detection_scan_summary import pack_detection_summary
    fields = DetectionRateResult._fields
    joint_field = 'm1_gt50_q_lt03_rate'
    joint_index = fields.index(joint_field)
    mus = np.array([1e-14, 2e-14, 3e-14])
    fs = np.array([1e15, 1e16, 1e17])
    values = np.array([[1., 5., 9.], [2., 6., 10.], [3., 7., 11.]])
    errors = np.full_like(values, .5)
    runs = tmp_path / 'joint_runs'
    for i, f_value in enumerate(fs):
        for j, mu in enumerate(mus):
            path = runs / f'f{i}_mu{j}'
            path.mkdir(parents=True)
            metadata = dict(schema_version=DETECTION_RUN_SCHEMA_VERSION,
                            run_id=path.name, rate_fields=list(fields),
                            parameters=dict(MBH_MAX=100., beta=1., mu=float(mu),
                                            cloud_f_GeV=float(f_value)))
            (path / 'metadata.json').write_text(json.dumps(metadata))
            mean = np.zeros(len(fields)); mean[joint_index] = values[i, j]
            stderr = np.zeros(len(fields)); stderr[joint_index] = errors[i, j]
            np.savez(path / 'rates.npz', fields=np.asarray(fields), mean=mean,
                     stderr=stderr, batch_std=stderr*np.sqrt(2), n_samples=100,
                     n_batches=2, samples_per_batch=50, schema_version=DETECTION_RUN_SCHEMA_VERSION)
    archive = tmp_path / 'joint_summary.npz'
    pack_detection_summary(runs, archive, expected_count=9, require_joint_fields=True)
    return archive, joint_field, mus, fs, values, errors


@pytest.mark.parametrize('level,upper', [(.9, 6.2), (.68, 4.1)])
@pytest.mark.requires_data
def test_joint_archive_works_for_rate_and_plane_posterior_plots(joint_archive, level, upper):
    from plot_rates import plot_detection_rate_comparison_posterior
    archive, field, mus, fs, values, errors = joint_archive
    limits = {field: dict(confidence_level=level, upper_limit_yr=upper,
                         rate_yr=3., rate_lower_yr=.5, rate_upper_yr=8.,
                         expected_count=1.2, count_sd=.6, tobs_yr=.545675564681725)}
    # Unrequested channels must not require validation or appear as observations.
    limits['unrequested'] = {'unvalidated': 'ignored'}
    options = dict(posterior_limits=limits, lvk_detector='L',
                   lvk_poisson_confidence_level=level, print_LVK_limits=False)
    with (patch('plot_rates.load_lvk_detection_rates', side_effect=AssertionError('CSV read')),
          patch('plot_rates._poisson_rate_limits', side_effect=AssertionError('integer count'))):
        line = plot_detection_rate_comparison_posterior(
            archive, fields=((field, '$M_1>50,q<0.3$', 'C2', '-'),),
            f_GeV=fs[-1], smooth_sigma=0., lvk_poisson_interval_kind='central', **options)
        plane = plot_lvk_exclusion_plane_summary_posterior(
            archive, fields=((field, '$M_1>50,q<0.3$', 'C2'),),
            smooth_sigma=0., fill_contours=False, **options)
    for result, expected, stderr in ((line, values[-1], errors[-1]),
                                      (plane, values, errors)):
        summary = next(iter(result.exclusions.values()))[field]
        np.testing.assert_array_equal(summary['model_rate_yr'], expected)
        np.testing.assert_array_equal(summary['model_stderr_yr'], stderr)
        np.testing.assert_array_equal(summary['excluded'], expected > upper)
        np.testing.assert_array_equal(summary['excluded_conservative'],
                                      expected - NormalDist().inv_cdf(level)*stderr > upper)
        assert summary['lvk_rate_upper_limit_yr'] == upper
        assert summary['lvk_count'] is None
        assert summary['lvk_expected_count'] == 1.2
        assert set(result.lvk_limits) == {field}
        result.figure.canvas.draw()
    ax = line.axes[0, 0]
    observation = next(x for x in ax.lines if 'posterior' in x.get_label())
    np.testing.assert_array_equal(observation.get_ydata(), [3., 3.])
    edges = [x.get_ydata()[0] for x in ax.lines if x.get_label() == '_nolegend_'
             and len(x.get_ydata()) == 2 and x.get_ydata()[0] == x.get_ydata()[1]]
    assert .5 in edges and 8. in edges
    labels = [text.get_text() for text in line.figure.legends[0].get_texts()]
    assert any('posterior' in label and 'median' in label for label in labels)


@pytest.mark.parametrize('adapter', ['line', 'plane'])
def test_posterior_plot_rejects_missing_model_joint_field(data, limits, adapter):
    from plot_rates import plot_detection_rate_comparison_posterior
    joint = 'm1_gt50_q_lt03_rate'
    joint_limits = {joint: limits[FIELD]}
    if adapter == 'plane':
        with pytest.raises(ValueError, match='regenerated scan'):
            plot_lvk_exclusion_plane_summary_posterior(
                data, posterior_limits=joint_limits, fields=((joint, 'joint', 'C0'),))
    else:
        series = {'case': {joint: np.full(3, np.nan)}}
        with pytest.raises(ValueError, match='regenerated scan'):
            plot_detection_rate_comparison_posterior(
                np.array([1e-14, 2e-14, 3e-14]), series, posterior_limits=joint_limits,
                fields=((joint, 'joint', 'C0', '-'),))


def test_rate_adapter_preserves_legacy_line_and_band_geometry(data, limits):
    from plot_rates import plot_detection_rate_comparison, plot_detection_rate_comparison_posterior
    mus = data['beta=1']['mus']
    series = {'case': {FIELD: data['beta=1'][FIELD][-1],
                       FIELD+'_stderr': data['beta=1'][FIELD+'_stderr'][-1]}}
    options = dict(fields=((FIELD, '$q<0.3$', 'C2', '-'),), lvk_detector='L',
                   smooth_sigma=0., show_LVK_rate=True, print_LVK_limits=False,
                   lvk_poisson_confidence_level=.9, ylim=(.1, 20.))
    legacy = dict(count=0, tobs_yr=1., rate_yr=4., poisson_confidence_level=.9,
                  poisson_rate_lower_yr=1., poisson_rate_upper_yr=10.,
                  poisson_rate_upper_limit_yr=8.807202)
    with patch('plot_rates.load_lvk_detection_rates', return_value={FIELD: legacy}):
        before = plot_detection_rate_comparison(mus, series, **options)
    after = plot_detection_rate_comparison_posterior(
        mus, series, posterior_limits=limits, **options)
    a, b = before.axes[0, 0], after.axes[0, 0]
    assert len(a.lines) == len(b.lines)
    assert len(a.patches) == len(b.patches)
    np.testing.assert_array_equal(a.get_ylim(), b.get_ylim())
    for old, new in zip(a.lines, b.lines):
        np.testing.assert_array_equal(old.get_xdata(), new.get_xdata())
        np.testing.assert_array_equal(old.get_ydata(), new.get_ydata())
        assert old.get_linestyle() == new.get_linestyle()
        assert old.get_color() == new.get_color()
        assert old.get_marker() == new.get_marker()
    for old, new in zip(a.patches, b.patches):
        np.testing.assert_array_equal(old.get_path().vertices, new.get_path().vertices)
        assert old.get_alpha() == new.get_alpha()
        assert old.get_facecolor() == new.get_facecolor()

import numpy as np

import cross_section
import encounter_analysis
from core import dE_GW
from data_io import encounter_table_path, load_s_table, save_encounter_table
from generate_S import generate_s_table


def test_capture_roots_resolve_selected_angular_track(monkeypatch):
    q, alpha, speed = 0.1, 0.05, 1e-3
    kinetic = q * speed**2 / (2 * (1 + q))
    def curve(root):
        return lambda yp: kinetic * (yp / root - 2) - dE_GW(yp, alpha, q)

    monkeypatch.setattr(encounter_analysis, 'read_and_interpolate_cloud',
                        lambda *args, **kwargs: [[curve(1.), curve(2.)], [curve(3.), curve(4.)]])
    for index in (0, 1):
        results = encounter_analysis.find_capture_roots(
            q, alpha, speed, interp_kwargs={'pericenter_index': index})
        np.testing.assert_allclose(results['roots'], [[1. + index], [3. + index]])


def test_capture_area_sums_bands_before_averaging_pericenter(monkeypatch):
    q, alpha, speed = 0.1, 0.05, 1e-3
    kinetic = q * speed**2 / (2 * (1 + q))

    def curve(roots):
        def energy(yp):
            balance = np.prod(
                [np.tanh(np.log(yp / root)) for root in roots], axis=0
            )
            return kinetic * (balance - 1) - dE_GW(yp, alpha, q)

        return energy

    monkeypatch.setattr(
        cross_section,
        "read_and_interpolate_cloud",
        lambda *args, **kwargs: [
            [curve((0.5, 2.0, 3.0)), curve((1.0, 2.0, 4.0))],
            [curve((1.0,)), curve((2.0,))],
        ],
    )
    calculated = cross_section.find_sigma_capture_over_rg2(q, alpha, speed)
    # The first inclination averages disk+annuli of widths 1.5 and 3.0.
    # The second averages disks of widths 1.0 and 2.0.
    expected = cross_section.sigma_capture_over_rg2(
        np.asarray([2.25, 1.5]), speed, alpha, q
    )
    np.testing.assert_allclose(calculated, expected, rtol=2e-11)


def test_capture_area_recovers_gw_boundary_beyond_reference_mesh(monkeypatch):
    monkeypatch.setattr(
        cross_section, "read_and_interpolate_cloud",
        lambda *args, **kwargs: [np.zeros_like],
    )
    q, alpha, speed = 1.0, 0.1, 1e-10
    assert cross_section.yp_capture_GW(alpha, q, speed) > 1e3
    np.testing.assert_allclose(
        cross_section.find_sigma_capture_over_rg2(q, alpha, speed),
        [cross_section.sigma_GW_over_rg2(alpha, q, speed)],
        rtol=2e-11,
    )


def test_generate_s_table_keeps_one_area_row_per_angular_inclination(tmp_path):
    state, q, alpha, qc = (2, 1, 1), 0.1, 0.1, 0.01
    inclinations = [np.pi / 3, np.pi / 2]
    yp = np.array([0.01, 0.1, 0.4, 0.8, 1.5, 2.5, 4.0, 10.0, 30.0])
    amplitude = np.array([[1.0, 2.0], [0.5, 1.5]])
    b2f_energy = -amplitude[:, :, None] * 1e-6 * np.exp(-np.log(yp / 1.5)**2)

    def write_pair(directory, energy, pericenters=None):
        for channel, matrix in [("b2b", np.zeros_like(energy)), ("b2f", energy)]:
            save_encounter_table(
                encounter_table_path(directory, state, channel, alpha, q),
                state=state, channel=channel, observable="energy",
                alpha=alpha, q=q, qc=qc, inclinations=inclinations, yp=yp,
                pericenters=pericenters, values=matrix,
            )
        path = generate_s_table(
            state, q, results_dir=directory, velocity_min=1e-4,
            velocity_max=2e-3, num_velocity=3,
        )
        return load_s_table(path)

    angular = write_pair(tmp_path / "angular", b2f_energy, [0.0, np.pi])
    individual = [
        write_pair(tmp_path / f"single_{angle}", b2f_energy[:, angle])
        for angle in range(2)
    ]
    np.testing.assert_array_equal(angular.inclinations, inclinations)
    np.testing.assert_allclose(
        angular.sigma_capture, (individual[0].sigma_capture + individual[1].sigma_capture) / 2,
    )
    assert angular.metadata["capture_area_method"] == "focusing_interval_sum"
    assert angular.metadata["pericenter_averaging"] == "equal_weight_stored_angles"

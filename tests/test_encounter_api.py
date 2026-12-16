from pathlib import Path
import sys
import unittest
from unittest.mock import patch


PACKAGE_PARENT = Path(__file__).resolve().parents[1]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

import cloud_capture
from cloud_capture import EncounterConfig, Mode, State
from cloud_capture.encounter_api import b2b, b2f


class EncounterAPITests(unittest.TestCase):
    def test_bound_free_api_uses_regular_coulomb_evaluator(self):
        self.assertIs(b2f.Rkl, cloud_capture.core.Rkl)
        self.assertIs(b2f.coulomb_f_grid, cloud_capture.core.coulomb_f_grid)
        for name in ("hyp1f1_complex", "hyp1f1_large_z", "_2F0"):
            self.assertFalse(hasattr(b2f, name))
            self.assertFalse(hasattr(cloud_capture.core, name))

    def test_top_level_api_is_reexported_from_encounter_package(self):
        """Check that top level api is reexported from encounter package behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        self.assertIs(EncounterConfig, cloud_capture.encounter_api.EncounterConfig)
        self.assertIs(Mode, cloud_capture.encounter_api.Mode)
        self.assertIs(State, cloud_capture.encounter_api.State)
        self.assertIs(
            cloud_capture.run_b2b_capture,
            cloud_capture.encounter_api.run_b2b_capture,
        )

    def test_config_converts_gravitational_radius_to_yp(self):
        """Check that config converts gravitational radius to yp behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        config = EncounterConfig(
            alpha=0.1,
            q=0.5,
            qc=0.01,
            state=State(2, 1, 1),
            rp_over_Rg=100.0,
        )

        self.assertAlmostEqual(config.yp, 1.0)
        self.assertAlmostEqual(config.rp_over_Rg, 100.0)

    def test_b2b_api_delegates_to_relocated_facade(self):
        """Check that b2b api delegates to relocated facade behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        config = EncounterConfig(
            alpha=0.1,
            q=0.5,
            qc=0.01,
            state=State(2, 1, 1),
            yp=1.0,
            mode=Mode.FAST,
        )

        with patch.object(b2b, "compute_total_dE_b2b", return_value=-2.5) as compute:
            result = cloud_capture.run_b2b_capture(config)

        self.assertEqual(result, -2.5)
        kwargs = compute.call_args.kwargs
        self.assertEqual(kwargs["st1"], (2, 1, 1))
        self.assertEqual(kwargs["nmax_initial"], 6)
        self.assertEqual(kwargs["max_n_limit"], 25)

    def test_b2f_api_delegates_to_relocated_facade(self):
        """Check that b2f api delegates to relocated facade behaves as expected.

        Returns:
            None: This assertion helper returns no value.
        """
        config = EncounterConfig(
            alpha=0.1,
            q=0.5,
            qc=0.01,
            state=State(2, 1, 1),
            yp=1.0,
            mode=Mode.ACCURATE,
        )

        with patch.object(b2f, "compute_total_dE_b2f", return_value=-1.25) as compute:
            result = cloud_capture.run_b2f_capture(config)

        self.assertEqual(result, -1.25)
        kwargs = compute.call_args.kwargs
        self.assertEqual(kwargs["st1"], (2, 1, 1))
        self.assertEqual(kwargs["max_rho_pts"], 500)
        self.assertIsNone(kwargs["rho_max_cap"])


if __name__ == "__main__":
    unittest.main()

import json
import unittest

import numpy as np

from src.metrics.control import summarize


class ControlSummaryTest(unittest.TestCase):
    def test_single_step_belongs_to_its_start_minute(self):
        table = {"exp_turn": np.array([0.0]), "cmd_moving": np.array([True]), "rot_err": np.array([0.0])}
        result = summarize(table, np.array([False]), np.array([60.0]), 120)
        self.assertEqual(result["accuracy_by_minute_class"]["walk"], [None, 0.0])
        self.assertEqual(result["accuracy_motion"], 0.0)

    def test_idle_only_has_no_motion_accuracy(self):
        table = {"exp_turn": np.zeros(2), "cmd_moving": np.zeros(2, dtype=bool), "rot_err": np.array([1.0, 3.0])}
        result = summarize(table, np.array([True, True]), np.array([0.0, 0.5]), 60)
        self.assertIsNone(result["accuracy_motion"])
        self.assertEqual(result["idle_drift_deg_per_s"], 2.0)
        self.assertEqual(result["accuracy_by_minute_class"]["idle"], [1.0])
        json.dumps(result, allow_nan=False)

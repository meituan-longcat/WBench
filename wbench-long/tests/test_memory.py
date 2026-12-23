import unittest

import numpy as np

from src.control.actions import ACTIONS
from src.metrics.memory import return_pairs


class ReturnPairsTest(unittest.TestCase):
    def test_nested_visits_are_part_of_one_excursion(self):
        timeline = [(ACTIONS["right"], 5), (ACTIONS["left"], 5)]
        np.testing.assert_array_equal(return_pairs(timeline), [[0, 10]])

    def test_overlapping_visits_are_not_nested(self):
        # One revolution takes 24 seconds. The next pair starts and ends one second later.
        np.testing.assert_array_equal(return_pairs([(ACTIONS["right"], 25)]), [[0, 24], [1, 25]])

    def test_repeated_excursions_keep_returns_to_the_first_visit(self):
        timeline = [(ACTIONS["right"], 5), (ACTIONS["left"], 5)] * 2
        np.testing.assert_array_equal(return_pairs(timeline), [[0, 10], [0, 20], [5, 15]])

    def test_no_excursion(self):
        self.assertEqual(return_pairs([(ACTIONS["noop"], 5)]).shape, (0, 2))

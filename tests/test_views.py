"""Verify view sampling without Habitat, model weights or scene assets."""
import unittest
import numpy as np
from experiments.perception.views import observations, policy_output, position


class Views(unittest.TestCase):
    def setUp(self):
        self.route = dict(episode_id=1, start_position=[0, 0, 0],
                          reference_path=[[0, 0, 0], [2, 0, 0], [2, 0, 8]])

    def snap_point(self, xyz):
        return xyz

    def test_arc_length_sampling(self):
        expected = [[0, 0, 0], [2, 0, 0], [2, 0, 2], [2, 0, 4], [2, 0, 6]]
        for view, xyz in enumerate(expected):
            np.testing.assert_allclose(position(self.route, view, self), xyz)

    def test_distinct_caches(self):
        self.assertEqual(observations(0).name, "obs")
        self.assertEqual(policy_output(0).name, "etp.csv")
        for path in (observations, policy_output):
            self.assertEqual(len({path(view) for view in range(5)}), 5)

    def test_invalid_snap(self):
        self.snap_point = lambda point: np.full(3, np.nan)
        with self.assertRaisesRegex(ValueError, "episode 1"):
            position(self.route, 3, self)

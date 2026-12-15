"""以合成位姿測試五姿態擬合與獨立對點，不連接手臂。"""
import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pen_pivot import CONV, check_reference, inspect_points, pose_label, pose_plan


class PivotTest(unittest.TestCase):
    def setUp(self):
        self.tip = np.array([14., -8., 255.])
        pivot = np.array([430., -75., 220.])
        base = Rotation.from_euler(CONV, [-179., 0.5, -108.], degrees=True)
        self.rows = []
        for axis, angle in (([1, 0, 0], 0), ([1, 0, 0], 12), ([0, 1, 0], -12),
                            ([1, 0, 0], -12), ([0, 1, 0], 12)):
            rot = Rotation.from_rotvec(np.radians(np.array(axis) * angle)) * base
            pose = [*(pivot - rot.apply(self.tip)), *rot.as_euler(CONV, degrees=True)]
            self.rows.append({"tcp": pose, "tilt": [axis, angle] if angle else None})

    def test_missing_direction_and_invalid_pose(self):
        report = inspect_points(self.rows[:4] + [self.rows[1], {"tcp": None, "tilt": None}])
        self.assertEqual(report["missing"], ["Y+"])
        self.assertFalse(report["fit_ok"])

    def test_fit_and_independent_dimensions(self):
        report = inspect_points(self.rows)
        self.assertTrue(report["fit_ok"])
        np.testing.assert_allclose(report["p_tool_mm"], self.tip)
        target = np.array([460., -50., 230.])
        # 獨立對點的真實高度偏離基準 3 mm。
        pose = [*(target + [0, 0, 3] - self.tip), 0, 0, 0]
        for point, expected in ((target[:2], 0), (target, 3)):
            result = check_reference(report, {"target_robot_mm": point, "tcp_poses": [pose]})
            self.assertAlmostEqual(result["max_mm"], expected)

    def test_bad_contact_and_degenerate_orientations(self):
        self.rows[1]["tcp"][0] += 20
        self.assertFalse(inspect_points(self.rows)["fit_ok"])
        for row in self.rows:
            row["tcp"] = self.rows[0]["tcp"]
        self.assertFalse(inspect_points(self.rows)["fit_ok"])


class PlanTest(unittest.TestCase):
    def test_four_directions_match_old_order(self):
        self.assertEqual([pose_label(t) for t in pose_plan([12.0], 4)], ["X+", "Y-", "X-", "Y+"])

    def test_eight_directions_two_tilts_fit_and_tolerate_one_skip(self):
        tip, pivot = np.array([-52., 52.5, 270.]), np.array([480., -55., 300.])
        base = Rotation.from_euler(CONV, [-179.2, 0.6, -107.8], degrees=True)
        plan = pose_plan([10.0, 20.0], 8)
        self.assertEqual(len(plan), 16)
        rng = np.random.default_rng(3)
        rows = []
        for tilt in [None] + plan:
            rot = base if tilt is None else Rotation.from_rotvec(np.radians(tilt[1]) * np.array(tilt[0])) * base
            tcp = pivot - rot.apply(tip) + rng.normal(0, 0.1, 3)
            rows.append({"tcp": [*tcp, *rot.as_euler(CONV, degrees=True)], "tilt": tilt})
        expected = ["垂直"] + [pose_label(t) for t in plan]
        report = inspect_points(rows[:5] + rows[6:], expected)
        self.assertEqual(len(report["missing"]), 1)
        self.assertTrue(report["fit_ok"])
        self.assertLess(np.abs(np.array(report["p_tool_mm"]) - tip).max(), 0.6)


if __name__ == "__main__":
    unittest.main()

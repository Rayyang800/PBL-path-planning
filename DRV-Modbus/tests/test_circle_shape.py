"""橢圓 (依角度修正半徑) 回授:諧波擬合、路徑套用、學習方向正確。不碰手臂、不寫校正檔。"""
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import circle_rim
import pen_offset


class ShapeTest(unittest.TestCase):
    def test_harmonics_recovers_ellipse(self):
        a = np.arange(-177.5, 180, 5.0)
        t = np.radians(a)
        dev = -1.6 + 0.2 * np.cos(t) - 1.2 * np.sin(t) + 1.3 * np.cos(2 * (t + np.radians(8)))
        h = pen_offset.harmonics(np.c_[a, dev, np.full(len(a), 80)])
        amp, axis = pen_offset.describe_shape(h["c2"], h["s2"])
        self.assertAlmostEqual(h["mean"], -1.6, places=6)
        self.assertAlmostEqual(amp, 1.3, places=6)
        self.assertAlmostEqual(axis, -8.0, places=4)

    def test_path_shape_and_learned_cancels(self):
        meas = [(1.29, -0.36), (1.27, -0.27)]               # 兩次「沒修正時」的形狀
        recs = [{"c2": c, "s2": s, "kind": "circle_bottom"} for c, s in meas]
        with mock.patch.object(pen_offset, "_iter_records", lambda name: iter(recs)):
            corr, note, n = pen_offset.learned_shape("circle_bottom")
        self.assertEqual(n, 2)
        np.testing.assert_allclose(corr, [-1.28, 0.315])
        p = circle_rim.circle_path([0.0, 0.0], 50.0, 0.0, 2.0, 0.0, overlap_deg=0, shape=corr)
        a = np.arctan2(p[:, 1], p[:, 0])
        r = np.hypot(p[:, 0], p[:, 1]) - 50.0
        # 路徑修正 + 沒修正時的形狀 -> 剩下 ~0
        resid = r + 1.28 * np.cos(2 * a) - 0.315 * np.sin(2 * a)
        self.assertLess(np.abs(resid).max(), 1e-9)
        plain = circle_rim.circle_path([0.0, 0.0], 50.0, 0.0, 2.0, 0.0, overlap_deg=0)
        np.testing.assert_allclose(np.hypot(plain[:, 0], plain[:, 1]), 50.0)


if __name__ == "__main__":
    unittest.main()

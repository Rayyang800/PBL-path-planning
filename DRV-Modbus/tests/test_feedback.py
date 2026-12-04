# -*- coding: utf-8 -*-
"""pen_offset 回授修正:條件比對 (底面另外學)、圓的半徑回授 (記沒修正時的偏差,不會越修越歪)。用暫存資料夾,不碰真的 calibrations/。"""
import os
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pen_offset  # noqa: E402
import run_log     # noqa: E402

TMP = tempfile.mkdtemp(prefix="fb_")
pen_offset.CalibrationStore = lambda: run_log.CalibrationStore(TMP)
BOT = {"target": "bottom", "tilt_deg": 20.0, "pen_len": 270.0, "tip_xy": "-50.8,50.2"}


def test_radial_converges_without_oscillation():
    # 真正的系統偏差:筆跡比規劃整圈往內 3.24 mm (e = -3.24)
    e_true, applied = -3.24, 0.0
    for it in range(4):
        dr, note, k = pen_offset.learned_radial("circle_bottom", BOT)
        applied = dr
        measured = e_true + applied + np.random.default_rng(it).normal(0, 0.05)   # 相對目標圓量到的
        assert pen_offset.record_radial(measured, applied, "circle_bottom", BOT)
        if it >= 1:
            assert abs(measured) < 0.3, (it, measured)          # 修正一次之後就落在目標上
    dr, note, k = pen_offset.learned_radial("circle_bottom", BOT)
    assert abs(dr - 3.24) < 0.1 and k == 4, (dr, note)


def test_condition_must_match():
    other = dict(BOT, tip_xy="-52.2,43.2")                     # 換了筆尖校正 -> 舊的回授不能用
    assert pen_offset.learned_radial("circle_bottom", other)[2] == 0
    assert pen_offset.learned_radial("circle_bottom", dict(BOT, tilt_deg=15.0))[2] == 0
    assert pen_offset.learned_radial("circle", {"target": "rim"})[2] == 0     # 頂面不吃底面的


def test_center_offset_by_condition():
    assert pen_offset.record(np.eye(2), [0.8, -0.5], [0, 0], "circle_bottom", extra=dict(BOT, coverage=0.6))
    o, note, k = pen_offset.learned("circle_bottom", match=BOT)
    assert k == 1 and np.allclose(o, [0.8, -0.5], atol=1e-6)
    o2, _, k2 = pen_offset.learned("circle_bottom", match=dict(BOT, pen_len=280.0))
    assert k2 == 0 and not np.any(o2)


def test_limits():
    assert not pen_offset.record_radial(7.0, 0.0, "circle", {"target": "rim"})          # 太大不信
    assert not pen_offset.record_radial(float("nan"), 0.0, "circle", {"target": "rim"})


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("ok", name)

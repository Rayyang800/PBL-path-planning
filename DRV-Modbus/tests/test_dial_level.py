# -*- coding: utf-8 -*-
"""dial_level 的純計算:已知傾斜平面 + 雜訊 -> 擬合回來。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dial_level as D


def _pts(a, b, noise=0.0, invert=False, seed=0):
    rng = np.random.default_rng(seed)
    P = D.grid_points((40, 40, 220, 140), 3, 3)
    out = []
    for i, (x, y) in enumerate(P):
        X, Y = 400 + x, -150 + y
        r = 5.0 + a * X + b * Y - (a * 440 + b * -110) + rng.normal(0, noise)
        out.append({"robot_xy": [X, Y], "paper_xy": [x, y], "reading": -r if invert else r})
    return out


def test_grid_snake():
    P = D.grid_points((0, 0, 10, 10), 3, 2)
    assert P[:3] == [(0, 0), (5, 0), (10, 0)] and P[3:] == [(10, 10), (5, 10), (0, 10)]


def test_recover_tilt():
    res = D.analyze(_pts(0.004, -0.002))
    assert res["ok"] and abs(res["a"] - 0.004) < 1e-9 and abs(res["b"] + 0.002) < 1e-9
    assert res["resid_max"] < 1e-9 and abs(res["tilt_deg"] - np.degrees(np.arctan(np.hypot(.004, .002)))) < 1e-9
    assert abs(res["heights"][0]["h"]) < 1e-12


def test_invert_and_noise_and_repeat():
    pts = _pts(0.003, 0.001, noise=0.01, invert=True, seed=3)
    res = D.analyze(pts, repeat=pts[0]["reading"] - 0.02, invert=True)
    assert res["ok"] and abs(res["a"] - 0.003) < 3e-4 and abs(res["b"] - 0.001) < 3e-4
    assert abs(res["repeat_diff"] - 0.02) < 1e-9
    assert "傾斜" in D.summarize(res)


def test_skips_and_too_few():
    pts = _pts(0.001, 0)
    for p in pts[2:]:
        p["reading"] = None
    assert not D.analyze(pts)["ok"]
    pts = _pts(0.001, 0)
    pts[4]["reading"] = None
    assert D.analyze(pts)["n"] == 8


def test_parse():
    assert D.parse_reading(" 4,37 ") == ("value", 4.37)
    assert D.parse_reading("R") == ("r", None)
    assert D.parse_reading("abc")[0] is None and D.parse_reading("99")[0] is None


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)

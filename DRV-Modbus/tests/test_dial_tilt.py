# -*- coding: utf-8 -*-
"""dial_tilt:球形測頭碰平面的物理模型 -> 產生讀數 -> 解回尖端側向位置。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dial_tilt as D

ORI0 = [-179.198, 0.559, -107.773]
R0 = D.R_of(ORI0)


def _readings(p_guess, p_true, tilt=15.0, n=8, s0_target=5.0, bias=0.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    T0 = np.array([505.0, -90.0, 500.0])
    X0 = T0 + R0 @ p_guess
    h0 = (T0 + R0 @ p_true)[2]
    plane = h0 + s0_target                                  # 讓垂直推入 5 mm (plane = 球心要到的高度)
    obs = []
    for a in np.arange(n) * 360.0 / n:
        R = D.tilt_R(R0, a, tilt)
        T = D.tcp_for(X0, R, p_guess)
        h = (T + R @ p_true)[2] + bias
        s = (plane - h) / np.cos(np.radians(tilt)) + rng.normal(0, noise)
        obs.append({"az": float(a), "tilt": tilt, "R": R.tolist(), "s": float(s), "s0": s0_target, "dz": 0.0})
    return obs


def test_tilt_angle_and_tip_fixed():
    R = D.tilt_R(R0, 30, 15)
    ang = np.degrees(np.arccos(np.clip(R[:, 2] @ R0[:, 2], -1, 1)))
    assert abs(ang - 15) < 0.05      # R0 本身偏垂直 0.6°
    p = np.array([-50.0, 50.0, 300.0])
    X = np.array([500.0, -80.0, 480.0])
    assert np.allclose(D.tcp_for(X, R, p) + R @ p, X)


def test_rot_steps():
    st = D.rot_steps(R0, D.tilt_R(R0, 0, 15), 3.0)
    assert len(st) == 5 and np.allclose(st[-1], D.tilt_R(R0, 0, 15))


def test_recover_xy():
    pg = np.array([-50.8, 50.2, 300.0])
    pt = pg + [1.4, 7.0, 2.0]                     # 12-02 底面量到的那種誤差 + 長度錯 2 mm
    res = D.solve(_readings(pg, pt), R0)
    assert res["ok"] and np.allclose(res["dp_xy"], [1.4, 7.0], atol=0.05), res["dp_xy"]
    assert res["rms_mm"] < 0.01


def test_bias_and_noise():
    pg = np.array([-50.8, 50.2, 300.0])
    pt = pg + [-2.0, 0.5, 0.0]
    res = D.solve(_readings(pg, pt, bias=0.3, noise=0.01, seed=2), R0)
    assert res["ok"] and np.allclose(res["dp_xy"], [-2.0, 0.5], atol=0.15), res["dp_xy"]
    assert abs(res["c_mm"] - 0.3) < 0.05
    assert "尖端側向位置" in D.summarize(res, pg, 15.0, [-50.8, 50.2])


def test_dz_adjust_and_skip():
    pg = np.array([-50.8, 50.2, 300.0])
    obs = _readings(pg, pg + [3.0, 0, 0])
    obs[0]["s"] += 1.0 / np.cos(np.radians(15))   # 那一點多往下 1 mm -> 讀數多推入 1/cosβ
    obs[0]["dz"] = 1.0
    obs[1]["s"] = None
    res = D.solve(obs, R0)
    assert res["n"] == 7 and np.allclose(res["dp_xy"], [3.0, 0.0], atol=0.02)
    assert not D.solve(obs[:4], R0)["ok"]


def test_two_tilts_separate_length_and_bias():
    pg = np.array([-50.8, 50.2, 300.0])
    pt = pg + [1.0, -2.0, 9.0]                    # 長度真的錯 9 mm
    obs = _readings(pg, pt, tilt=8.0) + _readings(pg, pt, tilt=15.0)
    res = D.solve(obs, R0)
    assert res["ok"] and abs(res["dL_mm"] - 9.0) < 0.3 and abs(res["c_mm"]) < 0.02, (res["dL_mm"], res["c_mm"])
    assert np.allclose(res["dp_xy"], [1.0, -2.0], atol=0.1)
    obs = _readings(pg, pg + [1.0, -2.0, 0.0], tilt=8.0, bias=0.3) + _readings(pg, pg + [1.0, -2.0, 0.0], tilt=15.0, bias=0.3)
    res = D.solve(obs, R0)                        # 長度對、手臂本身偏 0.3
    assert abs(res["dL_mm"]) < 0.3 and abs(res["c_mm"] - 0.3) < 0.02, (res["dL_mm"], res["c_mm"])
    assert "尖端長度誤差" in D.summarize(res, pg, 15.0)
    assert D.solve(_readings(pg, pt), R0)["dL_mm"] is None      # 只有一個傾角:分不開


def test_can_clearance():
    can = {"c": [0.0, 0.0], "r": 40.0, "h": 45.0}
    p = np.array([-52.0, 52.5, 300.0])
    X0 = np.array([80.0, 0.0, 0.0])
    segs = D.dial_envelope(30.0, 5.0)
    def run(r, tilt=15.0, hop=65.0):
        azs = np.arange(8) * 45.0
        Xks = [np.array([r * np.cos(np.radians(a)), r * np.sin(np.radians(a)), 0.0]) for a in azs]
        Rs = [D.tilt_R(R0, a, tilt) for a in azs]
        return D.can_clearance(D.waypoints(X0, Xks, Rs, R0, hop), p, segs, can, 0.0)
    g, _, low = run(50.0)
    assert 4.0 < g < 5.5 and low > 50, (g, low)       # 離罐壁 10、測桿半徑 5 -> 約 5 mm (傾斜往外,最近在尖端)
    assert run(44.0)[0] < 0.5                          # 太靠近:檢查得出來
    assert run(50.0, hop=30.0)[0] < D.CAN_MARGIN_R      # 沒抬過罐頂就平移:弦的中間太靠近,會被拒絕


def test_parse():
    assert D.parse_reading("5,12") == ("value", 5.12)
    assert D.parse_reading("D") == ("d", None)
    assert D.parse_reading("x")[0] is None


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print("ok", k)

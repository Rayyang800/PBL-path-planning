# -*- coding: utf-8 -*-
"""pen_spin_calib:法蘭旋轉畫點 -> 筆尖側向位置。用合成資料 (已知筆尖、紙面校正誤差、量測雜訊) 檢查解得回來。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import pen_spin_calib as m  # noqa: E402

ORI0 = [-179.198, 0.559, -107.773]          # 實機 home 姿態 (略不垂直)


def synth(p_true, c_err, angles, noise=0.0, seed=0, T=(364.5, -83.0)):
    rng = np.random.default_rng(seed)
    th = np.radians(-88.0)                   # 紙面 -> 手臂:旋轉約 -88°,比例 1.003
    A = 1.003 * np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = np.array([520.0, 30.0])
    R0 = m.R_xyz(ORI0)
    obs, pts = [], []
    for k, a in enumerate(angles):
        ori = m.spun(ORI0, a)
        R = m.R_xyz(ori)
        Tk = np.array([T[0], T[1], 465.0])
        # 真正的筆尖 = T + R p;紙面校正 (有平移誤差 c_err) 認為筆尖 = A P + t + R0 p - c_err
        tip = Tk + R @ p_true
        P = np.linalg.solve(A, tip[:2] - (R0 @ p_true)[:2] - t + c_err) + rng.normal(0, noise, 2)
        obs.append({"T": list(Tk), "R": R, "P": P})
        pts.append({"index": k, "deg": a, "T": list(Tk) + ori})
    return A, t, R0, obs, pts


def test_spun_is_rotation_about_vertical():
    for a in (45.0, -90.0, 135.0):
        R = m.R_xyz(m.spun(ORI0, a))
        Rz = np.array([[np.cos(np.radians(a)), -np.sin(np.radians(a)), 0], [np.sin(np.radians(a)), np.cos(np.radians(a)), 0], [0, 0, 1]])
        assert np.allclose(R, Rz @ m.R_xyz(ORI0), atol=1e-9)


def test_exact_recovery():
    p = np.array([-50.8, 50.2, 270.0])
    A, t, R0, obs, _ = synth(p, np.array([0.7, -0.4]), m.pick_angles(ORI0[2]))
    r = m.solve(A, t, R0, 270.0, obs)
    assert np.allclose(r["p_xy"], p[:2], atol=1e-6)
    assert np.allclose(r["c_mm"], [0.7, -0.4], atol=1e-6)
    assert r["rms_mm"] < 1e-6
    assert abs(r["radius_mm"] - np.hypot(*(R0 @ p)[:2])) < 1e-6


def test_noise_and_wrong_pen_len():
    p = np.array([-52.0, 44.0, 278.0])                  # 真筆長 278,但填 270:垂直時幾乎不影響
    A, t, R0, obs, _ = synth(p, np.zeros(2), m.pick_angles(ORI0[2]), noise=0.25, seed=3)
    r = m.solve(A, t, R0, 270.0, obs)
    assert np.linalg.norm(np.asarray(r["p_xy"]) - p[:2]) < 0.6, r
    assert r["rms_mm"] < 0.6 and r["loo_max_mm"] < 1.0


def test_pick_angles_keep_rz_in_range():
    for rz0 in (-175.0, -107.8, 0.0, 90.0, 174.0):
        a = m.pick_angles(rz0)
        assert a[0] == 0 and len(a) == 5 and np.ptp(a) == 180
        assert all(abs(rz0 + v) <= m.RZ_LIMIT for v in a)


def test_images_end_to_end():
    """合成「之前 / 之後」照片 (十字畫在真正的筆尖落點),跑 analyze:要找到 5 個十字並解回筆尖。"""
    import json
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from test_pen_marks import paper_canvas, to_camera, PPM
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    lay = os.path.join(root, "print", "lab_sheet_layout.json")
    layout = json.load(open(lay, encoding="utf-8"))
    W, H = layout["paper_mm"]
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]]) * PPM
    Hp = cv2.getPerspectiveTransform(src, np.float32([[240, 140], [770, 136], [775, 498], [236, 503]]))
    p_true = np.array([-48.9, 53.0, 270.0])                    # 和初值差約 3 mm
    c_err = np.array([0.4, -0.3])
    angles = m.pick_angles(ORI0[2])
    A, t, R0, obs, pts = synth(p_true, c_err, angles)
    # 讓十字落在紙中央:把指令平移 (和程式一樣以外框置中)
    P = np.array([o["P"] for o in obs])
    shift = A @ (np.array([W / 2, H / 2]) - (P.min(0) + P.max(0)) / 2)
    A, t, R0, obs, pts = synth(p_true, c_err, angles, T=(364.5 + shift[0], -83.0 + shift[1]))
    marks = [(o["P"], 0.0) for o in obs]
    before = to_camera(paper_canvas(layout, [], stroke_mm=3.0, ink_mm=1.0), Hp, 1)
    after = to_camera(paper_canvas(layout, marks, stroke_mm=3.0, ink_mm=1.0), Hp, 2)
    res = m.analyze(before, after, lay, A, t, R0, 270.0, np.array([-50.8, 50.2, 270.0]), pts)
    print(m.summarize(res))
    assert res["ok"] and res["n_points"] == 5, res.get("reason")
    assert np.linalg.norm(np.asarray(res["p_xy"]) - p_true[:2]) < 0.6, res["p_xy"]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_") and callable(f):
            f()
            print("ok", name)

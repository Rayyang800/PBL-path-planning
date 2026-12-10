# -*- coding: utf-8 -*-
"""
筆尖側向位置校正 (法蘭旋轉畫點):在護貝紙校正 (pen_sheet_calib.py) 之後做,量出筆尖在法蘭座標的 (x, y)。
傾斜描繪 (罐頭底面) 需要它:筆尖側向位置錯 7 mm,傾斜 20° 繞圈時整圈高低差就有 ±2.6 mm (12-02 實測)。

原理
  筆垂直、TCP 的 XY 固定,只轉 rz (繞鉛直軸),在每個角度畫一個小十字。筆尖 = T_k + R_k·p (p = 筆尖在法蘭座標)。
  護貝紙校正的意思是:指令 C = A·P + t 會讓「home 姿態 R_0 的筆尖」落在紙面 P,也就是筆尖 = A·P + t + R_0·p。
  所以第 k 點量到紙面 P_k 時:
      A·P_k + t − T_k = (R_k − R_0)·p + c          (只取 x、y 兩列;c = 護貝紙校正本身的平移誤差,一起解)
  未知數 p_x、p_y、c (4 個),每點 2 個方程;預設 5 個角度 -> 10 個方程,還能做留一法。
  幾何上就是:十字落在以法蘭軸為圓心、半徑 = 筆尖離法蘭軸水平距離的圓上,圓心和相位決定 p_x、p_y。
  筆長 (p_z) 這個方法量不到 (繞鉛直軸轉,筆尖高度不變),用尺量 (--pen-len,和罐頭底面用的一樣)。
  不需要手眼 (相機在法蘭上的位置),所以不受手眼誤差影響。

流程 (--go;紙上不要放工件)
  0. 手臂在 home:拍「之前」照片
  1. 移到圓心上方 (預設 home 的 XY,「直上直下」),人工下降找接觸 (c),在 0° 畫十字
  2. 抬 --hop mm -> 轉到下一個角度 -> 垂直下降到接觸高度畫十字 -> 抬起 (預設 0、+45、+90、-45、-90°)
  3. 抬到安全高度回 home 拍「之後」照片 -> 找十字 -> 解 p_x、p_y -> 殘差夠小就存 calibrations/pen_tip_tilt
     (circle_trace 傾斜描繪會直接用,只碰起點一點)

  python pen_spin_calib.py --pen-len 270                    # dry-run:印計畫、預測十字位置 (pen_spin_plan.png)
  python pen_spin_calib.py --pen-len 270 --go --pen-loaded  # 執行
  python pen_spin_calib.py --analyze runs\\<id>              # 重新分析

按鍵:Ctrl+C = 停止 -> 垂直抬起回 home;移動中 空白/Esc/p = 停止並選單 (r 重做 / s 跳過 / h 回 home 用已完成點分析 / q 結束)
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import pen_marks
from paper_frame import PaperFrame
from run_log import RunLog, CalibrationStore, load_run

HERE = os.path.dirname(os.path.abspath(__file__))
RZ_LIMIT = 175.0                               # 指令的 rz 保持在 ±175° 內 (不跨 ±180,避免控制器走遠路轉一圈)
SAVE_RESID_MM = 0.6                            # 殘差 RMS 小於這個才存檔
GUESS_XY = [-50.8, 50.2]                       # 沒有任何紀錄時的初值 (12-02 4 點反推)


def R_xyz(a):
    return Rotation.from_euler("xyz", a, degrees=True).as_matrix()      # 台達 (rx, ry, rz) = Rz Ry Rx (同 pen_tip_twin)


def spun(ori0, deg):
    """home 姿態繞鉛直軸轉 deg 度後的 (rx, ry, rz)。R = Rz(rz)·Ry·Rx,左乘 Rz(deg) 剛好就是 rz + deg (rx、ry 不變,
    不經過歐拉角換算,所以不會出現 rx 從 180 跳成 -180 這種等價但控制器會亂轉的寫法)。"""
    return [float(ori0[0]), float(ori0[1]), float(ori0[2]) + float(deg)]


def pick_angles(rz0, span=180.0, n=5, limit=RZ_LIMIT):
    """涵蓋 span 度、n 個角度 (含 0),全部讓 rz0 + 角度留在 ±limit 內;盡量以 0 為中心。
    順序:0 -> 往一邊 -> 回到 0 上方 -> 往另一邊 (轉的時候筆尖都在高處)。"""
    step = span / (n - 1)
    best = None
    for k in range(n):                              # 0 是第 k 個
        a = [(j - k) * step for j in range(n)]
        if all(-limit <= rz0 + v <= limit for v in a):
            if best is None or abs(k - (n - 1) / 2) < abs(best[0] - (n - 1) / 2):
                best = (k, a)
    if best is None:
        raise ValueError(f"home 的 rz {rz0:.1f}° 附近轉不出 {span:g}° 的範圍")
    a = best[1]
    pos = [v for v in a if v > 0]
    neg = sorted((v for v in a if v < 0), reverse=True)
    return [0.0] + pos + neg


TURN_STEP = 45.0                               # 每個 MovL 最多轉幾度 (12-10:一次轉 180° 控制器走了反方向,第 6 軸多繞 315°)


def turn_steps(a_from, a_to, step=TURN_STEP):
    """a_from -> a_to (相對 home 的 rz 度) 之間的角度 (不含起點、含終點),每步 <= step,方向固定 (不跨 ±180)。"""
    n = max(1, int(np.ceil(abs(a_to - a_from) / step - 1e-9)))
    return [float(a_from + (a_to - a_from) * k / n) for k in range(1, n + 1)]


# ---------------- 模型 ----------------
def predict_paper(A, t, T, R, R0, p):
    """指令 T、姿態 R 時筆尖落在紙面哪裡 (紙面 mm)。"""
    rhs = np.asarray(T, float)[:2] + ((np.asarray(R) - R0) @ p)[:2] - t
    return np.linalg.solve(A, rhs)


def solve(A, t, R0, pen_len, obs):
    """obs: [{"T": [x, y, ...], "R": 3x3, "P": [px, py] (紙面)}]。回傳 dict(p_xy, c, resid, rms, loo)。"""
    A, t, R0 = np.asarray(A, float), np.asarray(t, float), np.asarray(R0, float)

    def fit(sub):
        M, d = [], []
        for o in sub:
            D = np.asarray(o["R"], float) - R0
            lhs = A @ np.asarray(o["P"], float) + t - np.asarray(o["T"], float)[:2] - D[:2, 2] * pen_len
            for i in range(2):
                M.append([D[i, 0], D[i, 1], 1.0 if i == 0 else 0.0, 1.0 if i == 1 else 0.0])
                d.append(lhs[i])
        x, *_ = np.linalg.lstsq(np.array(M), np.array(d), rcond=None)
        return x

    x = fit(obs)
    p = np.array([x[0], x[1], pen_len])

    def resid(o, xx):
        pp = np.array([xx[0], xx[1], pen_len])
        D = np.asarray(o["R"], float) - R0
        return A @ np.asarray(o["P"], float) + t - np.asarray(o["T"], float)[:2] - (D @ pp)[:2] - xx[2:4]
    r = np.array([np.linalg.norm(resid(o, x)) for o in obs])
    loo = None
    if len(obs) >= 4:
        loo = []
        for k in range(len(obs)):
            xk = fit([o for j, o in enumerate(obs) if j != k])
            loo.append(float(np.linalg.norm(xk[:2] - x[:2])))
    w = (R0 @ p)[:2]
    return {"p_xy": [float(x[0]), float(x[1])], "c_mm": [float(x[2]), float(x[3])], "resid_mm": r.tolist(),
            "rms_mm": float(np.sqrt(np.mean(r ** 2))), "radius_mm": float(np.hypot(*w)),
            "loo_shift_mm": loo, "loo_max_mm": float(max(loo)) if loo else None}


# ---------------- 分析 ----------------
def analyze(before, after, layout, A, t, R0, pen_len, p_guess, points, radius_mm=15.0):
    """points: [{"index", "deg", "T": 實際 TCP (6), ...}]。找十字 -> solve。"""
    pfa, pfb = PaperFrame(layout=layout), PaperFrame(layout=layout)
    if not (pfa.detect(after) and pfb.detect(before)):
        return {"ok": False, "reason": "前後照片沒有都看到 4 個 tag:" + pfa.describe() + " / " + pfb.describe()}
    excl = pen_marks.tag_exclusion_mask(after.shape, pfa, grow_mm=3.0)
    blobs = pen_marks.new_ink_components(before, after, pfa, pfb, min_drop=30, min_area=4, exclude=excl)
    pred_mm = [predict_paper(A, t, q["T"], R_xyz(q["T"][3:]), R0, p_guess) for q in points]
    pred_uv = [pfa.paper_to_pix([m])[0] for m in pred_mm]
    idx = pen_marks.assign_nearest(blobs, pred_uv, radius_mm / pfa.mm_per_pixel())
    det, obs = [], []
    for q, pm, pu, k in zip(points, pred_mm, pred_uv, idx):
        d = {"index": q["index"], "deg": q["deg"], "predicted_uv": np.asarray(pu).tolist(), "predicted_mm": pm.tolist(),
             "ok": k is not None}
        if k is None:
            d["reason"] = f"預測位置 {radius_mm:g} mm 內找不到十字"
        else:
            P = pfa.pix_to_paper([blobs[k][1]], 0.0)[0]
            d.update(uv=list(blobs[k][1]), area_px=blobs[k][0], paper_mm=P.tolist(),
                     pred_err_mm=float(np.hypot(*(P - pm))))
            obs.append({"T": q["T"], "R": R_xyz(q["T"][3:]), "P": P})
        det.append(d)
    res = {"ok": False, "detections": det, "n_blobs": len(blobs)}
    if len(obs) < 3:
        res["reason"] = f"只找到 {len(obs)} 個十字,至少要 3 個 (而且角度要分開)"
        return res
    degs = [q["deg"] for q, d in zip(points, det) if d["ok"]]
    if np.ptp(degs) < 60:
        res["reason"] = f"找到的十字角度只涵蓋 {np.ptp(degs):.0f}°,太窄解不準"
        return res
    res.update(solve(A, t, R0, pen_len, obs), ok=True, n_points=len(obs), span_deg=float(np.ptp(degs)))
    return res


def summarize(res, prev=None):
    lines = []
    for d in res.get("detections", []):
        if d["ok"]:
            lines.append(f"  {d['deg']:+5.0f}°: 紙面 ({d['paper_mm'][0]:6.1f},{d['paper_mm'][1]:6.1f}) mm  (與預測差 {d['pred_err_mm']:.1f} mm)")
        else:
            lines.append(f"  {d['deg']:+5.0f}°: {d['reason']}")
    if not res.get("ok"):
        lines.append("分析失敗:" + res.get("reason", ""))
        return "\n".join(lines)
    lines.append(f"筆尖側向位置 (法蘭座標) p_xy = ({res['p_xy'][0]:+.2f}, {res['p_xy'][1]:+.2f}) mm,離法蘭軸 {res['radius_mm']:.1f} mm")
    loo = "" if res["loo_max_mm"] is None else f";留一法最大變動 {res['loo_max_mm']:.2f} mm"
    lines.append(f"  {res['n_points']} 點、涵蓋 {res['span_deg']:.0f}°,殘差 RMS {res['rms_mm']:.2f} mm{loo};"
                 f"護貝紙校正平移誤差 ({res['c_mm'][0]:+.2f}, {res['c_mm'][1]:+.2f}) mm")
    if prev is not None:
        dp = np.asarray(res["p_xy"]) - np.asarray(prev["p_xy"])
        lines.append(f"  和之前存的 ({prev['p_xy'][0]:+.1f}, {prev['p_xy'][1]:+.1f}) 差 ({dp[0]:+.2f}, {dp[1]:+.2f}) mm"
                     f" [{prev.get('method', '4 點反推')}]")
    return "\n".join(lines)


def overlay(img, res):
    v = img.copy()
    for d in res.get("detections", []):
        pu = tuple(int(round(x)) for x in d["predicted_uv"])
        cv2.circle(v, pu, 14, (0, 200, 255), 1)
        if d["ok"]:
            u = tuple(int(round(x)) for x in d["uv"])
            cv2.drawMarker(v, u, (0, 0, 255), cv2.MARKER_CROSS, 22, 2)
            cv2.putText(v, f"{d['deg']:+.0f}", (u[0] + 9, u[1] - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
    if res.get("ok"):
        cv2.putText(v, f"p_xy ({res['p_xy'][0]:+.1f}, {res['p_xy'][1]:+.1f}) RMS {res['rms_mm']:.2f} mm",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return v


def previous_tip():
    try:
        return CalibrationStore().load_latest("pen_tip_tilt")["data"]
    except FileNotFoundError:
        return None


def store(res, pen_len, run):
    return CalibrationStore().save("pen_tip_tilt", {
        "p_xy": res["p_xy"], "pen_len": float(pen_len), "method": "spin", "radius_mm": res["radius_mm"],
        "resid_mm": res["rms_mm"], "loo_max_mm": res["loo_max_mm"], "c_mm": res["c_mm"], "n_points": res["n_points"]},
        source_run=run, notes="法蘭旋轉畫點量的筆尖側向位置 (法蘭座標);換筆 / 重新夾筆後要重做")


def reanalyze(run_dir):
    meta, _ = load_run(run_dir)
    with open(os.path.join(run_dir, "data", "plan.json"), encoding="utf-8") as f:
        plan = json.load(f)
    rd = lambda n: cv2.imdecode(np.fromfile(os.path.join(run_dir, "images", n), np.uint8), cv2.IMREAD_COLOR)  # noqa
    res = analyze(rd("home_before.png"), rd("home_after.png"), os.path.join(run_dir, "inputs", plan["layout"]),
                  np.array(plan["A"]), np.array(plan["t"]), R_xyz(plan["ori0"]), plan["pen_len"], np.array(plan["p_guess"]),
                  plan["points"])
    return meta, plan, res


# ---------------- 主程式 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pen-len", type=float, required=True, help="尺量筆長:法蘭面 -> 筆尖 (mm),和罐頭底面用的同一個值")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--pen-loaded", action="store_true")
    ap.add_argument("--angles", type=float, nargs="+", default=None,
                    help="相對 home 的 rz 角度 (度),第一個要是 0;預設自動選 5 個、涵蓋 180° (rz 不跨 ±180)")
    ap.add_argument("--center", choices=["home", "paper"], default="home",
                    help="home = 用 home 的 XY 直上直下 (預設);paper = 讓十字落在紙中央")
    ap.add_argument("--hop", type=float, default=10.0, help="轉角度時筆尖離紙多高 (mm)")
    ap.add_argument("--stroke", type=float, default=3.0, help="小十字每筆半長 (mm)")
    ap.add_argument("--speed", type=int, default=15)
    ap.add_argument("--margin", type=float, default=10.0, help="十字要在 tag 內緣再往內縮幾 mm 的範圍內")
    ap.add_argument("--z-floor", type=float, default=None)
    ap.add_argument("--unplug", action="store_true",
                    help="相機線太短:拍完「之前」照片後拔掉相機線再轉法蘭,回 home 後插回去再拍「之後」")
    ap.add_argument("--label", default="")
    ap.add_argument("--analyze", help="重新分析 runs\\<id>")
    args = ap.parse_args()
    if args.analyze:
        after_png = os.path.join(args.analyze, "images", "home_after.png")
        if not os.path.exists(after_png):            # --unplug 時插回相機前就停了:十字畫好但沒拍「之後」
            from pen_calibrate import grab
            input("這次紀錄沒有「之後」照片。確認手臂在 home、相機線插好、紙沒動,按 Enter 現在拍 ")
            ok_, buf = cv2.imencode(".png", grab())
            buf.tofile(after_png)
            print("已拍:", after_png)
        meta, plan, res = reanalyze(args.analyze)
        print(summarize(res, previous_tip()))
        if res.get("ok") and input("存成新的筆尖側向位置? (y/N) ").strip().lower() == "y":
            print("已存:", store(res, plan["pen_len"], meta["run_id"]))
        return
    if not 200 <= args.pen_len <= 320:
        sys.exit("--pen-len 不合理 (200~320 mm)")
    if args.angles is not None and (args.angles[0] != 0 or np.ptp(args.angles) < 90 or max(abs(a) for a in args.angles) > 180):
        sys.exit("--angles:第一個要是 0,涵蓋至少 90°,每個不超過 ±180°")

    # 延後 import:--analyze 不需要手臂、相機
    from pymodbus.client import ModbusTcpClient
    import warp_pick as wp
    from drv_modbus import send, request
    from pen_calibrate import Arm, MOVE_ERRORS, Paused, ask, grab, LAST_GRAB, LAYOUT, MAX_SPEED, safe_region, small_cross

    def grab_after(required=True):
        """回 home 後拍「之後」。--unplug 時先請使用者插回相機線;拍不到可以重試。回傳 None = 放棄。"""
        if args.unplug:
            ask("\n手臂已回 home。請把相機線插回去 (等 2~3 秒讓電腦認到相機),好了按 Enter 拍照 ")
        while True:
            try:
                return grab()
            except Exception as e:                       # 相機還沒認到 / 線沒插好
                print(f"  拍照失敗:{e}")
                a = ask("  檢查相機線後按 Enter 重試" + ("" if required else ",或輸入 q 放棄 (之後可以 --analyze)") + " > ")
                if a.strip().lower() == "q" and not required:
                    return None
    from pen_quick_calib import Quit, probe_with_nudge, point_menu
    if not 1 <= args.speed <= MAX_SPEED:
        sys.exit(f"速度需在 1~{MAX_SPEED}")

    try:
        cal = CalibrationStore().load_latest("pen_paper")
    except FileNotFoundError:
        sys.exit("沒有護貝紙校正 (python pen_sheet_calib.py --go),先做那個")
    cd = cal["data"]
    A, t, z_touch0 = np.array(cd["A"], float), np.array(cd["t"], float), float(cd["z_touch"])
    ori0 = list(cd.get("orientation") or wp.load_calibration()["home"][3:])
    R0 = R_xyz(ori0)
    layout = os.path.join(HERE, "print", cd.get("layout") or os.path.basename(LAYOUT))
    if not os.path.exists(layout):
        layout = LAYOUT
    prev = previous_tip()
    p_guess = np.r_[prev["p_xy"] if prev else GUESS_XY, args.pen_len]
    calib = wp.load_calibration()
    home = calib["home"]
    z_safe = min(home[2], calib["drop"][2])
    z_floor = args.z_floor if args.z_floor is not None else calib["z_pick"] - 2.0

    c = ModbusTcpClient(host=wp.ROBOT_IP, port=502, timeout=3)
    if not c.connect():
        sys.exit("連線手臂失敗")
    tcp = request.Get_TCP_Pose(c)
    ok, dpos, dang = wp.check_home(calib, tcp)
    flag = request.Get_Pose_Flag(c)
    print(f"TCP 與 home 差: 位置 {dpos:.1f} mm, 角度 {dang:.1f} 度;旗標 {flag}")
    if not ok:
        sys.exit("手臂不在 home (python go_home.py)")
    if flag != 1:
        sys.exit("旗標不是 1,請先在教導器清除警報")

    before = grab()
    snap_b, cam_info = LAST_GRAB["snap"], LAST_GRAB["info"]
    pf = PaperFrame(layout=layout)
    if not pf.detect(before):
        sys.exit("校正紙: " + pf.describe())

    # 圓心 (TCP XY):預設 home 的 XY;十字超出紙面可畫範圍就改成讓十字落在紙中央
    if args.angles is None:
        args.angles = pick_angles(ori0[2])
    oris = [spun(ori0, a) for a in args.angles]
    if any(abs(o[2]) > RZ_LIMIT for o in oris):
        sys.exit(f"有角度會讓 rz 超過 ±{RZ_LIMIT:g}° (home rz {ori0[2]:.1f}°),請換 --angles")
    x0, y0, x1, y1 = safe_region(pf, args.margin)

    def plan_for(T):
        return [predict_paper(A, t, T, R_xyz(o), R0, p_guess) for o in oris]

    def inside(P):
        return all(x0 <= q[0] <= x1 and y0 <= q[1] <= y1 for q in P)
    T = np.array(home[:2], float)
    P = plan_for(T)
    if args.center == "paper" or not inside(P):
        if args.center == "home":
            print("用 home 的 XY,十字會超出紙面可畫範圍 -> 改成讓十字落在紙中央")
        Pc = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        P_ = np.asarray(P)
        T = T + A @ (Pc - (P_.min(0) + P_.max(0)) / 2)               # 十字的外框置中 (不是平均:180° 的弧平均會偏一邊)
        P = plan_for(T)
        if not inside(P):
            sys.exit("十字放不進紙面可畫範圍 (筆尖離法蘭軸太遠?);可減少 --angles 的範圍或 --margin")
    print(f"護貝紙校正: {os.path.basename(str(cal.get('source_run')))},接觸高度 z {z_touch0:.2f}")
    print(f"筆尖初值 p_xy ({p_guess[0]:+.1f}, {p_guess[1]:+.1f}) mm ({'之前存的' if prev else '預設'}),筆長 {args.pen_len:g} (尺量)")
    print(f"圓心 TCP ({T[0]:.1f}, {T[1]:.1f}),角度 {args.angles},轉角度時筆尖離紙 {args.hop:g} mm")
    view = before.copy()
    cv2.polylines(view, [np.int32(pf.paper_to_pix([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))], True, (0, 200, 0), 1)
    for a, q in zip(args.angles, P):
        u = pf.paper_to_pix([q])[0]
        cv2.drawMarker(view, tuple(int(v) for v in u), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(view, f"{a:+.0f}", (int(u[0]) + 7, int(u[1]) - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
        print(f"  {a:+5.0f}°: 預測十字在紙面 ({q[0]:.0f}, {q[1]:.0f}) mm")
    cv2.imencode(".png", view)[1].tofile(os.path.join(HERE, "pen_spin_plan.png"))
    plan = {"A": A.tolist(), "t": t.tolist(), "ori0": ori0, "pen_len": args.pen_len, "p_guess": p_guess.tolist(),
            "center_tcp": T.tolist(), "angles": args.angles, "layout": os.path.basename(layout), "points": [],
            "pen_paper_run": cal.get("source_run")}
    if not args.go:
        with RunLog("pen_spin", label=args.label or "dryrun", params=vars(args)) as log:
            log.add_input(layout)
            log.save_snapshot("home_before", snap_b, cam_info)
            log.save_image("plan.jpg", view)
            log.save_json("plan", plan)
            log.finish("dry-run")
            print("紀錄:", log.path)
        print("\n(dry-run) 沒有移動手臂。預覽 pen_spin_plan.png;加 --go 執行 (紙上不要放工件)")
        c.close()
        return

    with RunLog("pen_spin", label=args.label, params=dict(vars(args), z_safe=z_safe, z_floor=z_floor)) as log:
        log.add_input(layout)
        log.event("tcp", pose=tcp, flag=flag)
        log.save_snapshot("home_before", snap_b, cam_info)
        arm = Arm(c, log, ori0, args.speed)
        points, z_touch = plan["points"], None

        def save_plan():
            log.save_json("plan", dict(plan, z_touch=z_touch))

        cur = {"deg": 0.0}                            # 目前法蘭相對 home 轉了幾度 (回 home 前要一步步轉回 0)

        def turn_to(deg, z):
            """在 (x, y, z) 一步步轉到 deg,每步 <= TURN_STEP,不讓控制器自己選方向。"""
            for a in turn_steps(cur["deg"], deg):
                arm.move(x, y, z, ori=spun(ori0, a))
                cur["deg"] = a
            arm.ori = spun(ori0, deg)

        def unwind():
            """回 home 前:先抬到安全高度,再一步步轉回 0°。"""
            arm.lift_to(z_safe)
            if abs(cur["deg"]) > 1e-6:
                now = request.Get_TCP_Pose(c)
                zz = now[2] if now is not None else z_safe
                turn_to(0.0, zz)
            arm.ori = list(ori0)

        def dot(k, ori):
            """在角度 k 的姿態畫十字,記下實際 TCP (含角度)。"""
            arm.ori = list(ori)
            small_cross(arm, x, y, z_touch, args.stroke)
            now = request.Get_TCP_Pose(c) or [x, y, z_touch + 2.0] + list(ori)
            points.append({"index": k, "deg": float(args.angles[k]), "T": [x, y, z_touch] + [float(v) for v in now[3:]],
                           "cmd_ori": list(ori)})
            log.event("dot", index=k, deg=args.angles[k], tcp=now)

        print("\n[Ctrl+C = 停止並回 home] [移動中 空白/Esc/p = 停止並選單]")
        try:
            x, y = map(float, T)
            if args.unplug:
                ask("\n「之前」照片已拍好。請拔掉相機線 (建議拔相機那一端,線收好、不要垂在手臂旁邊被捲到),好了按 Enter ")
            ask("\n確認紙上沒有工件、手放急停旁後按 Enter:移到圓心上方安全高度 ")
            arm.move(x, y, z_safe, mov=send.MovP)
            if not args.pen_loaded:
                arm.grip(close=False)
                ask("把白板筆放進夾爪 (筆尖朝下),扶好後按 Enter ")
                for s in (3, 2, 1):
                    print(f"  {s} ... 手離開夾爪")
                    time.sleep(1)
                arm.grip(close=True)
            arm.move(x, y, max(z_touch0 + 5.0, z_floor + 5.0))
            print("\n=== 0°:人工下降,筆尖剛好畫得出來時按 c (盡量不要 x/y 微調;微調也沒關係,會記實際位置) ===")
            x, y, z_touch = probe_with_nudge(arm, x, y, max(z_touch0 + 5.0, z_floor + 5.0), 0.5, z_floor, z_safe)
            arm.move(x, y, z_touch + 2.0)
            dot(0, oris[0])
            k = 1
            while k < len(oris):
                try:
                    arm.move(x, y, z_touch + args.hop, ori=spun(ori0, cur["deg"]))
                    print(f"  轉到 {args.angles[k]:+.0f}° (筆尖離紙 {args.hop:g} mm)")
                    turn_to(args.angles[k], z_touch + args.hop)
                    arm.move(x, y, z_touch + 2.0, ori=oris[k])
                    dot(k, oris[k])
                    arm.move(x, y, z_touch + args.hop, ori=oris[k])
                except (Paused, KeyboardInterrupt) as e:
                    if isinstance(e, KeyboardInterrupt) or str(e) == "ctrl_c":
                        if isinstance(e, KeyboardInterrupt):
                            arm.stop_and_check("ctrl_c")
                        raise Quit("Ctrl+C")
                    ch = point_menu(arm)
                    if ch == "r":
                        continue
                    if ch == "s":
                        k += 1
                        continue
                    if ch == "q":
                        raise Quit("使用者結束")
                    break
                k += 1
            unwind()
            arm.move(*home[:3], mov=send.MovP, ori=home[3:])
        except (Quit, Paused, KeyboardInterrupt) + MOVE_ERRORS as e:
            print("\n結束:", e, "-> 垂直抬起回 home")
            try:
                unwind()
                arm.move(*home[:3], mov=send.MovP, ori=home[3:])
                if points and grab_after(required=False) is not None:
                    log.save_snapshot("home_after", LAST_GRAB["snap"], LAST_GRAB["info"])
                    print("已拍下目前的十字,可用 python pen_spin_calib.py --analyze", log.path)
            except (Paused, KeyboardInterrupt) + MOVE_ERRORS:
                print("已停止,手臂停在目前位置 (之後用 python go_home.py)")
            save_plan()
            log.finish("aborted", {"reason": str(e), "points_done": len(points)})
            c.close()
            return

        save_plan()
        time.sleep(1.0)
        try:
            after = grab_after()
        except KeyboardInterrupt:
            log.finish("aborted", {"reason": "插回相機線時 Ctrl+C", "points_done": len(points)})
            print("\n手臂已在 home,十字都畫好了,只是還沒拍照。相機線插好後執行:\n"
                  f"  python pen_spin_calib.py --analyze {log.path}")
            c.close()
            return
        log.save_snapshot("home_after", LAST_GRAB["snap"], LAST_GRAB["info"])
        res = analyze(before, after, layout, A, t, R0, args.pen_len, p_guess, points)
        log.save_json("spin_result", res)
        log.save_image("spin_overlay.jpg", overlay(after, res))
        print("\n" + summarize(res, prev))
        if res.get("ok") and res["rms_mm"] < SAVE_RESID_MM:
            print("已存筆尖側向位置:", os.path.relpath(store(res, args.pen_len, os.path.basename(log.path)), HERE))
            print("罐頭底面傾斜描繪會直接用這個值 (筆長要填同樣的", args.pen_len, ")")
            log.finish("ok", {k: res[k] for k in ("p_xy", "radius_mm", "rms_mm", "loo_max_mm", "n_points")})
        else:
            why = res.get("reason") or f"殘差 {res['rms_mm']:.2f} mm 太大 (> {SAVE_RESID_MM})"
            print("沒有存檔:", why, ";看 spin_overlay.jpg,可用 --analyze 重新分析")
            log.finish("ok", {"analysis": "not_saved", "reason": why})
        print("紀錄:", log.path)
    c.close()


if __name__ == "__main__":
    main()

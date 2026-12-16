# -*- coding: utf-8 -*-
"""
沿圓形工件頂面外圈描繪 (工件 C:鮪魚罐頭頂面的捲邊)。筆垂直、不傾斜。

流程 (--go)
  0. home 拍照 -> 找物體 -> 粗估圓
  1. 快速掃描 (--views,預設 1):相機在罐頭正上方 380 mm 拍深度 (朝下、不傾斜)
  2. 頂部點的外緣做圓擬合 -> 圓心、外緣半徑;捲邊高度 = 外緣往內 1~6 mm 的高度 90 百分位 x 深度增益
     描繪半徑 = 外緣半徑 - --inset (預設 2.5 mm,讓筆落在捲邊上)
  3. 移到起點上方安全高度 -> 降到「估計捲邊高度 + approach」-> 人工每步 0.5 mm 往下,筆尖剛好碰到按 c
  4. 沿圓周每 --step-mm 一點 MovL (圓是曲線,台達 GO 一次只能一個目標,所以是多段直線;--step-mm 4 時弦高 < 0.1 mm)
  5. 抬起 -> 回正上方拍照 -> 量筆跡離規劃圓的徑向偏差 / 涵蓋率 (data/circle_check.json、images/circle_check.jpg) -> 回 home

傾斜描繪 (--tilt-deg 5~20,或 --target bottom = 底面外圍,預設 15 度):
  - 只需要護貝紙筆尖校正:筆尖 3D 位置由這次的 home 照片 + 分身的手眼自動推出 (pen_tip_twin.estimate),不做傾斜碰點。
  - 開始前用分身檢查整套動作和「每一點中止時怎麼回 home」(tilt_plan / twin_check),沒過就不動。
  - 換姿態一律繞筆尖轉 (筆尖留在工件上方原處);先空走一圈,再按 Enter 下降,人工確認接觸 (c) 才畫。
  - 底面外圍畫在紙上;離罐壁多遠由工具外形自動算 (15 度約 11 mm,受筆身粗細限制,貼不到牆角)。

連續運動 (--smooth):控制器 RL MovL + PASS,見 smooth_motion.py。控制器沒設定好時自動改用逐點。

  python circle_trace.py                 # dry-run:只用 home 一張找圓、出計畫圖 (circle_trace_plan.png),不動手臂
  python circle_trace.py --go            # 執行
按鍵:Ctrl+C = 停止 -> 抬起回 home;移動中 空白/Esc/p = 選單 (r 繼續 / q 結束)
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

import circle_rim
import pen_offset
import ridge_check
import scan3d
from ridge_trace import height_gain, quick_targets
from run_log import RunLog, CalibrationStore

HERE = os.path.dirname(os.path.abspath(__file__))


def draw_plan(color, pose, K, rim, path, r_draw):
    img = color.copy()
    for rad, col in ((rim["r_outer"], (0, 255, 0)), (r_draw, (255, 0, 255))):
        P = circle_rim.circle_path(rim["center"], rad, path[0][2], 2.0, overlap_deg=0)
        cv2.polylines(img, [np.int32(ridge_check.project(pose, K, P))], True, col, 1)
    s0 = ridge_check.project(pose, K, path[:1])[0]
    cv2.circle(img, tuple(int(v) for v in s0), 8, (0, 255, 0), 2)
    cv2.putText(img, "start", (int(s0[0]) + 10, int(s0[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img


PRIOR_INK_MAX = 1500       # 描繪前走廊內已有的紅色像素超過這個 -> 筆跡分析不可靠 (12-16:乾淨紙 ~500、畫過一圈 ~3300)


def analyze_circle(before, after, layout, K, center, r, h, corridor=8.0, bin_deg=5.0, r_min=None, arc=None):
    """筆跡離規劃圓的徑向偏差 (正 = 往外)。回傳 (dict, overlay)。
    r_min:走廊內緣最小半徑 (罐壁;更內側在罐頭底下,看不到)。arc=(方位角, 半寬) 度:只用這段 (四周檢查照片看得到的那側)。"""
    # before=None:單獨檢查 (沒有描繪前的照片) -> 直接用紅色程度,不做前後相減
    pa = scan3d.tag_pose(after, layout, K)
    pb = pa if before is None else scan3d.tag_pose(before, layout, K)
    if pb is None or pa is None:
        return {"ok": False, "reason": "前或後的照片看不到校正紙 tag"}, after.copy()

    def ring(pose, rr):
        return ridge_check.project(pose, K, circle_rim.circle_path(center, rr, h, 2.0, overlap_deg=0))

    mask = np.zeros(after.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.int32(ring(pa, r + corridor))], 1)
    cv2.fillPoly(mask, [np.int32(ring(pa, max(1.0, r - corridor, r_min or 0.0)))], 0)
    if before is None:
        bw = np.full_like(after, 255)
        d_red = ridge_check.redness(after)
        d_dark = np.zeros(after.shape[:2], np.float32)
    else:
        src = np.vstack([ring(pb, r + corridor + 8)[::6], ring(pb, max(1.0, r - corridor - 8))[::6]])
        dst = np.vstack([ring(pa, r + corridor + 8)[::6], ring(pa, max(1.0, r - corridor - 8))[::6]])
        Hm, _ = cv2.findHomography(np.float32(src), np.float32(dst))
        bw = cv2.warpPerspective(before, Hm, (after.shape[1], after.shape[0]))
        d_red = ridge_check.redness(after) - ridge_check.redness(bw)
        d_dark = cv2.cvtColor(bw, cv2.COLOR_BGR2GRAY).astype(np.float32) - cv2.cvtColor(after, cv2.COLOR_BGR2GRAY).astype(np.float32)
    inm = mask > 0
    # 12-16:第 2 次畫在同一張紙上,「之前」照片裡走廊內已經有第 1 次的紅線 -> 新線壓在舊線上的地方前後沒變化,
    # 被當成沒畫到 (涵蓋 99% 量成 74%、回授也記錯)。先數「之前」就有的紅色筆跡,太多就標記,回授不記錄。
    prior = 0 if before is None else int(((ridge_check.redness(bw) > 40.0) & inm).sum())

    def thr(x, floor):
        v_ = x[inm]
        med = float(np.median(v_))
        return max(floor, med + 6.0 * 1.4826 * float(np.median(np.abs(v_ - med))))
    t_red, t_dark = thr(d_red, 8.0), thr(d_dark, 12.0)
    if before is None:
        # 單獨檢查:不是前後相減,走廊裡筆跡佔很大比例 -> 中位數 / MAD 被筆跡拉高 (12-16 門檻 47,漏掉一半)。
        # 背景用走廊的 25 百分位 (紙),筆跡實測紅色 35~60、紙 -6~10
        t_red = max(15.0, float(np.percentile(d_red[inm], 25)) + 15.0)
    ink = ((d_red > t_red) | ((d_dark > t_dark) & (d_red > 0.5 * t_red))) & inm
    ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    v, u = np.nonzero(ink)
    res = {"ok": False, "ink_pixels": int(len(v)), "r_plan_mm": r, "corridor_mm": corridor, "thr_red": t_red,
           "prior_ink_pixels": prior}
    view = after.copy()
    cv2.polylines(view, [np.int32(ring(pa, r))], True, (255, 0, 255), 1)
    if len(v) < 30:
        res["reason"] = "走廊內幾乎沒有新筆跡"
        return res, view
    xy = ridge_check.backproject_to_height(pa, K, np.c_[u, v].astype(float), h)
    rel = xy - np.asarray(center)
    ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
    dr = np.hypot(rel[:, 0], rel[:, 1]) - r
    if arc is not None:
        keep = np.abs((ang - arc[0] + 180.0) % 360.0 - 180.0) <= arc[1]
        xy, ang, dr, u, v = xy[keep], ang[keep], dr[keep], u[keep], v[keep]
        ink = np.zeros_like(ink)
        ink[v, u] = True
    rows = []
    for a0 in np.arange(-180, 180, bin_deg):
        m = (ang >= a0) & (ang < a0 + bin_deg)
        if m.sum() >= 3:
            rows.append([a0 + bin_deg / 2, float(np.median(dr[m])), int(m.sum())])
    n_bins = int(360 / bin_deg)
    res["coverage"] = len(rows) / n_bins
    if len(rows) < 3:
        res["reason"] = "筆跡太少"
        return res, view
    R_ = np.array(rows)
    dev = R_[:, 1]
    # 筆跡圓 (中位數點) 擬合:看是圓心偏還是半徑偏
    pts = np.c_[center[0] + (r + dev) * np.cos(np.radians(R_[:, 0])), center[1] + (r + dev) * np.sin(np.radians(R_[:, 0]))]
    cx, cy, rr = circle_rim.fit_circle(pts) if len(pts) >= 5 else (np.nan, np.nan, np.nan)
    res.update(ok=True, mean_abs_dev_mm=float(np.mean(np.abs(dev))), p90_abs_dev_mm=float(np.percentile(np.abs(dev), 90)),
               max_abs_dev_mm=float(np.max(np.abs(dev))), radial_bias_mm=float(np.mean(dev)),
               ink_circle={"center_shift_mm": [float(cx - center[0]), float(cy - center[1])], "r_mm": float(rr)},
               profile=[[round(a, 1), round(d, 2), n] for a, d, n in rows])
    view[ink] = (0, 255, 0)
    for q in ridge_check.project(pa, K, np.c_[pts, np.full(len(pts), h)]):
        cv2.circle(view, tuple(np.int32(q)), 2, (0, 230, 255), -1)
    return res, view


CHECK_RADIUS = 60.0     # 四周檢查照片:相机中心離圓心 mm (朝正下方;算過 60 mm 時離罐壁 3.5 mm 的線,每張看得到 ±77°)
CHECK_HALF = 50.0       # 每張只用朝向相機那側 ±50° (4 張 = 整圈,相鄰重疊 10°)


def merge_checks(parts, center, r, bin_deg=5.0):
    """四周檢查照片各自分析 (只用自己那側) -> 合併成一整圈。每個角度用方位最接近的那張。"""
    best = {}
    for res, az in parts:
        if not res.get("ok"):
            continue
        for a, d, n in res["profile"]:
            a = (a + 180.0) % 360.0 - 180.0
            k = round(a, 1)
            dist = abs((a - az + 180.0) % 360.0 - 180.0)
            if k not in best or dist < best[k][0]:
                best[k] = (dist, d, n)
    rows = sorted([a, d, n] for a, (_, d, n) in best.items())
    out = {"ok": False, "r_plan_mm": r, "views": [{"az": az, "ok": bool(res.get("ok")), "coverage": res.get("coverage"),
                                                   "thr_red": res.get("thr_red"), "reason": res.get("reason")} for res, az in parts],
           "prior_ink_pixels": int(sum(res.get("prior_ink_pixels") or 0 for res, _ in parts)),
           "ink_pixels": int(sum(res.get("ink_pixels") or 0 for res, _ in parts))}
    out["coverage"] = min(1.0, len(rows) / int(360 / bin_deg))
    if len(rows) < 5:
        out["reason"] = "四周檢查照片筆跡太少"
        return out
    R_ = np.array(rows, float)
    dev = R_[:, 1]
    pts = np.c_[center[0] + (r + dev) * np.cos(np.radians(R_[:, 0])), center[1] + (r + dev) * np.sin(np.radians(R_[:, 0]))]
    cx, cy, rr = circle_rim.fit_circle(pts)
    out.update(ok=True, mean_abs_dev_mm=float(np.mean(np.abs(dev))), p90_abs_dev_mm=float(np.percentile(np.abs(dev), 90)),
               max_abs_dev_mm=float(np.max(np.abs(dev))), radial_bias_mm=float(np.mean(dev)),
               ink_circle={"center_shift_mm": [float(cx - center[0]), float(cy - center[1])], "r_mm": float(rr)},
               profile=[[round(a, 1), round(d, 2), int(n)] for a, d, n in rows])
    return out


def summarize_check(r):
    if not r.get("ok"):
        return f"筆跡分析:無法量測 ({r.get('reason', '?')})"
    ic = r["ink_circle"]
    return (f"筆跡分析:離規劃圓 平均 {r['mean_abs_dev_mm']:.2f} mm、90% 在 {r['p90_abs_dev_mm']:.2f} mm 內、最大 {r['max_abs_dev_mm']:.2f} mm;"
            f"徑向整體 {r['radial_bias_mm']:+.2f} mm (正 = 偏外);筆跡圓心偏 ({ic['center_shift_mm'][0]:+.2f}, {ic['center_shift_mm'][1]:+.2f}) mm;"
            f"涵蓋 {r['coverage'] * 100:.0f}%")


RIM_CONTACT = "rim_contact"     # 12-09:真的畫得出來 (涵蓋 >= 80%) 的接觸高度


def learned_rim_height(h_depth, tol=3.0, n_last=5):
    """最新筆尖校正之後、畫得出來的捲邊接觸高度 (相對紙面接觸 z)。
    12-09 實測:紙面 (千分表) 整張高低差 0.24 mm,但深度估的捲邊高度換位置會差 1.1 mm (紙右邊估 45.65,
    其他位置 44.4~44.6),按估計高度 c 時筆離捲邊 1 mm -> 整圈沒墨水。同一個罐頭的接觸高度很穩,所以優先用它。
    只用和這次深度估計差 tol mm 以內的紀錄 (換了不同高度的罐頭就不用)。回傳 (高度, 筆數) 或 (None, 0)。"""
    hs = [float(d["h_contact_mm"]) for d in pen_offset._iter_records(RIM_CONTACT)
          if abs(float(d.get("h_contact_mm", 1e9)) - h_depth) < tol][:n_last]
    return (float(np.median(hs)), len(hs)) if hs else (None, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--views", type=int, choices=[1, 3, 5], default=1, help="快速掃描幾個正上方視角")
    ap.add_argument("--cam-h", type=float, default=380.0)
    ap.add_argument("--radius", type=float, default=60.0, help="快速掃描:周圍視角離圓心 mm")
    ap.add_argument("--inset", type=float, default=2.5, help="描繪半徑 = 外緣半徑 - inset (mm)")
    ap.add_argument("--clearance", type=float, default=30.0)
    ap.add_argument("--approach", type=float, default=5.0)
    ap.add_argument("--height-gain", type=float, default=None)
    ap.add_argument("--press", type=float, default=0.0)
    ap.add_argument("--step-mm", type=float, default=8.0,
                    help="圓周上每幾 mm 一點 (8 mm 在半徑 37 mm 時弦高 0.2 mm;每段手臂要約 2 秒加減速,段數越少越快)")
    ap.add_argument("--no-color", action="store_true", help="不用彩色邊緣修正圓心 (只用深度)")
    ap.add_argument("--no-rim-history", action="store_true", help="捲邊高度只用深度估計 (不用之前畫得出來的接觸高度)")
    ap.add_argument("--no-pen-offset", action="store_true", help="不套用筆跡回饋學到的筆尖偏移")
    ap.add_argument("--target", choices=["rim", "bottom"], default="rim", help="rim = 頂面捲邊;bottom = 底面外圍 (紙上)")
    ap.add_argument("--tilt-deg", type=float, default=None,
                    help="筆往圓心外傾斜幾度 (5~20);0 = 垂直。預設:rim 0、bottom 15")
    ap.add_argument("--bottom-offset", type=float, default=None,
                    help="底面模式:筆尖中心離罐壁 mm (不能比分身算的最小值小;預設 = 最小值)")
    ap.add_argument("--pen-len", type=float, default=None,
                    help="尺量筆長:法蘭面到筆尖 mm (筆垂直時)。傾斜描繪一定要給:11-25 實機分身推算短了約 40 mm,筆跡往內偏 11 mm")
    ap.add_argument("--touch-points", type=int, default=None,
                    help="傾斜時沿圓人工碰幾個點 (擬合高度 z0 + a cos + b sin,補筆尖側向誤差造成的一邊高一邊低);"
                         "預設 bottom 4、其他 1")
    ap.add_argument("--pen-near-wall", action="store_true",
                    help="底面:筆 (筆尖、錐面、筆桿) 不做離罐壁檢查,用 --bottom-offset 指定的距離畫 (夾爪、相機照樣檢查;"
                         "最少 = 筆尖半徑 + 形狀回授)。一定會先空走一圈")
    ap.add_argument("--check-views", type=int, choices=[0, 4], default=None,
                    help="描繪前後在罐頭四周 (相機朝下、離圓心 60 mm) 各拍 4 張檢查筆跡。離罐壁很近時罐頭頂蓋會擋住正上方的相機。"
                         "預設:--pen-near-wall 時 4,其他 0")
    ap.add_argument("--overlap-deg", type=float, default=None,
                    help="圓頭尾重疊幾度 (預設:頂面 8、底面 0)。12-16 底面重疊 10° 那段畫兩次,入刀 / 退刀處看起來有兩條線")
    ap.add_argument("--skip-air", action="store_true",
                    help="傾斜時不空走一圈:傾斜好之後直接下降找接觸 (碰撞仍由分身檢查;罐頭位置、TCP 確認過再用)")
    ap.add_argument("--air-lift", type=float, default=None,
                    help="空走一圈時筆尖比描繪高幾 mm (預設 20)。拿掉罐頭、設 3 可以看筆尖和紙的距離是否整圈一樣")
    ap.add_argument("--smooth", action="store_true", help="連續運動 (控制器要先裝 loader,見 smooth_motion.py)")
    ap.add_argument("--smooth-speed", type=float, default=5.0,
                    help="連續運動的速度 %% (RL 的 SPD)。還沒和逐點的速度 %% 對照過,先用低速 (預設 5)")
    ap.add_argument("--tilt-in", action="store_true", help="改成往圓心內傾斜 (筆身往內倒)")
    ap.add_argument("--start-deg", type=float, default=None, help="起點角度 (紙面座標;預設 = 離 home 最近的方向)")
    ap.add_argument("--cw", action="store_true", help="順時針 (預設逆時針)")
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--n-depth", type=int, default=10)
    ap.add_argument("--layout", default=scan3d.LAYOUT)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    args.min_range, args.max_travel, args.n_ring = 230.0, 150.0, 0
    if not 0.0 <= args.inset <= 8.0:
        sys.exit("--inset 需在 0~8 mm")

    if args.tilt_deg is None:
        args.tilt_deg = 15.0 if args.target == "bottom" else 0.0
    if not np.isfinite(args.tilt_deg) or args.tilt_deg < 0:
        ap.error("傾角必須是有限的非負數")
    if args.target == "bottom" and args.tilt_deg == 0:
        ap.error("底面外圍一定要傾斜 (垂直時夾爪和筆身的檢查不在這個流程裡)")
    if not np.isfinite(args.approach) or args.approach < 0:
        ap.error("接近高度必須是有限的非負數")
    if args.tilt_deg > 0 and not args.pen_len:
        ap.error("傾斜描繪要先用尺量筆長 (法蘭面到筆尖,筆垂直),填 --pen-len / 網頁進階設定「尺量筆長」。\n"
                 "11-25 實機:分身推算的筆長短了約 40 mm,筆尖整圈往罐頭內偏 11 mm、差點壓壞筆")
    if args.air_lift is not None and not 2.0 <= args.air_lift <= 60.0:
        ap.error("--air-lift 需在 2~60 mm")
    if args.tilt_deg > 0:
        args.speed = min(args.speed, 8)                 # 傾斜還沒上機驗證:限速
    import smooth_motion
    import tilt_plan
    import pen_tip_twin
    from pymodbus.client import ModbusTcpClient
    import warp_pick as wp
    from drv_modbus import send, request
    from pen_calibrate import refresh
    from rs_capture import RSCamera
    from pen_calibrate import Arm, MOVE_ERRORS, Paused, ask
    from pen_quick_calib import Quit, probe_with_nudge

    with open(args.layout, encoding="utf-8") as f:
        layout = json.load(f)
    W, H = layout["paper_mm"]
    try:
        cal = CalibrationStore().load_latest("pen_paper")
    except FileNotFoundError:
        sys.exit("還沒有筆尖校正 (calibrations/pen_paper)")
    A, tcal, z_touch = np.array(cal["data"]["A"]), np.array(cal["data"]["t"]), cal["data"].get("z_touch")
    calib = wp.load_calibration()
    home = calib["home"]
    c = ModbusTcpClient(host=wp.ROBOT_IP, port=502, timeout=3)
    if not c.connect():
        sys.exit("連線手臂失敗")
    tcp = request.Get_TCP_Pose(c)
    ok, dpos, dang = wp.check_home(calib, tcp)
    flag = request.Get_Pose_Flag(c)
    print(f"TCP 與 home 差: 位置 {dpos:.1f} mm, 角度 {dang:.1f} 度;旗標 {flag}")
    if not ok:
        sys.exit("手臂不在 home (先回 home)")
    if flag != 1:
        sys.exit("旗標不是 1,請先在教導器清除警報")

    cam = RSCamera()
    info = cam.info()
    K = scan3d.K_of(info["color_intrinsics"])
    snap, mm = scan3d.capture(cam, info, args.n_depth)
    hp = scan3d.tag_pose(snap["color"], layout, K)
    if hp is None or hp["n_tags"] < 4:
        cam.close()
        sys.exit("home 要看到校正紙 4 個 tag")
    home_view = {"name": "home", "color": snap["color"], "mm": mm, "K": K, "pose": hp, "pose_source": "tags"}
    xy0, h0, _, _, obj = scan3d.process_views([home_view], layout)
    rim0 = circle_rim.extract_rim(xy0, h0) if obj is not None else None
    if rim0 is None:
        cam.close()
        sys.exit("home 照片找不到圓形物體的頂面")
    print(f"[home 一張] 圓心 ({rim0['center'][0]:.1f}, {rim0['center'][1]:.1f})、外緣半徑 {rim0['r_outer']:.1f} mm、"
          f"捲邊高 {rim0['h_rim_mm']:.1f} mm (未修正)")

    with RunLog("circle_trace", label=args.label or ("" if args.go else "dryrun"), params=vars(args)) as log:
        log.add_input(args.layout)
        log.add_input(os.path.join(HERE, "calibrations", "pen_paper", "latest.json"), as_name="pen_paper.json")
        log.event("tcp", pose=tcp, flag=flag)
        log.save_snapshot("home", snap, info)
        log.save_json("rim_home", rim0)
        obj_plan = dict(obj, h_max=max(obj["h_max"], rim0["h_max_mm"]) * 1.15 + 5.0)
        arm = Arm(c, log, home[3:], args.speed)
        views_done = [home_view]
        rim, src, pose_src, img_src = rim0, "home", hp, snap["color"]
        status, res = "failed", {}
        tp, sm, stuck = None, None, False
        tilted = args.tilt_deg > 0
        pending_contact, h_depth_est = None, None
        tip = None

        def fb_condition():
            """回授紀錄的種類與條件。垂直 (頂面):circle;傾斜 (底面):circle_bottom,傾角、筆長、筆尖側向位置都要一樣。"""
            if not tilted:
                return "circle", {"target": args.target}
            p_ = np.asarray(tip["p"], float)
            return "circle_bottom", {"target": args.target, "tilt_deg": float(args.tilt_deg), "pen_len": round(float(p_[2]), 1),
                                     "tip_xy": f"{p_[0]:.1f},{p_[1]:.1f}"}
        try:
            if tilted:
                # 動之前先用 home 一張的結果完整檢查一次,不通過就連掃描都不做
                import twin_check
                twin = twin_check.Twin()
                tip = pen_tip_twin.estimate(hp, tcp, cal["data"], twin.model["hand_eyes"], args.pen_len)
                print(f"  筆尖 (分身推算) {np.round(tip['p'], 1).tolist()} mm,筆長來源 {tip['z_source']} ±{tip['z_unc']:.1f}")
                # 之前沿圓碰 4 點反推過的筆尖側向位置 (換筆 / 重新夾筆後要重做:--touch-points 4,網頁勾「重新校正筆尖」)
                if args.touch_points is None:
                    try:
                        st_ = CalibrationStore().load_latest("pen_tip_tilt")
                        if abs(float(st_["data"]["pen_len"]) - float(tip["p"][2])) <= 1.0:
                            tip = dict(tip, p=np.r_[st_["data"]["p_xy"], tip["p"][2]], xy_source=st_.get("source_run"))
                            if st_["data"].get("method") == "pivot_pin":
                                # 12-16:筆長也是 TCP 量的 (留一法變動 < 0.5 mm),不是尺量 ±2 -> 淨空餘裕跟著縮小
                                tip = dict(tip, z_unc=0.5, z_source="筆尖 TCP 校正")
                                print("  筆長用筆尖 TCP 校正的值,不確定度 ±0.5 mm")
                            how = {"spin": "法蘭旋轉畫點量的", "dial": "千分表傾斜量的", "dial+ink": "千分表 + 筆跡修正的", "pivot_pin": "筆尖 TCP 校正 (碰尖點) 量的"}.get(st_["data"].get("method"), "之前 4 點反推的")
                            print(f"  筆尖側向位置用{how} {np.round(st_['data']['p_xy'], 1).tolist()} mm "
                                  f"({os.path.basename(str(st_.get('source_run')))});這次只碰起點一點")
                        else:
                            print(f"  之前反推筆尖時的筆長 {st_['data']['pen_len']} 和這次 {tip['p'][2]:g} 不同,不用,改碰 4 點")
                    except FileNotFoundError:
                        pass
            if args.smooth and args.go:
                sm = smooth_motion.Smooth(c, log)
                try:
                    ask("連續運動自我測試 (不動手臂):會啟動控制器 RL 900,之後描繪會覆蓋點位表 501 起的暫存點。按 Enter ")
                    refresh(c)
                    sm.preflight()
                    print("  連續運動可以用")
                except smooth_motion.SmoothUnavailable as e:
                    print("  連續運動不能用,改成逐點描繪:", e)
                    sm = None
            if args.go:
                obj_c = dict(obj_plan, center=rim0["center"])
                targets = quick_targets(obj_c, [1.0, 0.0], args.views, args.radius)
                views, pinfo = scan3d.plan_views(obj_plan, hp, tcp, A, tcal, z_touch, args, (W, H), targets=targets)
                print(f"\n快速掃描 {len(views)} 點:相機離紙 {pinfo['cam_h_scan']:.0f} mm,筆尖比物體高 "
                      f"{pinfo['pen_clearance_over_object']:.0f} mm,全部朝正下方 (不傾斜)")
                ask("確認筆已夾好、手放急停旁後按 Enter 開始快速掃描 ")
                for v in views:
                    arm.move(*v["tcp"], ori=home[3:])
                    s_, mmv = scan3d.capture(cam, info, args.n_depth)
                    tcp_now = request.Get_TCP_Pose(c) or (list(v["tcp"]) + list(home[3:]))   # 讀不到 = 用剛到位的指令位置
                    d_tcp = np.array(tcp_now[:3]) - np.array(tcp[:3])
                    dpen = np.linalg.solve(A, d_tcp[:2])
                    pred_C = hp["C"] + np.array([dpen[0], dpen[1], -d_tcp[2]])
                    pose, psrc, _, _ = scan3d.choose_pose(s_["color"], layout, K, scan3d.pose_from_center(hp["R"], pred_C))
                    log.save_snapshot(v["name"], s_, info)
                    views_done.append({"name": v["name"], "color": s_["color"], "mm": mmv, "K": K, "pose": pose,
                                       "pose_source": psrc, "pred_C": pred_C, "tcp": tcp_now})
                    print(f"  {v['name']} 拍好 ({'tag' if psrc == 'tags' else '手臂推算'})")
                scan3d.fix_arm_poses(views_done, log)
                xy, h, rgb, rows, _ = scan3d.process_views(views_done, layout, obj, log=log)
                rr = circle_rim.extract_rim(xy, h) if xy is not None else None
                if rr is not None:
                    rim, src = rr, f"quick{len(views_done) - 1}"
                    cv_ = next(v for v in views_done if v["name"] == "c")
                    pose_src, img_src = cv_["pose"], cv_["color"]
            cam_h_src = float(-pose_src["C"][2])
            gain, gain_src = height_gain(cam_h_src, args.height_gain)
            h_draw = rim["h_rim_mm"] * gain
            h_depth_est = h_draw
            if args.target == "rim" and not args.no_rim_history:
                h_hist, n_hist = learned_rim_height(h_depth_est)
                if h_hist is not None:
                    h_draw = h_hist
                    print(f"  捲邊高度用之前 {n_hist} 次畫得出來的接觸高度 {h_hist:.2f} mm (深度估 {h_depth_est:.2f},"
                          f"差 {h_depth_est - h_hist:+.2f} mm;紙面已確認水平)")
            # 圓心 / 半徑用彩色邊緣修正 (深度在邊緣有一側偏,11-18 罐頭圓心偏 ~2 mm 造成偏心)
            if not args.no_color:
                rcol = circle_rim.refine_with_color(img_src, pose_src, K, rim["center"], rim["r_outer"], h_draw)
                if rcol and rcol["rms_mm"] < 1.0 and rcol["kept_frac"] > 0.6 and np.hypot(*rcol["shift_mm"]) < 5.0 \
                        and abs(rcol["r_outer"] - rim["r_outer"]) < 4.0:
                    print(f"  彩色邊緣修正:圓心移 ({rcol['shift_mm'][0]:+.2f}, {rcol['shift_mm'][1]:+.2f}) mm、外緣半徑 "
                          f"{rim['r_outer']:.2f} → {rcol['r_outer']:.2f} mm (擬合殘差 {rcol['rms_mm']:.2f} mm)")
                    rim = dict(rim, center_depth=rim["center"], r_outer_depth=rim["r_outer"], center=rcol["center"],
                               r_outer=rcol["r_outer"], color_rms_mm=rcol["rms_mm"])
                else:
                    print("  彩色邊緣修正不可靠,用深度的圓", (rcol or {}).get("rms_mm"))
            r_draw = rim["r_outer"] - args.inset
            print(f"\n[{src}] 圓心 ({rim['center'][0]:.1f}, {rim['center'][1]:.1f})、外緣半徑 {rim['r_outer']:.1f} mm "
                  f"(擬合殘差 {rim['rms_mm']:.2f} mm)、描繪半徑 {r_draw:.1f} mm")
            print(f"  捲邊高度 (深度) {rim['h_rim_mm']:.2f} x {gain:.3f} = {h_depth_est:.2f} mm (增益:{gain_src});頂蓋中間 "
                  f"{(rim['h_top_mm'] or float('nan')) * gain:.1f} mm")
            # 起點:離 home 最近的方向 (手臂少繞)
            if args.start_deg is None:
                pen_home = np.linalg.solve(A, np.array(tcp[:2]) - tcal)
                d = pen_home - np.array(rim["center"])
                start_deg = float(np.degrees(np.arctan2(d[1], d[0])))
            else:
                start_deg = args.start_deg
            h_path = 0.0 if args.target == "bottom" else h_draw
            # 回授修正 (網頁開關;--no-pen-offset = 關):筆尖 XY 偏移 + 圓的半徑。
            # 傾斜 (底面) 的偏差含筆長、筆尖側向位置誤差,另外學,條件 (傾角、筆長、筆尖) 一樣才用
            fb_kind, fb_cond = fb_condition()
            if args.no_pen_offset:
                o_pen, o_note, dr_fb, dr_note = np.zeros(2), "已關閉", 0.0, "已關閉"
            else:
                o_pen, o_note, _ = pen_offset.learned(fb_kind, match=fb_cond if tilted else None)
                dr_fb, dr_note, _ = pen_offset.learned_radial(fb_kind, fb_cond)
            # 形狀 (依角度修正半徑):只用在底面 (頂面是期末展示項目,先不動)
            sh_fb, sh_note = (0.0, 0.0), "只用在底面"
            if args.target == "bottom":
                if args.no_pen_offset:
                    sh_note = "已關閉"
                else:
                    sh_fb, sh_note, _ = pen_offset.learned_shape(fb_kind, fb_cond)
            if np.any(o_pen != 0):
                print(f"  回授修正 筆尖偏移 ({o_note}):路徑移 ({-o_pen[0]:+.2f}, {-o_pen[1]:+.2f}) mm")
            if np.any(np.asarray(sh_fb) != 0):
                print(f"  回授修正 形狀 ({sh_note}):半徑依角度修正,最多 ±{np.hypot(*sh_fb):.2f} mm")
            if dr_fb != 0:
                print(f"  回授修正 半徑 ({dr_note}):描繪半徑 {dr_fb:+.2f} mm")
            elif args.no_pen_offset:
                print("  回授修正:關閉 (不用之前的筆跡修正路徑;這次的筆跡仍會記錄)")
            r_target = r_draw                                # 目標圓 (筆跡分析拿它比);描繪半徑 = 目標 + 回授修正
            if not tilted:
                r_draw = r_target + dr_fb

            overlap = args.overlap_deg if args.overlap_deg is not None else (0.0 if args.target == "bottom" else 8.0)

            def make_path(r):
                return circle_rim.circle_path(rim["center"], r, h_path, args.step_mm, start_deg, ccw=not args.cw,
                                              overlap_deg=overlap,
                                              shape=sh_fb if np.any(np.asarray(sh_fb) != 0) else None)

            offset, precheck = None, None
            if tilted:
                try:
                    tp = tilt_plan.TiltPlan(cal["data"], tcp, tip, rim["center"], rim["r_outer"],
                                            max(h_draw, obj["h_max"]) + 3.0, args.tilt_deg, twin=twin, inward=args.tilt_in)
                    if args.target == "bottom" and args.pen_near_wall:
                        tp.pen_wall_ok = True
                        # 筆尖 (半徑 nib_r) 不能進到罐壁裡。回授 (圓心、半徑、橢圓) 改的是「命令」路徑,
                        # 目的是讓筆跡落在離罐壁 offset 的圓上 -> 實際筆尖離罐壁 ≈ offset,只留回授殘差 0.5 mm
                        # 12-16:3.5 mm (筆尖半徑) 實測線中心在 4.6 mm,整圈往外 1.1 mm -> 使用者要再靠近,下限放到 2.0
                        # (比筆尖半徑小 = 命令上筆尖會壓向罐壁;罐頭可能被推動,畫完看四周檢查照片)
                        least = 2.0
                        auto_least = None
                        try:
                            tp.pen_wall_ok = False
                            auto_least = tilt_plan.bottom_offset(tp, make_path, o_pen)
                        except tilt_plan.PlanError:
                            pass
                        tp.pen_wall_ok = True
                        if not args.bottom_offset:
                            # 沒填離罐壁:從分身模型算的安全距離開始,空走後再當次往內調
                            args.bottom_offset = float(auto_least) if auto_least is not None else 9.0
                            print(f"  沒有指定離罐壁,先用分身模型的安全距離 {args.bottom_offset:g} mm;空走後可以輸入更近的距離")
                        if args.bottom_offset < least:
                            raise tilt_plan.PlanError(f"離罐壁 {args.bottom_offset:g} mm 太近,最少 {least:g} mm")
                        offset = args.bottom_offset
                        print(f"  !!! 筆靠近罐壁模式:離罐壁 {offset:g} mm (分身模型算的安全距離是 {auto_least} mm)。"
                              "筆尖、錐面、筆桿不檢查會不會碰罐頭,夾爪、相機照樣檢查。空走時看筆有沒有碰到罐頭,碰到就 Ctrl+C")
                        r_target = rim["r_outer"] + offset
                        r_draw = r_target + dr_fb        # 回授全用:筆跡 (實際筆尖) 落在 r_target
                    elif args.target == "bottom":
                        least = tilt_plan.bottom_offset(tp, make_path, o_pen)
                        if args.bottom_offset is not None and args.bottom_offset < least:
                            raise tilt_plan.PlanError(f"離罐壁 {args.bottom_offset:g} mm 太近,最少要 {least:g} mm"
                                                      "(確定筆比模型細、可以更靠近,網頁勾「底面:允許筆靠近罐壁」)")
                        offset = args.bottom_offset or least
                        r_target = rim["r_outer"] + offset
                        # 半徑回授只能往外推或往內推到「最少離罐壁」為止 (不能比分身檢查的最近距離更靠近罐壁)
                        r_draw = rim["r_outer"] + max(offset + dr_fb, least)
                        if abs((r_draw - r_target) - dr_fb) > 1e-6:
                            print(f"  半徑回授 {dr_fb:+.2f} mm 會太靠近罐壁,只用 {r_draw - r_target:+.2f} mm")
                    tp.set_path(make_path(r_draw), o_pen, args.target)
                    print("  分身執行前檢查中 (可達、關節、奇異點、碰撞、每一點的中止路徑) ...")
                    precheck = tp.verify(start=list(__import__("pen_pivot").read_pose(c)) if args.go else None,
                                         air_lift=args.air_lift)
                except tilt_plan.PlanError as e:
                    print("  分身執行前檢查:不通過 ->", e)
                    log.event("precheck", ok=False, reason=str(e))
                    raise Quit(str(e))
                print(f"  分身執行前檢查:通過 (關節最小餘裕 {precheck['margin_deg']:.1f} 度、筆尖側向誤差約 "
                      f"±{precheck['tip_err_mm']:.1f} mm" + (f"、離罐壁 {offset:g} mm" if offset else "") + ")")
                log.event("precheck", pen_tip=np.asarray(tip["p"]).tolist(), z_unc=tip["z_unc"], bottom_offset=offset,
                          **precheck)
            path3 = make_path(r_draw)
            if tilted:
                path_robot = np.array([p[:3] for p in tp.draw])
                oris = [p[3:] for p in tp.draw]
            else:
                path_robot = np.array([[*(A @ (p[:2] - o_pen) + tcal), z_touch + p[2]] for p in path3])
                oris = [list(home[3:])] * len(path_robot)
            view = draw_plan(img_src, pose_src, K, dict(rim), path3, r_draw)
            log.save_image("plan.jpg", view)
            cv2.imencode(".png", view)[1].tofile(os.path.join(HERE, "circle_trace_plan.png"))
            z_safe = min(float(home[2]), z_touch + max(h_draw, obj["h_max"]) + args.clearance + 5.0)
            plan = {"rim": rim, "rim_home": rim0, "source": src, "r_draw": r_draw, "h_draw": h_draw, "height_gain": gain,
                    "start_deg": start_deg, "path_paper_xyh": path3.tolist(), "path_robot": path_robot.tolist(),
                    "z_touch": z_touch, "z_safe": z_safe, "object_home": obj, "cam_h_mm": cam_h_src,
                    "pen_offset_applied": o_pen.tolist(), "pen_offset_note": o_note,
                    "radius_feedback_mm": r_draw - r_target, "radius_feedback_note": dr_note, "r_target": r_target,
                    "shape_feedback": list(sh_fb), "shape_feedback_note": sh_note,
                    "feedback": not args.no_pen_offset, "feedback_kind": fb_kind, "feedback_cond": fb_cond,
                    "tilt_deg": args.tilt_deg, "oris": oris, "target": args.target, "bottom_offset": offset,
                    "h_path": h_path, "precheck": precheck, "smooth": sm is not None}
            log.save_json("plan", plan)
            log.save_csv("path_robot_mm", ["x", "y", "z_est"], path_robot.tolist())
            print(f"  路徑 {len(path3)} 點 (每 {args.step_mm:g} mm,含頭尾重疊);起點 TCP ({path_robot[0][0]:.1f}, "
                  f"{path_robot[0][1]:.1f}),估計接觸 z {path_robot[0][2]:.2f};移動高度 z {z_safe:.1f}")
            if not args.go:
                status, res = "dry-run", {"r_outer": rim["r_outer"], "h_rim_mm": rim["h_rim_mm"]}
                print("\n(dry-run) 沒有移動手臂。看 circle_trace_plan.png:綠 = 外緣、洋紅 = 要畫的圓、綠圈 = 起點。確認後加 --go")
                raise StopIteration

            def follow(points, what):
                """目前在 points[0]:沿 points 走完。連續運動可用就用,否則逐點。回傳走到第幾點。"""
                k, t0 = 1, time.monotonic()
                how = "smooth" if sm else "segmented"
                while k < len(points):
                    if sm:
                        refresh(c)
                        why, n = sm.run(points[k:], min(args.smooth_speed, smooth_motion.MAX_SPEED), poll=arm._poll)
                        if why == "ctrl_c":
                            raise Paused("ctrl_c")
                        k = len(points) if why == "done" else k + n
                        if why == "done":
                            break
                    else:
                        try:
                            arm.move(*map(float, points[k][:3]), ori=list(points[k][3:]))
                            k += 1
                            continue
                        except send.CommandIgnored as e:
                            arm.stop_and_check("circle_ignored")
                            raise Quit(f"手臂沒有走到第 {k} 點 (可能碰到關節極限 / 奇異點):{e}")
                        except Paused as e:
                            if str(e) == "ctrl_c":
                                raise
                    ch = ""
                    while ch not in ("r", "q"):
                        ch = ask(f"暫停 ({what} {k - 1}/{len(points) - 1}):r = 繼續 / q = 抬起回 home > ").strip().lower()
                    if ch == "q":
                        raise Quit("使用者結束")
                sec = time.monotonic() - t0
                log.event("path_done", what=what, how=how, seconds=round(sec, 1), points=len(points) - 1)
                print(f"  {what}完成:{len(points) - 1} 段,{sec:.0f} 秒 ({'連續' if sm else '逐點'})")
                return len(points) - 1

            # ---------- 四周檢查照片 (描繪前) ----------
            n_chk = args.check_views if args.check_views is not None else (4 if args.target == "bottom" and args.pen_near_wall else 0)
            chk_views = []
            if n_chk:
                c_ref = next((v for v in views_done if v["name"] == "c"), None)
                tg = [(f"chk{k}", np.asarray(rim["center"], float) + CHECK_RADIUS * np.array([np.cos(np.radians(90.0 * k)),
                                                                                              np.sin(np.radians(90.0 * k))]))
                      for k in range(n_chk)]
                cv_list, cinfo = scan3d.plan_views(obj_plan, hp, tcp, A, tcal, z_touch, args, (W, H), targets=tg)
                for n_ in cinfo["notes"]:
                    if "周圍視角半徑" not in n_:            # 指定了 targets,這條不適用
                        print("  注意:", n_)
                ask(f"\n描繪前在罐頭四周拍 {len(cv_list)} 張檢查照片 (相機朝正下方、高度和快速掃描一樣,只平移)。按 Enter ")
                for v in cv_list:
                    try:
                        arm.move(*v["tcp"], ori=home[3:])
                    except send.CommandIgnored as e:
                        arm.stop_and_check("check_view_ignored")
                        print(f"  {v['name']} 沒有走到 ({e}),略過")
                        continue
                    s_, _ = scan3d.capture(cam, info, 3)
                    log.save_snapshot(v["name"], s_, info)
                    az = 90.0 * int(v["name"][3:])
                    chk_views.append({"name": v["name"], "tcp": v["tcp"], "az": az, "before": s_["color"]})
                    print(f"  {v['name']} 拍好 (看方位 {az:.0f}° 那側)")
                if c_ref is not None and c_ref.get("tcp"):
                    arm.move(*c_ref["tcp"][:3], ori=home[3:])
                log.event("check_views", n=len(chk_views), radius=CHECK_RADIUS)

            # ---------- 接觸 ----------
            x0, y0, zr0 = path_robot[0]
            z_floor = zr0 - (2.0 if args.target == "bottom" else 4.0)
            allow = None
            if tilted:
                above, up = tp.entry()
                lift = tilt_plan.AIR_LIFT if args.air_lift is None else args.air_lift
                air = [[p[0], p[1], p[2] + lift] + p[3:] for p in tp.draw]
                if args.skip_air:
                    ask(f"\n確認洋紅圓位置 (circle_trace_plan.png)、工件和校正紙沒動、周圍沒有其他東西,手放急停旁。\n"
                        f"按 Enter:移到起點上方、繞筆尖傾斜 {args.tilt_deg:g} 度 (這次不空走,碰撞只靠分身檢查) ")
                else:
                    ask(f"\n確認洋紅圓位置 (circle_trace_plan.png)、工件和校正紙沒動、周圍沒有其他東西,手放急停旁。\n"
                        f"按 Enter:移到起點上方、繞筆尖傾斜 {args.tilt_deg:g} 度,先在高 {lift:g} mm 處空走一圈 (不碰工件)。"
                        f"筆尖和紙的距離整圈都應該差不多是 {lift:g} mm,不是就按 Ctrl+C ")
                arm.move(*above[:3], ori=list(home[3:]))
                arm.move(*up[:3], ori=up[3:])
                arm.ori = list(up[3:])
                if args.skip_air:
                    log.event("air_walk_skipped")
                    ask("已傾斜在起點上方。按 Enter 下降找接觸 (不對就按 Ctrl+C) ")
                else:
                    near_wall = args.target == "bottom" and args.pen_near_wall
                    while True:
                        arm.move(*air[0][:3], ori=air[0][3:])
                        follow(air, "空走")
                        end_up = tp.raised(air[-1])
                        arm.move(*end_up[:3], ori=end_up[3:])
                        arm.move(*up[:3], ori=up[3:])
                        if not near_wall:
                            ask("空走時夾爪、相機、線材都沒有碰到東西,而且圓的位置正確?按 Enter 下降找接觸 (不對就按 Ctrl+C) ")
                            break
                        # 筆靠近罐壁模式:當次調整離罐壁距離 -> 重新規劃 + 分身檢查 -> 再空走一次
                        new_off = None
                        while new_off is None:
                            s_ = ask(f"空走完成 (離罐壁 {offset:g} mm)。夾爪、相機、筆身都沒有碰到罐頭?\n"
                                     f"  輸入新的離罐壁距離 (mm,最少 {least:g}) = 重新規劃、檢查後再空走一次;"
                                     f"直接 Enter = 用 {offset:g} mm 下降找接觸 > ").strip()
                            if not s_:
                                break
                            try:
                                v_ = float(s_)
                            except ValueError:
                                print("  請輸入數字 (例如 6),或直接 Enter")
                                continue
                            if v_ < least:
                                print(f"  {v_:g} mm 太近:最少 {least:g} mm (下限)")
                                continue
                            if v_ > 30:
                                print("  最多 30 mm")
                                continue
                            r_t2 = rim["r_outer"] + v_
                            r_d2 = r_t2 + dr_fb
                            tp.set_path(make_path(r_d2), o_pen, args.target)
                            try:
                                print("  重新做分身檢查 ...")
                                pc2 = tp.verify(start=list(__import__("pen_pivot").read_pose(c)), air_lift=args.air_lift)
                            except tilt_plan.PlanError as e:
                                print(f"  {v_:g} mm 不通過 ({e}),維持 {offset:g} mm")
                                tp.set_path(make_path(r_draw), o_pen, args.target)
                                continue
                            new_off = v_
                        if new_off is None:
                            break
                        log.event("offset_changed", old=offset, new=new_off)
                        print(f"  離罐壁改成 {new_off:g} mm (檢查通過,關節最小餘裕 {pc2['margin_deg']:.1f} 度),再空走一次")
                        offset, r_target, r_draw, precheck = new_off, r_t2, r_d2, pc2
                        path3 = make_path(r_draw)
                        path_robot = np.array([p[:3] for p in tp.draw])
                        oris = [p[3:] for p in tp.draw]
                        x0, y0, zr0 = path_robot[0]
                        z_floor = zr0 - 2.0
                        plan.update(r_draw=r_draw, r_target=r_target, bottom_offset=offset, precheck=precheck,
                                    path_paper_xyh=path3.tolist(), path_robot=path_robot.tolist(), oris=oris,
                                    radius_feedback_mm=r_draw - r_target)
                        log.save_json("plan", plan)
                        log.save_csv("path_robot_mm", ["x", "y", "z_est"], path_robot.tolist())
                        view = draw_plan(img_src, pose_src, K, dict(rim), path3, r_draw)
                        log.save_image("plan.jpg", view)
                        above, up = tp.entry()
                        air = [[p[0], p[1], p[2] + lift] + p[3:] for p in tp.draw]
                        arm.move(*above[:3], ori=list(home[3:]))
                        arm.move(*up[:3], ori=up[3:])
                        arm.ori = list(up[3:])
                z_hi = up[2]
                allow = lambda x, y, z: tp.allowed([x, y, z] + list(arm.ori))
            else:
                ask(f"\n確認洋紅圓在罐頭捲邊上 (circle_trace_plan.png)、手放急停旁後按 Enter:移到起點上方 z {z_safe:.1f} ")
                z_hi = max(z_safe, zr0 + args.approach + 10.0)
                arm.move(x0, y0, z_hi)
            z_start = zr0 + args.approach
            arm.move(x0, y0, z_start)
            print(f"\n=== 已在起點上方 {args.approach:g} mm (z = {z_start:.2f});每步 0.5 mm 往下 (Enter),"
                  f"筆尖剛好碰到{'紙' if args.target == 'bottom' else '捲邊'}就按 c (最低到 z {z_floor:.2f}) ===")

            def touch(x0, y0, z_start, z_floor, z_hi):
                """人工下降到剛好碰到。回傳 (x, y, z, 是否真的往下找過)。"""
                while True:
                    x, y, z_c = probe_with_nudge(arm, x0, y0, z_start, 0.5, z_floor, z_hi, allow=allow)
                    if z_c < z_start - 0.05:
                        return x, y, z_c, True
                    if ask("  還沒往下就按 c:筆可能已經壓著。確定剛好碰到?(y / Enter = 往上 3 mm 再找) ").strip().lower() == "y":
                        return x, y, z_c, False
                    z_start = z_c + 3.0
                    if z_start > z_hi:
                        raise Quit("已抬到移動高度,請檢查高度")
                    arm.move(x, y, z_start)
                    x0, y0 = x, y

            x, y, z_c, genuine = touch(x0, y0, z_start, z_floor, z_hi)
            pending_contact = None
            shift = np.array([x - path_robot[0][0], y - path_robot[0][1]])
            dz = z_c - zr0
            log.event("contact", robot_xy=[x, y], z=z_c, z_est=zr0, dz=dz, shift=shift.tolist())
            h_contact = z_c - z_touch
            print(f"  接觸 z {z_c:.2f} (估計 {zr0:.2f},差 {dz:+.2f} mm);接觸換算捲邊高 {h_contact:.2f} mm")
            if not tilted and genuine and rim["h_rim_mm"] > 5:
                g_obs = h_contact / rim["h_rim_mm"]
                if 0.9 < g_obs < 1.25:
                    # 12-09:畫完確認真的有墨水 (涵蓋 >= 80%) 才記;沒碰到也記的話,錯的高度會被當成學到的增益
                    pending_contact = {"gain": g_obs, "h_contact_mm": h_contact, "h_apex_raw_mm": rim["h_rim_mm"],
                                       "cam_h_mm": cam_h_src, "object": "circle_rim"}
            # ---------- 傾斜:沿圓多碰幾點 ----------
            # 筆尖在法蘭座標的側向位置 (手眼推的,各次差到 10 mm) 錯 1 mm,傾斜 15 度時整圈高度就差 ±0.3 mm、
            # 一圈一個起伏 (12-02 實機:先往上離開紙、再下來回到起點)。紙面不平也是一圈一個起伏。
            # 所以人工碰 N 點,擬合 dz(角度) = z0 + a cos + b sin,每點用自己的高度。
            n_touch = args.touch_points or (4 if args.target == "bottom" and not (tilted and tip.get("xy_source")) else 1)
            dz_pts = np.full(len(path_robot), dz)
            redescend, fitted = False, False
            if tilted and genuine and n_touch > 1:
                n_p = len(path_robot)
                th = np.arctan2(path3[:, 1] - rim["center"][1], path3[:, 0] - rim["center"][0])
                ks = sorted({int(round(j * (n_p - 1) / n_touch)) for j in range(1, n_touch)} - {0})

                def at(k, h):
                    return [float(path_robot[k][0] + shift[0]), float(path_robot[k][1] + shift[1]),
                            float(path_robot[k][2] + dz + h)] + list(oris[k])
                air_t = [at(k, lift) for k in range(n_p)]
                # 其他點最低可以找到「規劃高度和起點接觸高度較低者」再往下 8 / 6.5 / 5 mm (分身允許的最深的)。
                # 12-02 實機:第 20 點 (圓的另一邊) 比起點低 4 mm 以上,原本只開放到估計下 3 mm,碰不到
                for drop in (8.0, 6.5, 5.0):
                    h_lo = min(dz, 0.0) - dz - drop
                    route, prev = [at(0, 0.0), air_t[0]], 0
                    for k in ks:
                        route += air_t[prev + 1:k + 1] + [at(k, h_lo), air_t[k]]
                        prev = k
                    route += air_t[prev + 1:] + [tp.raised(air_t[-1]), up, at(0, args.approach)]
                    chk = tp.check_moves(route, tp.q_start)
                    if chk["ok"]:
                        break
                if not chk["ok"]:
                    print(f"  多點接觸的路線沒通過分身檢查 ({chk['reason']}),只用起點一點的高度")
                    log.event("touch_points", ok=False, reason=chk["reason"])
                else:
                    obs = [(0, z_c - zr0)]
                    ask(f"\n接下來沿圓再碰 {len(ks)} 點 (第 {', '.join(map(str, ks))} 點),每點和剛才一樣:Enter 往下、"
                        f"剛好點出顏色按 c。點之間會抬到 {lift:g} mm 高、沿圓空走過去。按 Enter 開始 ")
                    arm.move(*air_t[0][:3], ori=air_t[0][3:])
                    prev = 0
                    for k in ks:
                        follow(air_t[prev:k + 1], f"移到第 {k} 點")
                        arm.ori = list(oris[k])
                        a_k = at(k, args.approach)
                        arm.move(*a_k[:3], ori=a_k[3:])
                        print(f"\n=== 第 {k} 點 (圓上 {np.degrees(th[k] - th[0]) % 360:.0f} 度):估計接觸 z "
                              f"{path_robot[k][2] + dz:.2f},最低到 z {path_robot[k][2] + dz + h_lo:.2f} ===")
                        z_lo = path_robot[k][2] + dz + h_lo
                        xk, yk, zk, real = touch(a_k[0], a_k[1], a_k[2], z_lo, air_t[k][2])
                        if real and zk < z_lo + 0.6 and ask(
                                "  已經到最低高度附近:筆真的有點出顏色嗎?(y = 採用 / Enter = 不採用這點) ").strip().lower() != "y":
                            real = False
                        arm.move(xk, yk, air_t[k][2])
                        if abs(xk - a_k[0]) > 0.05 or abs(yk - a_k[1]) > 0.05:
                            arm.move(*air_t[k][:3])
                        if real:
                            obs.append((k, zk - path_robot[k][2]))
                        else:
                            print("  這點沒有往下找,不採用")
                        log.event("contact", point=k, robot_xy=[xk, yk], z=zk, z_est=float(path_robot[k][2] + dz),
                                  genuine=real)
                        prev = k
                    follow(air_t[prev:], "回起點")
                    for p_ in (tp.raised(air_t[-1]), up):
                        arm.move(*p_[:3], ori=p_[3:])
                    arm.ori = list(oris[0])
                    redescend = True
                    if len(obs) >= 3:
                        kk = np.array([o[0] for o in obs])
                        print(f"  {len(obs)} 點接觸 (和估計差):" + "、".join(f"第{k_}點 {d_:+.2f}" for k_, d_ in obs) + " mm")
                        z_obs = np.array([path_robot[k_][2] + d_ for k_, d_ in obs])      # 實際碰到時的 TCP z
                        # 反推筆尖側向位置 (法蘭座標):筆尖真的在 p + d 時,碰到紙的 TCP z = 規劃 - (R d)_z + 常數。
                        # 筆長方向 (R[2,2] 整圈幾乎一樣) 和常數分不開,只解 x、y。
                        Rk = [twin_check.R_of(oris[k_]) for k_ in kk]
                        Mt = np.array([[1.0, -Rm[2, 0], -Rm[2, 1]] for Rm in Rk])
                        c_t, dpx, dpy = np.linalg.lstsq(Mt, z_obs - path_robot[kk, 2], rcond=None)[0]
                        d_tip = float(np.hypot(dpx, dpy))
                        tip_fix = None
                        if d_tip > 12.0:
                            print(f"  反推筆尖側向偏 {d_tip:.1f} mm 太大 (不合理),不改筆尖,只修高度")
                        elif d_tip >= 0.5:
                            tip2 = dict(tip, p=np.asarray(tip["p"], float) + np.array([dpx, dpy, 0.0]))
                            try:
                                tp2 = tilt_plan.TiltPlan(cal["data"], tcp, tip2, rim["center"], rim["r_outer"],
                                                         max(h_draw, obj["h_max"]) + 3.0, args.tilt_deg, twin=twin,
                                                         inward=args.tilt_in)
                                tp2.set_path(make_path(r_draw), o_pen, args.target)
                                tp2.verify(air_lift=args.air_lift)
                                tp, tip = tp2, tip2
                                path_robot = np.array([p_[:3] for p_ in tp.draw])
                                oris = [p_[3:] for p_ in tp.draw]
                                tip_fix = [float(dpx), float(dpy)]
                                print(f"  反推筆尖側向位置:修正 ({dpx:+.1f}, {dpy:+.1f}) mm (法蘭座標) -> 整圈路徑 (XY 和高度) 重算,"
                                      f"分身檢查通過")
                            except tilt_plan.PlanError as e:
                                print(f"  反推筆尖修正 ({dpx:+.1f}, {dpy:+.1f}) mm 後分身檢查沒過 ({e}),不改筆尖,只修高度")
                        M = np.c_[np.ones(len(kk)), np.cos(th[kk]), np.sin(th[kk])]
                        dzo = z_obs - path_robot[kk, 2]                                   # 修正筆尖後剩下的高度差
                        coef = np.linalg.lstsq(M, dzo, rcond=None)[0]
                        resid = dzo - M @ coef
                        dz_pts = np.c_[np.ones(n_p), np.cos(th), np.sin(th)] @ coef
                        dz_pts = np.clip(dz_pts, dzo.min() - 0.5, dzo.max() + 0.5)
                        amp = float(np.hypot(coef[1], coef[2]))
                        fitted = True
                        print(f"  {'修正筆尖後' if tip_fix else ''}剩下的整圈高低差 ±{amp:.2f} mm (紙面不平等),每點用擬合高度"
                              + (f",殘差 {np.sqrt(np.mean(resid ** 2)):.2f} mm" if len(obs) > 3 else ""))
                        if len(obs) >= 4 and np.sqrt(np.mean(resid ** 2)) < 0.5 and (tip_fix or d_tip < 0.5):
                            CalibrationStore().save("pen_tip_tilt", {
                                "p_xy": [float(v) for v in np.asarray(tip["p"])[:2]], "pen_len": float(tip["p"][2]),
                                "tilt_deg": args.tilt_deg, "tip_fix": tip_fix, "obs": obs,
                                "resid_mm": float(np.sqrt(np.mean(resid ** 2)))}, source_run=os.path.basename(str(log.path)),
                                notes="傾斜時沿圓碰 4 點反推的筆尖側向位置 (法蘭座標);換筆 / 重新夾筆後要重做")
                            print("  筆尖側向位置已存檔,下次傾斜描繪自動使用 (只碰起點一點)")
                        log.event("touch_fit", obs=obs, tip_fix=tip_fix, tip_dxy_raw=[float(dpx), float(dpy)],
                                  pen_tip=np.asarray(tip["p"]).tolist(), coef=coef.tolist(), amp_mm=amp,
                                  resid_mm=resid.tolist(), dz_pts=dz_pts.tolist())
                    else:
                        print("  有效接觸點不到 3 點,只用起點一點的高度")
            path_draw = path_robot.copy()
            path_draw[:, :2] += shift
            if fitted:
                path_draw[:, 2] = path_robot[:, 2] + dz_pts - args.press
            else:
                path_draw[:, 2] = np.maximum(path_robot[:, 2] + dz - args.press, path_robot[:, 2] - (zr0 - z_floor))
            draw6 = [list(map(float, p)) + list(o) for p, o in zip(path_draw, oris)]
            lift_in = None
            if tilted and args.target == "bottom" and not redescend:
                # 12-16:碰到紙之後筆尖停在起點等 (檢查、上傳連續運動) -> 起點一團墨。先垂直抬 1.5 mm,描繪第一段再垂直下去
                d0 = draw6[0]
                lift_in = [d0[0], d0[1], d0[2] + 1.5] + list(d0[3:])
                arm.move(*lift_in[:3], ori=lift_in[3:])
            if tilted:
                try:
                    tp.verify(draw6, air_lift=args.air_lift)    # 微調 + 接觸高度之後再檢查一次
                except tilt_plan.PlanError as e:
                    raise Quit(f"微調後的路徑沒通過檢查:{e}")
            if redescend:                                   # 多點接觸後在起點上方:垂直下降到起點
                _, up2 = tp.entry(draw6)                    # 筆尖修正後起點上方會差幾 mm
                arm.move(*up2[:3], ori=up2[3:])
                d0 = draw6[0]
                arm.move(d0[0], d0[1], d0[2] + args.approach, ori=d0[3:])
                arm.move(*d0[:3], ori=d0[3:])
            # ---------- 描繪 ----------
            t0 = time.monotonic()
            done = follow(([lift_in] if lift_in else []) + draw6, "描繪") - (1 if lift_in else 0)
            log.event("trace_done", points=done, of=len(path_draw) - 1, seconds=round(time.monotonic() - t0, 1))
            if tilted:
                refresh(c)
                for p in tp.escape(list(request.Get_TCP_Pose(c)))[:2]:
                    arm.move(*p[:3], ori=p[3:])
                arm.ori = list(home[3:])
            else:
                arm.lift_to(z_hi)
            check_pairs = []
            c_view = next((v for v in views_done if v["name"] == "c" and v.get("tcp")), None)
            if c_view is not None:
                try:
                    arm.move(*c_view["tcp"][:3], ori=home[3:])
                    s_c, _ = scan3d.capture(cam, info, 5)
                    log.save_snapshot("c_after", s_c, info)
                    check_pairs.append((c_view["color"], s_c["color"], "c"))
                except send.CommandIgnored as e:
                    print("  回正上方拍照沒有完成:", e)
            for v in chk_views:
                try:
                    arm.move(*v["tcp"], ori=home[3:])
                    s_, _ = scan3d.capture(cam, info, 3)
                    log.save_snapshot(v["name"] + "_after", s_, info)
                    v["after"] = s_["color"]
                except send.CommandIgnored as e:
                    arm.stop_and_check("check_view_ignored")
                    print(f"  {v['name']} 描繪後沒有走到 ({e}),略過")
            arm.move(*home[:3], ori=home[3:])
            time.sleep(1.0)
            s_after, _ = scan3d.capture(cam, info, 5)
            log.save_snapshot("home_after", s_after, info)
            check_pairs.append((snap["color"], s_after["color"], "home"))
            status, res = "ok", {"points_done": done, "dz_mm": dz}
            best = None
            for before, after, name in check_pairs:
                r_, v_ = analyze_circle(before, after, layout, K, [rim["center"][0] + 0, rim["center"][1]], r_target, h_path + dz,
                                        corridor=8.0 + abs(r_draw - r_target) + float(np.hypot(*sh_fb)))
                r_["view"] = name
                pose_a = scan3d.tag_pose(after, layout, K)
                if pose_a is not None:
                    pix = ridge_check.project(pose_a, K, path3)
                    log.save_image(f"circle_check_{name}.jpg", ridge_check.crop_around(v_, pix))
                if best is None and r_.get("ok"):
                    best = r_
            best = best or r_
            if any("after" in v for v in chk_views):
                parts = []
                for v in chk_views:
                    if "after" not in v:
                        continue
                    r_, v_ = analyze_circle(v["before"], v["after"], layout, K, rim["center"], r_target, h_path + dz,
                                            corridor=8.0, r_min=rim["r_outer"] + 0.3, arc=(v["az"], CHECK_HALF))
                    parts.append((r_, v["az"]))
                    pose_a = scan3d.tag_pose(v["after"], layout, K)
                    if pose_a is not None:
                        log.save_image(f"circle_check_{v['name']}.jpg",
                                       ridge_check.crop_around(v_, ridge_check.project(pose_a, K, path3)))
                    print(f"  {v['name']} (方位 {v['az']:.0f}° ±{CHECK_HALF:g}°):"
                          + (f"涵蓋 {r_['coverage'] * 100:.0f}%" if r_.get("ok") else f"無法量測 ({r_.get('reason')})"))
                mg = merge_checks(parts, rim["center"], r_target)
                mg["view"] = "四周檢查"
                log.save_json("circle_check_views", mg)
                print("  四周檢查照片合併:" + summarize_check(mg).replace("筆跡分析:", ""))
                if mg.get("ok") and mg["coverage"] >= (best.get("coverage") or 0):
                    best = mg
            log.save_json("circle_check", best)
            print("\n" + summarize_check(best))
            # 記錄這次的筆跡偏差 (回授開關只管「用不用」,記錄一直做);傾斜的另外記 (kind circle_bottom + 條件)
            fb_kind, fb_cond = fb_condition()
            cov = best.get("coverage", 0) or 0
            if (best.get("prior_ink_pixels") or 0) >= PRIOR_INK_MAX:
                print(f"  !!! 描繪前照片的走廊裡已經有紅色筆跡 ({best['prior_ink_pixels']} 像素,上一次畫的線?)。"
                      "新線壓在舊線上的地方量不到,上面的涵蓋率、偏差都不可靠,這次不記錄回授、不記錄接觸高度。"
                      "下次請換一張紙 / 擦掉舊線,或把罐頭移到紙上別的位置")
                best = dict(best, ok=False)
            if args.target == "bottom" and args.pen_near_wall and best.get("ok"):
                # 12-16 08:51:離罐壁 3.5 mm,罐頭擋住相機一半 (涵蓋 53%),筆尖也可能被罐壁擋住 -> 偏差不是手臂誤差
                print("  筆靠近罐壁模式:筆尖可能被罐壁擋住、線也可能被罐頭遮住,這次不記錄回授 (回授用離罐壁 9 mm 學到的)")
                best = dict(best, ok=False)
            if best.get("ok") and cov >= 0.5:               # 圓心:要涵蓋半圈以上,圓弧太短時圓心和半徑分不開
                sh = best["ink_circle"]["center_shift_mm"]
                if pen_offset.record(np.eye(2), sh, o_pen, fb_kind, run=log.path,
                                     extra=dict(fb_cond if tilted else {}, coverage=cov)):
                    print(f"  回饋:筆跡圓心偏 ({sh[0]:+.2f}, {sh[1]:+.2f}) mm 已記錄,下次自動修正筆尖偏移")
            if best.get("ok") and cov >= (0.2 if tilted else 0.3) and best.get("radial_bias_mm") is not None:
                if pen_offset.record_radial(best["radial_bias_mm"], r_draw - r_target, fb_kind, fb_cond, run=log.path,
                                            extra={"coverage": cov}):
                    e_ = best["radial_bias_mm"] - (r_draw - r_target)
                    print(f"  回饋:筆跡整圈{'往外' if e_ > 0 else '往內'} {abs(e_):.2f} mm (沒修正時) 已記錄,下次自動修正描繪半徑")
            if args.target == "bottom" and best.get("ok") and cov >= pen_offset.SHAPE_MIN_COV:
                hm = pen_offset.harmonics(best.get("profile") or [])
                if hm is not None and pen_offset.record_shape((hm["c2"], hm["s2"]), sh_fb, fb_kind, fb_cond, run=log.path,
                                                               extra={"coverage": cov, "resid_mm": hm["resid"]}):
                    amp, axis = pen_offset.describe_shape(hm["c2"] - sh_fb[0], hm["s2"] - sh_fb[1])
                    amp_now, _ = pen_offset.describe_shape(hm["c2"], hm["s2"])
                    print(f"  回饋:筆跡橢圓 {amp_now:.2f} mm (沒修正時 {amp:.2f} mm、長軸 {axis:.0f}°) 已記錄,下次依角度修正半徑")
            if pending_contact is not None and best.get("ok") and cov >= 0.8:
                CalibrationStore().save("ridge_height_gain", pending_contact, source_run=log.path,
                                        notes="circle_trace 人工確認接觸 (畫完確認有墨水)")
                CalibrationStore().save(RIM_CONTACT, dict(pending_contact, z_contact=z_c, z_touch=z_touch,
                                                          h_depth_mm=h_depth_est, center=list(rim["center"]), coverage=cov),
                                        source_run=log.path, notes="畫得出來的捲邊接觸高度")
                print(f"  這次接觸高度 {pending_contact['h_contact_mm']:.2f} mm 有畫出來 (涵蓋 {cov * 100:.0f}%),已記錄,下次直接用")
            elif not tilted and (not best.get("ok") or cov < 0.3) and (best.get("prior_ink_pixels") or 0) < PRIOR_INK_MAX:
                print("  !!! 幾乎沒有筆跡:筆可能沒碰到捲邊。這次的接觸高度不記錄。"
                      "下次到估計高度後請每次 0.5 mm 往下,看到筆尖點出顏色再按 c")
            res.update({k_: best.get(k_) for k_ in ("mean_abs_dev_mm", "p90_abs_dev_mm", "max_abs_dev_mm", "radial_bias_mm",
                                                    "coverage")}, check_view=best.get("view"))
        except StopIteration:
            pass
        except smooth_motion.SmoothStuck as e:
            stuck = True
            status, res = "failed", {"reason": str(e)}
            print("\n!!! 連續運動狀態不明:", e, "\n!!! 不再送任何移動指令。請按實體急停,在教導器確認 RL 已停止後再回 home")
        except (Quit, Paused, KeyboardInterrupt, smooth_motion.SmoothFailed,
                smooth_motion.SmoothUnavailable) + MOVE_ERRORS as e:
            status, res = "aborted", {"reason": str(e)}
            if not args.go:
                print("\n停止:", e, "(dry-run,手臂沒有動)")
            else:
                print("\n停止:", e, "-> 垂直抬起回 home")
                try:
                    refresh(c)
                    now = __import__("pen_pivot").read_pose(c)
                    if now is None:
                        raise ConnectionError("讀不到手臂位置")
                    if tp is not None:
                        # 傾斜:維持姿態抬到工件上方 -> 繞筆尖轉回垂直 -> 回 home (抬到 home 高度在圓上很多點到不了)
                        for p in tp.escape(list(now)):
                            arm.move(*p[:3], ori=p[3:])
                    else:
                        arm.lift_to(min(float(home[2]), z_touch + obj_plan["h_max"] + args.clearance))
                        arm.move(*home[:3], ori=home[3:])
                except (Paused, KeyboardInterrupt) + MOVE_ERRORS:
                    print("已停止,手臂停在目前位置 (之後用回 home)")
        cam.close()
        c.close()
        res.update(target=args.target, tilt_deg=args.tilt_deg, stuck=stuck, source=src, r_outer=rim["r_outer"], h_rim_raw=rim["h_rim_mm"])
        log.finish(status, res)
        print("紀錄:", log.path)


if __name__ == "__main__":
    main()

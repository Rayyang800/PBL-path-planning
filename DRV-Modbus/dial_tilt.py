# -*- coding: utf-8 -*-
"""
傾斜工具尖端校正 (千分表):量「工具傾斜時尖端的高度誤差」,反推尖端在法蘭座標的側向位置 (p_x, p_y)。
罐頭底面 (傾斜描繪) 需要它:尖端側向位置錯 e mm,傾斜 β 時繞一圈高度起伏 ±e·sinβ (12-02 實測 ±2.6 mm)。

為什麼用千分表
  pen_spin_calib (法蘭旋轉畫點) 要看墨水;千分表直接讀數字,0.01 mm。千分表夾在夾爪上 (測桿朝下),
  圓球測頭碰紙面 (12-09 千分表量過:整張紙高低差 0.24 mm,平的),傾斜時球偏一點也碰同一個平面,讀數不受影響。

原理
  先垂直量一次 (讀數 s0)。每個方向 k:姿態繞「預測的尖端」傾斜 β (尖端應該留在同一點),垂直下降到同一個預測高度,
  讀數 s_k。測桿沿自己的軸被推入,所以垂直方向的推入 = s_k·cosβ。
    e_k = s_k·cosβ − s0 = −[(R_k − R0)·δp]_z − c
  δp = 尖端真實位置 − 預設值 (法蘭座標);c = 手臂傾斜時本身的高度偏差 (常數)。8 個方向 -> 最小平方解 δp_x、δp_y、c。
  尖端長度 (p_z) 這樣幾乎量不到 (只有 1−cosβ = 3%),用接觸高度換算:千分表垂直碰紙的 TCP 高度 vs 筆的 (護貝紙校正)。

千分表和筆
  量到的是「千分表測頭」的位置。千分表和筆夾在夾爪同一個位置 (同樣夾持深度、貼同一邊) 時,側向位置一樣,
  最後可以選擇存成筆尖側向位置 (calibrations/pen_tip_tilt,method "dial",罐頭底面會用)。夾的位置不同就只當參考。

流程 (--go;紙上不要放工件)
  0. 手臂在 home -> 移到紙中央上方 -> (沒加 --loaded) 張開夾爪,放千分表 (測桿朝下),夾緊;在空中按 ZERO 歸零
  1. 人工下降,測桿推入約 5 mm 按 c -> 輸入讀數 (垂直)
  2. 每個方向:抬 --hop -> 繞尖端轉成傾斜 (分小步,尖端不亂掃) -> 垂直降回量測高度 -> 輸入讀數 -> 抬起轉回垂直
  3. 最後再垂直量一次 (漂移) -> 回 home -> 解 δp,印出底面描繪會差多少

  python dial_tilt.py --pen-len 270                 # dry-run:印出每個方向的姿態 (不連手臂)
  python dial_tilt.py --pen-len 270 --go
  python dial_tilt.py --analyze runs\\<id>
  python dial_tilt.py --pen-len 270 --circle 45 --go   # 走底圓:尖端沿半徑 45 mm 的圓,傾斜方向和畫底面一樣 (紙上不放罐頭)

--circle R (12-09):驗證用。每一點尖端在 中央 + R·(cosθ, sinθ),工具上端往外倒 θ 方向 (尖端朝圓心,和罐頭底面描繪一樣)。
  讀數直接就是「畫底面時這一點的高度誤差」;一樣解 δp (傾斜方向一樣分布在 360°)。尖端初值預設用最新一次千分表量的值
  (calibrations/dial_tilt),量對了一圈讀數應該幾乎一樣。

輸入讀數時:數字 = 讀數 (mm) / d = 再往下 1 mm (沒碰到時) / u = 往上 1 mm / r = 重讀 / s = 跳過 / q = 結束
按鍵:Ctrl+C = 停止 -> 垂直抬起、轉回垂直、回 home;移動中 空白/Esc/p = 停止並選單
"""
import argparse
import json
import os
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

from run_log import RunLog, CalibrationStore, load_run

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "dial_tilt"
GUESS_XY = [-50.8, 50.2]
ROT_STEP = 3.0                 # 轉姿態每步最多幾度 (繞尖端轉,中間尖端偏離很小)
ADJ_MAX = 5.0                  # 每點 d / u 微調總量上限 (mm)


# ---------------- 純計算 ----------------
def R_of(ori):
    return Rotation.from_euler("xyz", ori, degrees=True).as_matrix()


def tilt_R(R0, az_deg, tilt_deg):
    """把垂直姿態 R0 往方位角 az (手臂座標,0 = +x) 傾斜 tilt 度:尖端那頭往 az 方向的反方向擺 (工具上端偏向 az)。"""
    a = np.radians(az_deg)
    axis = np.array([-np.sin(a), np.cos(a), 0.0])
    return Rotation.from_rotvec(np.radians(tilt_deg) * axis).as_matrix() @ R0


def rot_steps(Ra, Rb, max_deg=ROT_STEP):
    """Ra -> Rb 之間的姿態 (不含 Ra,含 Rb),每步不超過 max_deg。"""
    ra, rb = Rotation.from_matrix(Ra), Rotation.from_matrix(Rb)
    ang = np.degrees((ra.inv() * rb).magnitude())
    n = max(1, int(np.ceil(ang / max_deg)))
    from scipy.spatial.transform import Slerp
    sl = Slerp([0, 1], Rotation.concatenate([ra, rb]))
    return [sl([k / n]).as_matrix()[0] for k in range(1, n + 1)]


def tcp_for(X, R, p):
    """尖端要在 X、姿態 R 時的 TCP 位置。"""
    return np.asarray(X, float) - R @ np.asarray(p, float)


def solve(obs, R0):
    """obs:[{"R": 3x3, "tilt": 度, "s": 讀數, "s0": 垂直讀數, "dz": 額外下降 mm}];回傳 dict。
    e = s·cosβ − dz − s0 = −[(R − R0) δp]_z − c,解 δp_x、δp_y、c (δp_z 固定 0)。"""
    ok = [o for o in obs if o.get("s") is not None]
    if len(ok) < 4:
        return {"ok": False, "msg": f"有讀數的方向只有 {len(ok)} 個,至少要 4 個 (分散在不同方向)"}
    M, e = [], []
    for o in ok:
        D = (np.asarray(o["R"]) - R0)[2]
        M.append([-D[0], -D[1], -1.0])
        e.append(o["s"] * np.cos(np.radians(o["tilt"])) - o.get("dz", 0.0) - o["s0"])
    M, e = np.array(M), np.array(e)
    if np.linalg.matrix_rank(M[:, :2]) < 2:
        return {"ok": False, "msg": "方向不夠分散,分不出 x、y"}
    x, *_ = np.linalg.lstsq(M, e, rcond=None)
    r = e - M @ x
    loo = []
    for i in range(len(e)):
        m = np.arange(len(e)) != i
        xi, *_ = np.linalg.lstsq(M[m], e[m], rcond=None)
        loo.append(float(np.hypot(*(xi[:2] - x[:2]))))
    return {"ok": True, "dp_xy": [float(x[0]), float(x[1])], "c_mm": float(x[2]), "n": len(ok),
            "rms_mm": float(np.sqrt(np.mean(r ** 2))), "max_mm": float(np.max(np.abs(r))),
            "loo_max_mm": float(max(loo)), "e_mm": e.tolist(), "resid_mm": r.tolist(),
            "az": [o.get("az") for o in ok]}


def summarize(res, p_guess, tilt, p_old=None):
    if not res.get("ok"):
        return "無法分析:" + res.get("msg", "")
    p = np.asarray(p_guess[:2]) + res["dp_xy"]
    L = [f"{res['n']} 個方向,傾斜 {tilt:g}°:尖端高度誤差 (讀數換算) "
         + " ".join(f"{a:.0f}°:{v:+.2f}" for a, v in zip(res["az"], res["e_mm"])),
         f"尖端側向位置 (法蘭座標):({p[0]:+.2f}, {p[1]:+.2f}) mm  (預設 ({p_guess[0]:+.1f}, {p_guess[1]:+.1f}),"
         f"修正 ({res['dp_xy'][0]:+.2f}, {res['dp_xy'][1]:+.2f}))",
         f"擬合殘差 RMS {res['rms_mm']:.3f} mm、最大 {res['max_mm']:.3f};留一法 XY 最多變 {res['loo_max_mm']:.2f} mm",
         f"手臂傾斜時整體高度偏差 c = {res['c_mm']:+.3f} mm (含尖端長度誤差 × (1−cos{tilt:g}°))"]
    if p_old is not None:
        d = float(np.hypot(*(p - np.asarray(p_old[:2]))))
        L.append(f"和目前存的筆尖側向位置 ({p_old[0]:+.1f}, {p_old[1]:+.1f}) 差 {d:.2f} mm -> 用舊值傾斜 {tilt:g}° 畫底面,"
                 f"一圈高度起伏約 ±{d * np.sin(np.radians(tilt)):.2f} mm")
    if res["rms_mm"] > 0.1:
        L.append("注意:殘差偏大 (> 0.1 mm),可能千分表夾得不穩、讀數抄錯,或手臂傾斜時的誤差不是常數")
    return "\n".join(L)


def parse_reading(s):
    s = s.strip().lower().replace(",", ".")
    if s in ("d", "u", "r", "s", "q"):
        return s, None
    try:
        v = float(s)
    except ValueError:
        return None, "請輸入讀數 (mm);d = 再往下 1 mm、u = 往上 1 mm、r = 重讀、s = 跳過、q = 結束"
    if not -1.0 <= v <= 30.0:
        return None, "讀數不合理 (空中歸零後,推入量應在 0~30 mm)"
    return "value", v


def previous_tip():
    try:
        return CalibrationStore().load_latest("pen_tip_tilt")["data"]
    except FileNotFoundError:
        return None


def reanalyze(run_dir):
    meta, _ = load_run(run_dir)
    with open(os.path.join(run_dir, "data", "plan.json"), encoding="utf-8") as f:
        plan = json.load(f)
    return meta, plan, solve(plan["obs"], R_of(plan["ori0"]))


# ---------------- 主程式 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pen-len", type=float, required=True, help="尺量筆長 (法蘭面 -> 筆尖 mm),換算千分表尖端長度用")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--loaded", action="store_true", help="千分表已經夾好")
    ap.add_argument("--tilt", type=float, default=15.0, help="傾斜角 (度,和底面描繪一樣最好)")
    ap.add_argument("--n-dir", type=int, default=8, help="幾個方向 (平均分布在 360°)")
    ap.add_argument("--hop", type=float, default=20.0, help="轉姿態前抬多高 (mm,要大於測桿推入量)")
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--settle", type=float, default=0.8)
    ap.add_argument("--start-above", type=float, default=80.0, help="人工下降從筆尖接觸高度上方幾 mm 開始")
    ap.add_argument("--z-floor", type=float, default=None)
    ap.add_argument("--circle", type=float, default=0.0, help="走底圓驗證:尖端沿這個半徑 (mm) 的圓,0 = 原地傾斜")
    ap.add_argument("--p-from", choices=["auto", "dial", "pen"], default="auto",
                    help="尖端側向位置初值:dial = 最新千分表結果、pen = 存的筆尖;auto = 走底圓時用 dial,否則 pen")
    ap.add_argument("--label", default="")
    ap.add_argument("--analyze", help="重新分析 runs\\<id>")
    args = ap.parse_args()
    if args.analyze:
        meta, plan, res = reanalyze(args.analyze)
        print(summarize(res, plan["p_guess"], plan["tilt"], (previous_tip() or {}).get("p_xy")))
        return
    if not 5 <= args.tilt <= 25:
        sys.exit("--tilt 需在 5~25 度")
    if not 4 <= args.n_dir <= 12:
        sys.exit("--n-dir 需在 4~12")
    if not 10 <= args.hop <= 40:
        sys.exit("--hop 需在 10~40 mm")
    if not 200 <= args.pen_len <= 320:
        sys.exit("--pen-len 不合理 (200~320 mm)")
    if args.circle and not 20 <= args.circle <= 60:
        sys.exit("--circle 需在 20~60 mm (0 = 原地)")

    import warp_pick as wp
    from pen_calibrate import LAYOUT, safe_region
    from paper_frame import PaperFrame
    try:
        cal = CalibrationStore().load_latest("pen_paper")
    except FileNotFoundError:
        sys.exit("沒有護貝紙校正,先做那個")
    cd = cal["data"]
    A, t, z_touch_pen = np.array(cd["A"], float), np.array(cd["t"], float), float(cd["z_touch"])
    calib = wp.load_calibration()
    home = calib["home"]
    ori0 = list(cd.get("orientation") or home[3:])
    R0 = R_of(ori0)
    layout = os.path.join(HERE, "print", cd.get("layout") or os.path.basename(LAYOUT))
    if not os.path.exists(layout):
        layout = LAYOUT
    x0_, y0_, x1_, y1_ = safe_region(PaperFrame(layout=layout), 15.0)
    T_xy = A @ np.array([(x0_ + x1_) / 2, (y0_ + y1_) / 2]) + t
    prev = previous_tip()
    p_xy0 = list(prev["p_xy"]) if prev and prev.get("p_xy") else GUESS_XY
    p_src = "目前存的筆尖" if prev else "預設"
    use_dial = args.p_from == "dial" or (args.p_from == "auto" and args.circle > 0)
    if use_dial:
        try:
            dl_ = CalibrationStore().load_latest(NAME)["data"]
            p_xy0, p_src = list(dl_["p_xy"]), "最新千分表量的"
        except FileNotFoundError:
            if args.p_from == "dial":
                sys.exit("還沒有千分表的紀錄 (calibrations/dial_tilt)")
    azs = [float(a) for a in np.arange(args.n_dir) * 360.0 / args.n_dir]
    Rs = [tilt_R(R0, a, args.tilt) for a in azs]
    import twin_check
    oris = [twin_check.ori_of(R, near=ori0) for R in Rs]
    print(f"護貝紙校正:筆尖接觸 z {z_touch_pen:.2f};量測點 紙中央 -> 手臂 ({T_xy[0]:.1f}, {T_xy[1]:.1f})")
    print(f"尖端側向位置初值 ({p_xy0[0]:+.2f}, {p_xy0[1]:+.2f}) ({p_src});筆長 {args.pen_len:g} (尺量)")
    print(f"傾斜 {args.tilt:g}°,{args.n_dir} 個方向" + (f",走底圓:尖端在半徑 {args.circle:g} mm 的圓上 (工具上端往外倒)" if args.circle else "") + ":")
    for a, o in zip(azs, oris):
        off = f"  尖端 +({args.circle * np.cos(np.radians(a)):+.1f}, {args.circle * np.sin(np.radians(a)):+.1f}) mm" if args.circle else ""
        print(f"  {a:5.0f}°:姿態 ({o[0]:.1f}, {o[1]:.1f}, {o[2]:.1f}){off}")
    if not args.go:
        print("\n(dry-run) 沒有移動手臂。加 --go 執行 (紙上不要放工件,夾爪夾千分表、測桿朝下)")
        return

    from pymodbus.client import ModbusTcpClient
    from drv_modbus import send, request
    from pen_calibrate import Arm, MOVE_ERRORS, Paused, ask, MAX_SPEED
    from pen_quick_calib import Quit, point_menu
    if not 1 <= args.speed <= MAX_SPEED:
        sys.exit(f"速度需在 1~{MAX_SPEED}")
    z_safe = min(home[2], calib["drop"][2])
    z_floor = args.z_floor if args.z_floor is not None else z_touch_pen - 80.0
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

    plan = {"pen_paper_run": cal.get("source_run"), "z_touch_pen": z_touch_pen, "pen_len": args.pen_len, "tilt": args.tilt,
            "ori0": ori0, "T_xy": T_xy.tolist(), "p_guess": None, "obs": [], "s0": [], "z_meas": None,
            "circle": args.circle, "p_src": p_src}
    with RunLog("dial_tilt", label=args.label, params=dict(vars(args), z_safe=z_safe, z_floor=z_floor)) as log:
        log.event("tcp", pose=tcp, flag=flag)
        arm = Arm(c, log, ori0, args.speed)
        state = {"R": R0, "X_up": None, "p": None}       # 目前姿態、轉姿態用的尖端點 (Ctrl+C 時要轉回垂直)

        def save_plan():
            log.save_json("plan", plan)

        def read_here(label):
            time.sleep(args.settle)
            while True:
                kind, v = parse_reading(ask(f"  {label} 讀數 (mm) > "))
                if kind is None:
                    print("   ", v)
                    continue
                if kind == "q":
                    raise Quit("使用者結束")
                return v if kind == "value" else kind

        def move_R(R, X, speed=None):
            arm.move(*tcp_for(X, R, state["p"]), ori=twin_check.ori_of(R, near=ori0), speed=speed)
            state["R"] = R

        def rotate_to(Rb):
            """尖端留在 X_up,分小步轉到 Rb。"""
            for R in rot_steps(state["R"], Rb):
                move_R(R, state["X_up"])

        def back_vertical_home():
            """任何時候:沿目前姿態垂直抬到 X_up 高度 -> 轉回垂直 -> 抬到安全高度 -> home。"""
            if state["X_up"] is not None and not np.allclose(state["R"], R0):
                now = request.Get_TCP_Pose(c)
                if now is not None:
                    tip = np.asarray(now[:3]) + state["R"] @ state["p"]
                    if tip[2] < state["X_up"][2]:
                        move_R(state["R"], [tip[0], tip[1], state["X_up"][2]])
                    state["X_up"] = np.array([tip[0], tip[1], max(tip[2], state["X_up"][2])])
                rotate_to(R0)
            arm.ori = list(ori0)
            arm.lift_to(z_safe)
            arm.move(*home[:3], mov=send.MovP, ori=home[3:])

        def report(status, extra=None):
            res = solve(plan["obs"], R0) if plan["p_guess"] else {"ok": False, "msg": "沒有量到"}
            if plan["p_guess"]:
                print("\n" + summarize(res, plan["p_guess"], args.tilt, (prev or {}).get("p_xy")))
                if len(plan["s0"]) > 1:
                    print(f"垂直讀數 開始 {plan['s0'][0]:.2f} / 結束 {plan['s0'][-1]:.2f} mm (漂移 {plan['s0'][-1] - plan['s0'][0]:+.2f})")
            save_plan()
            log.save_json("result", res)
            if res.get("ok"):
                p = (np.asarray(plan["p_guess"][:2]) + res["dp_xy"]).tolist()
                CalibrationStore().save(NAME, dict(res, p_xy=p, p_z=plan["p_guess"][2], tilt=args.tilt, pen_len=args.pen_len,
                                                   circle=args.circle),
                                        source_run=log.path, notes="千分表傾斜量的尖端側向位置 (千分表測頭)")
                if res["rms_mm"] < 0.1 and res["loo_max_mm"] < 1.0:
                    a = ask("\n千分表和筆夾在夾爪「同一個位置」嗎?是的話把這個 XY 存成筆尖側向位置 (罐頭底面用) (y/N) ")
                    if a.strip().lower() == "y":
                        path = CalibrationStore().save("pen_tip_tilt", {
                            "p_xy": p, "pen_len": float(args.pen_len), "method": "dial", "tilt_deg": args.tilt,
                            "resid_mm": res["rms_mm"], "loo_max_mm": res["loo_max_mm"], "c_mm": res["c_mm"],
                            "n_points": res["n"]}, source_run=log.path,
                            notes="千分表傾斜量的尖端側向位置 (千分表和筆夾同一個位置);換筆 / 重新夾筆後要重做")
                        print("已存筆尖側向位置:", path)
                else:
                    print("殘差或留一法偏大,不建議存成筆尖位置 (只記錄在 calibrations/dial_tilt)")
            log.finish(status, dict({k: res.get(k) for k in ("dp_xy", "c_mm", "rms_mm", "n")}, **(extra or {})))

        print("\n[Ctrl+C = 停止並回 home] [移動中 空白/Esc/p = 停止並選單]")
        try:
            x, y = map(float, T_xy)
            ask("\n確認紙上沒有工件、手放急停旁後按 Enter:移到紙中央上方安全高度 ")
            arm.move(x, y, z_safe, mov=send.MovP)
            # 12-09:預設當作千分表已經夾好 (直接張開夾爪的話,夾著的千分表會掉下去);要換才輸入 o
            if not args.loaded and ask("千分表已經夾在夾爪上了嗎? Enter = 已夾好 / o = 張開夾爪重新放 > ").strip().lower() == "o":
                ask("要張開夾爪了:請先用手扶住千分表,好了按 Enter ")
                arm.grip(close=False)
                ask("把千分表放進夾爪 (測桿朝下、垂直;夾的位置盡量和筆一樣),扶好後按 Enter ")
                for s in (3, 2, 1):
                    print(f"  {s} ... 手離開夾爪")
                    time.sleep(1)
                arm.grip(close=True)
            ask("千分表在空中 (測桿沒碰東西) 時按 ZERO 歸零,好了按 Enter ")
            z = min(z_safe, z_touch_pen + args.start_above)
            print(f"\n=== 垂直:人工下降 (先到 z {z:.1f};千分表比筆長很多的話先用 u 確認不會撞) ===")
            print("  Enter = 往下一步  數字 (如 5 / 0.5) = 改步距並往下  u = 往上一步")
            print("  c = 測桿碰到紙、推入約 5 mm (讀數約 5)  q = 結束")
            arm.move(x, y, z)
            step = 5.0
            while True:
                s = ask(f"    z = {z:.2f} (步距 {step:g}) > ").strip().lower()
                if s == "c":
                    break
                if s == "q":
                    raise Quit("使用者結束")
                if s == "u":
                    z = min(z + step, z_safe)
                    arm.move(x, y, z)
                    continue
                if s:
                    try:
                        step = float(s)
                    except ValueError:
                        continue
                    if not 0.1 <= step <= 30:
                        print("    步距需在 0.1~30 mm")
                        step = 5.0
                        continue
                if z - step < z_floor:
                    print(f"    拒絕:{z - step:.2f} 低於下限 {z_floor:.2f} (可用 --z-floor)")
                    continue
                z -= step
                arm.move(x, y, z)
            v = read_here("垂直")
            while not isinstance(v, float):
                v = read_here("垂直 (請輸入數字)")
            if v < 1.0:
                print("  注意:推入量小於 1 mm,傾斜時尖端可能離開紙面 (可以輸入 d 往下)")
            plan["z_meas"], plan["s0"] = z, [v]
            # 千分表尖端長度:垂直時「剛好碰到」的 TCP 高度 = z + 推入量;和筆剛好碰到的 TCP 高度比
            z_touch_dial = z + v
            p_z = args.pen_len + (z_touch_dial - z_touch_pen)
            if not 100 <= p_z <= 450:
                raise Quit(f"換算的千分表尖端長度 {p_z:.0f} mm 不合理 (筆長或護貝紙校正不對?)")
            p = np.array([p_xy0[0], p_xy0[1], p_z])
            state["p"], plan["p_guess"] = p, p.tolist()
            X0 = np.array([x, y, z]) + R0 @ p                # 預測尖端 (垂直量測時)
            print(f"千分表尖端長度 ≈ {p_z:.1f} mm (筆 {args.pen_len:g} + 接觸高度差 {z_touch_dial - z_touch_pen:+.1f})")
            log.event("vertical", z=z, s0=v, p_guess=p.tolist())
            save_plan()
            first = True
            k = 0
            while k < len(Rs):
                try:
                    Xk = X0 + args.circle * np.array([np.cos(np.radians(azs[k])), np.sin(np.radians(azs[k])), 0.0])
                    move_R(R0, state["X_up"] if state["X_up"] is not None else X0 + [0, 0, args.hop])   # 垂直抬起
                    state["X_up"] = Xk + [0, 0, args.hop]
                    move_R(R0, state["X_up"])                 # 垂直平移到這一點上方
                    rotate_to(Rs[k])
                    if first:
                        ask(f"  第一個傾斜姿態 ({azs[k]:.0f}°):看表身 / 夾爪最低處離紙有沒有超過 {args.hop + 5:g} mm,"
                            f"有就按 Enter 下降 (不夠請按 Ctrl+C) ")
                        first = False
                    dz = 0.0
                    move_R(Rs[k], Xk, speed=max(1, min(args.speed, 8)))
                    while True:
                        r_ = read_here(f"{azs[k]:.0f}° 傾斜")
                        if r_ in ("d", "u"):
                            nd = dz + (1.0 if r_ == "d" else -1.0)
                            if abs(nd) > ADJ_MAX:
                                print(f"    微調超過 ±{ADJ_MAX:g} mm,請檢查 (s 跳過)")
                                continue
                            dz = nd
                            move_R(Rs[k], Xk - [0, 0, dz], speed=max(1, min(args.speed, 8)))
                            continue
                        break
                    if r_ == "r":                              # 重讀:先垂直抬起、轉回垂直,再重來一次
                        move_R(Rs[k], state["X_up"])
                        rotate_to(R0)
                        continue
                    plan["obs"].append({"az": azs[k], "tilt": args.tilt, "R": Rs[k].tolist(), "ori": oris[k],
                                        "s": None if r_ == "s" else r_, "s0": plan["s0"][0], "dz": dz,
                                        "tip": Xk.tolist()})
                    log.event("reading", az=azs[k], s=plan["obs"][-1]["s"], dz=dz)
                    save_plan()
                    move_R(Rs[k], state["X_up"])               # 垂直抬起
                    rotate_to(R0)
                except (Paused, KeyboardInterrupt) as e:
                    if isinstance(e, KeyboardInterrupt) or str(e) == "ctrl_c":
                        if isinstance(e, KeyboardInterrupt):
                            arm.stop_and_check("ctrl_c")
                        raise Quit("Ctrl+C")
                    ch = point_menu(arm, "回 home 用已量的方向分析")
                    if ch == "q":
                        raise Quit("使用者結束")
                    if ch == "h":
                        break
                    back_up = request.Get_TCP_Pose(c)
                    if back_up is not None:                    # r / s:先回垂直再繼續
                        tip = np.asarray(back_up[:3]) + state["R"] @ p
                        move_R(state["R"], [tip[0], tip[1], state["X_up"][2]])
                        state["X_up"] = np.array([tip[0], tip[1], state["X_up"][2]])
                        rotate_to(R0)
                    if ch == "s":
                        k += 1
                    continue
                k += 1
            # 最後垂直再量一次 (漂移)
            move_R(R0, state["X_up"])
            state["X_up"] = X0 + [0, 0, args.hop]
            move_R(R0, state["X_up"])
            move_R(R0, X0, speed=max(1, min(args.speed, 8)))
            v = read_here("垂直 (複測)")
            if isinstance(v, float):
                plan["s0"].append(v)
                s0m = float(np.mean(plan["s0"]))
                for o in plan["obs"]:
                    o["s0"] = s0m                           # 用開始 / 結束的平均
            move_R(R0, state["X_up"])
            back_vertical_home()
        except (Quit, Paused, KeyboardInterrupt) + MOVE_ERRORS as e:
            print("\n結束:", e, "-> 垂直抬起、轉回垂直、回 home")
            try:
                back_vertical_home()
            except (Paused, KeyboardInterrupt) + MOVE_ERRORS:
                print("已停止,手臂停在目前位置 (之後用 python go_home.py;傾斜中的話先在教導器轉回垂直)")
            report("aborted", {"reason": str(e)})
            c.close()
            return
        report("ok")
    c.close()


if __name__ == "__main__":
    main()

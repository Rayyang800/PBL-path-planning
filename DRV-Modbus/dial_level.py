# -*- coding: utf-8 -*-
"""
紙面水平量測 (千分表):檢查護貝紙平面是不是水平、有沒有翹。
12-09:懷疑紙面不水平 —— 筆尖校正只在一點找接觸高度 (z_touch),整張紙都用同一個 z;紙面一邊高一邊低時,
另一側的筆會壓太深或畫不到。千分表直接量,不靠相機深度。

原理
  夾爪夾千分表 (測桿朝下),手臂姿態固定 (home 姿態)、每一點都下降到「同一個 z」。
  測桿碰到紙被往內推:紙面越高,讀數越大 (一般千分表往內推讀數變大;相反的話加 --invert)。
  所以 讀數 = 紙面高度 + 常數。各點 (手臂 x, y, 讀數) 擬合平面 h = a·x + b·y + c:
    - 傾斜角 = atan(√(a²+b²));每 100 mm 高低差 = 100·a、100·b
    - 平面殘差 = 紙面不平 (翹、起泡、桌面變形)
    - 最後回第 1 點再量一次 = 重複性 (夾持鬆動、千分表回彈)
  量的是千分表測頭的位置;測頭和筆尖在法蘭上的位置不一樣,但姿態固定時只差一個常數平移,不影響斜率。

流程 (--go;紙上不要放工件)
  0. 手臂在 home -> 移到第 1 點上方安全高度 -> (沒加 --loaded) 張開夾爪,把千分表放進去 (測桿朝下) 夾緊
  1. 人工下降 (Enter 往下、數字改步距、u 往上),測桿碰到紙、讀數約在行程中間 (建議推入 3~6 mm) 按 c
     -> 這個 z 就是所有點的量測高度
  2. 每一點:抬到量測高度 + --hop -> 水平移到下一點 -> 慢慢降到量測高度 -> 停 --settle 秒 -> 人眼讀數、輸入
  3. 回第 1 點複測 -> 抬起回 home -> 擬合平面、存 calibrations/paper_level (目前只記錄,描繪還沒用)

  python dial_level.py                  # dry-run:印出量測點 (不連手臂)
  python dial_level.py --go             # 執行 (3x3 點)
  python dial_level.py --go --grid 4 3  # 4 欄 x 3 列
  python dial_level.py --analyze runs\\<id>

輸入讀數時:數字 = 讀數 (mm) / r = 抬起重量這一點 / s = 跳過 / q = 結束 (已量的點照樣分析)
按鍵:Ctrl+C = 停止 -> 垂直抬起回 home;移動中 空白/Esc/p = 停止並選單
"""
import argparse
import json
import os
import sys
import time

import numpy as np

from run_log import RunLog, CalibrationStore, load_run

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = "paper_level"
READ_RANGE = (-30.0, 30.0)     # 讀數合理範圍 (mm)


# ---------------- 純計算 (測試用) ----------------
def grid_points(region, cols, rows):
    """紙面可量範圍 (xmin, ymin, xmax, ymax) 內 cols x rows 個點,蛇形順序 (少走路)。"""
    x0, y0, x1, y1 = region
    xs = np.linspace(x0, x1, cols) if cols > 1 else [(x0 + x1) / 2]
    ys = np.linspace(y0, y1, rows) if rows > 1 else [(y0 + y1) / 2]
    out = []
    for j, y in enumerate(ys):
        row = [(float(x), float(y)) for x in xs]
        out += row if j % 2 == 0 else row[::-1]
    return out


def fit_plane(xy, h):
    """h = a·x + b·y + c 最小平方。回傳 (a, b, c, 殘差)。"""
    xy, h = np.asarray(xy, float).reshape(-1, 2), np.asarray(h, float).reshape(-1)
    M = np.c_[xy, np.ones(len(h))]
    coef, *_ = np.linalg.lstsq(M, h, rcond=None)
    return float(coef[0]), float(coef[1]), float(coef[2]), h - M @ coef


def analyze(points, repeat=None, invert=False):
    """points:[{"robot_xy": [x, y], "reading": r 或 None}, ...];repeat:第 1 點複測讀數。"""
    sgn = -1.0 if invert else 1.0
    ok = [p for p in points if p.get("reading") is not None]
    res = {"n": len(ok), "invert": invert}
    if len(ok) < 3:
        res.update(ok=False, msg=f"有讀數的點只有 {len(ok)} 個,至少要 3 個 (不共線) 才能算平面")
        return res
    xy = np.array([p["robot_xy"] for p in ok], float)
    h = sgn * np.array([p["reading"] for p in ok], float)
    h = h - h[0]                                            # 以第 1 個有讀數的點為 0
    if np.linalg.matrix_rank(np.c_[xy - xy.mean(0)]) < 2:
        res.update(ok=False, msg="量測點共線,算不出平面")
        return res
    a, b, c, r = fit_plane(xy, h)
    tilt = float(np.degrees(np.arctan(np.hypot(a, b))))
    plane = a * xy[:, 0] + b * xy[:, 1] + c
    res.update(ok=True, a=a, b=b, c=c, tilt_deg=tilt,
               per100_x=100 * a, per100_y=100 * b,
               downhill_deg=float(np.degrees(np.arctan2(-b, -a))) if np.hypot(a, b) > 1e-9 else None,
               span_mm=(xy.max(0) - xy.min(0)).tolist(),
               pv_mm=float(np.ptp(h)), plane_pv_mm=float(np.ptp(plane)),
               resid_rms=float(np.sqrt(np.mean(r ** 2))) if len(ok) > 3 else 0.0,
               resid_max=float(np.max(np.abs(r))) if len(ok) > 3 else 0.0,
               heights=[{"robot_xy": p["robot_xy"], "paper_xy": p.get("paper_xy"), "h": float(hh), "resid": float(rr)}
                        for p, hh, rr in zip(ok, h, r)])
    if repeat is not None and points and points[0].get("reading") is not None:
        res["repeat_diff"] = float(sgn * (repeat - points[0]["reading"]))
    return res


def summarize(res):
    if not res.get("ok"):
        return "無法分析:" + res.get("msg", "")
    L = [f"量了 {res['n']} 點,範圍 {res['span_mm'][0]:.0f} x {res['span_mm'][1]:.0f} mm (手臂 x、y)",
         f"紙面傾斜 {res['tilt_deg']:.3f}°:手臂 x 方向每 100 mm 高 {res['per100_x']:+.2f} mm、"
         f"y 方向每 100 mm 高 {res['per100_y']:+.2f} mm",
         f"量測點之間最高 - 最低 {res['pv_mm']:.2f} mm (平面本身造成 {res['plane_pv_mm']:.2f} mm)"]
    if res.get("downhill_deg") is not None:
        L.append(f"往低處的方向:手臂座標 {res['downhill_deg']:.0f}° (0° = +x,90° = +y)")
    if res["n"] > 3:
        L.append(f"扣掉傾斜後的不平 (翹 / 起泡):RMS {res['resid_rms']:.2f} mm、最大 {res['resid_max']:.2f} mm")
    if "repeat_diff" in res:
        L.append(f"第 1 點複測差 {res['repeat_diff']:+.2f} mm (重複性;大於 0.05 表示千分表夾持鬆動或手臂沒回到同高度)")
    pv = res["plane_pv_mm"]
    if pv < 0.3:
        L.append("判斷:紙面夠水平 (整張高低差 < 0.3 mm),描繪偏差不是紙面傾斜造成的")
    elif pv < 1.0:
        L.append("判斷:有一點傾斜 (0.3~1 mm),遠端的筆壓會不一樣;可以考慮描繪時依位置補高度")
    else:
        L.append("判斷:紙面明顯不水平 (> 1 mm),建議墊平或描繪時依位置補高度")
    for p in res["heights"]:
        L.append(f"  手臂 ({p['robot_xy'][0]:7.1f}, {p['robot_xy'][1]:7.1f})  高 {p['h']:+.2f}  殘差 {p['resid']:+.2f} mm")
    return "\n".join(L)


def heatmap(res, path):
    """量測點高度圖 (存成 png),網頁紀錄可以看。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hs = res["heights"]
    xy = np.array([p["robot_xy"] for p in hs])
    h = np.array([p["h"] for p in hs])
    fig, ax = plt.subplots(figsize=(6, 4.5), dpi=110)
    g = np.mgrid[xy[:, 0].min():xy[:, 0].max():40j, xy[:, 1].min():xy[:, 1].max():40j]
    zz = res["a"] * g[0] + res["b"] * g[1] + res["c"]
    cs = ax.contourf(g[1], g[0], zz, 12, cmap="coolwarm", alpha=0.6)
    fig.colorbar(cs, ax=ax, label="fitted height (mm)")
    ax.scatter(xy[:, 1], xy[:, 0], c="k", s=18)
    for (x, y), v in zip(xy, h):
        ax.annotate(f"{v:+.2f}", (y, x), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("robot y (mm)")
    ax.set_ylabel("robot x (mm)")
    ax.set_title(f"paper tilt {res['tilt_deg']:.3f} deg, plane P-V {res['plane_pv_mm']:.2f} mm")
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def store(res, run):
    keep = {k: res[k] for k in ("a", "b", "c", "tilt_deg", "per100_x", "per100_y", "plane_pv_mm", "resid_rms", "n",
                                "invert") if k in res}
    keep["heights"] = res["heights"]
    keep["note"] = "h = a·x + b·y + c (手臂 x、y mm;h 越大越高,相對第 1 點)"
    return CalibrationStore().save(NAME, keep, source_run=run, notes="千分表量紙面水平 (dial_level.py)")


def reanalyze(run_dir):
    meta, _ = load_run(run_dir)
    with open(os.path.join(run_dir, "data", "plan.json"), encoding="utf-8") as f:
        plan = json.load(f)
    return meta, plan, analyze(plan["points"], plan.get("repeat"), plan.get("invert", False))


def parse_reading(s):
    """回傳 ("value", float) / ("r"|"s"|"q", None) / (None, 錯誤訊息)。"""
    s = s.strip().lower().replace(",", ".")
    if s in ("r", "s", "q"):
        return s, None
    try:
        v = float(s)
    except ValueError:
        return None, "請輸入讀數 (mm,例如 4.37);r = 重量、s = 跳過、q = 結束"
    if not READ_RANGE[0] <= v <= READ_RANGE[1]:
        return None, f"讀數超出 {READ_RANGE[0]:g}~{READ_RANGE[1]:g} mm,請再確認"
    return "value", v


# ---------------- 主程式 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--loaded", action="store_true", help="千分表已經夾好 (不張開夾爪)")
    ap.add_argument("--grid", type=int, nargs=2, default=[3, 3], metavar=("COLS", "ROWS"))
    ap.add_argument("--margin", type=float, default=15.0, help="tag 內緣再往內縮 (mm)")
    ap.add_argument("--hop", type=float, default=15.0, help="點和點之間抬起多高 (mm,要大於測桿推入量)")
    ap.add_argument("--settle", type=float, default=0.8, help="下降後停幾秒再讀")
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--start-above", type=float, default=80.0, help="人工下降從筆尖接觸高度上方幾 mm 開始")
    ap.add_argument("--z-floor", type=float, default=None, help="人工下降最低 z (預設 筆尖接觸高度 - 80)")
    ap.add_argument("--invert", action="store_true", help="千分表往內推讀數變小時加這個")
    ap.add_argument("--no-repeat", action="store_true", help="最後不回第 1 點複測")
    ap.add_argument("--label", default="")
    ap.add_argument("--analyze", help="重新分析 runs\\<id>")
    args = ap.parse_args()
    if args.analyze:
        meta, plan, res = reanalyze(args.analyze)
        print(summarize(res))
        return
    if min(args.grid) < 1 or args.grid[0] * args.grid[1] < 3 or max(args.grid) > 6:
        sys.exit("--grid:每邊 1~6 點,總共至少 3 點")
    if not 5 <= args.hop <= 40:
        sys.exit("--hop 需在 5~40 mm")

    from paper_frame import PaperFrame
    from pen_calibrate import LAYOUT, safe_region
    try:
        cal = CalibrationStore().load_latest("pen_paper")
    except FileNotFoundError:
        sys.exit("沒有護貝紙校正 (pen_sheet_calib.py),先做那個 (要用它把紙面位置換成手臂座標)")
    cd = cal["data"]
    A, t, z_touch0 = np.array(cd["A"], float), np.array(cd["t"], float), float(cd["z_touch"])
    layout = os.path.join(HERE, "print", cd.get("layout") or os.path.basename(LAYOUT))
    if not os.path.exists(layout):
        layout = LAYOUT
    pf = PaperFrame(layout=layout)
    P = grid_points(safe_region(pf, args.margin), *args.grid)
    XY = [A @ np.array(p) + t for p in P]
    z_floor = args.z_floor if args.z_floor is not None else z_touch0 - 80.0
    print(f"護貝紙校正 {os.path.basename(str(cal.get('source_run')))}:筆尖接觸 z {z_touch0:.2f}")
    print(f"量測點 {args.grid[0]} x {args.grid[1]} = {len(P)} 點 (蛇形順序){',最後回第 1 點複測' if not args.no_repeat else ''}:")
    for i, (p, q) in enumerate(zip(P, XY)):
        print(f"  {i + 1}: 紙面 ({p[0]:6.1f}, {p[1]:6.1f}) mm -> 手臂 ({q[0]:7.1f}, {q[1]:7.1f})")
    if not args.go:
        print("\n(dry-run) 沒有移動手臂。加 --go 執行 (紙上不要放工件,夾爪夾千分表、測桿朝下)")
        return

    from pymodbus.client import ModbusTcpClient
    import warp_pick as wp
    from drv_modbus import send, request
    from pen_calibrate import Arm, MOVE_ERRORS, Paused, ask, MAX_SPEED
    from pen_quick_calib import Quit, point_menu
    if not 1 <= args.speed <= MAX_SPEED:
        sys.exit(f"速度需在 1~{MAX_SPEED}")
    calib = wp.load_calibration()
    home = calib["home"]
    ori0 = list(cd.get("orientation") or home[3:])
    z_safe = min(home[2], calib["drop"][2])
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

    plan = {"pen_paper_run": cal.get("source_run"), "z_touch_pen": z_touch0, "grid": args.grid, "invert": args.invert,
            "points": [{"index": i, "paper_xy": list(p), "robot_xy": [float(q[0]), float(q[1])], "reading": None}
                       for i, (p, q) in enumerate(zip(P, XY))], "repeat": None, "z_meas": None}
    with RunLog("dial_level", label=args.label, params=dict(vars(args), z_safe=z_safe, z_floor=z_floor)) as log:
        log.add_input(layout)
        log.event("tcp", pose=tcp, flag=flag)
        arm = Arm(c, log, ori0, args.speed)

        def save_plan():
            log.save_json("plan", plan)

        def read_here(label):
            """停好後問讀數。回傳 float / "r" / "s";q -> Quit。"""
            time.sleep(args.settle)
            while True:
                kind, v = parse_reading(ask(f"  {label} 讀數 (mm) > "))
                if kind is None:
                    print("   ", v)
                    continue
                if kind == "q":
                    raise Quit("使用者結束")
                return v if kind == "value" else kind

        def finish_home():
            arm.lift_to(z_safe)
            arm.move(*home[:3], mov=send.MovP, ori=home[3:])

        def report(status, extra=None):
            res = analyze(plan["points"], plan.get("repeat"), args.invert)
            print("\n" + summarize(res))
            save_plan()
            if res.get("ok"):
                img = os.path.join(log.path, "images", "paper_level.png")
                os.makedirs(os.path.dirname(img), exist_ok=True)
                try:
                    heatmap(res, img)
                except Exception as e:     # noqa: BLE001 - 畫圖失敗不影響結果
                    print("(高度圖沒畫成:", e, ")")
                print("已存紙面水平紀錄:", store(res, log.path))
            log.save_json("result", res)
            log.finish(status, dict({k: res.get(k) for k in ("tilt_deg", "plane_pv_mm", "resid_rms", "n")}, **(extra or {})))

        print("\n[Ctrl+C = 停止並回 home] [移動中 空白/Esc/p = 停止並選單]")
        try:
            x, y = plan["points"][0]["robot_xy"]
            ask("\n確認紙上沒有工件、手放急停旁後按 Enter:移到第 1 點上方安全高度 ")
            arm.move(x, y, z_safe, mov=send.MovP)
            # 12-09:預設當作千分表已經夾好 (直接張開夾爪的話,夾著的千分表會掉下去);要換才輸入 o
            if not args.loaded and ask("千分表已經夾在夾爪上了嗎? Enter = 已夾好 / o = 張開夾爪重新放 > ").strip().lower() == "o":
                ask("要張開夾爪了:請先用手扶住千分表,好了按 Enter ")
                arm.grip(close=False)
                ask("把千分表放進夾爪 (測桿朝下、垂直),扶好後按 Enter ")
                for s in (3, 2, 1):
                    print(f"  {s} ... 手離開夾爪")
                    time.sleep(1)
                arm.grip(close=True)
            z = min(z_safe, z_touch0 + args.start_above)
            print(f"\n=== 第 1 點:人工下降 (目前會先到 z {z:.1f},千分表比筆長很多的話,先用 u 確認不會撞) ===")
            print("  Enter = 往下一步  數字 (如 5 / 0.5) = 改步距並往下  u = 往上一步")
            print("  c = 測桿已碰到紙、讀數在行程中間 (建議推入 3~6 mm)  q = 結束")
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
            plan["z_meas"] = z_meas = z
            log.event("z_meas", z=z_meas)
            print(f"量測高度 z {z_meas:.2f} (所有點都降到這個高度);點和點之間抬 {args.hop:g} mm")
            if args.hop < 8:
                print("  注意:抬起高度小,測桿推入量要小於它")
            v = read_here("第 1 點")
            while v == "r":
                arm.move(x, y, z_meas + args.hop)
                arm.move(x, y, z_meas)
                v = read_here("第 1 點 (重量)")
            plan["points"][0]["reading"] = None if v == "s" else v
            save_plan()
            k = 1
            while k < len(plan["points"]):
                p = plan["points"][k]
                try:
                    arm.move(x, y, z_meas + args.hop)
                    x, y = p["robot_xy"]
                    arm.move(x, y, z_meas + args.hop)
                    arm.move(x, y, z_meas, speed=max(1, min(args.speed, 8)))
                    v = read_here(f"第 {k + 1} 點")
                    if v == "r":
                        continue
                    p["reading"] = None if v == "s" else v
                    log.event("reading", index=k, robot_xy=p["robot_xy"], reading=p["reading"])
                    save_plan()
                except (Paused, KeyboardInterrupt) as e:
                    if isinstance(e, KeyboardInterrupt) or str(e) == "ctrl_c":
                        if isinstance(e, KeyboardInterrupt):
                            arm.stop_and_check("ctrl_c")
                        raise Quit("Ctrl+C")
                    ch = point_menu(arm, "回 home 用已量的點分析")
                    if ch == "r":
                        continue
                    if ch == "s":
                        k += 1
                        continue
                    if ch == "q":
                        raise Quit("使用者結束")
                    break
                k += 1
            if not args.no_repeat and plan["points"][0]["reading"] is not None:
                arm.move(x, y, z_meas + args.hop)
                x, y = plan["points"][0]["robot_xy"]
                arm.move(x, y, z_meas + args.hop)
                arm.move(x, y, z_meas, speed=max(1, min(args.speed, 8)))
                v = read_here("第 1 點複測")
                plan["repeat"] = v if isinstance(v, float) else None
            finish_home()
        except (Quit, Paused, KeyboardInterrupt) + MOVE_ERRORS as e:
            print("\n結束:", e, "-> 垂直抬起回 home")
            try:
                finish_home()
            except (Paused, KeyboardInterrupt) + MOVE_ERRORS:
                print("已停止,手臂停在目前位置 (之後用 python go_home.py)")
            report("aborted", {"reason": str(e)})
            c.close()
            return
        report("ok")
    c.close()


if __name__ == "__main__":
    main()

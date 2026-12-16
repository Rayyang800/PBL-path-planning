# -*- coding: utf-8 -*-
"""
罐頭底面筆跡:單獨檢查 (不畫線)。

紙上已經畫好的線,離罐壁很近時罐頭頂蓋會擋住正上方的相機 (12-16 離罐壁 3.5 mm:正上方完全看不到)。
相機朝正下方、在快速掃描的高度,平移到罐頭四周 (離圓心 60 mm) 各拍一張;每張只用朝向相機那側 ±50°,合併成一整圈。
沒有描繪前的照片 -> 用紅色程度直接找筆跡 (紙是白的;只看罐壁外側,罐頭本身不在範圍內)。

  python circle_check.py                 # 預覽:印出拍照位置,不動手臂
  python circle_check.py --go            # 實際拍照分析
  --offset 3.5                           # 線預期離罐壁幾 mm (預設 = 最新一次底面描繪的設定)
罐頭圓心 / 外緣:用最新一次底面描繪的量測 (快速掃描 + 彩色邊緣修正);home 照片和當時的 home 照片差超過 1.5 mm (罐頭被動過) 就改用 home 量的。
Ctrl+C:回 home。不記錄回授。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

import circle_rim
import scan3d
from circle_trace import (CHECK_HALF, CHECK_RADIUS, HERE, analyze_circle, merge_checks, summarize_check)
import ridge_check
from run_log import RunLog, CalibrationStore


def latest_bottom_plan():
    for d in sorted(glob.glob(os.path.join(HERE, "runs", "*_circle_trace")), reverse=True):
        try:
            with open(os.path.join(d, "data", "plan.json"), encoding="utf-8") as f:
                pl = json.load(f)
        except (OSError, ValueError):
            continue
        if pl.get("target") == "bottom":
            return d, pl
    return None, None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--go", action="store_true", help="實際移動手臂拍照 (沒有 = 只預覽)")
    ap.add_argument("--offset", type=float, default=None, help="線預期離罐壁 mm (預設 = 最新一次底面描繪)")
    ap.add_argument("--radius", type=float, default=CHECK_RADIUS, help="相機中心離圓心 mm")
    ap.add_argument("--speed", type=int, default=10)
    ap.add_argument("--layout", default=scan3d.LAYOUT)
    ap.add_argument("--label", default="")
    args = ap.parse_args()
    if not 40.0 <= args.radius <= 100.0:
        ap.error("--radius 需在 40~100 mm")
    # plan_views 要的參數 (和 circle_trace 的快速掃描一樣)
    args.cam_h, args.clearance, args.min_range, args.max_travel, args.n_ring = 380.0, 30.0, 230.0, 150.0, 0

    from pymodbus.client import ModbusTcpClient
    import warp_pick as wp
    from drv_modbus import send, request
    from rs_capture import RSCamera
    from pen_calibrate import Arm, MOVE_ERRORS, Paused, ask

    with open(args.layout, encoding="utf-8") as f:
        layout = json.load(f)
    W, H = layout["paper_mm"]
    cal = CalibrationStore().load_latest("pen_paper")
    A, tcal, z_touch = np.array(cal["data"]["A"]), np.array(cal["data"]["t"]), cal["data"].get("z_touch")
    calib = wp.load_calibration()
    home = calib["home"]
    run_dir, pl = latest_bottom_plan()
    if pl is not None:
        print(f"最新一次底面描繪:{os.path.basename(run_dir)} (離罐壁 {pl.get('bottom_offset')} mm、傾斜 {pl.get('tilt_deg')}°)")
    offset = args.offset if args.offset is not None else float((pl or {}).get("bottom_offset") or 3.5)

    c = ModbusTcpClient(host=wp.ROBOT_IP, port=502, timeout=3)
    if not c.connect():
        sys.exit("連線手臂失敗")
    tcp = request.Get_TCP_Pose(c)
    ok, dpos, dang = wp.check_home(calib, tcp)
    flag = request.Get_Pose_Flag(c)
    if not ok:
        sys.exit(f"手臂不在 home (差 {dpos:.1f} mm、{dang:.1f} 度),先回 home")
    if flag != 1:
        sys.exit("旗標不是 1,請先在教導器清除警報")

    cam = RSCamera()
    info = cam.info()
    K = scan3d.K_of(info["color_intrinsics"])
    snap, mm = scan3d.capture(cam, info, 10)
    hp = scan3d.tag_pose(snap["color"], layout, K)
    if hp is None or hp["n_tags"] < 4:
        cam.close()
        sys.exit("home 要看到校正紙 4 個 tag")
    xy0, h0, _, _, obj = scan3d.process_views([{"name": "home", "color": snap["color"], "mm": mm, "K": K, "pose": hp,
                                                "pose_source": "tags"}], layout)
    rim0 = circle_rim.extract_rim(xy0, h0) if obj is not None else None
    if rim0 is None:
        cam.close()
        sys.exit("home 照片找不到罐頭")
    rim, rim_src = rim0, "home 照片"
    if pl is not None:
        # 12-16:home 一張量的圓心和快速掃描差約 4 mm (每次都一樣的系統誤差) -> 罐頭有沒有動,要比 home 對 home
        ref = pl.get("rim_home") or pl["rim"]
        d = float(np.hypot(*(np.asarray(ref["center"]) - np.asarray(rim0["center"]))))
        if d <= 1.5:
            rim, rim_src = pl["rim"], f"最新一次描繪的量測 (home 照片和當時差 {d:.1f} mm)"
        else:
            print(f"  !!! 罐頭和最新一次描繪時的位置差 {d:.1f} mm (被移動過?),改用 home 照片量的圓心 / 外緣 (較不準)")
    r_line = rim["r_outer"] + offset
    print(f"罐頭圓心 ({rim['center'][0]:.1f}, {rim['center'][1]:.1f})、外緣半徑 {rim['r_outer']:.2f} mm ({rim_src});"
          f"線預期在離罐壁 {offset:g} mm (半徑 {r_line:.2f})")
    obj_plan = dict(obj, h_max=max(obj["h_max"], rim0["h_max_mm"]) * 1.15 + 5.0)
    n = 4
    tg = [(f"chk{k}", np.asarray(rim["center"], float) + args.radius * np.array([np.cos(np.radians(90.0 * k)),
                                                                                 np.sin(np.radians(90.0 * k))]))
          for k in range(n)]
    views, vinfo = scan3d.plan_views(obj_plan, hp, tcp, A, tcal, z_touch, args, (W, H), targets=tg)
    for n_ in vinfo["notes"]:
        if "周圍視角半徑" not in n_:
            print("  注意:", n_)
    print(f"拍照位置 {len(views)} 個:相機離紙 {vinfo['cam_h_scan']:.0f} mm、朝正下方,筆尖比罐頭高 "
          f"{vinfo['pen_clearance_over_object']:.0f} mm")
    for v in views:
        print(f"  {v['name']}:看方位 {90.0 * int(v['name'][3:]):.0f}° 那側,TCP ({v['tcp'][0]:.1f}, {v['tcp'][1]:.1f}, {v['tcp'][2]:.1f})")
    if not args.go:
        cam.close()
        c.close()
        print("\n(預覽) 沒有移動手臂。確認後按「執行」")
        return

    with RunLog("circle_check", label=args.label, params=vars(args)) as log:
        log.add_input(args.layout)
        log.save_snapshot("home", snap, info)
        log.save_json("rim", dict(rim, source=rim_src, offset_mm=offset, plan_run=run_dir))
        arm = Arm(c, log, home[3:], args.speed)
        status, res = "failed", {}
        try:
            ask("\n確認手放急停旁,按 Enter:手臂在罐頭上方的高度平移到四周拍照 (不傾斜、不下降) ")
            parts = []
            for v in views:
                arm.move(*v["tcp"], ori=home[3:])
                s_, _ = scan3d.capture(cam, info, 3)
                log.save_snapshot(v["name"], s_, info)
                az = 90.0 * int(v["name"][3:])
                r_, ov = analyze_circle(None, s_["color"], layout, K, rim["center"], r_line, 0.0, corridor=8.0,
                                        r_min=rim["r_outer"] + 0.3, arc=(az, CHECK_HALF))
                parts.append((r_, az))
                pa = scan3d.tag_pose(s_["color"], layout, K)
                if pa is not None:
                    P = circle_rim.circle_path(rim["center"], r_line, 0.0, 2.0, overlap_deg=0)
                    log.save_image(f"check_{v['name']}.jpg", ridge_check.crop_around(ov, ridge_check.project(pa, K, P)))
                print(f"  {v['name']} (方位 {az:.0f}° ±{CHECK_HALF:g}°):"
                      + (f"涵蓋 {min(1.0, r_['coverage'] * 360.0 / (2 * CHECK_HALF)) * 100:.0f}% (這側)、徑向 {r_['radial_bias_mm']:+.2f} mm"
                         if r_.get("ok") else f"無法量測 ({r_.get('reason')})"))
            arm.move(*home[:3], ori=home[3:])
            mg = merge_checks(parts, rim["center"], r_line)
            log.save_json("circle_check", dict(mg, offset_mm=offset, r_outer=rim["r_outer"]))
            print("\n" + summarize_check(mg))
            if mg.get("ok"):
                prof = np.array(mg["profile"], float)
                wall = offset + prof[:, 1]
                print(f"  線離罐壁 (線中心):平均 {np.mean(wall):.2f} mm、最近 {np.min(wall):.2f} mm (方位 {prof[np.argmin(wall), 0]:.0f}°)、"
                      f"最遠 {np.max(wall):.2f} mm (方位 {prof[np.argmax(wall), 0]:.0f}°)")
                missing = [a for a in np.arange(-177.5, 180, 5) if not np.any(np.isclose(prof[:, 0], a, atol=0.6))]
                if missing:
                    print(f"  沒看到筆跡的方位 ({len(missing)} 段 x 5°):{', '.join(f'{a:.0f}' for a in missing[:24])}"
                          + (" ..." if len(missing) > 24 else ""))
                res = {k: mg.get(k) for k in ("coverage", "mean_abs_dev_mm", "p90_abs_dev_mm", "max_abs_dev_mm", "radial_bias_mm")}
                res.update(wall_mean_mm=float(np.mean(wall)), wall_min_mm=float(np.min(wall)), wall_max_mm=float(np.max(wall)))
            status = "ok"
        except (Paused, KeyboardInterrupt) + MOVE_ERRORS as e:
            status, res = "aborted", {"reason": str(e)}
            print("\n停止:", e, "-> 回 home")
            try:
                arm.move(*home[:3], ori=home[3:])
            except (Paused, KeyboardInterrupt) + MOVE_ERRORS:
                print("已停止,手臂停在目前位置 (之後用回 home)")
        except send.CommandIgnored as e:
            status, res = "aborted", {"reason": str(e)}
            arm.stop_and_check("check_ignored")
            print("\n手臂沒有走到:", e)
        cam.close()
        c.close()
        log.finish(status, res)
        print("紀錄:", log.path)


if __name__ == "__main__":
    main()

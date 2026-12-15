# -*- coding: utf-8 -*-
"""
筆跡回饋 -> 筆尖水平偏移 (紙面座標 mm) 的學習與修正。

每次描繪後的筆跡分析 (ridge_check / circle_trace) 會量到「筆跡相對幾何目標」的偏移:
  - 脊線:只知道垂直脊線方向的偏移 (n · o = b)
  - 圓:  筆跡圓心相對目標圓心的 2D 偏移 (兩個方向都有)
把最近幾筆一起做最小平方,得到筆尖的系統偏移 o;下次描繪時路徑先減掉 o,筆跡就會落在目標上。
11-18 實測:脊線 3 次都往同一側偏 0.66~1.06 mm、罐頭圓心偏 (+0.8, +0.9) mm (扣掉深度圓心誤差後) -> 筆尖校正有約 1 mm 固定偏移。

紀錄存在 calibrations/pen_xy_offset/ (每筆:n 方向、b 量到的偏移 (已加回當時套用的修正)、來源)。

12-05 回授修正擴充 (網頁「回授修正」開關 = 各任務的 --no-pen-offset):
  - match:只用條件相同的紀錄。罐頭底面 (傾斜) 的偏差含筆長、筆尖側向位置的誤差,
    所以用 kind "circle_bottom" 另外學,而且傾斜角、筆長、筆尖校正版本都要一樣才用。
  - 圓的「半徑」也回授 (calibrations/circle_radial/):筆跡整圈往內 / 往外 (徑向平均偏差) -> 下次描繪半徑反向修正。
    12-02 14:50 底面實測筆跡整圈往罐壁偏 3.24 mm (筆長誤差 × sin 傾角),這個量用一次就能補回去。
    記錄的是「沒修正時」的偏差 e (量到的 - 當時套用的修正),所以不會越修越歪;取最近幾筆的中位數。
"""
import json

import numpy as np

from run_log import CalibrationStore

NAME = "pen_xy_offset"
RADIAL = "circle_radial"
SHAPE = "circle_shape"
MAX_SHAPE = 3.0        # 橢圓 (2 次諧波) 修正振幅上限 (mm)
SHAPE_MIN_COV = 0.8    # 筆跡涵蓋這麼多才記錄形狀 (缺一段時 2 次諧波會被帶歪)
MAX_ABS = 3.0          # 超過 3 mm 的修正不信 (可能是目標本身找錯)
MAX_RADIAL = 5.0       # 半徑修正上限 (mm)
BASE_CALIB = "pen_paper"   # 12-09:回饋只用這個校正「最新一版之後」的紀錄


def _since():
    """最新筆尖-紙面校正的時間 (ISO 字串);沒有就 None。
    12-09 實測:今天 05:48 重做筆尖校正後,縫合兩次都偏 +1.5 / +2.1 mm,但回饋把 11-25 (舊校正) 的紀錄一起平均,
    只修了 0.05 mm。重新校正後舊紀錄量的是另一組誤差,不能混用。"""
    try:
        return CalibrationStore().load_latest(BASE_CALIB).get("created")
    except (OSError, ValueError, FileNotFoundError):
        return None


def _iter_records(name):
    """新到舊,只回傳最新筆尖校正之後的紀錄 data。"""
    since = _since()
    for p_ in reversed(CalibrationStore().history(name)):
        try:
            with open(p_, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        if since and str(rec.get("created", "")) < since:
            break                              # history 依時間排序,再往前都更舊
        if "data" in rec:
            yield rec["data"]


def _matches(d, match):
    """紀錄 d 的條件和 match 一樣 (數字差 < 0.51 視為一樣;match 沒有的鍵不管)。"""
    for k, v in (match or {}).items():
        w = d.get(k)
        if isinstance(v, (int, float)) and isinstance(w, (int, float)):
            if abs(float(v) - float(w)) > 0.51:
                return False
        elif w != v:
            return False
    return True


def record(n_list, b_list, applied, kind, run=None, extra=None):
    """n_list: 方向 (k,2);b_list: 量到的筆跡偏移 (k,) (相對幾何目標,當時已套用 applied 修正)。"""
    applied = np.asarray(applied if applied is not None else [0.0, 0.0], float)
    n = np.asarray(n_list, float).reshape(-1, 2)
    b = np.asarray(b_list, float).reshape(-1) + n @ applied          # 換成「沒修正時」的偏移
    if np.any(np.abs(b) > MAX_ABS):
        return False
    CalibrationStore().save(NAME, {"n": n.tolist(), "b": b.tolist(), "kind": kind, **(extra or {})}, source_run=run,
                            notes="筆跡回饋分析自動記錄")
    return True


def learned(kind=None, n_last=8, match=None):
    """回傳 (o (2,), 說明, 筆數)。資料不夠 (某方向沒有約束) 時該方向給 0。
    kind:只用同一種工件的紀錄 ("ridge" / "seam" / "circle")。11-25:同一個紙面方向上,縫合的偏差是 -1.1 mm、
    脊線是 +0.9 mm,方向相反 -> 不是單純的筆尖偏移,而是每種工件各自的系統偏差 (量測基準不同);
    混在一起平均時,脊線學到的修正把縫合多推了約 0.9 mm。"""
    N, B, k = [], [], 0
    for d in _iter_records(NAME):
        if kind is not None and d.get("kind") != kind:
            continue
        if not _matches(d, match):
            continue
        N += d["n"]
        B += d["b"]
        k += 1
        if k >= n_last:
            break
    if not N:
        return np.zeros(2), "最新筆尖校正之後還沒有這種工件的回饋紀錄,不修正", 0
    N, B = np.array(N), np.array(B)
    # rcond 0.3:只有一個方向有資料時 (直線工件),另一個方向的奇異值很小,直接當 0,
    # 只沿有資料的方向修正;不然 n 的微小分量會把另一個方向放大成好幾 mm
    o, *_ = np.linalg.lstsq(N, B, rcond=0.3)
    sv = np.linalg.svd(N, compute_uv=False)
    if len(sv) < 2 or sv[-1] < 0.3 * sv[0]:
        # 只有一個方向的資料 (例如只有脊線):只修那個方向 (最小範數解本來就是這樣)
        note = f"最近 {k} 筆{kind or ''}回饋 (只有一個方向有資料)"
    else:
        note = f"最近 {k} 筆{kind or ''}回饋"
    if np.linalg.norm(o) > MAX_ABS:
        return np.zeros(2), "回饋算出的偏移太大,不修正", k
    return o, note, k


# ---------------- 圓的半徑回授 ----------------
def record_radial(measured, applied, kind, cond=None, run=None, extra=None):
    """measured:筆跡相對「目標圓」的徑向平均偏差 (正 = 偏外);applied:當時描繪半徑加了多少修正。
    存「沒修正時」的偏差 e = measured - applied。"""
    e = float(measured) - float(applied or 0.0)
    if not np.isfinite(e) or abs(e) > MAX_RADIAL:
        return False
    CalibrationStore().save(RADIAL, {"e": e, "kind": kind, **(cond or {}), **(extra or {})}, source_run=run,
                            notes="筆跡回饋:圓的徑向偏差 (沒修正時);下次描繪半徑 -= 中位數")
    return True


def learned_radial(kind, cond=None, n_last=5):
    """回傳 (半徑修正 dr, 說明, 筆數)。dr 要加到描繪半徑上 (= -最近幾筆 e 的中位數)。"""
    es = []
    for d in _iter_records(RADIAL):
        if d.get("kind") != kind or not _matches(d, cond):
            continue
        es.append(float(d["e"]))
        if len(es) >= n_last:
            break
    if not es:
        return 0.0, "最新筆尖校正之後沒有條件相同的半徑回饋紀錄,不修正", 0
    dr = -float(np.median(es))
    if abs(dr) > MAX_RADIAL:
        return 0.0, "半徑回饋太大,不修正", len(es)
    return dr, f"最近 {len(es)} 筆{kind}半徑回饋 (筆跡平均{'往內' if dr > 0 else '往外'} {abs(dr):.2f} mm)", len(es)


# ---------------- 圓的形狀 (依角度修正半徑) 回授 ----------------
# 12-16 罐頭底面 (傾斜 15°) 兩次:筆跡相對目標圓除了整圈內外、圓心偏,還有一個橢圓 (2 次諧波)
# 1.32 mm 長軸 -8° / 1.28 mm 長軸 -6°,大小方向幾乎一樣 -> 可重複,下次依角度反向補。
# 控制器自己記錄的筆尖軌跡是正圓 (誤差 0.1 mm),所以來源在手臂傾斜姿態的絕對定位或筆本身,不是路徑規劃。
def harmonics(profile):
    """profile:[[角度 (度), 徑向偏差 mm, 像素數], ...] (circle_trace 筆跡分析)。
    回傳 dict(mean, c1, s1, c2, s2, resid);偏差 ≈ mean + c1 cos a + s1 sin a + c2 cos 2a + s2 sin 2a。"""
    pr = np.asarray(profile, float)
    if pr.ndim != 2 or len(pr) < 12:
        return None
    t = np.radians(pr[:, 0])
    M = np.c_[np.ones_like(t), np.cos(t), np.sin(t), np.cos(2 * t), np.sin(2 * t)]
    c, *_ = np.linalg.lstsq(M, pr[:, 1], rcond=None)
    return {"mean": float(c[0]), "c1": float(c[1]), "s1": float(c[2]), "c2": float(c[3]), "s2": float(c[4]),
            "resid": float(np.std(pr[:, 1] - M @ c))}


def describe_shape(c2, s2):
    amp = float(np.hypot(c2, s2))
    axis = float(np.degrees(np.arctan2(s2, c2)) / 2.0)          # 往外最多的方向 (長軸)
    return amp, axis


def record_shape(measured, applied, kind, cond=None, run=None, extra=None):
    """measured / applied:(c2, s2)。存「沒修正時」的形狀 = 量到的 - 當時路徑已加的。"""
    u = np.asarray(measured, float) - np.asarray(applied if applied is not None else (0.0, 0.0), float)
    if not np.all(np.isfinite(u)) or np.hypot(*u) > MAX_SHAPE:
        return False
    CalibrationStore().save(SHAPE, {"c2": float(u[0]), "s2": float(u[1]), "kind": kind, **(cond or {}), **(extra or {})},
                            source_run=run, notes="筆跡回饋:圓的橢圓形狀 (2 次諧波,沒修正時);下次半徑依角度 -= c2 cos2a + s2 sin2a")
    return True


def learned_shape(kind, cond=None, n_last=5):
    """回傳 ((c2, s2) 要加到路徑半徑的修正, 說明, 筆數)。修正 = -最近幾筆的中位數 (c2、s2 各自)。"""
    cs = []
    for d in _iter_records(SHAPE):
        if d.get("kind") != kind or not _matches(d, cond):
            continue
        cs.append((float(d["c2"]), float(d["s2"])))
        if len(cs) >= n_last:
            break
    if not cs:
        return (0.0, 0.0), "最新筆尖校正之後沒有條件相同的形狀回饋紀錄,不修正", 0
    med = np.median(np.array(cs), axis=0)
    if np.hypot(*med) > MAX_SHAPE:
        return (0.0, 0.0), "形狀回饋太大,不修正", len(cs)
    amp, axis = describe_shape(*med)
    return (float(-med[0]), float(-med[1])), f"最近 {len(cs)} 筆{kind}形狀回饋 (橢圓 {amp:.2f} mm、長軸 {axis:.0f}°)", len(cs)

"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
let VIEW = "color", CFG = null, WORKPIECES = {}, TASKS = {}, LAST_STATUS = null;

function toast(msg, ms = 2600) {
  const t = $("#toast"); t.textContent = msg; t.classList.add("show");
  clearTimeout(toast._h); toast._h = setTimeout(() => t.classList.remove("show"), ms);
}
async function api(path, body) {
  const opt = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok || j.ok === false) throw new Error(j.error || r.statusText);
  return j;
}
const fmt = (v, d = 1) => (v === null || v === undefined || v === "") ? "—" : (typeof v === "number" ? v.toFixed(d) : String(v));
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function badge(el, text, cls) { el.textContent = text; el.className = "badge " + (cls || ""); }
function kv(el, rows) { el.innerHTML = rows.map(([k, v]) => `<div class="k">${esc(k)}</div><div class="v">${v}</div>`).join(""); }
function ago(iso) {
  if (!iso) return "—";
  const s = (Date.now() - new Date(iso).getTime()) / 1000;
  if (s < 90) return `${Math.round(s)} 秒前`; if (s < 5400) return `${Math.round(s / 60)} 分前`;
  if (s < 172800) return `${Math.round(s / 3600)} 小時前`; return `${Math.round(s / 86400)} 天前`;
}

// ---------------- 影像 ----------------
function setView(v) {
  VIEW = v;
  $$("#view-tabs button").forEach(b => b.classList.toggle("active", b.dataset.view === v));
  $("#video").src = `/stream.mjpg?view=${v}&overlay=${$("#chk-overlay").checked ? 1 : 0}&t=${Date.now()}`;
}
$$("#view-tabs button").forEach(b => b.onclick = () => setView(b.dataset.view));
$("#chk-overlay").onchange = () => setView(VIEW);
$("#video").onerror = () => setTimeout(() => setView(VIEW), 2000);

// ---------------- 狀態 ----------------
async function pollStatus() {
  try {
    const s = await api("/api/status");
    LAST_STATUS = s;
    renderStatus(s);
  } catch (e) {
    badge($("#b-robot"), "伺服器離線", "bad");
  }
  setTimeout(pollStatus, 1000);
}
function renderStatus(s) {
  const r = s.robot || {};
  if (r.ok) {
    const flagTxt = r.flag === 1 ? "1 (可接受指令)" : `${r.flag} (忙碌或異常)`;
    badge($("#b-robot"), `手臂 ${r.flag === 1 ? "待命" : "旗標 " + r.flag}${r.at_home ? " · home" : ""}`, r.flag === 1 ? "ok" : "warn");
    $("#robot-msg").textContent = r.msg;
    const p = r.pose || [];
    kv($("#robot-kv"), [
      ["位置 (mm)", p.slice(0, 3).map(v => v.toFixed(1)).join(", ")],
      ["姿態 (度)", p.slice(3).map(v => v.toFixed(1)).join(", ")],
      ["旗標 0x031F", flagTxt],
      ["離 home", r.home_dpos !== undefined ? `${r.home_dpos} mm / ${r.home_dang}°${r.at_home ? " ✓" : ""}` : "—"],
      ["夾爪 (0x02FE)", `${esc(r.gripper)} (${r.do})`],
    ]);
  } else {
    badge($("#b-robot"), "手臂 " + (s.task.running ? "任務中" : "離線"), s.task.running ? "warn" : "bad");
    $("#robot-msg").textContent = r.msg || "";
    kv($("#robot-kv"), [["狀態", esc(r.msg || "—")]]);
  }
  const c = s.camera || {};
  badge($("#b-camera"), `相機 ${c.state}${c.fps ? " · " + c.fps + " fps" : ""}`, c.state === "串流中" ? "ok" : (c.state.startsWith("已釋放") ? "warn" : "bad"));
  const pp = s.paper || {};
  badge($("#b-paper"), pp.ok ? `校正紙 4/4 · ${fmt(pp.rms_mm, 2)} mm` : "校正紙 未完整", pp.ok ? "ok" : "warn");
  $("#paper-line").textContent = `${pp.desc || "—"}${pp.aruco && pp.aruco.length ? "  |  舊 ArUco: " + pp.aruco.join(", ") : ""}` +
    (c.info ? `  |  ${c.info.name || ""} ${c.info.serial || ""} USB ${c.info.usb || ""}` : "");
  const t = s.task || {};
  if (t.running) {
    badge($("#b-task"), "任務:" + t.current.label + " (" + t.current.mode + ")", "warn");
    $("#task-box").innerHTML = `<b>${esc(t.current.label)}</b> (${esc(t.current.mode)}) · PID ${t.current.pid} · 已執行 ${Math.round(s.time - t.current.started)} 秒
      <pre class="cmd">${esc(t.current.cmdline)}</pre>`;
  } else {
    badge($("#b-task"), "任務 無", "");
    $("#task-box").innerHTML = t.last ? `上一個:<b>${esc(t.last.label)}</b> (${esc(t.last.mode)}),結束碼 ${t.last.exit_code}` +
      (t.last.run ? ` · 紀錄 <a href="#" data-run="${esc(t.last.run)}">${esc(t.last.run)}</a>` : "") : "沒有任務在執行";
  }
  renderKeybar(t);
  $$("[data-launch]").forEach(b => b.disabled = !!t.running);
  $$("[data-grip]").forEach(b => b.disabled = !!t.running || !r.ok);
  $("#btn-kill").disabled = !t.running;
  renderCalib(s.calib || {});
  renderWork(s.work || {});
}
function renderWork(w) {
  $("#work-age").textContent = w.t ? `${Math.max(0, Math.round(Date.now() / 1000 - w.t))} 秒前更新` : "";
  if (!w.ok) { kv($("#work-kv"), [["狀態", esc(w.msg || "—")]]); return; }
  const rows = [];
  if (w.t_raw_mm != null) {
    const set = w.board_h_setting, corr = w.t_corrected_mm, diff = corr - set;
    rows.push(["板厚 (深度)", `原始 ${fmt(w.t_raw_mm, 2)} + 材質修正 ${fmt(w.depth_bias_mm, 1)} = <b>${fmt(corr, 2)} mm</b>`],
      ["設定板厚", `${fmt(set, 1)} mm ${Math.abs(diff) <= 1 ? "✓ 一致" : `<span class="warn-txt">差 ${diff > 0 ? "+" : ""}${diff.toFixed(1)} mm</span>`}`]);
  }
  rows.push(["工件大小", w.board_size_mm ? w.board_size_mm.map(v => v.toFixed(0)).join(" × ") + " mm" : "—"]);
  const cs = w.color_seam || {}, ds = w.depth_seam || {};
  rows.push(["影像縫", cs.ok ? `✓ ${cs.mode === "touching" ? "貼合" : "白紙縫"},長 ${fmt(cs.length_mm, 0)} mm` : `✗ ${esc(cs.reason || "")}`],
    ["深度縫", ds.ok ? `✓ 凹陷 ${fmt(ds.dip_mm, 2)} mm,長 ${fmt(ds.length_mm, 0)} mm` : `✗ ${esc(ds.reason || "")}`]);
  if (w.seam_diff) rows.push(["兩者差", `側向 ${w.seam_diff.offset_mm >= 0 ? "+" : ""}${w.seam_diff.offset_mm.toFixed(2)} mm、夾角 ${w.seam_diff.angle_deg.toFixed(1)}° `
    + (w.seam_diff.agree ? "✓ 一致" : `<span class="warn-txt">不一致,看畫面確認</span>`)]);
  rows.push(["紙面深度雜訊", `${fmt(w.paper_rms_mm, 2)} mm`]);
  kv($("#work-kv"), rows);
}
function renderCalib(cal) {
  const p = cal.pen_paper, w = cal.warp_plane, rows = [];
  if (p) {
    const err = p.loo_max_mm != null ? `留一法最大 ${fmt(p.loo_max_mm, 2)} mm` :
      (p.est_err_at_100mm != null ? `估 100 mm 外 ${fmt(p.est_err_at_100mm, 1)} mm` : "—");
    rows.push(["筆尖校正", `<b>${esc(p.method || "?")}</b>${p.fit ? " / " + esc(p.fit) : ""} · ${ago(p.created)}`],
      ["精度", `RMS ${fmt(p.rms_mm, 2)} mm · ${err}`],
      ["點數 / 範圍", `${fmt(p.n_points, 0)} 點${p.span_mm ? " · " + p.span_mm.map(v => v.toFixed(0)).join("×") + " mm" : ""}`],
      ["z_touch", fmt(p.z_touch, 2)],
      ["來源", p.source_run ? `<a href="#" data-run="${esc(p.source_run)}">${esc(p.source_run)}</a> (共 ${p.n_versions} 版)` : "—"]);
  } else rows.push(["筆尖校正", "<span class='muted'>尚未完成任何一次</span>"]);
  rows.push(["舊 ArUco 平面", w ? `${ago(w.created)} (粗略換算用)` : "—"]);
  kv($("#calib-kv"), rows);
}

// ---------------- 任務執行中的按鍵提示列 ----------------
const K = s => s.split(" ").map(k => `<kbd>${esc(k)}</kbd>`).join(" ");
const COMMON_KEYS = [["Ctrl+C", "停止→抬起→回 home"], ["空白", "暫停選單"], ["o g", "夾爪開/夾"]];
const PROBE_KEYS = [["Enter", "往下"], ["2 0.5", "改步距"], ["u", "往上"], ["x 2", "水平微調"], ["c", "記下高度"]];
const TASK_KEYS = {
  sheet_calib: { hint: "第一點:人工下降到剛好畫得出來按 c,之後自動", keys: [...PROBE_KEYS, ...COMMON_KEYS] },
  quick_calib: { hint: "第一點:人工下降到剛好點出顏色按 c,之後自動", keys: [...PROBE_KEYS, ...COMMON_KEYS] },
  depth_closeup: { hint: "先在 home 量 3 組;提示時按 Enter 手臂才會垂直下降 150 mm,量完自動回 home", keys: [["Enter", "開始下降"], ["Ctrl+C", "停止"]] },
  pen_pivot: { hint: "Enter 開始 → 垂直往下點一個點 (c) → 每個傾斜姿態:Enter 往下 (輸入 0.5 改小步)、x / y 微調,筆尖對準那個點中心按 c",
    keys: [["Enter", "往下"], ["0.5", "改步距"], ["u", "往上"], ["x 2", "水平微調"], ["c", "對準了"], ...COMMON_KEYS] },
  pen_pivot_pin: { hint: "Enter 開始 → 筆尖停在尖點上方 5 mm:w/a/s/d 對準尖點正上方、Enter 往下 (剩 1 mm 輸入 0.1)、剛好碰到按 c → 每個傾斜姿態一樣:往下、看筆尖在尖點哪邊用 w/a/s/d 修、碰到按 c",
    keys: [["Enter", "往下"], ["0.5 0.1", "改步距"], ["u", "往上"], ["a 1", "沿紙面微調"], ["c", "碰到了"], ["q", "結束回 home"], ...COMMON_KEYS] },
  circle_trace: { hint: "Enter → 正上方拍照 → 找圓 → Enter 移到起點上方 → 每步 0.5 mm 往下,筆尖剛好碰到捲邊按 c → 繞一圈 → 回正上方拍照量偏差",
    keys: [["Enter", "往下 0.5"], ["u", "往上"], ["x 2", "微調 (套用整圈)"], ["c", "記下高度開始畫"], ...COMMON_KEYS] },
  circle_bottom: { hint: "Enter 掃描 → 自動算筆尖、檢查碰撞 → Enter 傾斜並空走一圈 → 沒問題按 Enter 下降 → 筆尖碰到紙按 c → 繞底面畫一圈",
    keys: [["Enter", "確認 / 往下"], ["u", "往上"], ["c", "碰到紙,開始畫"], ...COMMON_KEYS] },
  circle_check: { hint: "Enter → 手臂在罐頭上方平移到四周拍 4 張 → 回 home → 印出整圈涵蓋率、偏差、線離罐壁幾 mm",
    keys: [["Enter", "開始拍照"], ...COMMON_KEYS] },
  dial_level: { hint: "Enter 移到第 1 點 → 放千分表夾緊 → Enter 往下 (輸入 5 / 0.5 改步距),測桿推入 3~6 mm 按 c → 每點停好後輸入千分表讀數 (mm) 按 Enter",
    keys: [["Enter", "往下"], ["5 0.5", "改步距"], ["u", "往上"], ["c", "記下量測高度"], ["4.37", "輸入讀數"], ["r", "重量這點"], ["s", "跳過"], ...COMMON_KEYS] },
  dial_tilt: { hint: "Enter → 放千分表夾緊 → 空中按 ZERO → 往下到推入約 5 mm 按 c → 輸入讀數 → 每個傾斜方向停好後輸入讀數 (沒碰到輸入 d 往下 1 mm)",
    keys: [["Enter", "往下 / 確認"], ["5 0.5", "改步距"], ["c", "記下量測高度"], ["5.12", "輸入讀數"], ["d u", "往下 / 上 1 mm"], ["s", "跳過"], ...COMMON_KEYS] },
  dial_circle: { hint: "同傾斜尖端校正:空中 ZERO → 往下推入約 5 mm 按 c → 輸入讀數 → 沿圓每一點停好後輸入讀數 (沒碰到輸入 d)",
    keys: [["Enter", "往下 / 確認"], ["c", "記下量測高度"], ["5.12", "輸入讀數"], ["d u", "往下 / 上 1 mm"], ["s", "跳過"], ...COMMON_KEYS] },
  dial_bottom: { hint: "罐頭留原位。空中 ZERO → 往下推入約 5 mm 按 c → 輸入讀數 → 每一點停好後輸入讀數 (沒碰到輸入 d)",
    keys: [["Enter", "往下 / 確認"], ["c", "記下量測高度"], ["5.12", "輸入讀數"], ["d u", "往下 / 上 1 mm"], ["s", "跳過"], ...COMMON_KEYS] },
  smooth_diag: { hint: "唯讀,不動手臂;結束後按任意鍵關閉視窗", keys: [] },
  pen_tip_twin: { hint: "不動手臂;用手眼 + 筆尖校正 + home 照片算筆尖 3D 位置。「計算」只顯示,「存檔」只是留紀錄,底面描繪會自己即時算", keys: [] },
  ridge_check: { hint: "不動手臂;分析最新一次脊線描繪的筆跡偏差,結果在執行紀錄 (trace_check)", keys: [] },
  ridge_trace: { hint: "Enter → 快速掃描 (正上方,不傾斜) → 找脊線 → Enter 移到起點上方 → 每步 0.5 mm 往下,筆尖剛好碰到脊線按 c → 自動沿脊線畫 → 回正上方拍照量偏差",
    keys: [["Enter", "往下 0.5"], ["u", "往上"], ["x 2", "微調 (套用整條)"], ["c", "記下高度開始畫"], ...COMMON_KEYS] },
  scan3d: { hint: "執行:Enter → 正上方一圈 → 原地試轉 3 次量手眼 → 再按 Enter → 傾斜往物體看一圈 (會降低、傾斜) → 回 home 合併。不下筆",
    keys: [["Enter", "開始"], ["Ctrl+C", "停止→回 home (已拍的照樣合併)"], ["空白", "選單 r/s/h/q"]] },
  depth_compare: { hint: "唯讀,不動手臂;約 1 分鐘,結束後在紀錄看總結表", keys: [] },
  verify_circle: { hint: "dry-run:看預覽圖編號,填到設定的「目標十字編號」;執行:按 Enter 開始,畫完自動回 home 量誤差",
    keys: [["Enter", "開始"], ...COMMON_KEYS] },
  seam_trace: { hint: "Enter 開始 → 先垂直下降近距離量測 (板厚、縫) → 移到起點、降到板面上方,每步 0.5 mm 往下,剛好畫得出來按 c → 自動沿縫畫完",
    keys: [["Enter", "往下 0.5"], ["u", "往上"], ["x 2", "微調 (套用整條)"], ["c", "記下高度開始畫"], ...COMMON_KEYS] },
  go_home: { hint: "確認路徑安全後在視窗按 Enter 開始移動", keys: [["Enter", "開始"], ["q", "取消"], ["Ctrl+C", "停止"]] },
  gripper_ctl: { hint: "按鍵直接生效,不用 Enter", keys: [["o", "張開"], ["g", "夾緊"], ["s", "讀狀態"], ["q", "離開"]] },
  seam_boards: { hint: "唯讀,不動手臂;結束後按任意鍵關閉視窗", keys: [] },
  warp_sort: { hint: "dry-run 不動手臂;--go 時每步確認", keys: [["Enter", "確認"], ["Ctrl+C", "停止"]] },
};
function renderKeybar(t) {
  const bar = $("#keybar");
  if (!t.running) { bar.hidden = true; return; }
  const spec = TASK_KEYS[t.current.task] || { hint: "", keys: COMMON_KEYS };
  bar.innerHTML = `<span class="title">▶ ${esc(t.current.label)} (${esc(t.current.mode)}) — 請在新開的主控台視窗操作</span>` +
    (spec.hint ? `<span class="item">${esc(spec.hint)}</span>` : "") +
    spec.keys.map(([k, d]) => `<span class="item">${k.includes("+") ? k.split("+").map(x => `<kbd>${esc(x)}</kbd>`).join("+") : K(k)} ${esc(d)}</span>`).join("") +
    `<span class="item warn-txt">急停在手邊</span>`;
  bar.hidden = false;
}
$("#btn-keys-toggle").onclick = () => {
  const body = $("#keys-body"), hide = !body.hidden;
  body.hidden = hide; $("#btn-keys-toggle").textContent = hide ? "展開" : "收起";
  try { localStorage.setItem("keysHidden", hide ? "1" : "0"); } catch (e) { /* 無痕模式等 */ }
};
try { if (localStorage.getItem("keysHidden") === "1") { $("#keys-body").hidden = true; $("#btn-keys-toggle").textContent = "展開"; } } catch (e) { /* ignore */ }

// ---------------- 紀錄 ----------------
async function loadRuns() {
  try {
    const runs = await api("/api/runs?limit=40");
    $("#runs-body").innerHTML = runs.map(r => {
      const sum = Object.entries(r.summary || {}).map(([k, v]) => `${k}=${typeof v === "number" ? (+v).toFixed(2) : v}`).join(" ");
      return `<tr data-run="${esc(r.id)}"><td>${esc((r.started || "").replace("T", " ").slice(5, 19))}</td>
        <td>${esc(r.kind)}${r.label ? " <span class='muted'>" + esc(r.label) + "</span>" : ""}</td>
        <td><span class="st ${esc(r.status)}">${esc(r.status)}</span></td><td class="sum">${esc(sum)}</td><td>${r.n_snap || ""}</td></tr>`;
    }).join("") || `<tr><td colspan="5" class="muted">還沒有紀錄</td></tr>`;
  } catch (e) { toast("讀取紀錄失敗:" + e.message); }
}
document.addEventListener("click", e => {
  const a = e.target.closest("[data-run]");
  if (a) { e.preventDefault(); openRun(a.dataset.run); }
});
async function openRun(id) {
  try {
    const d = await api("/api/run?id=" + encodeURIComponent(id));
    const m = d.meta;
    $("#dlg-title").textContent = id;
    const imgs = d.images.filter(n => /\.(png|jpe?g)$/i.test(n));
    const tc = d.results["trace_check.json"] || d.results["circle_check.json"];
    const res = d.results["verify_result.json"] || d.results["marks_result.json"] || (tc && (tc.best || tc)) || d.results["result.json"];
    let resTxt = "";
    if (res) {
      const keys = ["ok", "mean_dev_mm", "p90_dev_mm", "offset_mm", "center_error_mm", "center_error_xy_mm", "circle_radius_mm", "radius_error_mm", "coverage",
        "fit", "rms_mm", "max_mm", "loo_mean_mm", "loo_max_mm", "n_points", "rotation_deg", "rotation_vs_rough_deg",
        "est_err_at_100mm", "gap_mm", "length_mm", "mean_abs_dev_mm", "p90_abs_dev_mm", "max_abs_dev_mm", "bias_mm", "radial_bias_mm", "longest_gap_mm", "view", "reason"];
      resTxt = keys.filter(k => res[k] !== undefined).map(k => `${k}: ${typeof res[k] === "number" ? res[k].toFixed(3) : res[k]}`).join("\n");
    }
    $("#dlg-body").innerHTML = `
      <div class="kv">
        <div class="k">類型 / 狀態</div><div class="v">${esc(m.kind)} · <span class="st ${esc(m.status)}">${esc(m.status)}</span></div>
        <div class="k">時間</div><div class="v">${esc(m.started)} → ${esc(m.ended || "")}</div>
        <div class="k">指令</div><div class="v">${esc((m.script || {}).name)} ${esc(((m.script || {}).argv || []).join(" "))}</div>
        <div class="k">程式版本</div><div class="v">${m.git ? esc((m.git.commit || "").slice(0, 8)) + (m.git.dirty_files && m.git.dirty_files.length ? " (有未提交修改)" : "") : "—"}</div>
        <div class="k">相機</div><div class="v">${m.camera ? esc(m.camera.name + " " + m.camera.serial) : "—"}</div>
        <div class="k">事件數</div><div class="v">${d.n_events}(含手臂指令與軌跡)</div>
        <div class="k">結果</div><div class="v">${esc(JSON.stringify(m.result || {}))}</div>
      </div>
      ${d.data.includes("model.ply") ? `<div class="row" style="margin-top:10px"><button class="btn primary" id="dlg-m3">在立體視窗開啟模型</button></div>` : ""}
      ${resTxt ? `<h2 style="margin-top:10px">分析結果</h2><pre class="cmd">${esc(resTxt)}</pre>` : ""}
      <h2 style="margin-top:10px">影像 (${imgs.length})</h2>
      <div class="thumbs">${imgs.map(n => `<figure><a href="/files/runs/${encodeURIComponent(id)}/images/${encodeURIComponent(n)}" target="_blank">
        <img loading="lazy" src="/files/runs/${encodeURIComponent(id)}/images/${encodeURIComponent(n)}"></a><figcaption>${esc(n)}</figcaption></figure>`).join("")}</div>
      ${d.data.length ? `<div class="small muted">data/:${d.data.map(n => `<a target="_blank" href="/files/runs/${encodeURIComponent(id)}/data/${encodeURIComponent(n)}">${esc(n)}</a>`).join("、")}</div>` : ""}
      ${d.console ? `<h2 style="margin-top:10px">終端輸出 (最後 120 行)</h2><pre class="console">${esc(d.console)}</pre>` : ""}`;
    const b3 = $("#dlg-m3");
    if (b3) b3.onclick = () => { $("#dlg-run").close(); openModel(id); $("#m3-canvas").scrollIntoView({ behavior: "smooth", block: "center" }); };
    $("#dlg-run").showModal();
  } catch (e) { toast("讀取失敗:" + e.message); }
}
$("#dlg-close").onclick = () => $("#dlg-run").close();
$("#btn-refresh-runs").onclick = loadRuns;

// ---------------- 設定表單 ----------------
const FIELDS = [
  ["sec", "工件"],
  ["workpiece.type", "工件類型", "select"],
  ["workpiece.surface_h", "工件表面比校正紙高 (mm)", "number"],
  ["workpiece.depth_bias", "home 高度的深度修正 (mm;近距離量測不需要)", "number"],
  ["seam.look_dz", "描繪前先下降近距離量測 (mm,0 = 不下降)", "number"],
  ["seam.source", "縫的來源", "choice", null, {auto: "影像 (建議)", color: "影像 + 顯示和深度縫的比較", depth: "只用深度 (會偏好幾 mm)"}],
  ["seam.board_h", "板厚 mm (0 = 用深度自動估計)", "number"],
  ["seam.approach", "自動降到板面上方 (mm)", "number"], ["seam.press", "沿縫多壓 (mm)", "number"],
  ["seam.reverse", "從縫的另一端開始", "checkbox"],
  ["workpiece.notes", "備註", "text", "full"],
  ["sec", "共通"],
  ["common.speed", "手臂速度 (1~30)", "number"],
  ["common.pen_loaded", "筆已夾好 (--pen-loaded)", "checkbox"],
  ["common.feedback", "回授修正:用之前的筆跡自動修正這次路徑 (A / B / C 共用;關掉時筆跡仍會記錄)", "checkbox"],
  ["sec", "護貝紙整張校正"],
  ["sheet.cols", "格點 欄", "number"], ["sheet.rows", "格點 列", "number"],
  ["sheet.margin", "離 tag 內緣 (mm)", "number"], ["sheet.stroke", "十字半長 (mm)", "number"],
  ["sheet.hop", "點間抬高 (mm)", "number"], ["sheet.press", "多壓 (mm)", "number"],
  ["sheet.touch_all", "每點人工確認高度", "checkbox"], ["sheet.no_refine", "不回 home 修正", "checkbox"],
  ["sec", "畫圓驗證"],
  ["verify.target", "目標十字編號 (auto = 最靠近紙中心)", "text"], ["verify.radius", "圓半徑 (mm)", "number"],
  ["verify.dz", "比 z_touch 多壓 (mm,圓斷斷續續時給 0.5)", "number"],
  ["sec", "沿圓外圈描繪 (工件 C)"],
  ["circle.views", "快速掃描視角數 (1 / 3 / 5)", "choice", null, {1: "1:只拍正上方", 3: "3", 5: "5"}],
  ["circle.inset", "描繪半徑往內縮 (mm,讓筆在捲邊上)", "number"], ["circle.approach", "自動降到捲邊上方 (mm)", "number"],
  ["circle.press", "多壓 (mm)", "number"], ["circle.step_mm", "圓周每幾 mm 一點", "number"],
  ["circle.cw", "順時針", "checkbox"],
  ["circle.smooth", "連續運動 (控制器要先裝 loader;不能用時自動改逐點)", "checkbox"],
  ["circle.smooth_speed", "連續運動速度 % (先用 5,確認實際速度再調)", "number"],
  ["circle.tilt_deg", "頂面:筆往外傾斜 (度,0 = 垂直,最多 20)", "number"],
  ["circle.bottom_tilt", "底面:筆往外傾斜 (度,10~25;越大越貼近罐壁)", "number"],
  ["circle.bottom_offset", "底面:離罐壁 (mm,0 = 自動算最小值)", "number"],
  ["circle.bottom_press", "底面:下筆多壓 (mm,預設 0;壓太多會把筆頭壓扁)", "number"],
  ["circle.retouch", "底面:重新校正筆尖 (沿圓碰 4 點;換筆、重新夾筆後勾一次)", "checkbox"],
  ["circle.pen_near_wall", "底面:允許筆靠近罐壁 (筆不做碰撞檢查,用上面「離罐壁」的距離;夾爪、相機照樣檢查;一定先空走)", "checkbox"],
  ["circle.skip_air", "傾斜描繪:跳過空走一圈 (傾斜好直接下降;碰撞只靠分身檢查)", "checkbox"],
  ["pivot.tilt", "筆尖 3D 校正:傾斜角度 (度)", "number"], ["pivot.guess_len", "筆尖 3D 校正:筆長初估 (mm)", "number"],
  ["pivot.approach", "筆尖 3D 校正:傾斜後先停在上方 (mm)", "number"],
  ["pivot.pin_x", "筆尖 TCP (碰尖點):尖點紙面 x (mm)", "number"], ["pivot.pin_y", "筆尖 TCP (碰尖點):尖點紙面 y (mm)", "number"],
  ["pivot.pin_h", "筆尖 TCP (碰尖點):尖點頂端離紙 (mm,游標卡尺量)", "number"],
  ["pivot.pin_tilts", "筆尖 TCP (碰尖點):傾斜角 (逗號分隔,如 15 或 10,20)", "text"],
  ["pivot.pin_n_dir", "筆尖 TCP (碰尖點):每個角度幾個方向", "choice", null, {4: "4 方向", 8: "8 方向"}],
  ["dial.cols", "紙面水平量測:欄數 (點)", "number"], ["dial.rows", "紙面水平量測:列數 (點)", "number"],
  ["dial.inward", "千分表走底圓 (上次罐頭位置):再往圓心靠多少 (mm)", "number"],
  ["dial.run_tilts", "千分表走底圓 (上次罐頭位置):傾角 (逗號分隔,如 8,15)", "text"],
  ["dial.circle_r", "千分表走底圓:半徑 (mm)", "number"], ["dial.tilt", "傾斜尖端校正:傾斜角 (度,和底面一樣)", "number"], ["dial.n_dir", "傾斜尖端校正:方向數", "number"],
  ["dial.hop", "紙面水平量測:點間抬起 (mm,大於測桿推入量)", "number"], ["dial.invert", "紙面水平量測:千分表往內推讀數變小", "checkbox"],
  ["pivot.pen_len", "尺量筆長:法蘭面到筆尖 (mm,筆垂直;傾斜描繪必填)", "number"],
  ["sec", "沿脊線描繪 (工件 A)"],
  ["ridge.views", "快速掃描視角數 (1 / 3 / 5)", "choice", null, {1: "1:只拍正上方", 3: "3:正上方 + 左右", 5: "5:正上方 + 前後左右"}],
  ["ridge.approach", "自動降到脊線上方 (mm)", "number"], ["ridge.press", "沿脊線多壓 (mm)", "number"],
  ["ridge.step_mm", "路徑點間距 (mm)", "number"], ["ridge.end_margin", "兩端各留不畫 (mm)", "number"],
  ["ridge.reverse", "從另一端開始", "checkbox"],
  ["ridge.segmented", "逐點描繪 (每點停一下;預設不勾 = 一次連續畫完)", "checkbox"],
  ["sec", "多視角立體重建"],
  ["scan.cam_h", "掃描時相機離紙 (mm,home 約 520)", "number"], ["scan.radius", "周圍視角半徑 (mm)", "number"],
  ["scan.n_ring", "周圍視角數 (0 = 只拍正上方)", "number"], ["scan.clearance", "筆尖比物體高至少 (mm,≥ 20)", "number"],
  ["scan.obj_h", "物體高度上限 (mm,0 = 深度估計)", "number"],
  ["scan.tilts", "傾斜視角角度 (度,逗號分隔;空白 = 不做)", "text"], ["scan.n_tilt", "每個傾斜角度幾個視角 (0 = 不做)", "number"],
  ["scan.view_dist", "傾斜時相機離物體中心 (mm)", "number"],
  ["sec", "快速校正"],
  ["quick.step", "偏移 step (mm)", "number"], ["quick.hop", "點間抬高 (mm)", "number"],
  ["quick.start_x", "第一點紙面 X (空 = 紙中心)", "number"], ["quick.start_y", "第一點紙面 Y", "number"],
];
function getPath(o, p) { return p.split(".").reduce((a, k) => (a || {})[k], o); }
function buildForm() {
  $("#cfg-form").innerHTML = FIELDS.map(f => {
    if (f[0] === "sec") return `<div class="sec">${esc(f[1])}</div>`;
    const [path, label, type, full] = f, v = getPath(CFG, path);
    if (type === "select") return `<label>${esc(label)}<select name="${path}">${Object.entries(WORKPIECES).map(([k, t]) =>
      `<option value="${k}" ${k === v ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`;
    if (type === "choice") return `<label>${esc(label)}<select name="${path}">${Object.entries(f[4]).map(([k, t]) =>
      `<option value="${k}" ${k === (v || "auto") ? "selected" : ""}>${esc(t)}</option>`).join("")}</select></label>`;
    if (type === "checkbox") return `<label class="inline"><input type="checkbox" name="${path}" ${v ? "checked" : ""}> ${esc(label)}</label>`;
    return `<label class="${full ? "full" : ""}">${esc(label)}<input name="${path}" type="${type}" step="any" value="${v ?? ""}"></label>`;
  }).join("");
}
function readForm() {
  const out = {};
  $$("#cfg-form [name]").forEach(el => {
    const [sec, key] = el.name.split(".");
    out[sec] = out[sec] || {};
    let v = el.type === "checkbox" ? el.checked : el.value;
    if (el.type === "number") v = v === "" ? null : Number(v);
    out[sec][key] = v;
  });
  return out;
}
async function loadConfig() {
  const j = await api("/api/config");
  CFG = j.config; WORKPIECES = j.workpieces; TASKS = j.tasks;
  buildForm();
  $("#smooth-toggle").checked = !!(CFG.circle || {}).smooth;
  $("#feedback-toggle").checked = (CFG.common || {}).feedback !== false;
}
$("#btn-save-cfg").onclick = async () => {
  const f = readForm();
  if (f.common.speed < 1 || f.common.speed > 30) return toast("速度需在 1~30");
  try { const j = await api("/api/config", f); CFG = j.config; $("#cfg-msg").textContent = "已儲存 " + new Date().toLocaleTimeString(); toast("設定已儲存"); }
  catch (e) { toast("儲存失敗:" + e.message); }
};

// ---------------- 動作 ----------------
function confirmDlg(title, text, cmd) {
  return new Promise(res => {
    $("#cf-title").textContent = title; $("#cf-text").textContent = text; $("#cf-cmd").textContent = cmd || "";
    $("#cf-cmd").style.display = cmd ? "" : "none";
    const d = $("#dlg-confirm");
    $("#cf-yes").onclick = () => { d.close(); res(true); };
    $("#cf-no").onclick = () => { d.close(); res(false); };
    d.showModal();
  });
}
async function launchTask(task, mode) {
  const info = TASKS[task] || {};
  // 先存目前表單,讓任務用最新設定
  try { const j = await api("/api/config", readForm()); CFG = j.config; } catch (e) { return toast("設定儲存失敗:" + e.message); }
  const pv = await api(`/api/preview_cmd?task=${task}&mode=${mode}`).catch(() => ({ cmd: "" }));
  const moves = mode === "go" || info.always_moves;
  if (moves) {
    const r = LAST_STATUS && LAST_STATUS.robot;
    const warn = r && r.ok && r.flag !== 1 ? "\n⚠ 手臂旗標不是 1,請先在教導器清除警報。" : "";
    const ok = await confirmDlg(`執行「${info.label}」— 手臂會動`,
      "手放急停旁、確認路徑無障礙。任務會在新視窗執行,請在那個視窗操作 (Ctrl+C = 停止回 home、空白鍵 = 暫停選單)。" + warn, pv.cmd);
    if (!ok) return;
  }
  try { await api("/api/launch", { task, mode }); toast(`已啟動「${info.label}」,請看新開的主控台視窗`); }
  catch (e) { toast("啟動失敗:" + e.message, 4000); }
}
$$("[data-launch]").forEach(b => b.onclick = () => launchTask(b.dataset.launch, b.dataset.mode));

// ---------------- 回授修正開關 (A / B / C 共用) ----------------
$("#feedback-toggle").onchange = async e => {
  const on = e.target.checked, f = $('#cfg-form [name="common.feedback"]');
  if (f) f.checked = on;
  try {
    const j = await api("/api/config", readForm()); CFG = j.config;
    toast(on ? "回授修正 開:描繪前用之前量到的筆跡偏差修正路徑 (筆尖偏移、圓的半徑)"
             : "回授修正 關:照原本規劃畫 (這次的筆跡仍會量、會記錄)", 4000);
  } catch (err) { e.target.checked = !on; toast("設定儲存失敗:" + err.message); }
};

// ---------------- 連續運動開關 (C 罐頭頂面) ----------------
$("#smooth-toggle").onchange = async e => {
  const on = e.target.checked, f = $('#cfg-form [name="circle.smooth"]');
  if (f) f.checked = on;
  try {
    const j = await api("/api/config", readForm()); CFG = j.config;
    toast(on ? "C 罐頭頂面:連續運動 開 (速度 " + (CFG.circle.smooth_speed || 5) + "%;控制器沒設定好會自動改逐點)" : "C 罐頭頂面:連續運動 關 (逐點)", 3500);
  } catch (err) { e.target.checked = !on; toast("設定儲存失敗:" + err.message); }
};

// ---------------- 自動判斷工件 ----------------
$("#btn-classify").onclick = async () => {
  const box = $("#classify-box"), btn = $("#btn-classify");
  $$(".work").forEach(w => w.classList.remove("picked"));
  btn.disabled = true;
  box.hidden = false;
  box.className = "classify";
  box.innerHTML = "拍照判斷中 (約 1 秒,手臂不動)…";
  try {
    const r = await api("/api/classify", {});
    const why = (r.reasons || []).map(esc).join("<br>");
    const tm = r.timing ? ` · 拍照 ${r.timing.capture_ms} ms + 判斷 ${r.timing.compute_ms} ms` : "";
    if (!r.kind) {
      box.classList.add("warn");
      box.innerHTML = `<b>無法判斷</b>,請自己選下面的工件。<div class="small muted">${why}</div>` +
        `<div class="small muted">紀錄 <a href="#" data-run="${esc(r.run)}">${esc(r.run)}</a>${tm}</div>`;
      return;
    }
    box.classList.add("ok");
    box.innerHTML = `判斷是 <b>${esc(r.name)}</b><div class="small">${why}</div>
      <div class="row"><button class="btn" id="cls-dry">預覽</button><button class="btn primary" id="cls-go">開始 ${esc(r.kind)}</button>
      <span class="small muted">不對就直接按下面正確的工件 · 紀錄 <a href="#" data-run="${esc(r.run)}">${esc(r.run)}</a>${tm}</span></div>`;
    $("#cls-dry").onclick = () => launchTask(r.task, "dry");
    $("#cls-go").onclick = () => launchTask(r.task, "go");
    const tile = document.querySelector(`.work [data-launch="${r.task}"]`);
    if (tile) tile.closest(".work").classList.add("picked");
  } catch (e) {
    box.classList.add("warn");
    box.innerHTML = "判斷失敗:" + esc(e.message);
  } finally {
    btn.disabled = false;
  }
};
$$("[data-grip]").forEach(b => b.onclick = async () => {
  const st = b.dataset.grip;
  if (st === "open" && !(await confirmDlg("夾爪張開", "夾著的筆或物體會掉下來,確定?"))) return;
  try { await api("/api/gripper", { state: st }); toast(st === "open" ? "夾爪張開" : "夾爪夾緊"); } catch (e) { toast("失敗:" + e.message); }
});
$("#btn-stop").onclick = async () => {
  try { const j = await api("/api/robot/stop", {}); toast(j.note, 5000); } catch (e) { toast("送出失敗:" + e.message + " — 請按實體急停!", 6000); }
};
$("#btn-kill").onclick = async () => {
  if (!(await confirmDlg("強制結束任務程式", "會直接關掉任務視窗;手臂若正在移動不一定會停 (請同時準備急停)。建議優先在任務視窗按 Ctrl+C。"))) return;
  try { await api("/api/kill", {}); toast("已結束任務程式"); } catch (e) { toast("失敗:" + e.message); }
};
$("#btn-snap").onclick = async () => {
  try { const j = await api("/api/snapshot", { label: "" }); toast("已存快照:" + j.run); loadRuns(); } catch (e) { toast("快照失敗:" + e.message); }
};

// ---------------- 立體模型 ----------------
let M3_OK = false, M3_LIST = [], M3_CUR = null;
function m3Info(inf) {
  const m = inf && inf.m, r = (inf && inf.result) || {};
  const rows = [["點數", `${inf ? inf.n.toLocaleString() : "—"} (1 mm 體素)`]];
  if (m) {
    rows.push(["最高點", `${fmt(m.h_max_mm, 2)} mm`], ["頂面高度", `${fmt(m.h_top_mm, 2)} mm (平整度 ${fmt(m.top_flatness_mm, 2)}、傾斜 ${fmt(m.top_tilt_deg, 1)}°)`]);
    if (m.top_rect) rows.push(["頂面長 × 寬", `${fmt(m.top_rect.long_mm)} × ${fmt(m.top_rect.short_mm)} mm (轉角 ${fmt(m.top_rect.angle_deg)}°)`]);
    if (m.footprint_rect) rows.push(["底面外框", `${fmt(m.footprint_rect.long_mm)} × ${fmt(m.footprint_rect.short_mm)} mm`]);
    rows.push(["體積 (約)", `${fmt(m.volume_cm3)} cm³`], ["側面點數", fmt(m.side_points, 0)]);
  } else rows.push(["量測", "<span class='muted'>沒有 result.json</span>"]);
  const pv = (r.per_view || []).filter(v => v.fused && v.h_top_mm !== undefined);
  if (pv.length > 1) {
    const hs = pv.map(v => v.h_top_mm), mean = hs.reduce((a, b) => a + b, 0) / hs.length;
    const sd = Math.sqrt(hs.map(v => (v - mean) ** 2).reduce((a, b) => a + b, 0) / hs.length);
    rows.push(["各視角頂面高", `${pv.length} 個近拍視角,平均 ${fmt(mean, 2)} ± ${fmt(sd, 2)} mm`]);
  }
  if (inf) rows.push(["紀錄", `<a href="#" data-run="${esc(inf.run)}">${esc(inf.run)}</a>`]);
  kv($("#m3-kv"), rows);
  $$("#m3-kv [data-run]").forEach(a => a.onclick = e => { e.preventDefault(); openRun(a.dataset.run); });
}
async function openModel(id) {
  if (!M3_OK) return;
  try {
    $("#m3-run").value = id;
    M3_CUR = id;
    m3Info(await Viewer3D.load(id));
  } catch (e) { toast("載入模型失敗:" + e.message); }
}
async function loadModels(autoOpenNewest) {
  try {
    const list = await api("/api/models");
    const newest = list[0] && list[0].id;
    const changed = newest !== (M3_LIST[0] && M3_LIST[0].id);
    M3_LIST = list;
    $("#m3-run").innerHTML = list.length ? list.map(r => {
      const res = r.result || {};
      const dims = res.top_long_mm ? ` · 頂 ${res.top_long_mm.toFixed(1)}×${res.top_short_mm.toFixed(1)}×${(res.h_top_mm || 0).toFixed(1)}` : "";
      return `<option value="${esc(r.id)}">${esc(r.id)}${esc(dims)}</option>`;
    }).join("") : `<option value="">(還沒有立體模型:先執行「多視角立體重建」)</option>`;
    if (M3_CUR) $("#m3-run").value = M3_CUR;
    if (newest && (autoOpenNewest || (changed && M3_CUR))) openModel(newest);
  } catch (e) { /* 伺服器舊版沒有 /api/models */ }
}
M3_OK = Viewer3D.init($("#m3-canvas"));
$("#m3-run").onchange = e => e.target.value && openModel(e.target.value);
$("#m3-refresh").onclick = () => loadModels(false);
$$("[data-m3view]").forEach(b => b.onclick = () => Viewer3D.view(b.dataset.m3view));
$$("input[name=m3-color]").forEach(r => r.onchange = () => Viewer3D.set("mode", r.value));
$("#m3-obj").onchange = e => Viewer3D.set("objOnly", e.target.checked);
$("#m3-size").oninput = e => Viewer3D.set("size", +e.target.value);
loadModels(true);
setInterval(() => loadModels(false), 10000);

// ---------------- 啟動 ----------------
setView("color");
loadConfig().catch(e => toast("讀取設定失敗:" + e.message));
pollStatus();
loadRuns();
setInterval(loadRuns, 8000);

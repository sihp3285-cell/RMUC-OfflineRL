"""Reusable SOP automation toolkit (`scripts/sop_tools.py`) to eliminate repetitive boilerplate.

Subcommands:
  precheck    Run SOP GPU probe, git diff --check, core unit tests, and replay audit in one call.
  sha256      Print size + SHA256 digests for checkpoints/configs/scripts (markdown or json).
  compare     Build a paired comparison Markdown table from one or more `episodes.json` files.
  plot-traj   Render labeled multi-model trajectory comparison PNGs from `episodes.json` files.
  pool-list   Display the League Opponent Pool (`configs/league/pool_v2.json`).
  pool-add    Register a verified Exploiter into `configs/league/pool_v2.json` with SHA256.
  new-heldout Generate a fresh untouched 20-condition held-out plan JSON (e.g. 22170000 series).
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_POOL = ROOT / "configs/league/pool_v2.json" if (ROOT / "configs/league/pool_v2.json").exists() else ROOT / "configs/league/opponent_pool_v1.json"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_precheck(args) -> int:
    ok = True
    print("=== 1. Git Status & Diff Check ===")
    r_st = subprocess.run(["git", "status", "--short"], cwd=ROOT, capture_output=True, text=True)
    print(r_st.stdout.strip() or "(clean)")
    r_df = subprocess.run(["git", "diff", "--check"], cwd=ROOT, capture_output=True, text=True)
    print("git diff --check:", "OK" if r_df.returncode == 0 else f"FAIL\n{r_df.stdout}{r_df.stderr}")
    ok &= r_df.returncode == 0

    print("\n=== 2. CUDA GPU Probe ===")
    try:
        import torch
        if torch.cuda.is_available():
            x = torch.ones(4, device="cuda")
            y = float((x * x).sum().item())
            torch.cuda.synchronize()
            print(f"OK: torch={torch.__version__} cuda={torch.version.cuda} gpu={torch.cuda.get_device_name(0)} probe={y}")
        else:
            print("WARN: CUDA not available")
            if args.require_gpu:
                ok = False
    except Exception as e:
        print(f"FAIL: {e}")
        ok = False

    print("\n=== 3. Core Unit Tests ===")
    test_cmds = [
        ["-m", "unittest", "discover", "-s", "tests", "-p", "test_protocol27.py"],
        ["-m", "unittest", "discover", "-s", "tests/station_experiment"],
        ["-m", "unittest", "discover", "-s", "tests", "-p", "test_decision_arch7.py"],
        ["-m", "unittest", "discover", "-s", "tests", "-p", "test_mdn_head.py"],
        ["-m", "unittest", "discover", "-s", "tests", "-p", "test_ally_coord7.py"],
        ["-m", "unittest", "discover", "-s", "tests", "-p", "test_ppo_core7.py"],
        ["-m", "unittest", "discover", "-s", "tests", "-p", "test_corridor_geom.py"],
        ["-m", "unittest", "discover", "-s", "tests", "-p", "test_league_v2.py"],
    ]
    if args.all_tests:
        test_cmds.extend([
            ["-m", "unittest", "discover", "-s", "tests", "-p", "test_realism_eval7.py"],
        ])
    env = {**subprocess.os.environ, "PYTHONPATH": str(ROOT)}
    for tc in test_cmds:
        label = tc[-1]
        r = subprocess.run([sys.executable, *tc], cwd=ROOT, env=env, capture_output=True, text=True)
        last_line = (r.stderr or r.stdout).strip().splitlines()[-1] if (r.stderr or r.stdout).strip() else ""
        print(f"  {label:28s} -> {'OK' if r.returncode == 0 else 'FAIL'} ({last_line})")
        ok &= r.returncode == 0

    print("\n=== 4. Replay Audit ===")
    demo = ROOT / "viz/replays/aux_noair_demo.json"
    if demo.exists():
        r = subprocess.run([sys.executable, str(ROOT / "skills/replay-audit/scripts/check.py"), str(demo)], cwd=ROOT, capture_output=True, text=True)
        print(" ", (r.stdout or r.stderr).strip())
        ok &= r.returncode == 0
    else:
        print("  SKIP: viz/replays/aux_noair_demo.json not found")

    return 0 if ok else 1


def cmd_sha256(args) -> int:
    rows = []
    for raw in args.paths:
        p = Path(raw)
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        if not p.exists():
            print(f"MISSING: {raw}", file=sys.stderr)
            return 1
        rows.append({"path": str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p),
                     "size_kb": round(p.stat().st_size / 1024.0, 1),
                     "sha256": file_sha256(p)})
    if args.json:
        print(json.dumps(rows, indent=2, ensure_ascii=False))
    else:
        print("| 文件 | 大小 (KB) | SHA256 |")
        print("|---|---:|---|")
        for r in rows:
            print(f"| `{r['path']}` | {r['size_kb']:.1f} | `{r['sha256']}` |")
    return 0


def _load_spec_records(spec: str) -> tuple[str, list[dict]]:
    # Format: label=path/to/episodes.json:system_name[@benchmark]
    label, rest = spec.split("=", 1)
    path_s, filt = rest.rsplit(":", 1)
    bench = None
    if "@" in filt:
        sys_name, bench = filt.split("@", 1)
    else:
        sys_name = filt
    p = Path(path_s)
    if not p.is_absolute():
        p = ROOT / p
    eps = json.loads(p.read_text(encoding="utf-8"))
    recs = [r for r in eps if r.get("system") == sys_name and (bench is None or r.get("benchmark") == bench)]
    if not recs:
        raise ValueError(f"No records matched spec: {spec}")
    return label, recs


def _spatial_summary(recs: list[dict]) -> dict[str, float]:
    import numpy as np

    if all("spatial" in r for r in recs):
        sp = [r["spatial"] for r in recs]
        return {
            "enemy_half": float(np.mean([s["enemy_half_pct"] for s in sp])),
            "p90_x": float(np.mean([s["p90_x"] for s in sp])),
            "pocket": float(np.mean([s["pocket_pct"] for s in sp])),
            "lo": float(np.mean([s["lane_lo_pct"] for s in sp])),
            "mid": float(np.mean([s["lane_mid_pct"] for s in sp])),
            "up": float(np.mean([s["lane_up_pct"] for s in sp])),
        }
    xs, ys = [], []
    for r in recs:
        traj = r.get("diagnostics", {}).get("trajectory_xy") or []
        for p in traj:
            xs.append(float(p[0]))
            ys.append(float(p[1]))
    if not xs:
        return {"enemy_half": 0.0, "p90_x": 0.0, "pocket": 0.0, "lo": 0.0, "mid": 0.0, "up": 0.0}
    xa, ya = np.asarray(xs), np.asarray(ys)
    return {
        "enemy_half": float(np.mean(xa >= 14.0) * 100.0),
        "p90_x": float(np.percentile(xa, 90)),
        "pocket": float(np.mean((xa >= 9.0) & (xa <= 13.5) & (ya <= 5.0)) * 100.0),
        "lo": float(np.mean(ya < 5.0) * 100.0),
        "mid": float(np.mean((ya >= 5.0) & (ya < 8.5)) * 100.0),
        "up": float(np.mean(ya >= 8.5) * 100.0),
    }


def cmd_compare(args) -> int:
    sys.path.insert(0, str(ROOT))
    from rm_rl.realism_eval7.diagnostics import summarize_suite

    print("| 系统 | 胜率 (胜/总) | 场均伤害 | DPM | 总阵亡 | 前哨敌控 | 敌方半场% | p90_X | 窝点% | 三路(下/中/上) | 空间熵 |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for spec in args.runs:
        label, recs = _load_spec_records(spec)
        o = summarize_suite(recs)
        sp = _spatial_summary(recs)
        print(
            f"| `{label}` | **{o['win_rate']*100:.1f}%** ({int(o['wins'])}/{o['n_games']}) | {o['mean_damage']:.1f} | "
            f"{o['pooled_damage_per_alive_min']:.1f} | {o['total_deaths']} | {o['mean_enemy_control_fraction']*100:.1f}% | "
            f"{sp['enemy_half']:.1f}% | {sp['p90_x']:.2f}m | {sp['pocket']:.1f}% | "
            f"{sp['lo']:.0f}/{sp['mid']:.0f}/{sp['up']:.0f}% | {o['mean_spatial_entropy_bits']:.2f}b |"
        )
    return 0


def _configure_cjk_font():
    import matplotlib
    import matplotlib.font_manager as fm

    candidates = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-DemiLight.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Medium.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    ]
    chosen_name = None
    for fp in candidates:
        p = Path(fp)
        if p.exists():
            fm.fontManager.addfont(str(p))
            chosen_name = fm.FontProperties(fname=str(p)).get_name()
            break
    if chosen_name:
        matplotlib.rcParams["font.sans-serif"] = [chosen_name, "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False


def _auto_chinese_diagnosis(recs: list[dict], o: dict, sp: dict, dz_pct: float, maxx: float) -> list[str]:
    """Generate concise, evidence-backed Chinese tactical analysis bullets from episode records."""
    bullets = []
    # 1. Forward pressing & pocket dependency
    if sp["enemy_half"] >= 5.0:
        bullets.append(f"• 前压表现：具备实质跨中线推进能力（敌半场 {sp['enemy_half']:.1f}%，最远达 {maxx:.1f}m）。")
    elif maxx >= 15.0:
        bullets.append(f"• 前压表现：仅在部分时机突入敌半场（占比 {sp['enemy_half']:.1f}%，最远 {maxx:.1f}m），常态仍偏己方半场。")
    else:
        bullets.append(f"• 前压表现：全程停留己方半场（敌半场 0.0%，最远 {maxx:.1f}m），缺乏跨中线主动压迫。")

    # 2. Pocket dependency & lane balance
    if sp["pocket"] >= 55.0:
        bullets.append(f"• 阵地倾向：高度依赖前哨下方点（{sp['pocket']:.1f}%），三路分布偏单核（{sp['lo']:.0f}/{sp['mid']:.0f}/{sp['up']:.0f}%），高集火下易挨打。")
    elif sp["pocket"] >= 25.0:
        bullets.append(f"• 阵地倾向：已明显脱离单一窝点依赖（窝点 {sp['pocket']:.1f}%），上下两翼机动切换（{sp['lo']:.0f}/{sp['mid']:.0f}/{sp['up']:.0f}%）。")
    else:
        bullets.append(f"• 阵地倾向：彻底摆脱右下窝点束缚（仅 {sp['pocket']:.1f}%），空间探索充分（熵 {o['mean_spatial_entropy_bits']:.2f}b）。")

    # 3. Stuck / dead-zone diagnostic
    if o["mean_stuck_cmd_s"] >= 20.0 or dz_pct >= 30.0:
        bullets.append(f"• 机动风险：低速卡滞偏高（{o['mean_stuck_cmd_s']:.1f}s/局）或滞留左上死角（{dz_pct:.1f}%），拖累持续火力与控场。")
    else:
        bullets.append(f"• 机动流畅度：走位干脆流畅（低速卡滞仅 {o['mean_stuck_cmd_s']:.1f}s/局，左上死角 {dz_pct:.1f}%），姿态切换与出力稳定。")

    # 4. Best / worst opponent summary
    by_opp: dict[str, list[int]] = {}
    for r in recs:
        by_opp.setdefault(r.get("opponent", "?"), []).append(int(bool(r["metrics"].get("win"))))
    if len(by_opp) >= 2:
        ranked = sorted(by_opp.items(), key=lambda kv: (sum(kv[1]) / len(kv[1]), sum(kv[1])), reverse=True)
        strong = [f"{k}({sum(v)}/{len(v)})" for k, v in ranked[:2] if sum(v) > 0]
        weak = [f"{k}({sum(v)}/{len(v)})" for k, v in reversed(ranked[-2:]) if sum(v) < len(v)]
        if strong:
            bullets.append("• 优势对局：" + "、".join(strong) + "。")
        if weak:
            bullets.append("• 主要失分：" + "、".join(weak) + "。")
    return bullets


def _wrap_cjk(text: str, max_units: int = 62) -> list[str]:
    """CJK-aware line wrapper (wide chars=2 units, ASCII=1 unit) preventing orphan bullets."""
    lines, cur, width = [], [], 0
    for ch in text:
        w = 2 if ord(ch) > 127 else 1
        if width + w > max_units and cur:
            lines.append("".join(cur))
            cur = ["  ", ch]
            width = 2 + w
        else:
            cur.append(ch)
            width += w
    if cur:
        lines.append("".join(cur))
    return lines


def cmd_plot_traj(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from rm_rl.realism_eval7.diagnostics import summarize_suite

    _configure_cjk_font()

    notes_map: dict[str, str] = {}
    for item in getattr(args, "note", None) or []:
        if "=" in item:
            k, v = item.split("=", 1)
            notes_map[k.strip()] = v.strip()

    loaded = []
    for spec in args.runs:
        label, recs = _load_spec_records(spec)
        src_path = spec.split("=", 1)[1].rsplit(":", 1)[0]
        loaded.append((label, recs, src_path))

    n = len(loaded)
    fig = plt.figure(figsize=(15.6, 5.45 * n + 1.05), dpi=160, facecolor="#ffffff")
    fig.suptitle(args.title, fontsize=15.0, fontweight="bold", y=0.985 if n > 1 else 0.965, color="#0f172a")
    gs = fig.add_gridspec(
        n, 2, width_ratios=[1.48, 1.05], wspace=0.055, hspace=0.23,
        left=0.045, right=0.985, top=0.932 if n > 1 else 0.875, bottom=0.082 if n > 1 else 0.14,
    )

    legend_handles, legend_labels = None, None
    for i, (label, recs, src_path) in enumerate(loaded):
        ax = fig.add_subplot(gs[i, 0])
        ax_info = fig.add_subplot(gs[i, 1])

        # ---- Left Panel: Rich Annotated RMUC 2027 Map ----
        ax.set_xlim(0, 28)
        ax.set_ylim(0, 15)
        ax.set_facecolor("#0f172a")

        # Highlight tactical zones on map
        pocket_rect = patches.Rectangle((9.0, 0.0), 4.5, 5.0, linewidth=1.2, edgecolor="#f59e0b", facecolor="#f59e0b", alpha=0.11, linestyle="--", zorder=2)
        ax.add_patch(pocket_rect)
        ax.text(11.25, 0.35, "前哨下方点 (高暴露区)", color="#fbbf24", fontsize=7.8, ha="center", va="bottom", fontweight="bold", zorder=7)

        dz_rect = patches.Rectangle((0.0, 11.6), 10.5, 3.4, linewidth=0.9, edgecolor="#94a3b8", facecolor="#94a3b8", alpha=0.09, linestyle=":", zorder=2)
        ax.add_patch(dz_rect)
        ax.text(5.25, 14.55, "左上低矮隧道/死角区", color="#cbd5e1", fontsize=7.4, ha="center", va="top", zorder=7)

        ax.axvline(14.0, color="#ef4444", linestyle="--", linewidth=1.35, alpha=0.9, label="中线 (14m)" if i == 0 else None)
        ax.text(14.25, 14.4, "敌方半场 →", color="#fca5a5", fontsize=8.0, fontweight="bold", va="top", zorder=7)

        ax.scatter([1.4], [13.0], c="#10b981", marker="s", s=55, zorder=6, label="己方补给区" if i == 0 else None)
        ax.scatter([5.9], [7.5], c="#22d3ee", marker="^", s=62, zorder=6, label="己方前哨高地" if i == 0 else None)
        ax.scatter([22.1], [7.5], c="#f43f5e", marker="v", s=62, zorder=6, label="敌方前哨高地" if i == 0 else None)

        gx, gy, all_x, all_y = [], [], [], []
        red_plotted = blue_plotted = False
        for r in recs:
            traj = np.asarray(r["diagnostics"]["trajectory_xy"], dtype=np.float32)
            goals = np.asarray(r["diagnostics"]["goal_xy"], dtype=np.float32)
            if len(traj) > 1:
                all_x.extend(traj[:, 0].tolist())
                all_y.extend(traj[:, 1].tolist())
                is_red = r.get("side") == "red"
                col = "#38bdf8" if is_red else "#c084fc"
                lbl = None
                if i == 0 and is_red and not red_plotted:
                    lbl = "红方轨迹"; red_plotted = True
                elif i == 0 and (not is_red) and not blue_plotted:
                    lbl = "蓝方轨迹"; blue_plotted = True
                ax.plot(traj[:, 0], traj[:, 1], color=col, linewidth=1.25, alpha=0.76, label=lbl, zorder=5)
            if len(goals) > 0:
                gx.extend(goals[:, 0].tolist())
                gy.extend(goals[:, 1].tolist())
        if gx:
            ax.scatter(gx, gy, c="#fbbf24", s=4.5, alpha=0.18, zorder=4, label="下发目标点" if i == 0 else None)

        ax.set_title(f"模型：{label}（{len(recs)} 局轨迹与目标分布）", fontsize=10.8, fontweight="bold", color="#0f172a", pad=6)
        ax.set_xlabel("标准场地 X 坐标 (米，己方基地→敌方基地)", fontsize=8.6, color="#334155")
        ax.set_ylabel("标准场地 Y 坐标 (米)", fontsize=8.6, color="#334155")
        ax.grid(True, color="#1e293b", linewidth=0.5)
        if i == 0:
            legend_handles, legend_labels = ax.get_legend_handles_labels()

        # ---- Right Panel: Structured Chinese Info & Tactical Diagnosis Card ----
        o = summarize_suite(recs)
        sp = _spatial_summary(recs)
        xa = np.asarray(all_x, dtype=np.float32) if all_x else np.zeros(1, dtype=np.float32)
        ya = np.asarray(all_y, dtype=np.float32) if all_y else np.zeros(1, dtype=np.float32)
        dz_pct = float(np.mean((xa < 10.5) & (ya > 11.6)) * 100.0)
        maxx = max((r["diagnostics"]["pos_x_max"] for r in recs), default=0.0)
        n_red = sum(1 for r in recs if r.get("side") == "red")
        n_blue = sum(1 for r in recs if r.get("side") == "blue")
        n_opps = len({r.get("opponent") for r in recs})
        n_allies = len({r.get("teammate", "strategy3_baseline") for r in recs})
        bench_names = sorted({str(r.get("benchmark", "eval")) for r in recs})
        deaths_pk = sum(int(r.get("spatial", {}).get("deaths_in_pocket", 0)) for r in recs) if all("spatial" in r for r in recs) else None
        death_str = f"{o['total_deaths']}（窝点内 {deaths_pk} 死）" if deaths_pk is not None else f"{o['total_deaths']}"

        ax_info.set_xlim(0, 1)
        ax_info.set_ylim(0, 1)
        ax_info.axis("off")
        card = patches.FancyBboxPatch((0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.015,rounding_size=0.025", facecolor="#f8fafc", edgecolor="#cbd5e1", linewidth=1.2)
        ax_info.add_patch(card)
        header = patches.FancyBboxPatch((0.01, 0.875), 0.98, 0.115, boxstyle="round,pad=0.012,rounding_size=0.02", facecolor="#1e293b", edgecolor="#1e293b")
        ax_info.add_patch(header)
        ax_info.text(0.04, 0.935, f"{label}  |  胜率 {o['win_rate']*100:.1f}% ({int(o['wins'])}/{o['n_games']})", color="#ffffff", fontsize=10.5, fontweight="bold", va="center")

        info_lines = [
            f"【基本信息】基准: {','.join(bench_names)} | 红{n_red}/蓝{n_blue} | {n_opps}对手 × {n_allies}队友",
            f"【核心战力】场均伤 {o['mean_damage']:.0f} | DPM {o['pooled_damage_per_alive_min']:.1f} | 阵亡 {death_str}",
            f"            前哨敌控 {o['mean_enemy_control_fraction']*100:.1f}% | 低速卡滞 {o['mean_stuck_cmd_s']:.1f}s/局 | 恢复闭环 {o['recovery_success_rate']*100:.0f}%",
            f"【空间前压】敌方半场 {sp['enemy_half']:.1f}% | p90_X {sp['p90_x']:.2f}m | 最远 maxX {maxx:.2f}m",
            f"            窝点占比 {sp['pocket']:.1f}% | 左上死角 {dz_pct:.1f}% | 空间熵 {o['mean_spatial_entropy_bits']:.2f} bits",
            f"            三路分布：下路 {sp['lo']:.0f}% / 中路 {sp['mid']:.0f}% / 上路 {sp['up']:.0f}%",
            "────────────────────────────────────────",
            "【中文战术解析】",
        ]
        diag_bullets = _auto_chinese_diagnosis(recs, o, sp, dz_pct, maxx)
        if label in notes_map:
            diag_bullets.append(f"• 补充点评：{notes_map[label]}")
        for b in diag_bullets:
            info_lines.extend(_wrap_cjk(b, max_units=70))

        n_regular = sum(1 for ln in info_lines if not ln.startswith("─"))
        n_sep = len(info_lines) - n_regular
        avail_h = 0.848 - 0.088
        step_reg = min(0.042, (avail_h - n_sep * 0.022) / max(1, n_regular))
        font_sz = 7.8 if step_reg >= 0.039 else (7.35 if step_reg >= 0.035 else 6.9)

        y_cursor = 0.850
        for ln in info_lines:
            if y_cursor < 0.092:
                break
            is_sec = ln.startswith("【")
            col = "#0f172a" if is_sec else ("#94a3b8" if ln.startswith("─") else "#334155")
            weight = "bold" if is_sec else "normal"
            ax_info.text(0.034, y_cursor, ln, color=col, fontsize=font_sz, fontweight=weight, va="top", family="sans-serif")
            y_cursor -= step_reg if not ln.startswith("─") else 0.022

        ax_info.plot([0.034, 0.966], [0.066, 0.066], color="#e2e8f0", linewidth=0.8)
        ax_info.text(0.036, 0.026, f"证据范围：Arena 2027 仿真（实机未验证） | 源：{Path(src_path).parent.name}", color="#64748b", fontsize=7.1, va="bottom")

    if legend_handles:
        fig.legend(legend_handles, legend_labels, loc="lower center", ncol=7, frameon=True, fontsize=8.8, bbox_to_anchor=(0.5, 0.008))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved SOP-annotated trajectory report -> {out}")
    return 0


def cmd_pool_list(args) -> int:
    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    ratios = pool.get("opponent_sampling_weights", pool.get("sampling_ratios", {}))
    print(f"League Pool: {pool['schema']} (opponents={len(pool['opponents'])}, teammates={len(pool.get('teammates', []))}, ratios={ratios})")
    print("\n### Opponents")
    print("| ID | 层级 | 类型 | 战术画像 | SHA256(前12位) |")
    print("|---|---|---|---|---|")
    for op in pool["opponents"]:
        oid = op.get("id", op.get("opponent_id", "?"))
        prof = op.get("profile", op.get("tactical_profile", "-"))
        print(f"| `{oid}` | `{op['tier']}` | `{op['kind']}` | {prof} | `{op['sha256'][:12]}` |")
    if pool.get("teammates"):
        print("\n### Teammates")
        print("| ID | 风格层级 | 类型 | 队友画像 | SHA256(前12位) |")
        print("|---|---|---|---|---|")
        for tm in pool["teammates"]:
            print(f"| `{tm['id']}` | `{tm['tier']}` | `{tm['kind']}` | {tm['profile']} | `{tm['sha256'][:12]}` |")
    return 0


def cmd_pool_add(args) -> int:
    pool_path = Path(args.pool)
    pool = json.loads(pool_path.read_text(encoding="utf-8"))
    if any(op["opponent_id"] == args.id for op in pool["opponents"]):
        print(f"ERROR: opponent_id '{args.id}' already exists in pool (append-only policy).", file=sys.stderr)
        return 1
    src = Path(args.source)
    if not src.is_absolute():
        src = (ROOT / src).resolve()
    if not src.exists():
        print(f"ERROR: source path does not exist: {src}", file=sys.stderr)
        return 1
    entry = {
        "opponent_id": args.id,
        "tier": args.tier,
        "kind": args.kind,
        "target_main_agent": args.target,
        "added_date": datetime.now().strftime("%Y-%m-%d"),
        "source_path": str(src.relative_to(ROOT)) if src.is_relative_to(ROOT) else str(src),
        "sha256": file_sha256(src),
        "baseline_8192_record": args.record,
        "tactical_profile": args.profile,
    }
    pool["opponents"].append(entry)
    pool_path.write_text(json.dumps(pool, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Added '{args.id}' (sha256={entry['sha256'][:12]}) -> {pool_path}")
    return 0


def cmd_new_heldout(args) -> int:
    out = Path(args.out)
    if out.exists() and not args.force:
        print(f"ERROR: {out} already exists (pass --force to overwrite).", file=sys.stderr)
        return 1
    opponents = ["opus_guard", "opus_assault", "trident", "gemini38_2027_hunter", "step5_2027_echo"]
    conditions = []
    for idx, opp in enumerate(opponents):
        base_seed = int(args.seed_start) + idx * 1000
        for s in (base_seed, base_seed + 101):
            for side in ("red", "blue"):
                conditions.append({"opponent": opp, "seed": s, "side": side})
    payload = {
        "created_date": datetime.now().strftime("%Y-%m-%d"),
        "heldout": True,
        "used_for_selection": False,
        "seed_band": f"{args.seed_start}+",
        "conditions": conditions,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Created untouched {len(conditions)}-condition heldout plan -> {out} (sha256={file_sha256(out)[:12]})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pre = sub.add_parser("precheck", help="Run SOP GPU/git/tests/replay-audit precheck.")
    p_pre.add_argument("--require-gpu", action="store_true")
    p_pre.add_argument("--all-tests", action="store_true")
    p_pre.set_defaults(fn=cmd_precheck)

    p_sha = sub.add_parser("sha256", help="Compute size and SHA256 table for files.")
    p_sha.add_argument("paths", nargs="+")
    p_sha.add_argument("--json", action="store_true")
    p_sha.set_defaults(fn=cmd_sha256)

    p_cmp = sub.add_parser("compare", help="Build comparison table from episodes.json specs (label=path:sys[@bench]).")
    p_cmp.add_argument("runs", nargs="+")
    p_cmp.set_defaults(fn=cmd_compare)

    p_plt = sub.add_parser("plot-traj", help="Render SOP-standard Chinese-annotated trajectory cards PNG from episodes.json specs.")
    p_plt.add_argument("--runs", nargs="+", required=True)
    p_plt.add_argument("--out", required=True)
    p_plt.add_argument("--title", default="RMUC 2027 哨兵轨迹与中文战术解析图")
    p_plt.add_argument("--cols", type=int, default=1)
    p_plt.add_argument("--note", action="append", default=[], help="Optional extra Chinese note per model: `label=补充中文解析`.")
    p_plt.set_defaults(fn=cmd_plot_traj)

    p_pl = sub.add_parser("pool-list", help="List League Opponent Pool entries.")
    p_pl.add_argument("--pool", default=str(DEFAULT_POOL))
    p_pl.set_defaults(fn=cmd_pool_list)

    p_pa = sub.add_parser("pool-add", help="Append verified Exploiter to League Opponent Pool.")
    p_pa.add_argument("--id", required=True)
    p_pa.add_argument("--source", required=True)
    p_pa.add_argument("--tier", choices=("base_strong", "latest_exploiter", "historical_exploiter"), default="latest_exploiter")
    p_pa.add_argument("--kind", default="learned_exploiter")
    p_pa.add_argument("--target", required=True)
    p_pa.add_argument("--record", default="pending")
    p_pa.add_argument("--profile", required=True)
    p_pa.add_argument("--pool", default=str(DEFAULT_POOL))
    p_pa.set_defaults(fn=cmd_pool_add)

    p_ho = sub.add_parser("new-heldout", help="Generate a fresh untouched 20-condition held-out plan JSON.")
    p_ho.add_argument("--seed-start", type=int, default=22171000)
    p_ho.add_argument("--out", required=True)
    p_ho.add_argument("--force", action="store_true")
    p_ho.set_defaults(fn=cmd_new_heldout)

    args = p.parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())

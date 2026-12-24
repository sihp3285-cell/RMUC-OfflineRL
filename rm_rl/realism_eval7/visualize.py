"""Generate multi-panel trajectory heatmaps, situational X-depth comparisons, and 6-axis radar plots."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render_diagnostic_figures(summary_payload: dict[str, Any], records: list[dict[str, Any]], out_dir: Path) -> dict[str, Path]:
    """Render two high-resolution diagnostic PNGs into `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["axes.unicode_minus"] = False

    # ---- Figure 1: 2x3 Canonical Field Trajectory & Goal Heatmap Grid -----------------------
    panels = [
        ("Suite A: Familiar Built-in AI\n(opus_guard + step5_echo)", lambda r: r["suite"] == "suite_a_familiar_ai"),
        ("Suite B1: Turtle Lead-Control\n(Anti-Camp / Refuses to Feed)", lambda r: r["suite"] == "suite_b_diverse_ood" and r["opponent"] == "turtle_lead_control"),
        ("Suite B2: Wolfpack Anti-Sentry\n(3-Unit Surround & Kite @ 6m)", lambda r: r["suite"] == "suite_b_diverse_ood" and r["opponent"] == "wolfpack_anti_sentry"),
        ("Suite B3: Split-Push & Feint\n(7.7m Decoy + Outpost Raid)", lambda r: r["suite"] == "suite_b_diverse_ood" and r["opponent"] == "split_feint_outpost"),
        ("Suite B4: RMUC 2026 Real Shadow\n(UPC vs HITsz Regional Trajectory)", lambda r: r["suite"] == "suite_b_diverse_ood" and r["opponent"] == "shadow_human_2026"),
        ("Suite C: Sim2Real Compound Stress\n(Wireless Loss + Chassis Lag + Weak Ally)", lambda r: r["suite"] == "suite_c_sim2real_stress"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    fig.suptitle(
        "RMUC 2027 Frozen 8192+Repair (StableController) — Canonical 28m×15m Trajectory & Goal Distribution",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    for ax, (title, pred) in zip(axes.flat, panels):
        sub = [r for r in records if pred(r)]
        ax.set_xlim(0, 28)
        ax.set_ylim(0, 15)
        ax.set_facecolor("#121824")
        # Draw field zones: own half, midline x=14, supply (1.4, 13.0), own central (5.9, 7.5), enemy central (22.1, 7.5)
        ax.axvline(14.0, color="#ff6b6b", linestyle="--", linewidth=1.3, alpha=0.85, label="Midline (14m)")
        ax.axvline(10.0, color="#ffd166", linestyle=":", linewidth=1.0, alpha=0.6)
        ax.scatter([1.4], [13.0], c="#06d6a0", marker="s", s=55, zorder=6, label="Own Supply")
        ax.scatter([5.9], [7.5], c="#4cc9f0", marker="^", s=60, zorder=6, label="Own Central")
        ax.scatter([22.1], [7.5], c="#f72585", marker="v", s=60, zorder=6, label="Enemy Central")

        all_gx, all_gy = [], []
        for idx, rec in enumerate(sub):
            traj = np.asarray(rec["diagnostics"]["trajectory_xy"], dtype=np.float32)
            goals = np.asarray(rec["diagnostics"]["goal_xy"], dtype=np.float32)
            if len(traj) > 1:
                color = "#38bdf8" if rec["side"] == "red" else "#a78bfa"
                ax.plot(traj[:, 0], traj[:, 1], color=color, linewidth=1.35, alpha=0.78)
                ax.scatter([traj[-1, 0]], [traj[-1, 1]], color=color, s=22, zorder=5)
            if len(goals) > 0:
                all_gx.extend(goals[:, 0].tolist())
                all_gy.extend(goals[:, 1].tolist())
        if all_gx:
            ax.scatter(all_gx, all_gy, c="#fbbf24", s=7, alpha=0.28, zorder=4, label="Issued Goals")

        if sub:
            w = sum(r["diagnostics"]["win"] for r in sub)
            dmg = np.mean([r["diagnostics"]["damage_dealt"] for r in sub])
            ent = np.mean([r["diagnostics"]["spatial_entropy_bits"] for r in sub])
            maxx = max(r["diagnostics"]["pos_x_max"] for r in sub)
            deaths = sum(r["diagnostics"]["deaths"] for r in sub)
            stat_str = f"Win {w:.0f}/{len(sub)} | Dmg {dmg:.0f} | Deaths {deaths} | H={ent:.2f}b | maxX={maxx:.1f}m"
        else:
            stat_str = "No games"

        ax.set_title(f"{title}\n{stat_str}", fontsize=9.5, pad=6)
        ax.set_xlabel("Canonical X (m)  [0=Own Base → 28=Enemy Base]", fontsize=8.5)
        ax.set_ylabel("Canonical Y (m)", fontsize=8.5)
        ax.grid(True, color="#2a364f", linewidth=0.5, alpha=0.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=True, fontsize=9.5)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    traj_png = out_dir / "trajectory_heatmaps_by_suite.png"
    fig.savefig(traj_png)
    plt.close(fig)

    # ---- Figure 2: 6-Axis Capability Radar + Situational X-Depth Comparison -----------------
    suites_meta = [
        ("suite_a_familiar_ai", "Suite A: Familiar AI (Nominal)", "#2563eb"),
        ("suite_b_diverse_ood", "Suite B: Anti-Camp + 2026 Human Shadow", "#d97706"),
        ("suite_c_sim2real_stress", "Suite C: Sim2Real Stress (Link+Chassis+Ally)", "#dc2626"),
    ]
    radar_keys = [
        "Win Rate",
        "Firepower",
        "Survival",
        "Outpost Ctrl",
        "Spatial Agility",
        "Proactive Play",
    ]
    raw_key_map = [
        "胜率表现 (Win Rate)",
        "存活火力 (Firepower)",
        "生存韧性 (Survival)",
        "阵地控制 (Outpost Ctrl)",
        "空间机动熵 (Spatial Agility)",
        "逆风主动性 (Proactive Play)",
    ]

    fig = plt.figure(figsize=(15.5, 6.6), dpi=160)
    ax_radar = fig.add_subplot(1, 2, 1, polar=True)
    angles = np.linspace(0, 2 * math.pi, len(radar_keys), endpoint=False).tolist()
    angles += angles[:1]

    for s_id, label, color in suites_meta:
        s_data = summary_payload["suites"].get(s_id)
        if not s_data:
            continue
        scores = [s_data["radar_scores_0_100"][k] for k in raw_key_map]
        scores += scores[:1]
        ax_radar.plot(angles, scores, color=color, linewidth=2.2, label=label)
        ax_radar.fill(angles, scores, color=color, alpha=0.14)

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(radar_keys, fontsize=10, fontweight="bold")
    ax_radar.set_ylim(0, 100)
    ax_radar.set_yticks([20, 40, 60, 80, 100])
    ax_radar.set_title("6-Axis Decision Capability Radar (0–100)\nOOD Generalization & Sim2Real Drop-off", fontsize=11.5, fontweight="bold", pad=18)
    ax_radar.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), fontsize=9)

    ax_bar = fig.add_subplot(1, 2, 2)
    sit_labels = ["Leading\n(Ahead)", "Even\n(Balanced)", "Trailing\n(Behind — Needs Push)"]
    sit_keys = ["leading", "even", "trailing"]
    x_idx = np.arange(len(sit_keys))
    width = 0.25

    for i, (s_id, label, color) in enumerate(suites_meta):
        s_data = summary_payload["suites"].get(s_id)
        if not s_data:
            continue
        vals = [s_data["situational_x_depth"][k]["pos_x_mean"] or 0.0 for k in sit_keys]
        bars = ax_bar.bar(x_idx + (i - 1) * width, vals, width=width, color=color, alpha=0.85, label=label)
        for b, v in zip(bars, vals):
            if v > 0:
                ax_bar.text(b.get_x() + b.get_width() / 2, v + 0.22, f"{v:.1f}m", ha="center", va="bottom", fontsize=8.5)

    ax_bar.axhline(14.0, color="#dc2626", linestyle="--", linewidth=1.3, label="Field Midline (14.0m)")
    ax_bar.axhline(5.9, color="#0284c7", linestyle=":", linewidth=1.1, label="Own Central Anchor (5.9m)")
    ax_bar.set_xticks(x_idx)
    ax_bar.set_xticklabels(sit_labels, fontsize=10, fontweight="bold")
    ax_bar.set_ylim(0, 18.0)
    ax_bar.set_ylabel("Mean Canonical Sentry X Position (m)", fontsize=10)
    ax_bar.set_title("Situational Positioning Test: Does the Policy Push When Trailing?", fontsize=11.5, fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)
    ax_bar.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    radar_png = out_dir / "capability_and_situational_gap.png"
    fig.savefig(radar_png, bbox_inches="tight")
    plt.close(fig)

    return {
        "trajectory_heatmaps": traj_png,
        "capability_radar": radar_png,
    }

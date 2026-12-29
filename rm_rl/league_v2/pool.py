"""League v2 Manifest Builder, Loader & Sampling Helpers (19 Opponents × 8 Teammates)."""
from __future__ import annotations

import copy
from datetime import datetime
import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ARENA_LIB_DIR = Path(
    "/home/delphine/.config/Arena-1/.arena_data/strategy-library/versions/"
    "d91ddfa67455e2a4112dde6970f3f8b7f4af335aa42fd7f4df15a65b11715ed8/strategies"
)
DEFAULT_BASELINE_PATH = Path("/home/delphine/rm/arena_strategy_backup/strategy3_baseline.py")
DEFAULT_POOL_V2_PATH = ROOT / "configs/league/pool_v2.json"
DEFAULT_STRATEGIES_V2_DIR = ROOT / "configs/league/strategies_v2"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rel_or_abs(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path.resolve())


def build_pool_v2_manifest(
    baseline_path: Path = DEFAULT_BASELINE_PATH,
    strategies_dir: Path = DEFAULT_STRATEGIES_V2_DIR,
    out_path: Path = DEFAULT_POOL_V2_PATH,
) -> dict[str, Any]:
    """Generate League v2 custom scripts and write verified `configs/league/pool_v2.json`."""
    from .exploiters import generate_league_v2_strategies

    gen_paths = generate_league_v2_strategies(baseline_path, strategies_dir)

    def _entry(eid: str, tier: str, kind: str, path: Path, profile: str) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Missing strategy for {eid}: {path}")
        return {
            "id": eid,
            "tier": tier,
            "kind": kind,
            "source_path": _rel_or_abs(path),
            "sha256": _sha256(path),
            "profile": profile,
        }

    realism_dir = ROOT / "rm_runs/realism_eval7_20261214/strategies"
    trident_path = ROOT / "arena_ref/legacy-strategies/gpt61_sol_max_2027/strategy.py"

    opponents = [
        # Tier 1: Core Built-in Strong AIs (5)
        _entry("gemini38_2027_hunter", "base_strong", "builtin_rule", ARENA_LIB_DIR / "gemini38_2027_hunter/strategy.py", "Aggressive corridor rusher; anti-forgetting firepower check."),
        _entry("opus_guard", "base_strong", "builtin_rule", ARENA_LIB_DIR / "claude_opus55_xhigh_2027_adaptive_2772_guard/strategy.py", "Disciplined defensive guard that punishes passive waiting."),
        _entry("opus_assault", "base_strong", "builtin_rule", ARENA_LIB_DIR / "claude_opus55_xhigh_2027_adaptive_2772_assault/strategy.py", "High-tempo coordinated multi-unit assault."),
        _entry("step5_2027_echo", "base_strong", "builtin_rule", ARENA_LIB_DIR / "step5_2027_echo/strategy.py", "Balanced mid-tempo skirmisher."),
        _entry("trident", "base_strong", "builtin_rule", trident_path, "Three-lane pressure script."),
        # Tier 2: Expanded Orthogonal Built-in RMUC 2027 AIs (11 strictly unique SHA256 scripts!)
        _entry("gpt61_2027_pressure", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "gpt61_2027_pressure/strategy.py", "Continuous multi-lane forward pressure (natural anti-pocket destroyer!)."),
        _entry("gpt61_2027_control", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "gpt61_2027_control/strategy.py", "Structured map & outpost control."),
        _entry("gpt61_2027_trident", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "gpt61_2027_trident/strategy.py", "Arena-lib RMUC 2027 three-lane trident pressure."),
        _entry("gpt61_sol_max_2027", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "gpt61_sol_max_2027/strategy.py", "Arena-lib RMUC 2027 sol-max all-round script."),
        _entry("dsv41_1017_heavy", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "dsv41_1017_heavy/strategy.py", "Heavy-centric siege & zone anchor."),
        _entry("dsv41_1017_pair_omni", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "dsv41_1017_pair_omni/strategy.py", "Paired omni-directional flanking."),
        _entry("dsv41_1017_sentry", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "dsv41_1017_sentry/strategy.py", "Sentry-centered high-aggression skirmish script."),
        _entry("dsv41_2027_control", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "dsv41_2027_control/strategy.py", "DSV 2027 macro map control."),
        _entry("gemini38_2027_blitz", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "gemini38_2027_blitz/strategy.py", "High-speed early blitz tempo."),
        _entry("gemini38_2027_tech_overload", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "gemini38_2027_tech_overload/strategy.py", "Economy/tech-rush overload pressure."),
        _entry("deepseek_flash_2027_anchor", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "deepseek_flash_2027_anchor/strategy.py", "Anchor-based mid-field defensive formation."),
        _entry("opus_adaptive_balanced", "expanded_builtin", "builtin_rule", ARENA_LIB_DIR / "claude_opus55_xhigh_2027_adaptive_2772/strategy.py", "Balanced adaptive Opus 2027 macro script."),
        # Tier 3: Historical Exploiters & Real-Match Shadow (4)
        _entry("turtle_lead_control", "historical_exploiter", "parametric_script", realism_dir / "turtle_lead_control.py", "Lead-capturing deep turtle."),
        _entry("wolfpack_anti_sentry", "historical_exploiter", "parametric_script", realism_dir / "wolfpack_anti_sentry.py", "Multi-unit 6m kite focus-fire on sentry."),
        _entry("split_feint_outpost", "historical_exploiter", "parametric_script", realism_dir / "split_feint_outpost.py", "7.7m decoy + outpost raid feint."),
        _entry("shadow_human_2026", "historical_exploiter", "human_shadow_26to27", realism_dir / "shadow_human_2026.py", "Real 2026 tournament macro trajectories isolated onto 2027 rules."),
        # Tier 4: NEW Anti-Pocket & Anti-Camp Exploiters (3)
        _entry("pocket_punisher_focus", "anti_pocket_exploiter", "exploiter_v2", gen_paths["pocket_punisher_focus"], "3-unit dual-arc crossfire shredding static lower-right outpost-pocket campers."),
        _entry("pocket_pincer_flank", "anti_pocket_exploiter", "exploiter_v2", gen_paths["pocket_pincer_flank"], "Upper-mid rear flank retreat cut + lower-corridor anvil pincer."),
        _entry("anti_camp_kite", "anti_pocket_exploiter", "exploiter_v2", gen_paths["anti_camp_kite"], "Strictly avoids lower-right pocket killzone; dominates upper lane to force midline crossing."),
    ]

    teammates = [
        _entry("strategy3_baseline", "balanced", "builtin_rule", baseline_path, "Standard reference teammates."),
        _entry("aggressive_wingman_ally", "aggressive_push", "teammate_v2", gen_paths["aggressive_wingman_ally"], "Coordinated upper/mid-lane wave-pushing teammates (x=15..20.5m)."),
        _entry("gemini38_2027_blitz", "aggressive_push", "builtin_rule", ARENA_LIB_DIR / "gemini38_2027_blitz/strategy.py", "Fast early-tempo pushing teammates."),
        _entry("gpt61_2027_pressure", "pressure_flank", "builtin_rule", ARENA_LIB_DIR / "gpt61_2027_pressure/strategy.py", "Relentless multi-lane pressure teammates."),
        _entry("dsv41_2027_control", "map_control", "builtin_rule", ARENA_LIB_DIR / "dsv41_2027_control/strategy.py", "Disciplined DSV 2027 map-control teammates."),
        _entry("dsv41_1017_pair_omni", "flank_pair", "builtin_rule", ARENA_LIB_DIR / "dsv41_1017_pair_omni/strategy.py", "Paired omni-directional flanking teammates."),
        _entry("deepseek_flash_2027_anchor", "defensive_hold", "builtin_rule", ARENA_LIB_DIR / "deepseek_flash_2027_anchor/strategy.py", "Defensive anchor-hold teammates."),
        _entry("weak_passive_ally", "passive_stressor", "parametric_script", realism_dir / "weak_passive_ally.py", "Hesitant rear-guard teammates (Sim2Real adversity carry test)."),
    ]

    manifest = {
        "schema": "rmuc2027-league-pool-v2",
        "created_date": datetime.now().strftime("%Y-%m-%d"),
        "sop_ref": "docs/TRAINING_SOP.md#14",
        "opponent_sampling_weights": {
            "base_strong": 0.25,
            "expanded_builtin": 0.25,
            "historical_exploiter": 0.15,
            "anti_pocket_exploiter": 0.35,
        },
        "teammate_sampling_policy": "uniform_across_styles_with_sim2real_stress",
        "opponents": opponents,
        "teammates": teammates,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def load_pool_v2(path: Path = DEFAULT_POOL_V2_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_strategy_path(source_path: str) -> str:
    # Frozen manifests retain the original path. Resolve the identical archived script.
    if source_path == "arena_ref/arena-0.8.0-beta.2/app/examples/gpt61_sol_max_2027/strategy.py":
        source_path = "arena_ref/legacy-strategies/gpt61_sol_max_2027/strategy.py"
    p = Path(source_path)
    return str(p if p.is_absolute() else (ROOT / p).resolve())


def register_pool_v2_in_config(base_cfg: dict[str, Any], pool: dict[str, Any] | None = None) -> tuple[dict[str, Any], dict[str, str], dict[str, str]]:
    """Return `(cfg_with_all_runners, opp_paths, ally_paths)` ready for `SpecialistEnv`."""
    pool = pool or load_pool_v2()
    cfg = copy.deepcopy(base_cfg)
    opp_paths: dict[str, str] = {}
    ally_paths: dict[str, str] = {}
    for entry in pool["opponents"]:
        p = resolve_strategy_path(entry["source_path"])
        cfg["opponents"][entry["id"]] = p
        opp_paths[entry["id"]] = p
    for entry in pool["teammates"]:
        p = resolve_strategy_path(entry["source_path"])
        # Register under `ally__<id>` inside cfg['opponents'] so SpecialistEnv preloads & certifies it in self.runners!
        cfg["opponents"][f"ally__{entry['id']}"] = p
        ally_paths[entry["id"]] = p
    return cfg, opp_paths, ally_paths

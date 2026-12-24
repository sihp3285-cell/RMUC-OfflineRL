"""Full-scale RMUC 2027 League v2: Diverse Teammate Pool, Expanded Opponent Pool & Anti-Pocket Exploiters."""
from .exploiters import generate_league_v2_strategies
from .pool import build_pool_v2_manifest, load_pool_v2, register_pool_v2_in_config

__all__ = [
    "generate_league_v2_strategies",
    "build_pool_v2_manifest",
    "load_pool_v2",
    "register_pool_v2_in_config",
]

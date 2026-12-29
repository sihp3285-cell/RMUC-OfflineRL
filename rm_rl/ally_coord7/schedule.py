"""Optional feedback multipliers applied after the trainer's baseline decay."""
from dataclasses import asdict, dataclass
import math


@dataclass
class AdaptivePPOScheduler:
    mode: str = "fixed"
    target_kl: float = .028
    lr_scale: float = 1.
    entropy_scale: float = 1.
    mi_scale: float = 1.

    def __post_init__(self):
        if self.mode not in ("fixed", "adaptive") or not 0 < self.target_kl < math.inf:
            raise ValueError("invalid scheduler configuration")
        if not (.25 <= self.lr_scale <= 1.25 and .5 <= self.entropy_scale <= 2.
                and .5 <= self.mi_scale <= 2.):
            raise ValueError("invalid scheduler scale")

    def values(self, lr, ent_coef, bal_coef, cond_ent_penalty):
        if self.mode == "fixed":
            return lr, ent_coef, bal_coef, cond_ent_penalty
        return (lr*self.lr_scale, ent_coef*self.entropy_scale,
                bal_coef*self.mi_scale, cond_ent_penalty*self.mi_scale)

    def step(self, stats):
        if self.mode == "fixed":
            return
        kl = float(stats["approx_kl"])
        if stats["early_stopped"] or not math.isfinite(kl) or kl > self.target_kl:
            self.lr_scale = max(.25, self.lr_scale*.9)
            return
        if not stats.get("updates", 1):
            return
        if kl < .5*self.target_kl:
            self.lr_scale = min(1.25, self.lr_scale*1.02)
        mi, cond = float(stats["mode_mi"]), float(stats["h_cond"])
        if not all(map(math.isfinite, (mi, cond))) or mi+cond <= 0:
            return
        # Low information with low conditional entropy suggests mode starvation.
        # Raise both MI coefficients together to preserve their original ratio.
        low = mi < .05
        self.mi_scale = .95*self.mi_scale + .05*(1.5 if low else 1.)
        self.entropy_scale = .95*self.entropy_scale + .05*(1.25 if low and cond < .5 else 1.)

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        if set(state) != set(self.state_dict()):
            raise ValueError("incomplete scheduler state")
        restored = type(self)(**state)
        self.__dict__.update(restored.state_dict())

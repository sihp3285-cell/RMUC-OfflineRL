"""Mixture of diagonal bivariate Gaussians in untransformed coordinates."""
import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.distributions import Categorical


def _working_precision(x: Tensor) -> Tensor:
    # Squaring standardized residuals can overflow in half precision.
    return x.float() if x.dtype in (torch.float16, torch.bfloat16) else x


class MDN2DHead(nn.Module):
    """Project [..., D] features to K logits, K means and K log scales."""

    def __init__(self, in_dim: int, num_components: int = 3,
                 min_log_std: float = -3.0, max_log_std: float = 0.5,
                 init_mu: Sequence[tuple[float, float]] | None = None):
        super().__init__()
        if in_dim < 1 or num_components < 1:
            raise ValueError("in_dim and num_components must be positive")
        if not (math.isfinite(min_log_std) and math.isfinite(max_log_std)
                and min_log_std <= max_log_std):
            raise ValueError("expected finite, ordered log scale bounds")
        self.num_components = num_components
        self.min_log_std = min_log_std
        self.max_log_std = max_log_std
        self.projection = nn.Linear(in_dim, 5 * num_components)
        if init_mu is not None:
            bias = self.projection.bias
            centers = torch.as_tensor(init_mu, dtype=bias.dtype, device=bias.device)
            if centers.shape != (num_components, 2) or not centers.isfinite().all():
                raise ValueError("init_mu must contain one finite pair per component")
            with torch.no_grad():
                bias.view(num_components, 5)[:, 1:3].copy_(centers)

    def forward(self, feat: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        raw = self.projection(feat).unflatten(-1, (self.num_components, 5))
        return (raw[..., 0], raw[..., 1:3],
                raw[..., 3:].clamp(self.min_log_std, self.max_log_std))

    @staticmethod
    def log_prob(pi_logits: Tensor, mu: Tensor, log_std: Tensor, actions: Tensor) -> Tensor:
        """Marginal log density, summing over all possible component choices."""
        if actions.shape != (*pi_logits.shape[:-1], 2):
            raise ValueError("expected actions [..., 2] matching logits [..., K]")
        scale_log = _working_precision(log_std)
        z = (actions.unsqueeze(-2) - _working_precision(mu)) * (-scale_log).exp()
        log_component = (-0.5 * z.square() - scale_log).sum(-1) - math.log(2 * math.pi)
        log_pi = _working_precision(pi_logits).log_softmax(-1)
        return torch.logsumexp(log_pi + log_component, dim=-1)

    def nll_loss(self, pi_logits: Tensor, mu: Tensor, log_std: Tensor, targets: Tensor,
                 mask: Tensor | None = None, pi_entropy_coef: float = 0.01,
                 balance_coef: float = 0.0) -> dict:
        """Average over valid steps. Padding may contain NaN targets.

        balance_loss is unscaled KL(uniform || mean mixture weights).
        argmax_comp_dist is a detached [K] vector of hard selection rates.
        """
        if mask is not None:
            if mask.shape != pi_logits.shape[:-1] or not mask.any():
                raise ValueError("mask must match the leading dimensions and select valid steps")
            valid = mask.bool()
            pi_logits, mu, log_std, targets = (
                x[valid] for x in (pi_logits, mu, log_std, targets)
            )
        nll = -self.log_prob(pi_logits, mu, log_std, targets).mean()
        k = pi_logits.size(-1)
        scores = _working_precision(pi_logits).reshape(-1, k)
        if scores.size(0) == 0:
            raise ValueError("expected at least one valid step")
        mixture = Categorical(logits=scores)
        entropy = mixture.entropy().mean()
        # Average in log space so even severely underused components get gradients.
        log_mean = torch.logsumexp(mixture.logits, dim=0) - math.log(scores.size(0))
        balance = -math.log(k) - log_mean.mean()
        winners = scores.argmax(-1)
        rates = F.one_hot(winners, k).to(scores.dtype).mean(0)
        loss = nll - pi_entropy_coef * entropy
        if balance_coef != 0:
            loss = loss + balance_coef * balance
        return dict(loss=loss, nll=nll, pi_entropy=entropy, balance_loss=balance,
                    argmax_comp_dist=rates)

    def sample(self, pi_logits: Tensor, mu: Tensor, log_std: Tensor,
               deterministic: bool = False) -> tuple[Tensor, Tensor, Tensor]:
        """Select one component. Treat the sampled action as fixed for log_prob."""
        with torch.no_grad():
            idx = (pi_logits.argmax(-1) if deterministic
                   else Categorical(logits=_working_precision(pi_logits)).sample())
            index = idx[..., None, None].expand(*idx.shape, 1, 2)
            action = mu.gather(-2, index).squeeze(-2)
            if not deterministic:
                std = log_std.gather(-2, index).squeeze(-2).exp()
                action = torch.normal(action, std)
        return action, self.log_prob(pi_logits, mu, log_std, action), idx

    @staticmethod
    def approx_entropy(pi_logits: Tensor, mu: Tensor, log_std: Tensor) -> Tensor:
        """Joint entropy H(component, action), an upper bound on H(action).

        Independent of means. Differential entropy can be negative at small scales.
        """
        weights = Categorical(logits=_working_precision(pi_logits))
        conditional = _working_precision(log_std).sum(-1) + math.log(2 * math.pi * math.e)
        return weights.entropy() + (weights.probs * conditional).sum(-1)

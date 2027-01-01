"""The learned bidder: one network for the bid (actor) and one that predicts the final reward (critic)."""

import torch
import torch.nn as nn
from torch.distributions import Beta, Categorical

from squad_rl.actions import BID, highest_bid


class Reader(nn.Module):
    """Rivals are read as a set: the same small network for each, then mean and maximum, so order and names do not matter."""

    def __init__(self, widths, hidden, extra=0):
        super().__init__()
        self.rival = nn.Sequential(nn.Linear(2 * widths["team"], hidden // 2), nn.SiLU(), nn.Linear(hidden // 2, hidden // 2), nn.SiLU())
        self.body = nn.Sequential(nn.Linear(widths["team"] + hidden + widths["rest"] + extra, hidden), nn.LayerNorm(hidden), nn.SiLU(),
                                  nn.Linear(hidden, hidden), nn.SiLU())

    def forward(self, seen, extra=None):
        ours, rivals = seen["ours"], seen["rivals"]
        r = self.rival(torch.cat([rivals, ours[:, None].expand_as(rivals)], 2))
        x = [ours, r.mean(1), r.amax(1), seen["rest"]] + ([] if extra is None else [extra])
        return self.body(torch.cat(x, 1))


class Agent(nn.Module):
    def __init__(self, widths, cfg):
        super().__init__()
        h = cfg.hidden
        self.sees_limits = cfg.critic_sees_limits
        self.actor, self.critic = Reader(widths, h), Reader(widths, h, widths["hidden"] if self.sees_limits else 0)
        self.act, self.value = nn.Linear(h, 5), nn.Linear(h, 1)
        nn.init.orthogonal_(self.act.weight, 0.01)
        nn.init.zeros_(self.value.weight)
        # Starts as a bidder that mostly bids near the middle, so that the first squads are not empty.
        self.act.bias.data = torch.tensor([0.0, 0.0, 1.5, 0.5, 0.5])

    def choices(self, seen):
        out = self.act(self.actor(seen))
        return Categorical(logits=out[:, :3]), Beta(*(1 + nn.functional.softplus(out[:, 3:])).unbind(1))

    def worth(self, seen):
        return self.value(self.critic(seen, seen["hidden"] if self.sees_limits else None))[:, 0]

    @staticmethod
    def log_prob(which, quantile, choice, q):
        """q only counts when it was used."""
        return which.log_prob(choice) + torch.where(choice == BID, quantile.log_prob(q), 0.0)

    @torch.no_grad()
    def sample(self, seen):
        which, quantile = self.choices(seen)
        choice, q = which.sample(), quantile.sample().clamp(1e-4, 1 - 1e-4)
        return choice, q, self.log_prob(which, quantile, choice, q)


class Learned:
    """A frozen agent as a policy. best=True takes the likeliest choice and the mean q, otherwise it draws as in training."""

    def __init__(self, agent, observer, best=True):
        self.agent, self.observer, self.best, self.log = agent, observer, best, None

    @torch.no_grad()
    def bid(self, sim):
        seen = self.observer(sim)
        if self.best:
            which, quantile = self.agent.choices(seen)
            choice, q = which.logits.argmax(1), quantile.mean
        else:
            choice, q, _ = self.agent.sample(seen)
        self.log = choice, q
        return highest_bid(sim, choice, q)

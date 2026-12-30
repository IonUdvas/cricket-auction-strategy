"""
A team's name has to earn its effect.

Every team starts with the same numbers (zeta_j = 0), and after each step of the training they are
pulled back towards zero:

    zeta_j  <-  zeta_j * (1 - learning rate * strength)

So a team keeps an effect of its own only as far as its bids keep asking for one, like a random
effect in a mixed model. Its purse, squad and needs are inputs of their own and are not touched.
"""

import torch


def start_teams_equal(model):
    """Sets the numbers of every team to zero, for a new model."""
    with torch.no_grad():
        model.intrinsic.team_embedding.weight.zero_()


def attach_team_shrink(optimizer, model, strength):
    """Shrink the team embedding after every step of `optimizer`."""
    if not strength:
        return None
    if strength < 0:
        raise ValueError("team_shrink must be 0 or more")
    e = model.intrinsic.team_embedding.weight

    @torch.no_grad()
    def hook(opt, args, kwargs):
        e.mul_(max(0.0, 1.0 - opt.param_groups[0]["lr"] * float(strength)))

    return optimizer.register_step_post_hook(hook)

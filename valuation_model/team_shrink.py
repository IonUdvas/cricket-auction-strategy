"""
Making a team's name earn its effect (training.team_shrink).

The team embedding starts at random N(0, 1) values and is not decayed, so what a
team's name does to a valuation starts as chance and is free to grow into
whatever fits the past.  From 2018 to 2025 the network learned to mark every
player down by about a third for KKR.  KKR did bid on fewer lots than its purse and
open slots predict in seven of those eight auctions, so some markdown is
plausible, but a third came from the random start.

With a strength above 0 every team starts at zero, i.e. identical, and after
each optimizer step the embeddings are pulled back towards zero:

    e  <-  e * (1 - lr * strength)

A team keeps an effect only as far as its bids keep asking for one, like a
random effect in a mixed model.  Its purse, squad and needs are separate inputs
and are not touched.
"""

from __future__ import annotations

import torch


def start_teams_equal(model):
    """Zero the team embedding.  For a new model only: fine-tuning a trained
    one keeps what it has."""
    with torch.no_grad():
        model.intrinsic.team_embedding.weight.zero_()


def attach_team_shrink(optimizer, model, strength):
    """Shrink the team embedding after every step of `optimizer`."""
    if not strength:
        return None
    if strength < 0:
        raise ValueError("training.team_shrink must be >= 0")
    e = model.intrinsic.team_embedding.weight
    if not e.requires_grad:     # frozen, e.g. while the joint model fine-tunes
        return None

    @torch.no_grad()
    def hook(opt, args, kwargs):
        e.mul_(max(0.0, 1.0 - opt.param_groups[0]["lr"] * float(strength)))

    return optimizer.register_step_post_hook(hook)

"""
Letting the network drop input columns (training.column_lasso).

A network does not drop a useless column by itself.  Every column starts with
random weights, and here they are barely touched afterwards: training runs a few
thousand steps at a learning rate of 1e-4 (longer, and it overfits the thousand
or so sales), and the weight decay of 1e-4 is far too small to remove anything
in that time.  So a column that carries nothing keeps the weights it was born
with, and its noise goes into every price.

This adds the missing force.  For each column, the weights that leave it are one
group, and after every optimizer step each group is pulled towards zero by a
fixed amount:

    w  <-  w * max(0, 1 - lr * strength / ||w||)

which is the proximal step of the group lasso.  A column whose gradient does not
push back reaches exactly zero and is out of the model; `dropped_columns` lists
them.  strength 0 turns it off.
"""

from __future__ import annotations

import torch


def input_weights(model):
    """[(block name, weight, first column, number of columns)] for every matrix
    that reads an input block.  The team embedding is not an input column."""
    m, out = model, []
    first = m.intrinsic.network[0].weight if len(m.intrinsic.network) else None
    roles = m.intrinsic.role_proj.weight
    if first is not None:
        n_player = first.shape[1] - roles.shape[0] - m.intrinsic.team_embedding.weight.shape[1]
        out.append(("player", first, 0, n_player))
    out.append(("role", roles, 0, roles.shape[1]))
    n_role = roles.shape[1]
    if len(m.auction.network):
        w = m.auction.network[0].weight
        out.append(("auction", w, 0, w.shape[1]))
    shared = getattr(m, "shared", None)
    if shared is not None and len(shared.network) and first is not None:
        w = shared.network[0].weight
        out += [("shared_player", w, 0, n_player),
                ("shared_role", w, n_player, n_role),
                ("shared_auction", w, n_player + n_role,
                 w.shape[1] - n_player - n_role)]
    return out


@torch.no_grad()
def shrink_columns(model, amount):
    """One proximal step: every input column's weights lose `amount` of norm.
    Frozen weights (the joint model's fine-tuning) are left as they are."""
    for _, w, start, n in input_weights(model):
        if not w.requires_grad:
            continue
        block = w[:, start:start + n]
        norm = block.norm(dim=0, keepdim=True)
        block.mul_((1.0 - amount / norm.clamp_min(1e-12)).clamp_min(0.0))


def attach_column_lasso(optimizer, model, strength):
    """Run `shrink_columns` after every step of `optimizer`."""
    if not strength:
        return None
    if strength < 0:
        raise ValueError("training.column_lasso must be >= 0")

    def hook(opt, args, kwargs):
        shrink_columns(model, opt.param_groups[0]["lr"] * float(strength))

    return optimizer.register_step_post_hook(hook)


@torch.no_grad()
def column_norms(model, columns):
    """{block: {column: norm of its weights}}.  `columns` maps "player", "role"
    and "auction" to the names, in the order the model reads them."""
    out = {}
    for block, w, start, n in input_weights(model):
        names = columns[block.replace("shared_", "")] if block != "shared_auction" \
            else columns["auction_state"]
        out[block] = dict(zip(names, w[:, start:start + n].norm(dim=0).tolist()))
    return out


def dropped_columns(model, columns):
    """Columns with no weight left in any part of the network, by block."""
    alive, seen = {}, {}
    for block, norms in column_norms(model, columns).items():
        key = block.replace("shared_", "").replace("auction_state", "auction")
        for c, v in norms.items():
            seen.setdefault(key, set()).add(c)
            if v > 0:
                alive.setdefault(key, set()).add(c)
    return {k: sorted(v - alive.get(k, set())) for k, v in seen.items()}

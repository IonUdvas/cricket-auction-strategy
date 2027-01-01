"""The rules of one sale: what a team can pay, when a fight starts, who wins and at what price."""

import torch

NO_BID = float("-inf")


def most_it_can_pay(purse, size, lowest_base, min_squad):
    """C = B - r max(0, 17 - n): enough is kept back to reach the smallest squad."""
    return purse - lowest_base[:, None] * (min_squad - 1 - size).clamp(min=0)


def bid_step(price, step_from, step_size):
    """(N,) the step above a standing bid. step_from, step_size: (N, B) bands."""
    at = (price[:, None] >= step_from).sum(1).clamp(min=1) - 1
    return step_size.gather(1, at[:, None])[:, 0]


def fight_bar(base, over, numbers, step):
    """theta = b (1 + theta_0 (1 crore / b)^gamma exp(eta (over - 1/2))), at least one bid step above b."""
    theta, gamma, eta = numbers.unbind(1)
    return base * (1 + torch.maximum(theta * (100.0 / base) ** gamma * torch.exp(eta * (over - 0.5)), step / base))


def resolve(bids, base, bar, step_from, step_size, tie):
    """
    bids: (N, K) highest bid of each team in lakh, NO_BID for none. bar: (N,), or the base price when any
    second bidder starts a fight. tie: (N, K) in 0..1, who wins when two teams stop at the same price.
    Returns sold (N,), winner (N,), price (N,), fight (N,).
    """
    bids = torch.where(bids >= base[:, None] * (1 - 1e-6), bids, NO_BID)
    sold = (bids > NO_BID).any(1)
    first, second = bids.topk(2, dim=1).values.unbind(1)
    at_top = bids >= first[:, None]
    winner = torch.where(at_top, tie, -1.0).argmax(1)
    fight = (bids >= bar[:, None] * (1 - 1e-6)).sum(1) >= 2
    floor = torch.where(fight, second, base)
    price = torch.where(fight, torch.minimum(floor + bid_step(floor, step_from, step_size), first), base)
    return sold, winner, torch.where(sold, price, 0.0), fight & sold

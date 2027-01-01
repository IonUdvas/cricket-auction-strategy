"""
Impact of a squad: its best playing 12 plus half of the best backup in each of six roles.

The best 12 is exact. Players fall into 8 classes (4 kinds, Indian or overseas), and within a class
the better one always plays first, so a 12 is a count per class. All counts that meet the rules are
listed once and scored together, for thousands of squads in one matrix product.

Two choices keep it exact and fast: the 12 is picked on v before the balls are scaled to 120, and the
backups are picked after the 12. An empty place is filled by a weak player, as few of them as possible.
"""

from itertools import product

import torch

from squad_rl.scenario import KINDS

MISSING, NEVER = 1e4, 1e6       # costs that make a filler the last resort, and an overseas filler impossible


def line_ups(cfg):
    """(8, size, C) which of the best players of each class play, for every allowed count of classes."""
    n = cfg.playing
    counts = []
    for bat, bowl, allr in product(range(n + 1), repeat=3):
        keep = n - bat - bowl - allr
        if keep >= cfg.min_keeper and bowl + allr >= cfg.min_bowl and bat + allr + keep >= cfg.min_bat:
            kinds = (bat, bowl, allr, keep)
            for abroad in product(*(range(min(k, cfg.playing_overseas) + 1) for k in kinds)):
                if sum(abroad) <= cfg.playing_overseas:
                    counts.append([k - a for k, a in zip(kinds, abroad)] + list(abroad))
    counts = torch.tensor(counts)
    return (torch.arange(n)[None, None] < counts[..., None]).permute(1, 2, 0).float(), counts


class SquadScore:
    def __init__(self, cfg, device="cpu"):
        self.cfg = cfg
        plays, counts = line_ups(cfg)
        self.plays, self.counts = plays.flatten(0, 1).to(device), counts.to(device)

    def best_twelve(self, value, kind, overseas, member, weak_value):
        """
        value, kind, overseas, member: (B, M) players of B squads. weak_value: (B, 4) v of a weak player of each kind.
        Returns plays (B, M) bool and fillers (B, 4), how many weak players of each kind fill the 12.
        """
        B, M, n = *value.shape, self.cfg.playing
        group = kind + len(KINDS) * overseas.long()
        ranked, order = [], []
        for g in range(2 * len(KINDS)):
            filler = (weak_value[:, g] - MISSING) if g < len(KINDS) else torch.full((B,), -NEVER, device=value.device)
            v = torch.where(member & (group == g), value, -torch.inf)
            if M < n:
                v = torch.cat([v, v.new_full((B, n - M), -torch.inf)], 1)
            top, at = v.topk(n, dim=1)
            order.append(at)
            ranked.append(torch.where(torch.isfinite(top), top, filler[:, None]))
        best = (torch.cat(ranked, 1) @ self.plays).argmax(1)
        count = self.counts[best]                                                                   # (B, 8)
        plays, fillers = torch.zeros(B, max(M, n), dtype=torch.bool, device=value.device), torch.zeros(B, len(KINDS), device=value.device)
        for g in range(2 * len(KINDS)):
            have = (member & (group == g)).sum(1)
            use = torch.arange(n, device=value.device)[None] < torch.minimum(count[:, g], have)[:, None]
            plays |= torch.zeros_like(plays).scatter(1, order[g], use)
            if g < len(KINDS):
                fillers[:, g] = (count[:, g] - have).clamp(min=0)
        return plays[:, :M], fillers

    def _scaled(self, plays, fillers, bat_rate, bat_balls, bowl_rate, bowl_balls, weak):
        """Runs of a playing 12 over the season, with 120 balls faced and bowled per match."""
        join = lambda x, i: torch.cat([x * plays, weak[..., i] * (fillers > 0)], 1)
        many = torch.cat([plays.float(), fillers], 1)
        faced, bowled = join(bat_balls, 1) * many, join(bowl_balls, 3) * many
        bat = (join(bat_rate, 0) * faced).sum(1) * self.cfg.balls / faced.sum(1).clamp(min=1e-6)
        most = self.cfg.max_bowled * many
        for _ in range(4):                                      # scale up until the spare balls are used or everybody is at the most
            left = self.cfg.balls - bowled.sum(1)
            open_ = torch.where(bowled < most - 1e-4, bowled, 0.0)
            grow = torch.where(left < 0, self.cfg.balls / bowled.sum(1).clamp(min=1e-6), 1 + left / open_.sum(1).clamp(min=1e-6))
            bowled = torch.minimum(torch.where((left[:, None] < 0) | (open_ > 0), bowled * grow[:, None], bowled), most)
        spare = (self.cfg.balls - bowled.sum(1)).clamp(min=0)
        bowl = (join(bowl_rate, 2) * bowled).sum(1) + spare * weak[:, 1, 2]
        return self.cfg.matches * (bat + bowl)

    def _backups(self, value, roles, spare, weak_role):
        """Best sum over the six roles, each player backup for one role, a weak player where nobody is better. (B,), (B, M) used."""
        B, M, R = roles.shape
        gain = torch.where(roles & spare[..., None], value[..., None] - weak_role[:, None], -torch.inf).clamp(min=-NEVER)
        best = torch.full((B, 2 ** R), -torch.inf, device=value.device)
        best[:, 0] = 0.0
        masks = torch.arange(2 ** R, device=value.device)
        chosen = []
        for m in range(M):
            now, took = best, torch.zeros(B, 2 ** R, dtype=torch.long, device=value.device)         # 0: not a backup, r + 1: role r
            for r in range(R):
                has = (masks >> r) & 1 == 1
                with_him = torch.full_like(best, -torch.inf)
                with_him[:, has] = best[:, masks[has] ^ (1 << r)] + gain[:, m, r, None]
                better = with_him > now
                now, took = torch.where(better, with_him, now), torch.where(better, r + 1, took)
            best = now
            chosen.append(took)
        total, at = best.max(1)
        used = torch.zeros(B, M, dtype=torch.bool, device=value.device)
        for m in reversed(range(M)):
            r = chosen[m].gather(1, at[:, None])[:, 0]
            used[:, m] = r > 0
            at = torch.where(r > 0, at ^ (1 << (r - 1).clamp(min=0)), at)
        return total + weak_role.sum(1), used

    def __call__(self, squads, weak_kind, weak_role):
        """
        squads: dict of (B, M) tensors value, kind, overseas, bat_rate, bat_balls, bowl_rate, bowl_balls, member and
        (B, M, 6) roles. weak_kind (B, 4, 4) and weak_role (B, 6) as made by impact.weak_players.
        Returns impact (B,), fillers (B,) how many places of the 12 are empty, plays and backup (B, M).
        """
        q = squads
        weak_value = self.cfg.matches * (weak_kind[..., 0] * weak_kind[..., 1] + weak_kind[..., 2] * weak_kind[..., 3])
        plays, fillers = self.best_twelve(q["value"], q["kind"], q["overseas"], q["member"], weak_value)
        front = self._scaled(plays, fillers, q["bat_rate"], q["bat_balls"], q["bowl_rate"], q["bowl_balls"], weak_kind)
        depth, backup = self._backups(q["value"], q["roles"], q["member"] & ~plays, weak_role)
        return dict(impact=front + self.cfg.backup_weight * depth, fillers=fillers.sum(1), plays=plays, backup=backup)


def squads_of(pool, scenario, owner, most=25):
    """Every team's squad as (N * K, most) tensors, from who owns whom. `index` (N * K, most) is the player's number."""
    N, K = len(scenario), pool.teams
    mine = owner[:, None] == torch.arange(K, device=owner.device)[None, :, None]                  # (N, K, P)
    member, index = mine.to(torch.uint8).topk(min(most, owner.shape[1]), dim=2)
    member, index = member.flatten(0, 1).bool(), index.flatten(0, 1)
    at = scenario.repeat_interleave(K)[:, None]
    out = {n: getattr(pool, n)[at, index] for n in ("value", "kind", "overseas", "roles", "bat_rate", "bat_balls", "bowl_rate", "bowl_balls")}
    return {**out, "member": member, "index": index}

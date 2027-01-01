"""One sale: the price, the winner and the bar, worked out by hand."""

import torch

from squad_rl.rules import NO_BID, bid_step, fight_bar, most_it_can_pay, resolve

FROM, SIZE = torch.tensor([[0.0, 100.0, 200.0, 500.0]]), torch.tensor([[5.0, 10.0, 20.0, 25.0]])


def sale(bids, base=100.0, bar=150.0, tie=None):
    b = torch.tensor([bids])
    sold, winner, price, fight = resolve(b, torch.tensor([base]), torch.tensor([bar]), FROM, SIZE, torch.tensor([tie]) if tie else torch.rand(b.shape))
    return bool(sold), int(winner), float(price), bool(fight)


def test_fight_is_one_step_above_the_second():
    assert sale([300.0, 210.0, NO_BID]) == (True, 0, 230.0, True)


def test_price_never_passes_the_winners_own_bid():
    assert sale([215.0, 210.0]) == (True, 0, 215.0, True)


def test_one_team_above_the_bar_pays_the_base_price():
    assert sale([300.0, 140.0]) == (True, 0, 100.0, False)


def test_without_a_bar_any_second_bidder_raises_the_price():
    assert sale([300.0, 140.0], bar=100.0) == (True, 0, 150.0, True)


def test_nobody_reaches_the_base_price():
    assert not sale([90.0, NO_BID])[0]


def test_a_tie_goes_to_the_higher_draw():
    assert sale([300.0, 300.0], tie=[0.2, 0.9])[1] == 1


def test_money_is_kept_back_for_the_smallest_squad():
    cap = most_it_can_pay(torch.tensor([[1000.0, 1000.0, 1000.0]]), torch.tensor([[10.0, 17.0, 22.0]]), torch.tensor([30.0]), 18)
    assert cap.tolist() == [[1000.0 - 30 * 7, 1000.0, 1000.0]]


def test_bar_and_steps():
    numbers = torch.tensor([[0.4, 0.75, 3.0]])
    half = torch.tensor([0.5])
    assert torch.isclose(fight_bar(torch.tensor([100.0]), half, numbers, torch.tensor([10.0])), torch.tensor([140.0]))
    assert fight_bar(torch.tensor([200.0]), torch.tensor([0.0]), numbers, torch.tensor([20.0])) == 220.0      # never less than one step
    assert bid_step(torch.tensor([99.0, 100.0, 499.0, 900.0]), FROM.expand(4, -1), SIZE.expand(4, -1)).tolist() == [5, 10, 20, 25]

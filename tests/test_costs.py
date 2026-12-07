from datetime import date

import pytest

import costs
from costs import CATEGORIES, INCLUDED, USER, Line


def test_gold_uses_pawn_rate_and_purity():
    # 16 g = 2 pawns; 22K is 22/24 of the 24K value
    assert costs.gold_jewellery_cost(240_000, 16, 22) == pytest.approx(440_000)
    assert costs.gold_jewellery_cost(240_000, 8, 24, 10_000, 5_000) == pytest.approx(255_000)


@pytest.mark.parametrize("args", [(-1, 8, 22), (100, -8, 22), (100, 8, 0), (100, 8, 25)])
def test_gold_rejects_bad_values(args):
    with pytest.raises(ValueError):
        costs.gold_jewellery_cost(*args)


def test_included_items_are_not_counted_twice():
    lines = [Line(CATEGORIES[0], "Package", 1000, USER),
             Line(CATEGORIES[2], "Poruwa", 200, USER, key="poruwa"),
             Line(CATEGORIES[2], "Flowers", 50, USER)]
    result = costs.apply_inclusions(lines, {"poruwa"})
    assert costs.total(result) == 1050
    assert result[1].source == INCLUDED
    assert costs.total(lines) == 1250  # the home scenario is unchanged


def test_category_totals_add_up_to_the_total():
    lines = [Line(c, c, i * 10, USER) for i, c in enumerate(CATEGORIES)]
    assert costs.by_category(lines).sum() == costs.total(lines)
    assert list(costs.by_category(lines).index) == list(CATEGORIES)


def test_negative_amount_and_unknown_category_are_rejected():
    with pytest.raises(ValueError):
        Line(CATEGORIES[0], "x", -1, USER)
    with pytest.raises(ValueError):
        Line("Other", "x", 1, USER)


def test_expiry():
    assert costs.is_valid_on("2027-03-31", date(2027, 3, 31))
    assert not costs.is_valid_on("2026-12-31", date(2027, 6, 1))
    assert costs.is_valid_on(float("nan"), date(2030, 1, 1))

"""Synthetic checks for the paired inventory report, independent of the simulator."""

import unittest

from research.inventory_metrics import Period, SLOTS, _late, rank


class InventoryMetrics(unittest.TestCase):
    def test_empty_period_and_conditional_spread(self):
        period = Period(1)
        ledger = dict(cash_hhi=0.1, top_cash_share=0.1)
        period.close_tick(1, [("wait", True)] * SLOTS, spread=None, traded=False,
                          cash=[100_000] * SLOTS)
        empty = period.report(1, ledger)
        self.assertEqual(empty["trades"], 0)
        self.assertIsNone(empty["median_price_cents"])
        self.assertEqual(empty["two_sided_rate"], 0)
        self.assertIsNone(empty["mean_spread_cents"])
        self.assertIsNone(empty["median_spread_cents"])

        period.close_tick(2, [("book", True)] * SLOTS, spread=7, traded=False,
                          cash=[500_000] * 2 + [0] * 8)
        mixed = period.report(2, dict(cash_hhi=0.5, top_cash_share=0.5))
        self.assertEqual(mixed["mean_cash_hhi"], 0.3)
        self.assertEqual(mixed["mean_top_cash_share"], 0.3)
        self.assertEqual(mixed["mean_spread_cents"], 7)
        self.assertEqual(mixed["two_sided_rate"], 0.5)
        self.assertEqual(mixed["wait_rate"], 0.5)
        self.assertEqual(mixed["action_wait_rate"], 1)

    def test_fifo_margin_excludes_free_sales_and_unsold_purchases(self):
        # Slot 0 starts with a grant, then buys two units and sells the oldest two.
        period = Period(1)
        period.trade(buyer=0, seller=1, price=120, cost=None)
        period.trade(buyer=0, seller=2, price=200, cost=None)
        period.trade(buyer=3, seller=0, price=150, cost=None)
        period.trade(buyer=4, seller=0, price=101, cost=120)
        period.close_tick(1, [("book", False)] * SLOTS, spread=None, traded=True,
                          cash=[100_000] * SLOTS)
        slot = period.slots[0].report(1)
        self.assertEqual(slot["free_proceeds_cents"], 150)
        self.assertEqual(slot["resale_cost_cents"], 120)
        self.assertEqual(slot["resale_margin_cents"], -19)
        self.assertEqual(slot["net_cash_cents"], -69)

    def test_spearman_uses_average_ranks_and_rejects_constant_series(self):
        self.assertEqual(rank([1, 1, 4], [2, 9, 100]), 0.866025)
        self.assertIsNone(rank([0, 0, 0], [2, 9, 100]))
        self.assertIsNone(rank([2, 9, 100], [0, 0, 0]))

    def test_late_flag_at_twenty_percent_and_without_a_baseline(self):
        baseline = [{"trades": 10}] * 9
        boundary = _late(baseline + [{"trades": 8}])
        self.assertEqual(boundary["relative_change"], -0.2)
        self.assertIs(boundary["at_least_20pct_fewer"], True)
        self.assertIs(_late(baseline + [{"trades": 9}])["at_least_20pct_fewer"], False)
        empty = _late([{"trades": 0}] * 10)
        self.assertIsNone(empty["relative_change"])
        self.assertIsNone(empty["at_least_20pct_fewer"])

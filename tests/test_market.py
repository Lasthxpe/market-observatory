"""Deterministic venue fixtures, independent of any learning code."""

import pickle
import random
import unittest

from observatory.market import Market, MONEY, WINDOW


def fixture(**config):
    market = Market(dict(seed=40, **config))
    market.openings.clear()
    market.drop_ticks.clear()
    return market


def give(market, *slots):
    for slot in slots:
        market.accounts[slot].held.append(0)
        market.drops += 1


def order(action, price):
    return dict(focus="auction" if action == "raise" else "secondary", action=action, price=price)


def cancel(key):
    return dict(focus="secondary", action="cancel", order=key)


def advance(market, decisions):
    market.begin()
    return market.finish(decisions)


def events(record, kind):
    return [event for event in record["events"] if event["type"] == kind]


class Issuance(unittest.TestCase):
    def test_schedule_and_full_window_with_rotation_to_exhaustion(self):
        market = Market({"seed": 49})
        self.assertEqual(len(market.openings), 500)
        self.assertEqual(len(market.drop_ticks), 500)
        self.assertTrue(market.drop_ticks <= set(range(1, WINDOW + 1)))
        self.assertEqual(market.drop_ticks, Market(dict(seed=49, duration_min=10)).drop_ticks)
        previous = 0
        for start, (_, duration) in sorted(market.openings.items()):
            self.assertTrue(5 <= duration <= 15)
            self.assertGreater(start, previous)
            previous = start + duration - 1
        self.assertLessEqual(previous, WINDOW)
        self.assertTrue(set(market.openings) & market.drop_ticks)

        sold = set()
        retries = []
        previous = WINDOW
        for tick in range(1, WINDOW + 1 + 4 * (20 + 15)):
            snapshots = market.begin()
            decisions = {}
            if market.auction and market.auction["close"] == tick:
                lot = market.auction["lot"]
                skip_first = tick <= WINDOW and lot in {"L1", "L2", "L500"}
                skip_retry = tick > WINDOW and len(retries) == 1
                if not (skip_first or skip_retry):
                    decisions[market.attempts % 10] = order("raise", 1)
            record = market.finish(decisions)
            for drop in events(record, "drop"):
                self.assertIn({"type": "drop"}, snapshots[drop["slot"]]["notices"])
            if tick == WINDOW:
                self.assertEqual((record["drops"], record["attempts"], record["completed"]), (500, 500, 500))
                self.assertEqual((record["pending"], record["unissued"]), (3, 3))
            for opened in events(record, "open"):
                if tick > WINDOW:
                    self.assertTrue(5 <= tick - previous - 1 <= 20)
                    retries.append(opened["lot"])
            for closed in events(record, "close"):
                if tick > WINDOW:
                    previous = tick
                if closed["leader"] is not None:
                    self.assertNotIn(closed["lot"], sold)
                    sold.add(closed["lot"])
        self.assertEqual(retries, ["L1", "L2", "L500", "L1"])
        self.assertEqual(len(sold), 500)
        self.assertEqual((record["issued"], record["unissued"], record["pending"]), (1000, 0, 0))
        self.assertEqual(record["completed"], 504)
        self.assertEqual(len(market.active), 10)
        self.assertIsNone(market.retry_at)

    def test_reserve_raise_outbid_and_rebate(self):
        market = fixture()
        market.openings[1] = ("L1", 3)
        advance(market, {0: order("raise", 80_000)})
        record = advance(market, {0: order("raise", 90_000)})
        self.assertEqual(record["balances"][0]["reserved_cash"], 90_000)
        self.assertEqual(record["rewards"][0], .1)
        self.assertFalse(record["public"]["auction"])
        market.begin()
        self.assertTrue(market.view(0, "auction")["leading"])
        self.assertEqual(market.view(1, "auction"),
                         dict(active=True, remaining=1, high=90_000, leading=False, close=3))
        record = market.finish({1: order("raise", 90_003), 2: order("raise", 90_003)})
        winner = next(i for i in record["shuffle"] if i in (1, 2))
        self.assertEqual(len(events(record, "reject")), 1)
        self.assertEqual(events(record, "close")[0]["leader"], winner)
        self.assertEqual(record["balances"][winner]["units"], 1)
        rebates = events(record, "rebate")
        self.assertEqual(sorted(e["amount"] for e in rebates), [9000] * 7 + [9001] * 3)
        self.assertEqual(-record["deltas"][winner]["cash"], events(record, "close")[0]["net"])
        self.assertTrue(all(b["reserved_cash"] == 0 for b in record["balances"]))
        self.assertEqual(record["public"]["auction"], [dict(open=1, close=3, duration=3, price=90_003)])
        notices = market.begin()[0]["notices"]
        self.assertEqual(notices[:2], [dict(type="outbid"), dict(type="refund", amount=90_000)])
        self.assertEqual(notices[2]["type"], "rebate")

    def test_exact_gross_and_displaced_funds_are_reusable(self):
        market = fixture()
        market.openings[1] = ("L1", 3)
        advance(market, {0: order("raise", 9_999)})
        advance(market, {1: order("raise", 10_000)})
        record = advance(market, {0: order("bid", 100_000)})
        self.assertEqual(record["balances"][0]["reserved_cash"], 100_000)
        self.assertEqual(record["balances"][1]["cash"], 91_000)
        self.assertEqual(record["rewards"][1], .091)
        self.assertEqual(events(record, "close")[0]["net"], 9000)

    def test_no_receipt_for_zero_rebate(self):
        market = fixture()
        market.openings[1] = ("L1", 1)
        record = advance(market, {0: order("raise", 1)})
        private = market.begin()
        for entry in events(record, "rebate"):
            if entry["amount"] == 0 and entry["slot"] != 0:
                self.assertFalse(private[entry["slot"]]["notices"])


class Book(unittest.TestCase):
    def test_price_time_same_tick_and_price_improvement(self):
        market = fixture()
        give(market, 0, 1, 2, 3)
        advance(market, {0: order("ask", 3), 3: order("ask", 1)})
        record = advance(market, {1: order("ask", 1), 2: order("ask", 1)})
        first, second = [slot for slot in record["shuffle"] if slot in (1, 2)]
        for expected in (3, first, second, 0):
            record = advance(market, {4: order("bid", 99_900)})
            trade, = events(record, "trade")
            self.assertEqual(trade["seller"], expected)
            self.assertEqual(trade["price"], 3 if expected == 0 else 1)
            self.assertEqual(record["balances"][4]["reserved_cash"], 0)
        self.assertEqual(record["balances"][4]["cash"], 99_994)
        self.assertEqual(record["last"], 3)
        self.assertFalse(record["book"])

    def test_self_cross_rejected_without_skipping_own_order(self):
        for side, incoming, own, other in (("ask", "bid", 1, 2), ("bid", "ask", 2, 1)):
            with self.subTest(side=side):
                market = fixture()
                give(market, 0, 1)
                before = advance(market, {0: order(side, own), 1: order(side, other)})
                after = advance(market, {0: order(incoming, other)})
                self.assertEqual(after["book"], before["book"])
                self.assertEqual(after["balances"], before["balances"])
                self.assertIsNone(after["last"])
                self.assertEqual(events(after, "reject")[0]["reason"], "self_trade")
                self.assertEqual(market.begin()[0]["notices"], [dict(type="reject", reason="self_trade")])

    def test_limits_reservations_cancellation_and_cross_at_cap(self):
        market = fixture(order_cap=1)
        give(market, 0)
        for invalid in (0, -1, 1.0, True, "1", 10_000_001):
            record = advance(market, {0: order("ask", invalid), 1: order("bid", invalid)})
            self.assertEqual(len(events(record, "reject")), 2)
        record = advance(market, {0: order("ask", 10_000_000), 1: order("bid", 100_000)})
        bid, ask = [o["order"] for o in record["book"]]
        self.assertEqual(record["balances"][1]["free_cash"], 0)
        self.assertEqual(record["balances"][0]["free_units"], 0)
        self.assertEqual(record["rewards"][1], .1)
        record = advance(market, {0: cancel(bid), 1: cancel(ask)})
        self.assertEqual(len(events(record, "reject")), 2)
        record = advance(market, {0: cancel(ask), 1: cancel(bid)})
        self.assertEqual(record["balances"][1]["free_cash"], 100_000)
        self.assertEqual(record["balances"][0]["free_units"], 1)
        advance(market, {0: order("ask", 12), 1: order("bid", 2)})
        record = advance(market, {1: order("bid", 3)})
        self.assertEqual(events(record, "reject")[0]["reason"], "order_cap")
        record = advance(market, {1: order("bid", 12)})
        self.assertEqual(len(events(record, "trade")), 1)
        self.assertEqual(record["balances"][1]["reserved_cash"], 2)

    def test_sell_into_resting_bid_and_low_protocol_cap(self):
        market = fixture(ask_cap=100)
        give(market, 1)
        advance(market, {0: order("bid", 1024)})
        record = advance(market, {1: order("ask", 1)})
        self.assertEqual(record["balances"][1]["cash"], 101_024)
        self.assertEqual(record["balances"][0]["reserved_cash"], 0)


class AttentionAndReplay(unittest.TestCase):
    def test_hidden_venues_anonymity_and_passive_fill_receipt(self):
        market = fixture()
        market.openings[2] = ("L1", 2)
        give(market, 0)
        key = advance(market, {0: order("ask", 11)})["book"][0]["order"]
        private = market.begin()
        self.assertEqual(set(private[0]), {"tick", "cash", "free_cash", "reserved_cash", "units",
                                           "free_units", "reserved_units", "notices", "orders"})
        self.assertFalse(private[1]["orders"])
        self.assertEqual(private[0]["orders"][0]["order"], key)
        auction = market.view(0, "auction")
        self.assertEqual(set(auction), {"active", "remaining", "close", "high", "leading"})
        with self.assertRaises(ValueError):
            market.view(0, "secondary")
        with self.assertRaises(ValueError):
            market.view(3, "secondary_history")
        view = market.view(1, "secondary")
        self.assertEqual(view, market.view(2, "secondary"))
        self.assertEqual(set(view["book"][0]), {"order", "tick", "side", "quantity", "price", "mine"})
        self.assertFalse(view["book"][0]["mine"])
        view["book"][0]["price"] = -1
        record = market.finish({0: order("raise", 5), 1: order("bid", 12),
                                3: dict(focus="secondary_history", action="bid", price=11)})
        self.assertEqual(events(record, "reject")[0]["slot"], 3)
        self.assertIsNone(auction["high"])
        self.assertEqual(record["public"]["auction"], [])
        self.assertEqual(record["public"]["secondary"][0]["resting"], key)
        notices = market.begin()[0]["notices"]
        fill = next(n for n in notices if n["type"] == "fill")
        self.assertEqual(fill, dict(type="fill", side="ask", order=key, price=11, passive=True))

    def test_free_visibility_does_not_allow_off_focus_action(self):
        market = fixture(free_visibility=True)
        market.openings[1] = ("L1", 3)
        private = market.begin()
        self.assertEqual(private[3]["secondary"], dict(book=[], last=None))
        self.assertEqual(private[3]["auction"], market.view(3, "auction"))
        record = market.finish({3: dict(focus="secondary", action="raise", price=10)})
        self.assertIsNone(record["auction"]["high"])
        self.assertEqual(len(events(record, "reject")), 1)

    def test_elimination_only_at_zero_owned_and_loss_of_dominance(self):
        market = fixture()
        give(market, 1)
        for account in market.accounts:
            account.cash = 0
        market.accounts[0].cash = MONEY
        record = advance(market, {1: order("ask", 1)})
        self.assertEqual(market.active, [0, 1])
        self.assertEqual(len(events(record, "elimination")), 8)
        self.assertEqual(events(record, "dominance")[0]["slot"], 0)
        self.assertEqual(record["balances"][1]["reserved_units"], 1)
        market.drop_ticks.update(range(2, 10))
        market.openings[2] = ("L1", 1)
        self.assertEqual(set(market.begin()), {0, 1})
        with self.assertRaises(ValueError):
            market.view(2, "auction")
        record = market.finish({0: order("raise", 8), 2: order("bid", 5)})
        self.assertEqual(events(record, "loss")[0]["slot"], 0)
        self.assertEqual([e["slot"] for e in events(record, "rebate")], [0, 1])
        self.assertEqual(set(record["rewards"]), {0, 1})
        self.assertFalse(events(record, "reject"))
        for _ in range(7):
            record = advance(market, {})
            self.assertIn(events(record, "drop")[0]["slot"], [0, 1])
            self.assertEqual(market.active, [0, 1])

    def test_dense_conservation_tape_reconstruction_and_recorded_action_replay(self):
        market = Market(dict(seed=7))
        rng = random.Random(119)
        public_book = {}
        trades = 0
        for tick in range(1, 1201):
            if tick == 1000:
                checkpoint = pickle.dumps(market)
                replay = pickle.loads(checkpoint)
            private = market.begin()
            decisions = {}
            for slot, account in private.items():
                action = rng.choice(["bid", "ask", "raise", "cancel"])
                if action == "cancel" and account["orders"]:
                    decisions[slot] = cancel(rng.choice(account["orders"])["order"])
                else:
                    decisions[slot] = order("bid" if action == "cancel" else action, rng.randint(1, 99))
            record = market.finish(decisions)
            self.assertEqual(sum(b["cash"] for b in record["balances"]), MONEY)
            self.assertEqual(sum(b["units"] for b in record["balances"]) + record["unissued"], 1000)
            self.assertEqual(len(market.active), 10)
            for item in record["public"]["secondary"]:
                if item["type"] == "post":
                    public_book[item["order"]] = item["price"]
                elif item["type"] == "cancel":
                    public_book.pop(item["order"])
                else:
                    self.assertEqual(public_book.pop(item["resting"]), item["price"])
                    trades += 1
            self.assertEqual(public_book, {o["order"]: o["price"] for o in record["book"]})
            if tick >= 1000:
                self.assertEqual(private, replay.begin())
                self.assertEqual(record, replay.finish(decisions))
        self.assertGreater(trades, 200)
        self.assertEqual(market.check(), replay.check())

    def test_detects_ledger_corruption(self):
        market = fixture()
        advance(market, {0: order("bid", 1)})
        market.accounts[0].reserved_cash = 0
        with self.assertRaises(RuntimeError):
            market.check()

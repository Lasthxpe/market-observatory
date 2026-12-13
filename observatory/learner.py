"""Independent recurrent advantage actor-critics with batched computation."""

import copy
import hashlib
import math
import random
from itertools import accumulate

import torch
from torch import nn


SLOTS = 10
FOCI = ("secondary", "auction", "secondary_history", "auction_history", "wait")
ACTIONS = ("wait", "bid", "ask", "cancel", "raise")
NOTICES = ("post", "cancel", "fill", "reject", "refund", "rebate", "drop", "leading", "outbid", "win")
PRICE_BITS = 31
LAG_BITS = 63
MEMORIES = 4


def discount(half_life):
    return 2 ** (-1 / half_life)


def _number(x):
    # Fixed unit transform, independent of peers, supply and the stage of issuance.
    return math.log1p(x or 0) / 10


def _one_hot(name, choices):
    return [int(name == choice) for choice in choices]


def _best(book, side):
    # The venue has already sorted each side in price/time order.
    return next((item for item in book if item["side"] == side), None)


def _archive(view):
    return [event for page in view.get("records", ()) for event in page]


def _venue(secondary, auction):
    book = secondary.get("book", ())
    row = [_number(secondary.get("last")), int(auction.get("active", False)),
           _number(auction.get("remaining")), _number(auction.get("high")),
           int(auction.get("leading", False))]
    for side in ("bid", "ask"):
        orders = [item for item in book if item["side"] == side]
        row.append(_number(len(orders)))
        for order in orders[:3]:
            row.extend((_number(order["price"]), int(order["mine"])))
        row.extend([0] * (2 * max(0, 3 - len(orders))))
    return row


def _memory(tick, item):
    account, view, choice = item["private"], item["view"], item["decision"]
    book = view.get("book", ())
    events = _archive(view)
    return [
        _number(tick - item["tick"]), _number(account["cash"]), _number(account["units"]),
        *_one_hot(choice["focus"], FOCI), *_one_hot(choice["action"], ACTIONS),
        _number(choice.get("price")), _number(view.get("high")), _number(view.get("last")),
        _number((_best(book, "bid") or {}).get("price")),
        _number((_best(book, "ask") or {}).get("price")),
        _number(events[-1].get("price")) if events else 0,
    ]


def _account_input(account, memories, cap):
    row = [1, _number(account["tick"])]
    for field in ("cash", "free_cash", "reserved_cash", "units", "free_units", "reserved_units"):
        row.append(_number(account[field]))
    counts = dict.fromkeys(NOTICES, 0)
    amounts = dict.fromkeys(NOTICES, 0)
    for notice in account["notices"]:
        kind = notice["type"]
        counts[kind] += 1
        amounts[kind] += notice.get("price", notice.get("amount", 0))
    row.extend(map(_number, counts.values()))
    row.extend(map(_number, amounts.values()))
    for order in account["orders"]:
        row.append(_number(order["price"]) * (1 if order["side"] == "bid" else -1))
    row.extend([0] * (cap - len(account["orders"])))
    row.extend(_venue(account.get("secondary", {}), account.get("auction", {})))
    for memory in memories[:MEMORIES]:
        row.extend(_memory(account["tick"], memory))
    return row


def _view_input(focus, view):
    events = _archive(view)
    row = [0, *_one_hot(focus, FOCI), *_venue(view, view), _number(len(events))]
    for event in reversed(events[-8:]):
        row.extend([*_one_hot(event.get("type", "close"), ("post", "cancel", "trade", "close")),
                    *_one_hot(event.get("side"), ("bid", "ask")),
                    _number(event.get("price")), _number(event.get("duration"))])
    return row


def legal_prices(account, view, focus, config):
    """Closed integer intervals from the selected snapshot, before shuffled execution."""
    cash = account["free_cash"]
    if focus == "auction" and config.get("supply", "legacy") == "legacy":
        high = view["high"] or 0
        limit = cash + (high if view["leading"] else 0)
        return {"raise": (high + 1, limit)} if view["active"] and high < limit else {}
    if focus != "secondary":
        return {}
    capped = len(account["orders"]) >= config["order_cap"]
    best_ask = _best(view["book"], "ask")
    best_bid = _best(view["book"], "bid")
    bid_min, bid_max = 1, cash
    ask_min, ask_max = 1, config["ask_cap"]
    if capped:
        bid_min = best_ask["price"] if best_ask else cash + 1
        ask_max = min(ask_max, best_bid["price"]) if best_bid else 0
    if best_ask and best_ask["mine"]:
        bid_max = min(bid_max, best_ask["price"] - 1)
    if best_bid and best_bid["mine"]:
        ask_min = best_bid["price"] + 1
    legal = {}
    if bid_min <= bid_max:
        legal["bid"] = (bid_min, bid_max)
    if account["free_units"] and ask_min <= ask_max:
        legal["ask"] = (ask_min, ask_max)
    return legal


class Heads:
    """Flat parameter offsets. Only selected heads enter the trace and the loss."""

    def __init__(self, order_cap):
        self.focus = 0
        self.lag = len(FOCI)
        self.length = self.lag + LAG_BITS
        self.action = self.length + 20
        self.cancel = self.action + len(ACTIONS)
        self.price = {}
        self.width = self.cancel + order_cap
        for name in ("bid", "ask", "raise"):
            self.price[name] = self.width
            self.width += PRICE_BITS + 2 * (PRICE_BITS - 1)


class Sampler:
    """Sample categorical decisions with one independent random stream per slot."""

    def __init__(self, heads, rng, logits, value):
        self.heads = heads
        self.rng = rng
        self.logits = logits
        self.picks = []
        self.trace = {"value": value, "logp": 0.0, "heads": [], "cost": 1}

    def draw(self, name, offset, valid):
        mask = list(valid)
        logits = [self.logits[offset + i] for i in mask]
        peak = max(logits)
        cdf = list(accumulate(math.exp(x - peak) for x in logits))
        target = self.rng.random() * cdf[-1]
        selected = next((i for i, upper in enumerate(cdf) if target < upper), len(mask) - 1)
        logp = logits[selected] - peak - math.log(cdf[-1])
        self.trace["heads"].append(dict(name=name, mask=mask, logits=logits,
                                        sample=mask[selected], logp=logp))
        self.trace["logp"] += logp
        if len(mask) > 1:
            self.picks.append((offset, mask, selected))
        return mask[selected]

    def attention(self, tick, wait_only, auction_enabled=True):
        if auction_enabled:
            valid = [0, 1, 4] if tick == 1 else range(len(FOCI))
        else:
            valid = [0, 4] if tick == 1 else [0, 2, 4]
        focus = FOCI[self.draw("focus", self.heads.focus, [4] if wait_only else valid)]
        decision = {"focus": focus, "action": "wait"}
        if focus.endswith("_history"):
            band = self.draw("lag_band", self.heads.lag, range((tick - 1).bit_length()))
            low, high = 1 << band, min((2 << band) - 1, tick - 1)
            lag = self.rng.randint(low, high)
            logp = -math.log(high - low + 1)
            self.trace["heads"].append(dict(name="uniform_lag", bounds=[low, high],
                                            sample=lag, logp=logp))
            self.trace["logp"] += logp
            end = tick - lag
            length = 1 + self.draw("length_minus_one", self.heads.length, range(min(end, 20)))
            decision.update(start=end - length + 1, length=length)
        return decision

    def price(self, name, low, high):
        offset = self.heads.price[name]
        band = self.draw(name + "_band", offset, range(low.bit_length() - 1, high.bit_length()))
        low, high = max(low, 1 << band), min(high, (2 << band) - 1)
        bit = 0
        while low < high:
            mid = (low + high) // 2
            upper = self.draw(f"{name}_bit_{bit}", offset + PRICE_BITS + 2 * bit, (0, 1))
            if upper:
                low = mid + 1
            else:
                high = mid
            bit += 1
        return low

    def action(self, decision, account, view, config):
        focus = decision["focus"]
        if focus not in ("secondary", "auction"):
            return
        legal = legal_prices(account, view, focus, config)
        allowed = {"wait", *legal}
        orders = account["orders"]
        if focus == "secondary" and orders:
            allowed.add("cancel")
        valid = [i for i, name in enumerate(ACTIONS) if name in allowed]
        action = ACTIONS[self.draw("action", self.heads.action, valid)]
        decision["action"] = action
        if action == "cancel":
            index = self.draw("cancel", self.heads.cancel, range(len(orders)))
            decision["order"] = orders[index]["order"]
        elif action in legal:
            decision["price"] = self.price(action, *legal[action])


def _matrix(rows, columns, generator):
    weights = torch.empty(rows + 1, columns)
    bound = 1 / math.sqrt(rows)
    return nn.Parameter(weights.uniform_(-bound, bound, generator=generator))


class Policy(nn.Module):
    """One GRU, two policy outputs and a pre-attention value. Last rows are biases."""

    def __init__(self, width, hidden, heads, seed):
        super().__init__()
        generator = torch.Generator().manual_seed(seed)
        self.inputs = _matrix(width, 3 * hidden, generator)
        self.recurrent = _matrix(hidden, 3 * hidden, generator)
        self.attention = _matrix(hidden, heads.action + 1, generator)
        self.execution = _matrix(hidden, heads.width - heads.action, generator)


def _linear(x, weights):
    biased = torch.cat((x, torch.ones_like(x[:, :1])), dim=1)
    return torch.bmm(biased.unsqueeze(1), weights).squeeze(1)


def _gru(x, previous, weights):
    ir, iz, candidate = _linear(x, weights["inputs"]).chunk(3, dim=1)
    hr, hz, memory = _linear(previous, weights["recurrent"]).chunk(3, dim=1)
    reset = torch.sigmoid(ir + hr)
    update = torch.sigmoid(iz + hz)
    return torch.lerp(torch.tanh(candidate + reset * memory), previous, update)


def returns(rewards, bootstrap, gamma):
    """Scaled discounted cash shares. Each entry contains exactly one market tick."""
    result = []
    future = bootstrap
    for reward in reversed(rewards):
        future = (1 - gamma) * reward + gamma * future
        result.append(future)
    return torch.stack(result[::-1])


def _policy_loss(logits, picks, advantage, slots):
    # Gather the heterogeneous categorical choices into one padded log-softmax.
    # Flatten only the indexing. Normalization is local to each sampled head.
    width = logits.size(-1)
    rows, targets, transitions = [], [], []
    for tick, decisions in enumerate(picks):
        for slot in slots:
            transition = tick * SLOTS + slot
            for offset, mask, chosen in decisions[slot]:
                rows.append([transition * width + offset + option for option in mask])
                targets.append(chosen)
                transitions.append(transition)
    if not rows:
        return logits.new_zeros(SLOTS)
    size = max(map(len, rows))
    indices = torch.tensor([row + [-1] * (size - len(row)) for row in rows], device=logits.device)
    values = logits.flatten()[indices].masked_fill(indices < 0, -torch.inf)
    columns = torch.tensor(targets, device=logits.device)[:, None]
    logp = values.log_softmax(1).gather(1, columns).squeeze(1)
    ids = torch.tensor(transitions, device=logits.device)
    losses = -logp * advantage.flatten()[ids]
    return logits.new_zeros(SLOTS).index_add(0, ids % SLOTS, losses) / logits.size(0)


def _hash_parts(digest, node):
    if torch.is_tensor(node):
        digest.update(str((node.shape, node.dtype)).encode())
        digest.update(node.detach().cpu().contiguous().numpy().tobytes())
    elif isinstance(node, dict):
        digest.update(b"{")
        for key in sorted(node):
            digest.update(repr(key).encode())
            _hash_parts(digest, node[key])
        digest.update(b"}")
    elif isinstance(node, list):
        digest.update(b"[")
        for child in node:
            _hash_parts(digest, child)
        digest.update(b"]")
    else:
        digest.update(repr(node).encode())
        digest.update(b";")


class Population:
    """Ten isolated streams and optimizers. Slot is always the batch dimension."""

    def __init__(self, config):
        self.config = {key: config[key] for key in (
            "temperature", "debug_start", "debug_end", "rollout", "order_cap", "ask_cap"
        )}
        self.config["supply"] = config.get("supply", "legacy")
        self.auction_enabled = self.config["supply"] == "legacy"
        self.mode = config["mode"]
        self.device = config["device"]
        self.gamma = discount(config["half_life"])
        self.cap = config["order_cap"]
        self.heads = Heads(self.cap)
        # Phase flag, time, six balances, notices, own orders, visible venues, memories.
        self.width = 8 + 2 * len(NOTICES) + self.cap + 19 + MEMORIES * 19
        base = Policy(self.width, config["hidden"], self.heads, config["seed"])
        self.models = [copy.deepcopy(base).to(self.device) for _ in range(SLOTS)]
        self.parameter_count = sum(p.numel() for p in base.parameters())
        self.optimizers = [torch.optim.Adam(model.parameters(), lr=config["lr"], foreach=False)
                           for model in self.models]
        self.hidden = torch.zeros(SLOTS, config["hidden"], device=self.device)
        self.initial = self.hidden
        self.rollout = []
        self._seed(config["seed"])
        self._refresh()

    def _seed(self, seed):
        self.random = [random.Random(f"policy/1/{seed}/{slot}") for slot in range(SLOTS)]

    def _stack(self):
        return {key: torch.stack([getattr(m, key) for m in self.models])
                for key, _ in self.models[0].named_parameters()}

    @torch.no_grad()
    def _refresh(self):
        self.weights = self._stack()

    def _rows(self, values):
        rows = []
        for slot in range(SLOTS):
            row = values.get(slot, [])
            rows.append(row + [0] * (self.width - len(row)))
        return torch.tensor(rows, dtype=torch.float32, device=self.device)

    def _private(self, private, memories):
        return self._rows({i: _account_input(data, memories.get(i, ()), self.cap)
                           for i, data in private.items()})

    @torch.no_grad()
    def attend(self, private, memories):
        self.private = private
        self.samplers = {}
        self.decisions = {}
        learned = self.mode in ("adaptive", "frozen")
        if learned:
            self.account = self._private(private, memories)
            self.middle = _gru(self.account, self.hidden, self.weights)
            output = _linear(self.middle, self.weights["attention"])
            output[:, :-1].div_(self.config["temperature"])
            rows = output.tolist()
        for slot, account in private.items():
            logits = rows[slot][:-1] if learned else [0.0] * self.heads.action
            value = rows[slot][-1] if learned else None
            sampler = Sampler(self.heads, self.random[slot], logits, value)
            self.samplers[slot] = sampler
            self.decisions[slot] = sampler.attention(account["tick"], self.mode == "wait",
                                                     self.auction_enabled)
        return {i: d.copy() for i, d in self.decisions.items()}

    @torch.no_grad()
    def act(self, views):
        learned = self.mode in ("adaptive", "frozen")
        if learned:
            self.selected = self._rows({i: _view_input(d["focus"], views[i])
                                        for i, d in self.decisions.items()})
            self.hidden = _gru(self.selected, self.middle, self.weights)
            if len(self.private) != SLOTS:
                self.hidden[[i for i in range(SLOTS) if i not in self.private]] = 0
            rows = (_linear(self.hidden, self.weights["execution"])
                    / self.config["temperature"]).tolist()
        for slot, sampler in self.samplers.items():
            sampler.logits.extend(rows[slot] if learned else [0.0] * (self.heads.width - self.heads.action))
            sampler.action(self.decisions[slot], self.private[slot], views[slot], self.config)
        return self.decisions, {slot: s.trace for slot, s in self.samplers.items()}

    @torch.no_grad()
    def _bootstrap(self, bootstrap, survivors):
        if not survivors:
            return self.hidden.new_zeros(SLOTS)
        private, memories = bootstrap()
        next_state = _gru(self._private(private, memories), self.hidden, self.weights)
        values = _linear(next_state, self.weights["attention"])[:, -1]
        mask = torch.tensor([i in survivors for i in range(SLOTS)], device=self.device)
        return torch.where(mask, values, 0.0)

    def _losses(self, slots, values_next):
        weights = self._stack()
        previous = self.initial
        logits, values, picks, rewards = [], [], [], []
        for transition in self.rollout:
            first = _gru(transition["account"], previous, weights)
            previous = _gru(transition["view"], first, weights)
            attention = _linear(first, weights["attention"])
            action = _linear(previous, weights["execution"])
            logits.append(torch.cat((attention[:, :-1], action), dim=1))
            values.append(attention[:, -1])
            picks.append(transition["picks"])
            rewards.append(transition["rewards"])
        rewards = torch.tensor(rewards, device=self.device)
        targets = returns(rewards, values_next, self.gamma)
        advantage = targets - torch.stack(values)
        actor = _policy_loss(torch.stack(logits) / self.config["temperature"],
                             picks, advantage.detach(), slots)
        critic = 0.5 * advantage.square().mean(0)
        return actor, critic, rewards.mean(0)

    def _update(self, tick, slots, values_next):
        for i in slots:
            self.optimizers[i].zero_grad(set_to_none=True)
        actor, critic, rewards = self._losses(slots, values_next)
        loss = actor + critic
        loss[slots].sum().backward()
        debug = self.config["debug_start"] <= tick <= self.config["debug_end"]
        gradients = bytearray()
        result = dict(start=tick - len(self.rollout) + 1, end=tick, agents={})
        for i in slots:
            model, optimizer = self.models[i], self.optimizers[i]
            if debug:
                for parameter in model.parameters():
                    gradients.extend(parameter.grad.detach().cpu().numpy().tobytes())
            norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            result["agents"][i] = dict(loss=loss[i].item(), policy=actor[i].item(),
                                       critic=critic[i].item(), grad_norm=norm.item(),
                                       mean_reward=rewards[i].item(), bootstrap=values_next[i].item(),
                                       step=int(optimizer.state[model.inputs]["step"].item()))
        if debug:
            result["gradients"] = bytes(gradients)
        self._refresh()
        return result

    def learn(self, rewards, eliminated, tick, bootstrap):
        if eliminated:
            self.hidden[list(eliminated)] = 0
        if self.mode != "adaptive":
            return {}
        self.rollout.append(dict(account=self.account, view=self.selected,
                                 picks={i: s.picks for i, s in self.samplers.items()},
                                 rewards=[rewards.get(i, 0.0) for i in range(SLOTS)]))
        full = len(self.rollout) == self.config["rollout"]
        slots = sorted(rewards if full else eliminated)
        if not slots:
            return {}
        values_next = self._bootstrap(bootstrap, set(slots).difference(eliminated))
        result = self._update(tick, slots, values_next)
        if full:
            self.rollout.clear()
            self.initial = self.hidden
        result["hash"] = self.digest()
        return result

    def freeze(self, pair, swap, seed):
        first, second = pair
        if first == second or not set(pair) <= set(range(SLOTS)):
            raise ValueError("Select two distinct policy slots in 0..9")
        self.mode = "frozen"
        self.rollout.clear()
        self.hidden[list(pair)] = 0
        self.initial = self.hidden
        if swap:
            for items in (self.models, self.optimizers):
                items[first], items[second] = items[second], items[first]
        self._seed(seed)
        self._refresh()

    def state(self):
        """Torch serialization payload at a completed tick boundary."""
        return dict(mode=self.mode, models=[m.state_dict() for m in self.models],
                    optimizers=[o.state_dict() for o in self.optimizers],
                    random=[r.getstate() for r in self.random], hidden=self.hidden,
                    initial=self.initial, rollout=self.rollout)

    def load(self, state):
        self.mode = state["mode"]
        for i in range(SLOTS):
            self.models[i].load_state_dict(state["models"][i])
            self.optimizers[i].load_state_dict(state["optimizers"][i])
            self.random[i].setstate(state["random"][i])
        self.hidden = state["hidden"].to(self.device)
        self.initial = state["initial"].to(self.device)
        self.rollout = [dict(step, account=step["account"].to(self.device),
                             view=step["view"].to(self.device)) for step in state["rollout"]]
        self._refresh()

    def digest(self):
        digest = hashlib.sha256()
        _hash_parts(digest, self.state())
        return digest.hexdigest()

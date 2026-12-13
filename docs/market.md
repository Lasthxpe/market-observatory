# Exchange protocol and record dictionary

The auction and rebate rules below describe the default market. [EXP-003](inventory.md) uses free inventory with both auction choices disabled. Secondary trading and the reward rule are unchanged.

All quantities are whole units and all ledger prices and balances are integer cents. Slots 0 through 9 start with 100,000 cents each. The sole item has no redemption value. There is no external reference price. The secondary last trade price starts absent and stays at the latest execution price between trades. See [the exchange implementation](../observatory/market.py) and [the observation boundary](../observatory/observations.py).

## What happens in one tick

1. `Market.begin()` advances the tick, opens any scheduled attempt, then issues any drop. Each active slot gets its private snapshot, including receipts from the preceding tick followed by any current drop. A private snapshot has `tick`, the six balance fields below, `orders` and `notices`. Under free current visibility it also has both current views.
2. Every active slot commits to one focus. Only after this barrier does the coordinator deliver a selected current view, paid history page or empty wait result. Snapshots are detached from the live book and ledger. All views precede execution. A page ends by tick t−1 and uses the slot’s full turn. Attention costs a choice, never a cash fee.
3. The coordinator collects decisions. `Market.finish()` executes one action per participating slot in the recorded shuffle, resolving ties and rechecking feasibility in sequence. A stale action can fail with a private rejection. A reinstated or replacement action must wait until a later tick.
4. After all bids on a closing tick, the auction settles. The engine assesses elimination, dominance and conservation, records end balances and computes raw cash shares. The coordinator then processes the learning transition.

The focus field is one of `secondary`, `auction`, `secondary_history`, `auction_history`, `wait`. A monitored secondary view contains `last` and `book`. Each order has `order`, `side`, `price`, `tick`, `quantity` and viewer-relative `mine`. The private order list uses insertion order and omits `mine`. The monitored auction view contains `active`, `close`, `remaining` including this tick, `high` and viewer-relative `leading`. The `high` field is null until an agent bids. An auction check can occur with no auction open.

## Settlement and observations

An accepted secondary limit is either filled immediately at the best resting price or posted for one unit. Ties use insertion order, including the recorded same-tick shuffle. A self-cross against the best order rejects the incoming limit. The default cap is 32 resting orders per slot across both sides. The default maximum ask is 10,000,000 cents. An incoming marketable order can execute at that cap. On posting, a bid locks its entire limit and an ask locks a single unit. A matched incoming buy pays only the resting ask, so the excess never leaves free cash. A matched incoming sale receives the resting bid. Fills and cancellations release the resting lock. The seller's oldest acquisition time is removed for the FIFO holding-duration statistic. The asset stays fungible, with no specific serial numbers earmarked on posting.

An auction raise must exceed the current bid by at least one cent. It locks the new standing price, replacing the previous lock. Displaced bidders get `outbid` then `refund` for their own old amount. A win debits the gross price, delivers one unit and divides the payment equally among active slots including the winner. The integer remainder goes to a uniform sample without replacement. All rebate amounts are logged, including zero. Only positive rebates produce private notices. These private transfers can reveal the timing and approximate size of a settlement to an agent monitoring another venue. This creates an indirect information channel. A large transfer or a crossing price alone cannot establish whether an agent recognized or deliberately targeted a counterparty.

Cash and units include reserves. An account with zero cash and positive units stays active. Under positive initial cash, the only way to pay away the last cent acquires an item. Selling the last item yields at least one cent. Natural elimination is therefore unreachable under the baseline. A constructed account with neither cash nor inventory after settlement is eliminated permanently. Full cash dominance can be lost on a later purchase. No calendar date or dominance event ends the market.

## Research record

| Field | Meaning |
| --- | --- |
| `tick`, `shuffle` | Experience tick number and permutation of all ten original slots, including skipped inactive ones |
| `local_tick` | Present in a restarted market. The supply clock begins at one while experience continues. See [restart semantics](storage.md#experienced-restart) |
| `balances` | Slot-indexed end records of `cash`, `reserved_cash`, `free_cash`, `units`, `reserved_units`, `free_units`, `active` |
| `deltas` | Changes in owned cash, units and their reserves from the preceding boundary, including drops |
| `checksum` | SHA-256 of compact JSON containing tick, owned and reserved balances, activity flags and counts of drops and sold lots. Event and view equality are checked separately in action replay |
| `rewards` | End cash divided by 1,000,000 for each slot active entering the tick |
| `book`, `last` | Post-execution orders with researcher-only owner, bids descending then asks ascending, and last secondary print |
| `auction` | Standing post-execution attempt with `lot`, `attempt`, `open`, `close`, `high`, `leader`, or null |
| `drops`, `sold`, `issued`, `unissued` | Cumulative drops, successful auctions, their sum, and the complement to 1,000 |
| `attempts`, `completed`, `pending` | Attempts started, attempts closed, unsold lots awaiting or undergoing a retry |
| `events` | Ordered researcher events with unique ID and `type`. Event sequence and decisions distinguish successful actions, failures and waits |
| `public.secondary` | Ordered anonymous `post`, `cancel`, `trade` projections. Insert a post, remove the cancelled ID or the trade's `resting` ID. Empty ticks are empty lists |
| `public.auction` | Completed attempts only, with open, close, inclusive duration and sale price or null if unsold |

Research events include drops, attempt opens and closes, raises, refunds, rebates, posts, cancellations, trades, rejections, eliminations, dominance and loss. The close event records the leader, gross `high` and winner's outflow `net` after the winner's own rebate. A trade identifies both slots by buyer/seller and passive/aggressive, incoming `order`, incoming `side` and `limit`, resting ID, execution price and holding time in ticks. A private fill gives only the slot's own order, side, passive flag and execution price. Other private notice types are `post`, `cancel`, `reject`, `drop`, `leading`, `outbid`, `refund`, `win`, `rebate`.

## Schedules and identity

The standard-library RNG seeds are strings `market/1/{seed}/{stream}`. The streams are `drops`, `openings`, `recipient`, `retry`, `remainder`, `shuffle`, `orders`. The schedule samples 500 distinct local ticks for private drops in 1–10,000. Each recipient is drawn uniformly from the active slots. The same window includes 500 initial one-unit auctions. First-offering durations are drawn before uniformly distributing the spare ticks over 501 gaps by stars and bars. Unsold lots rotate in first-in, first-out order after local tick 10,000. Default durations are 5–15 ticks, including both endpoints. Default retry gaps are 5–20 complete idle ticks. There can be at most 1,000 units in circulation. A short run can stop with lots awaiting reoffer.

Event IDs encode tick and researcher event sequence. Lot IDs begin with L and attempt IDs with A. Secondary order IDs begin with O and combine the already visible order tick with a random suffix sampled without replacement that tick. Suffixes are assigned in execution order and carry no slot code. Market state stores only the bounded outstanding obligations, acquisition times, notices, schedules, counters, RNGs and current tick data. Durable history lives in the run store.

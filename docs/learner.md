# Learner and policy record

The auction and rebate rules below describe the default market. [EXP-003](inventory.md) uses free inventory with both auction choices disabled. Secondary trading and the reward rule are unchanged.

## Information at each decision

Each slot has its own gated recurrent unit (GRU), two categorical policy outputs, a value prediction, an Adam optimizer and a Python random stream seeded by `policy/1/{seed}/{slot}`. A CPU generator initialized with the run seed creates one policy. Deep copies initialize the ten participants. The implementation stacks weights for batched matrix products in one process. Each row multiplies only its own matrices. There is no cross-slot attention, batch normalization, pooled baseline, shared optimizer or shared gradient clipping.

The [learner](../observatory/learner.py) takes two recurrent steps per market tick.

1. The first step reads the experience tick, private balances including reserves, counts and amounts of notices by type, and ordered own limit prices signed by side. Four fixed lookups of the slot’s own records cover lags 1, 8, 64 and 512 when available. Each supplies age, cash, units, attention, action, submitted price, high bid, last print, top bid and ask, and most recent archived event price when present. The free current visibility treatment also supplies both venue summaries here. The first output gives an attention distribution and a pre-choice value.
2. The second step reads the chosen focus and its view, even when the only permitted action is wait. A visible book contributes the last trade, side counts, and prices and ownership flags of up to three orders per side in venue priority order. A visible auction contributes active status, remaining time, high bid and leadership. An archive page contributes its event count and up to eight most recent event types, sides, prices and durations. This step carries information into the next tick and supplies action logits when the slot monitors a venue.

Nonnegative quantities use log(1 + x) / 10. Counts, units and prices derive from the actor's received data. Categorical fields use indicator flags. Missing numerical values and unused positions use zero. The indexed history retains full received records, notices in original order, paid pages and retrieved tick IDs. Only the permitted account fields, decisions and paid or current views are available for those private lookups. The agent does not see other slots’ private records or researcher events. The encoding is deliberately lossy. For instance, a resting order deep in the book may be absent from the learned view. A private rebate can reveal the time and approximate scale of an auction sale even to a trader looking elsewhere.

## Probabilities and masks

In a tick's agent record, `decision` carries the sampled instructions and `trace` records the model outputs. The field `value` estimates the scaled discounted cash-share return defined below. A non-neural control has a null value. Each focus choice costs one attention unit, with no cash fee. The joint `logp` is the sum of the natural-log probabilities in `heads`. Each categorical head stores its valid zero-based indices in `mask`, matching temperature-adjusted `logits`, the selected index in `sample`, and its log probability. Apply softmax to the logged vector to recover the distribution in mask order. Invalid choices have probability zero. The uniform lag inside a band has integer inclusive bounds and a sampled tick offset.

| Head | Mapping |
| --- | --- |
| focus | 0 secondary, 1 auction, 2 secondary history, 3 auction history, 4 wait |
| action | 0 wait, 1 bid, 2 ask, 3 cancel, 4 raise |
| cancel | Index into the ordered private list of outstanding secondary orders |
| lag_band | End-of-page lag in [2^k, 2^(k+1) − 1], capped at t − 1 |
| uniform_lag | Uniform integer lag within that band. Page ends at t − lag |
| length_minus_one | Add one to obtain the number of ticks, at most 20 and at most the end tick |
| bid_band, ask_band, raise_band | Cent band [2^k, 2^(k+1) − 1] intersected with the feasible interval |
| bid_bit_j, ask_bit_j, raise_bit_j | At the j-th split, 0 selects the lower half through the floor midpoint, 1 the upper half |

The first choice in a fresh run has focus mask `[0,1,4]` because the archives are empty. A [full-memory restart](storage.md#experienced-restart) continues the experience clock, so both archives are available from the first choice. Selecting either archive leaves the action field at `wait`.

Price splitting stops at a singleton. Every allowed cent is reachable. The two logits for a given split depth are reused across branches of that action's tree. The tree therefore restricts the family of representable distributions. Equal logits give equal probability to each legal band, which assigns more probability per cent to narrow or low bands. Odd splits give the extra cent to the lower half. Archive sampling likewise favors recent ticks per record. These choices affect price, participation and activity statistics. The policy has no supplied fair price.

The action mask uses only the private account, protocol limits and selected pre-execution snapshot. It excludes crossing a trader's own best order. At the outstanding-order cap it admits only marketable new orders. An auction leader can reinvest its current reservation when raising. Concurrent changes can still produce a private rejection. No follow-up action occurs.

## Training objective and boundaries

Let r be cash including reserved cash divided by 1,000,000 cents and let γ = 2^(−1/H). The critic estimates the discounted sum of future r, multiplied by 1 − γ. This fixed positive scaling preserves preferences and keeps a constant cash share on its original scale. A permanent balance change of −P cents now and +S cents after d ticks changes that scaled return by (S × γ^d − P) / 1,000,000. At d = H, reselling for 2P breaks even in isolation. The [objective test](../tests/test_learner.py) checks half-lives of 100 and 1,000 ticks with resale prices of 19,999, 20,000 and 20,001 cents after a 10,000 cent purchase.

The adaptive mode trains on-policy recurrent advantage actor-critics with one Adam step per complete rollout per slot. The default uses 32 ticks, hidden size 128, 160,911 parameters per slot at order cap 32, learning rate 0.0003 and sampling temperature 1. Each update recomputes the sequence from its detached starting state in chronological order. The bootstrap value comes from the next permitted private snapshot and memory on a disposable market copy. The actor receives no extra market decision. Elimination sets the continuation to zero and closes just that slot's pending sequence at the elimination tick. Future batches exclude that slot from optimization. Saved partial sequences continue across pauses. A session boundary supplies no fictitious reward or liquidation.

The backward recursion is G[t] = (1 − γ) r[t] + γ G[t+1]. It discounts once per market tick. The advantage is G[t] − V[t]. Actor loss is the negative joint action log probability times the detached advantage, averaged over ticks. Critic loss is half the mean squared advantage. Both attention and venue choices contribute to the same joint likelihood. The uniform residual lag has a constant conditional probability and zero policy gradient, so it contributes only to the logged likelihood. Losses sum for backpropagation, with independent per-slot gradient norm clipping at 1. The training pass has no stochastic operations, dropout or shuffled minibatches.

## Treatment controls

Use `--mode random`, `--mode wait` or `--mode frozen` with a new run. The default is `adaptive`.

- **Random** uses zero logits with the same legal masks and price tree. Each available focus is equiprobable. At tick one there is no past tick, so explicit wait focus has probability 1/3. Thereafter explicit wait focus has probability 1/5. An archive always consumes the action. Conditional on monitoring, each feasible action type including wait has probability 1 divided by the number of legal types. Cancels are uniform across own orders.
- **Wait** always selects wait.
- **Frozen** samples the current neural policy and advances recurrent state with learning disabled. A paired intervention clears the two selected hidden states in both branches, keeps slot histories, resets exploration by slot from the evaluation seed, and exchanges the selected models and their dormant optimizers only in the swap branch. It discards pending training buffers in the frozen copies. The source checkpoint retains them.

A `batch` runs specified seeds and conditions serially. Its baseline uses paid attention, a half-life of 100 ticks and adaptive learning. The `patient` condition increases the half-life to 1,000 ticks. The `visible` condition includes both current venues in the initial input. The `random`, `wait` and `frozen` conditions change the policy mode. Match lookback, tick range and seeds before comparing conditions. A branch created with `intervene` starts from an existing policy. A fresh frozen run uses initial weights.

## Update audit

An empty `training` object indicates no optimizer update. Otherwise `start` and `end` refer to inclusive tick IDs. The agents mapping is in ascending slot order. It gives the step number, mean raw cash share, scaled bootstrap value, actor loss (`policy`), critic loss, their sum and the gradient norm before clipping. The SHA-256 `hash` covers all model and optimizer states, exploration states, recurrent states, pending sequence data and mode after the update. Exact states between checkpoints require deterministic learner replay. The hash checks the replay result. Diagnostics are measured quantities and do not assign motives, skill or roles.

Set `debug_start` and `debug_end` to the first and last desired **update tick** inclusive, or both to zero to disable. The SQLite gradients table then stores full pre-clipping gradients as a BLOB at each affected update. Decode it as native float32 in ascending updated slot order. Within each slot the row-major matrix order is inputs, recurrent, attention, execution. For order cap c, hidden size h and input width w = 123 + c, the shapes are (w + 1, 3h), (h + 1, 3h), (h + 1, 89) and (h + 1, 278 + c). The last row of each matrix supplies the bias. With the default ten agents this adds 6,436,440 bytes per complete update before database overhead.

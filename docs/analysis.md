# Inspecting and comparing runs

The auction and rebate rules below describe the default market. [EXP-003](inventory.md) uses free inventory with both auction choices disabled. Secondary trading and the reward rule are unchanged.

First [generate the 257-tick demo](../README.md#try-a-257-tick-cpu-market) in a fresh data root. If you have already created it, reuse that run. From the repository with the virtual environment active, inspect a single decision and a summary before opening the viewer.

```sh
python -m observatory inspect demo 256 --slot 0
python -m observatory summary demo --window 32
python -m observatory dashboard demo
```

Use `--out runs/demo-summary.json` on the summary command to save a local file in an existing `runs/` directory. Pick a new filename for each export.

Open [the local dashboard](http://127.0.0.1:8765/). The viewer reads committed records and binds to loopback. Its play, pause and step buttons navigate recorded data. Space and the arrow keys work when focus is outside a control. Enter a tick, drag the slider or click the chart to seek. **Latest** goes to the most recent commit. The tick limit refreshes every three seconds. Ctrl+C in the dashboard terminal closes the server. Only the execution CLI advances the actual simulation.

The chart shows end-of-tick cash share, held units or the latest secondary execution over up to 128 ticks. Select an agent in the legend or ledger to highlight it. Each point reflects the last event in that tick. The trades and auctions tabs retain event order within a tick, newest first. The order book shows live orders at the selected boundary in price-time priority. Hover a price to see the order ID and submission tick. The agent table includes reserved cash in owned cash, and reserved inventory in units.

Use **Input** for the private snapshot and paid or current view. **Decision** includes the attention and action, retrieved memory ticks, observed cash-share reward and subsequent balance changes. **Policy** shows the model trace. **Learning** shows the latest update in the plotted window, identified by tick. **Tick record** exposes the full expanded record including researcher events, all agents, the shuffle, training references and balances. Optional binary debug gradients reside separately in the database. The dashboard formats its monetary displays in dollars. Raw records, JSON panels and JSON summaries use cents unless explicitly described as shares. The run-name menu shows the configuration and lineage. A branch can display inherited ticks, with the source run and mode in the header. After a market restart, the chart starts again at the new opening. The timeline uses experience ticks and also shows the current local tick.

## Measurement rules

The summary fixes the last committed tick when invoked. For a branch, it measures ticks after the immediate fork. The `origin` field identifies that fork. An ordinary fork takes opening balances and inherited order counts from the parent’s closing ledger at that tick. A [restart](storage.md#experienced-restart) uses the fresh economy with 100,000 cents per agent and no inherited orders. A branch needs at least one new completed tick. All tick counts, flows and incident events cover this evaluation period. Final balances, marks, supply and pending lot counts describe the last tick. Agent IDs are zero-based slots. Null rates have no eligible denominator. A zero with a positive denominator is an observed result.

- **Cash** includes reserves. `cash_share` is the final fraction of one million cents. `mean_cash_share` weights all evaluated ticks equally. `discounted_cash_share` weights the first evaluated tick by 1, the second by gamma and so on, divided by the sum of those weights. It measures the observed prefix. A training bootstrap has no place in this statistic.
- **Dominance** and **loss** count new entries into and exits from full cash ownership. First-event times are absolute ticks. `end_inactive` counts inactive slots, `eliminations` counts transitions into inactivity and `end_cashless_active` counts living agents with zero owned cash. `active_without_order_action` counts active agents who submitted no bid, ask, cancellation or auction raise in the period. They may still have watched venues or received fills. Natural elimination is unreachable under these baseline rules. Paying positive cash always acquires a unit, and selling the last unit returns at least one cent.
- **Flow** separates secondary `paid` and `received` from gross `auction_paid` and `rebates`. A private rebate can reveal settlement timing and approximate bid size. The agent's `attention` counts all five focus choices. `actions` counts attempted actions including rejections, with `wait` as the action field on history-only and wait ticks. `attempts_bid` counts distinct auction attempts with an accepted raise by this agent. `auction_wins` counts closes won. An ordinary branch can inherit a leading bid. An auction focus can arrive when the venue is closed. To count actual exposure, inspect `view.active` on auction checks. A submitted raise, an accepted raise and a win are different events.
- **Fills** count both legs for the aggregate fill rate. Its denominator is inherited open orders plus new accepted orders, each of which either posts or executes immediately. Cancelled and still-open orders remain in the denominator. `fills_per_active_tick` is a frequency and can exceed one. `volume` counts trades once each. `turnover` adds their execution prices. `mean_holding_ticks` covers sales only, using FIFO acquisition dates and accounting for same-tick transfers. Unfinished holdings are right-censored.
- **Prices** describe the secondary venue unless specified. `priced_ticks` includes ticks carrying a prior execution forward. `mean_spread` uses only ticks with both sides quoted. Mean depth is the count of resting units averaged over all ticks, including empty books. `marked_value` adds holdings times the last price to cash. It is absent before any print and can overstate realizable proceeds. `mean_sale_price` covers successful primary settlements.
- **Labels** can be supplied with `--labels labels.json`. A JSON object such as `{"2": {"note": "Review repeated bid cancellations", "ticks": [45, 89]}}` travels under `analyst_labels` in the output. Labels remain separate from model output and cannot reach the policy or reward.

## What can a balance tell you?

Net secondary cash flow is `received − paid`. Net auction cash flow is `rebates − auction_paid`. Adding these to opening cash gives final cash. Realized profit would require a defined acquisition cost for the units sold, including how to treat drops and rebates. A mark at the last price assumes all units could trade there. Estimating proceeds at current bids requires the available depth and eligibility of those bids, including the self-trade prohibition. Other orders can reach the market first.

An anonymous execution tells the researcher who traded with whom. Neither a crossing price nor a transfer size establishes that an agent identified a counterparty or intended to target it.

## Persistence

Choose the window width before inspecting outcomes. With the default width, adjacent full windows are ticks 1–1,000 versus 1,001–2,000, then 1,001–2,000 versus 2,001–3,000, and so on. The first tick after a fork starts a fresh window. A trailing partial window contributes to overall metrics but is excluded from the persistence comparisons.

Each slot has two categorical profiles. `attention` covers all focus choices. `orders` covers non-wait actions, including attempts that failed. A slot that always waits can have stable attention and insufficient order activity. To compare similar opportunities, the researcher stratifies decisions by the following pre-execution fields.

- Available cash in cents grouped as zero, 1–49,999, 50,000–149,999 or at least 150,000.
- Available units grouped as zero, one or at least two.
- Presence of bids and asks in the opening book, and whether an auction is open, including its closing tick.

For each stratum with at least ten observations on each side of a comparison, similarity is the sum over categories of the smaller of the two relative frequencies. This equals one minus total variation distance and ranges from zero to one. The aggregate weights a stratum by the smaller sample count. `matched_weight` sums these weights across adjacent windows. A middle window can contribute twice. `same_minus_other` subtracts the mean similarity to eligible other slots in the second window from the same-slot similarity. It uses only strata where at least one such peer has ten observations. `peer_matched_weight` reports support for this narrower comparison. A null score means the comparison lacks support.

These statistics describe behavioral persistence. Unequal sample sizes affect empirical similarity. Coarse matching leaves differences in prices, opportunities, learning histories and other unobserved conditions. Frequent fills, a high similarity score or one profitable path cannot establish skill. To compare treatments, align evaluation lengths and pair by market seed, then summarize differences across independently seeded markets. For frozen swaps, also match the fork and intervention seed. Trials sharing a parent measure variation conditional on that trained population. Neither individual slots nor overlapping window pairs provide independent market replicates. A short smoke run verifies mechanics. The fictional market provides no basis for real-market prediction.

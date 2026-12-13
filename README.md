# Market Observatory

Can ten initially identical learning agents develop different trading roles in a closed market?

I’m Lasthxpe, an independent developer exploring AI and markets. I have no formal qualifications or professional certifications as a scientist, mathematician, economist, or AI researcher. I’m learning as I go.

I chose the questions and helped design the experiments. ChatGPT helped me refine the design, analyze simulation data and interpret the results. I relied on Codex to implement the simulator, run tests and prepare the public documentation and website. I also use AI to help write up the work.

These are my exploratory findings from a simulated market. They have not been independently peer-reviewed. I’m responsible for what I publish, including any mistakes. I welcome criticism, corrections and attempts to reproduce the results.

Market Observatory is experimental software. It runs locally and records each decision and transaction so you can replay a market, inspect one agent and compare alternative experiments. It offers no financial advice or demonstrated real-world trading edge.

## Research Journal

- [EXP-003 · How leadership changed in two markets](research/EXP-003.md) · [Read the report](https://lasthxpe.github.io/market-observatory/experiments/exp-003/) · [Reproduce the inventory comparison](docs/inventory.md)
- [EXP-001 · Do initially identical agents develop different behaviors?](research/EXP-001.md)
- [EXP-002 · What carries over when the market restarts?](research/EXP-002.md)
- [Research sources and revision guide](research/README.md) · [Site build and preview](docs/publication.md)

[Read the journal](https://lasthxpe.github.io/market-observatory/) · [Experiments](https://lasthxpe.github.io/market-observatory/experiments/) · [Methods and limitations](https://lasthxpe.github.io/market-observatory/methods/)

Differences in decisions show **behavioral divergence**. A **persistent role** would require repeated differences under comparable opportunities. **Economic skill** would need an explicit performance measure, relevant controls and evidence from independent markets. One population trading with itself cannot settle those questions.

## Try a 257-tick CPU market

Use Git and 64-bit CPython 3.13. The CPU install pins PyTorch 2.15.0+cpu and its dependencies. Allow time and disk space for a large initial download, a virtual environment and a package cache. After installation the simulator and dashboard work offline. You generate the data yourself. No GPU, account or existing market is required to run the demo.

Keep more than **20 GB free** on the data drive and more than **3 GB of available system memory** throughout the run. The default directory budget is 5 GB across all runs. Use a local filesystem. Check that `OBSERVATORY_RUNS` is unset for the default `runs/` directory. If `demo` already exists, pick a new name and use it consistently. A new run never replaces an existing one.

### Windows PowerShell

```powershell
git clone https://github.com/Lasthxpe/market-observatory.git
cd market-observatory
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-cpu.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m observatory run demo --config configs/demo.json --ticks 257
.\.venv\Scripts\python.exe -m observatory inspect demo 256 --slot 0
.\.venv\Scripts\python.exe -m observatory replay demo
.\.venv\Scripts\python.exe -m observatory summary demo --window 32
.\.venv\Scripts\python.exe -m observatory dashboard demo
```

The completed run should show `end` and `last_checkpoint` at 257. Replay should show `exact` as true for both actions and learner. The summary covers all 257 ticks, with 32-tick windows for persistence.

Open [the local dashboard](http://127.0.0.1:8765/). Enter tick 256 and select A00 in **Agent ledger**. Compare **Input** with **Decision**, then check **Policy** for legal choices and **Learning** for the update. **Tick record** includes other agents’ decisions, which A00 cannot see. Playback only reads history. Press Ctrl+C in the dashboard terminal to close the viewer.

### Linux shell

This is a suggested route for systems with compatible CPU wheels. Linux execution has not been verified here.

```sh
git clone https://github.com/Lasthxpe/market-observatory.git
cd market-observatory
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-cpu.txt
python -m pip check
python -m observatory run demo --config configs/demo.json --ticks 257
python -m observatory inspect demo 256 --slot 0
python -m observatory replay demo
python -m observatory summary demo --window 32
python -m observatory dashboard demo
```

## How the market works

In the default market each agent starts with 1,000 dollars and zero units. The market conserves 10,000 dollars in integer cents. Up to 1,000 units can enter. Over the first 10,000 local ticks, 500 units arrive as private random drops and 500 go to auction. Unsold lots return later. Each winning payment is split among active agents, including the winner, with leftover cents assigned at random.

EXP-003 instead gives each slot 100 units for free, either over time or before the first decision. Both variants disable auctions, rebates and auction observations. The [protocol](docs/inventory.md) describes the paired design and the stopping-time comparison.

Each active agent makes one attention choice per tick. It can watch a live auction or the anonymous order book, request a historical page, or wait. A history request costs the whole turn, with no cash fee. Agents choose before execution. A shuffled sequence determines which orders reach the market first. A bid crossing a resting ask pays the ask price, and an ask crossing a resting bid receives the bid price. Each slot can have up to 32 resting orders by default.

Cash includes reservations. Valuing inventory at the last trade is an estimate, and the order book may lack enough bids to sell it. A slot with neither cash nor units after settlement is eliminated. The baseline makes this unreachable because spending the last cent buys a unit and selling the last unit brings cash.

## How learning works

Ten copies of the same initial recurrent policy have separate random streams, memories, weights and optimizers. Each agent gets private account data and selected summaries from its own history. The model sees a compact representation of its own account and up to four previous observations. The full research record stays private. Monitoring a venue gives it a current view before it samples a legal action.

Each tick rewards the agent’s fraction of total cash. A default discount half-life of 100 ticks gives a reward 100 ticks ahead half the weight of a current reward. By default, adaptive training updates each active agent every 32 ticks. This objective can favor holding cash, even when inventory would look valuable at the latest price.

```mermaid
flowchart LR
    A[Private account and memory] --> B[Choose focus]
    B --> C[Receive view and choose action]
    C --> D[Execute in shuffled order]
    D --> E[Settle and record cash shares]
    E --> F[Learn on complete rollouts]
    F --> A
```

## Compare short runs

For the remaining commands, run `python` in the activated environment or replace it with `.\.venv\Scripts\python.exe` in PowerShell. Run these optional checks once after closing the demo viewer.

```sh
python -m observatory run control --config configs/demo.json --mode frozen --ticks 257
python -m observatory intervene demo paired --at 257 --slots 0 1 --seeds 73 --ticks 32
python -m observatory fork demo branch --at 257
python -m observatory resume branch --ticks 31
python -m observatory replay branch
```

- **Baseline and control.** Compare the adaptive `demo` with `control`, which samples the initial policy without updating its weights. Both use seed 917.
- **Checkpoint intervention.** Compare `paired-73-control` and `paired-73-swap`. Both freeze learning, clear the two selected recurrent states and reseed sampling by slot. Only the second exchanges the two policies and dormant optimizers. The slots keep their own histories. This short check demonstrates the mechanism.
- **Ordinary fork.** The branch inherits the market and the unfinished rollout. It reaches tick 288 after 31 additional ticks.
- **Experienced restart.** [Round 2](docs/storage.md#experienced-restart) joins the original opening economy to trained agents at a complete rollout boundary. The demo ends one tick into a rollout and cannot serve directly as that boundary.

The [demo preset](configs/demo.json) uses 128 recurrent units. The [research preset](configs/research.json) changes several settings together, including width, rollout length, half-life and seed. Isolate one change at a time for a controlled comparison.

## Reproducibility and tests

Record the resolved configuration, seeds, source version, package versions, thread count and device. Small numerical differences can change later decisions. Replay on the same stack checks reconstruction. A new seed tests a different market. All ten slots interact, and branches share history. Neither provides independent populations.

Choose a tick budget for each session. During simulation, Ctrl+C requests a checkpoint after a complete tick. Check the actual endpoint before resuming. **Only load trusted checkpoints.** They contain serialized Python objects. Keep local databases, exports and generated reports private. They are excluded from the repository.

```sh
python -B -m unittest discover -v
```

| Location | Guide |
| --- | --- |
| `observatory/` | [Exchange and records](docs/market.md) · [Learning and controls](docs/learner.md) |
| `observatory/static/` | [Local viewer and measurements](docs/analysis.md) |
| `configs/` | [Configuration defaults](observatory/config.py) · [Benchmark procedure](docs/benchmarks.md) |
| `tests/` | [Replay, checkpoints and recovery](docs/storage.md) |
| `research/` and `site/` | [Research sources](research/README.md) · [Publication guide](docs/publication.md) |

No project license has been selected. Third-party dependencies retain their own licenses.

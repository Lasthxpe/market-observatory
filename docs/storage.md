# History, replay and recovery

**Only load histories and checkpoints from a trusted source.** The simulator deserializes Python objects when restoring state, including during replay. Checksums test integrity and cannot vouch for the author of a file.

## Run format

One simulation process owns ten policies. A file lock admits a single writer per data root. SQLite readers, including the local dashboard, see committed data. Each run has its own directory and `history.sqlite` database. The default root is `runs/`. An explicit `--root` before the command takes precedence over `OBSERVATORY_RUNS`. Schema 1 uses built-in SQLite integer primary keys as the tick index. Per-slot reads use that index followed by the integer slot key within a tick. SQLite synchronous mode is EXTRA with a rollback journal. Keep the run on a local filesystem with working locks and durable flushes.

- `metadata` holds the resolved configuration, UTC creation time, platform and package versions, device information, parameter count and a SHA-256 over Python module names and contents. A fork also records the parent name, boundary, chain hash, parent learner digest and intervention. Save the corresponding source and environment alongside important runs. The [source digest](../observatory/runtime.py) concatenates each top-level `observatory/*.py` filename and its bytes in sorted path order, with CRLF converted to LF. A digest identifies a version but cannot recreate its source.
- `ticks` stores a Zstandard-compressed MessagePack payload and a SHA-256 chain linking it to the prior tick and covering the public projection and any gradient bytes. A tick includes the ordered market events, shuffle, final accounting, each actor's own input, decision, model trace, retrieval IDs and the training result. See [the exchange fields](market.md) and [the policy fields](learner.md).
- `pages` stores the redacted public projection once per tick, including empty lists. The paid page reference is a venue, start, length and as-of tick. Expanding a record reconstructs its ordered, contiguous per-tick lists. The anonymous pre-execution book is shared within a tick. Each viewer's `mine` flags come from the intersection with its own order IDs. The final research book includes ownership. The storage layer caches up to 2,048 public tick projections and 80 expanded ticks per database. A fork resolves the inherited prefix from its parent. It never reads later parent activity for its own decisions.
- `snapshots` stores the complete pickled market, including queues, clocks, reservations, order priority, pending receipts and dedicated RNG states, followed by the PyTorch state of all independent agents. Each snapshot includes the tick, UTC timestamp, payload checksum, history chain at this boundary and learner digest. A learner snapshot includes the models, optimizers, exploration states, recurrent states, initial sequence states and partial transitions. History is addressed by the run and tick. Each full save is retained. The initial checkpoint is committed before publishing the run directory.
- `gradients` contains optional binary training diagnostics by update tick. The regular setting writes zero gradient bytes and zero update deltas. Training uses no stochastic minibatch ordering, dropout or separate update RNG. The input sequence, sampled decisions, rollout boundaries, order and state hashes permit exact reconstruction by learner replay on the verified stack. Raw gradients alone cannot reproduce all optimizer state.

A tick's agent key and tick number identify one memory entry. The live network reads only its own observations and the fixed set of retrieved records. It receives the selected venue before action submission and sees resulting private receipts on the next tick. Read-only policy inputs protect current venue records and cached history. The compact encoder intentionally discards some detail. The researcher can query any original entry with `python -m observatory inspect NAME TICK --slot SLOT`. This expands all views, including paid history. The dashboard and analysis layer have no policy input channel.

## Experienced restart

The command pattern is `python -m observatory round2 PARENT NEW_NAME --at TICK`. Choose a **positive saved tick** in an adaptive parent with its original tick-zero checkpoint, all ten active slots, no unfinished rollout and matching initial and current recurrent states. Keep the original configuration. This command saves an opening checkpoint without taking an action. Use `resume` separately only when ready to run additional ticks.

| Component | State at the new opening |
| --- | --- |
| Market | The parent’s tick-zero cash, empty holdings, order book, reservations, notifications and market random streams |
| Learners | The boundary policy and critic per slot, optimizer moments and counters, recurrent state and exploration streams |
| History | Earlier private experiences of that slot and the same paid public archives, resolved through the parent |
| Clocks | Local tick zero for supply. Experience time continues at the chosen boundary for memory, learner inputs, order ages and archive indexing |

The inherited final record and new opening checkpoint share a number. Observation lookups at the boundary read the last inherited record. Restore uses the child’s opening snapshot and its separate ledger checksum. No new cash flow, reward or learning transition occurs at the boundary. An inherited history allows both archive choices immediately, even at local tick one. Market conditions can repeat while bids, outcomes and conditional draws change. The child’s summary begins at its first action. The [boundary tests](../tests/test_round2.py) exercise both clocks, archive access, continuation and replay.

## Verification and restore

[Create the demo](../README.md#try-a-257-tick-cpu-market) first. With the virtual environment active, the following commands read its saved data.

```sh
python -m observatory info demo
python -m observatory replay demo --kind actions
python -m observatory replay demo --kind learner
python -m observatory replay demo --start 0 --end 100
```

Replay verifies database integrity, the chain and checkpoint payloads. Recorded-action replay uses only the saved market and submitted actions, rebuilding and comparing private inputs, retrieval IDs, views, event sequences, balances and checksums. Learner replay recomputes both decision stages, learning updates and subsequent state hashes. A differing field stops replay at the first divergence, reporting absolute error for numerical fields. An exact result requires equality for all recorded fields, update hashes and encountered checkpoints. The initial checkpoint for a branch is its fork boundary. Inspect the parent separately to replay its prefix.

Seeded generators for the market and exploration are independent. Model initialization uses a dedicated CPU generator. GPU execution requests deterministic algorithms, highest float32 matmul precision and a deterministic cuBLAS workspace. Use the [benchmark procedure](benchmarks.md) to measure your own environment. Changing hardware, PyTorch, compiler libraries, thread count or source may alter numerical continuation. Market action replay works independently of the original training device. A continued neural run uses the recorded device. For a second computer, create independent runs from the configs and seeds or inspect an exported bundle.

## Portable backups

The command `python -m observatory export demo portable` expects a new destination. It uses the SQLite backup API for the requested database and all ancestors, then verifies each copy. The directory becomes a self-contained run root. Keep all run names unchanged so inherited records resolve. Use `python -m observatory --root portable replay demo --kind actions` to check the copy. Store these files privately because the histories include machine metadata, model states and private agent records.

## Pauses, failures and capacity

Normal completion or a Ctrl+C request during simulation attempts a full save at a complete tick. Default periodic saves occur every 10,000 ticks. The ledger asserts cash and stock conservation, reconstructed locks, order capacity and a noncrossed book on every tick. By default SQLite commits up to 32 complete ticks together, splitting at checkpoint boundaries. Set `commit_interval` to 1 for per-tick durability at higher write cost. Abrupt power loss can require re-executing an uncommitted batch. SQLite rolls it back on reopen. The committed prefix stays authoritative.

1. After an interrupted run, open `python -m observatory info NAME`. Read `latest` and the saved checkpoint ticks. If the drive was full, restore sufficient free space first.
2. Run `python -m observatory replay NAME` for a full audit. With a large history, `--start` can select a saved checkpoint for recomputation. Keep a copy of any history that fails verification and restore the matching code, environment or known-good export before continuing.
3. Use `python -m observatory resume NAME --ticks 100` to add 100 ticks. The program restores the newest snapshot, verifies and replays the committed tail when necessary, then appends from the next tick. To reach a particular target, subtract the current latest tick from that target. A failed database write rolls back the open transaction. A failed final save can leave valid ticks after the last checkpoint. Never edit ledger or checkpoint rows to force a resume.

The disk guard counts file lengths under the selected root, including siblings, branches, journals, pending directories and exports stored there. It also checks free space on the drive. It reserves checkpoint room based on parameter count, optimizer moments, partial sequences and a journal margin, checks larger payloads, and checks the actual serialized snapshot size before insertion. An export additionally budgets the whole ancestor chain.

The default limits are 5 decimal GB for all run directories in the root, 20 GB of free disk reserve, 24 GB for process memory and 6 GB for the CUDA allocator. The monitor samples resident memory including children, protects 3 GB of system headroom and allows for 1 GB of free GPU headroom when configuring the CUDA allocator. These are application guards. Other programs, filesystem allocation overhead, caches, individual allocations and driver/context memory can change usage between checks. After a resource stop, inspect the latest committed tick and checkpoint before continuing. To raise the cap for one invocation use, for example, `python -m observatory resume NAME --ticks 100 --budget-gb 10`. The original configuration stays in the metadata. History is retained until you manage it manually.

# Reproducing EXP-003

[English manuscript](../research/EXP-003.md) · [Journal](https://lasthxpe.github.io/market-observatory/experiments/exp-003/) · [Simulator source commit](https://github.com/Lasthxpe/market-observatory/commit/d79f5398dc685aab08b2160b448658e6c2821849)

EXP-003 compares two 100,000-tick paths for seed 917. In A, 100 units per agent arrive over the first 10,000 ticks. In B, each agent owns 100 units before the first decision. Both markets have ten adaptive learners. The earlier 20,000-tick observation and the continuation belong to the same pair. Do not treat them as replications.

## Prepare the environment

Use a fresh clone and the [CPU installation steps](../README.md#try-a-257-tick-cpu-market). Use the journal revision for the report and analysis scripts. Its simulator Python sources match commit `d79f5398dc685aab08b2160b448658e6c2821849`. The commands below use `python` from the activated environment. In PowerShell you can substitute `.\.venv\Scripts\python.exe` directly. Verify the source before running.

```sh
python -B -c "from observatory.runtime import source_digest; print(source_digest())"
python -B -m unittest discover -v
python -B -m observatory.inventory --smoke
```

Expected simulator SHA-256 is `19363b3a7df8a573c82517e2a9d16b6e0ae649ce38f3caa318241bede9dc5415`. The hash concatenates each direct Python module filename under `observatory/` and its LF-normalized bytes in sorted order. It excludes the report, analysis scripts, dashboard assets, dependencies and input files.

The recorded stack used Python 3.13.17, PyTorch 2.15.0+cu132 running on CPU, NumPy 2.5.5 and SQLite 3.50.4. For the original wheel use `python -m pip install -r requirements.txt` in a separate compatible environment. The public CPU smoke test uses the 2.15.0+cpu wheel from `requirements-cpu.txt`. The smoke test requires more than 30 decimal GB free on the temporary drive. It runs two disposable 96-tick markets with both replay checks. Identical seeds on different builds do not guarantee identical floating-point decisions.

## Run the pair manually

The following commands are for a full research run. Start with a new output directory. The driver requires free disk space above 30 decimal GB and retains per-process memory and disk checks. Keep generated files private. These instructions assume the project root as the working directory.

```sh
python -B -m observatory.inventory --output runs/exp-003
```

This launches concurrent writers with separate roots, saves checkpoints at 0, 10,000 and 20,000, then replays both histories. If interrupted after both initial states have been prepared, use the same command with `--resume` to finish the first 20,000 ticks. The target of that driver is 20,000. Check each endpoint before the continuation.

```sh
python -B -m observatory --root runs/exp-003/A info staggered-917
python -B -m observatory --root runs/exp-003/B info starting-917
```

The original continuation used independent copies of the two complete databases under new run names. For a new reproduction the two generated roots already hold the required histories. To retain a separate 20,000-tick copy, back up the stopped roots before continuing. Open two terminals in the same checkout and start the following commands together, one in each terminal. Use only when both show `latest` 20,000. Each command adds ticks to the existing history.

```sh
python -B -m observatory --root runs/exp-003/A resume staggered-917 --ticks 80000
python -B -m observatory --root runs/exp-003/B resume starting-917 --ticks 80000
```

On interruption check `info` again. Subtract the actual last committed tick from 100,000 for that arm and supply only the remainder. At the endpoint each learner has 3,125 optimizer updates. There is no terminal liquidation. Do not use the 20,000-tick driver to resume this phase.

## Verify and measure

The first two commands replay the full new histories. This may take as long as another simulation. A quick learner check at the continuation boundary can instead use `--start 20000 --end 20096`. The following measurements read records and never advance a market. Use new filenames for every output.

```sh
python -B -m observatory --root runs/exp-003/A replay staggered-917 --kind both
python -B -m observatory --root runs/exp-003/B replay starting-917 --kind both
python -B -m research.exp003_metrics --root runs/exp-003/A staggered-917 --out runs/exp-003/A-summary.json
python -B -m research.exp003_metrics --root runs/exp-003/B starting-917 --out runs/exp-003/B-summary.json
```

The `opening` field covers ticks 1–10,000. Nine subsequent windows start with 10,001–20,000. Within each window, `cash_leaders` lists all agent IDs tied for the highest closing balance and `mean_cash_ranking` ranks the arithmetic mean of each agent’s tick-end cash shares. The slot index breaks exact ties in this descriptive ranking. Prices and cash are in cents. FIFO carries acquisition costs across windows. Resale margin covers sold purchases. Free-sale proceeds and cost still tied up in unsold units are separate. The program checks the ledger, attention masks, reward, updates, recorded holding ages and execution shuffle. It does not estimate causal effects or automatically recreate every individual event analysis in the article.

## Design and evidence

The single-market command accepts `--supply legacy` (default), `--supply staggered` and `--supply starting`. The paired driver fixes all other settings to the same values. Each learner starts with USD 1,000. Each market uses CPU, one thread, 128 hidden units, rollout length 32, a 100-tick reward half-life, temperature 1, Adam learning rate 0.0003, a cap of 32 resting orders per slot and one attention choice per tick with no cash fee. For exact defaults see [configuration](../observatory/config.py) and [paired settings](../observatory/inventory.py). The larger research preset is a different protocol.

A samples 1,000 distinct ticks uniformly from 1 through 10,000. The dedicated stream `market/1/917/inventory` sorts the sampled ticks and shuffles 100 repetitions of slots 0–9. The schedule is fixed before play. B records tick-zero acquisition times without adding history. The plan stays outside learner observations. Both arms mask auctions and their archives. Secondary trading, private receipts and cash-share rewards are unchanged.

The fresh population, optimizer state and sampling streams match across arms before the first decision. The execution shuffles match throughout. Legal actions and subsequent sampling draws may diverge. No other experiment supplies learner state.

The original histories, checkpoints, private observations, optimizers, replay records, logs and exports remain private. The first 20,000 ticks passed full learner replay. The saved continuations passed an exact 96-tick learner replay from 20,000, structural and accounting checks, and verification of stream states. Full learner replay of the original 100,000 ticks remains outstanding. A fresh result is a new execution with the same protocol.

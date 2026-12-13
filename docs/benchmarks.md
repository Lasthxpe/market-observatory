# Measuring local performance

Use this procedure to estimate throughput and storage on your own machine before allocating a longer session. Timing and resource diagnostics are private, machine-dependent outputs.

## Run a bounded comparison

Follow the [CPU installation steps](../README.md#try-a-257-tick-cpu-market), then run from the repository using the virtual environment’s Python. Select an unused prefix. This command creates its own short markets. It needs no research data.

```sh
python -m observatory benchmark check --ticks 320 --out runs/check-benchmark-results.json
```

The example assumes the default data root `runs/`. Choose an existing private output directory if you use another root. The CLI refuses to overwrite an existing output file. Use a fresh prefix and filename for each repetition.

- The [benchmark driver](../observatory/benchmark.py) attempts CPU cases of width 128 and 192, then the same CUDA cases if PyTorch reports availability. The CPU wheel suffices for CPU tests. For a separately configured compatible CUDA environment, [requirements.txt](../requirements.txt) pins the CUDA build. Keep the two environments separate.
- Each case uses seed 917, 32-tick rollouts, a discount half-life of 100 ticks and paid attention. The comparison changes width while keeping the other learning settings constant. The [research preset](../configs/research.json) also changes rollout length and discount horizon, so it answers a different question.
- Each case runs 64 warm-up ticks and saves a checkpoint. The measured segment restores the checkpoint, runs the requested additional ticks and attempts a final save. The timer covers decisions, settlement, learning, logging and the final save. It excludes initial creation, warm-up and later replay.
- The default measured length is 256 ticks and the limit is 2,048 ticks per case. The example requests 320. The driver uses a shared 570-second deadline and may omit later cases or checks. Read the actual tick counts, stop reasons and verification fields. A missing result is unverified.
- When time permits, the driver replays each case from zero through at most tick 384. The example totals 384 ticks per completed case, including warm-up. For longer cases run a separate full check, for example `python -m observatory replay check-cpu-128` after that case completes.
- The optional `--pilot` setting defaults to zero. A positive value requests a separate fresh run of up to 10,000 ticks on the fastest measured 128-unit configuration if time permits. Leave it off for a short systems check.

## Read the measurements

| Field | What it counts |
| --- | --- |
| `ticks_per_second` | Completed market ticks per elapsed second across all ten agents |
| `updates_per_second` | Synchronized learning rounds per second. `optimizer_steps` counts individual optimizer steps |
| `payload_bytes_per_second` | Growth in stored tick bodies and public projections per second |
| `growth_per_second` | Growth in run directory file lengths per second, including saves |
| `activity` | Payload bytes per tick for ordinary and busy ticks. Busy means at least three public secondary events in one tick |
| `peak_tree_rss` | Sampled process and child resident memory, in bytes |
| `cpu_core_percent`, `cpu_machine_percent` | Process utilization relative to one core and to all logical CPUs, respectively |
| `gpu_allocated_peak`, `gpu_reserved_peak` | PyTorch CUDA allocator peaks, in bytes, when running on CUDA |
| `gpu_device_mean_percent`, `gpu_device_peak_bytes` | Sampled device-wide load and used memory if monitoring is available |

The [monitor](../observatory/runtime.py) samples at boundaries and approximately every 200 ms. Brief peaks can fall between samples. Device totals can include unrelated applications. Repeat measurements with the same environment and report variability before choosing a configuration. Faster execution gives no evidence of better trading behavior.

## Estimate capacity

Use the measured ticks per second to estimate elapsed time. For disk space, combine the opening checkpoint, expected payload bytes per tick, mature checkpoint sizes and database overhead. Add room for journals, extra pauses, any debug gradients and exports. A short run can have a disproportionately large final checkpoint. Book depth, activity and historical queries may change later.

The [storage guard](storage.md#pauses-failures-and-capacity) applies across a data root. Check free space and planned checkpoint frequency before each manual session. Preserve exact software and environment information privately alongside the measurements. Exclude generated records, local paths and device details from public documentation.

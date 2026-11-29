# Detector optimization and validation

## Changes

- Replaced Python loops for the 256/64 and 512/128 RMS envelopes with NumPy window reductions. Window endpoints remain exclusive, matching the old `range`, and arithmetic retains the input dtype.
- Replaced per-sample audio deques with fixed-capacity float32 ring storage. Analysis and clip captures get independent chronological copies; clip capture copies only the requested tail.
- Extracted `process_audio_window(audio, current_time)` from the live loop. Live monitoring and Playground now share the promotions, 75% admission gate, deduplication, 500 ms cooldown, and detection-history updates.
- Each detector takes independent settings snapshots. Playground no longer changes live module settings. Runtime status reads the active detector's settings.
- Playground uses audio-end timestamps for decisions and baseline elapsed time, skips warmup before processing, and applies the live primary-hit requirement to fast-alert projections. Its reports can consequently differ from old reports.
- Short live windows can now become ready. A window shorter than one second used to wait forever for more samples than its buffer could hold. Longer windows retain the original startup behavior of beginning after one second of captured samples.

The live polling policy, thresholds, sensitivity rules, and repeated-buffer processing remain in place. Callback logging and UI delivery remain a separate future optimization.

## Regression checks

Run from the repository root:

```sh
.venv/bin/python -m unittest discover -s tests -v
```

The reference fixture in `tests/fixtures/detector_reference.json` was generated from commit `e19aee2`, before these optimizations. It covers 24 feature cases: 44.1/48 kHz, one/two-second windows, silence, seeded noise, tones, flutter, dropouts, and packet-loss-style gaps. Three synthetic timelines compare the complete original live loop against the optimized loop on identical capture/polling timestamps, including baseline learning, warmup, deduplication, accepted detections, episode resets, and queued alerts. Flags, reasons, counts and schedules must match; numeric comparisons permit only tiny roundoff differences.

Additional tests cover ring wraparound/ownership, selected-channel clip capture, short/long window startup, separate runtime settings, and Playground decision/alert parity. Tests use no audio devices or network connections.

Regenerate the reference deliberately only when changing intended behavior:

```sh
.venv/bin/python tests/test_detector_regression.py --generate-reference
```

## Local component measurements

Python 3.11 / NumPy 2.4.4. One-second, 44.1 kHz synthetic flutter, frozen baseline, default detection methods. Median of five batches of 150 calls after warmup:

| Operation | Original | Optimized |
| --- | ---: | ---: |
| `analyze_audio` | 4.27 ms | 1.04 ms |
| One-second audio snapshot | 0.637 ms | 0.003 ms |

The measured DSP call is approximately 4.1 times faster. These are isolated component measurements, not whole-application CPU or Windows/OBS measurements. A 35-second mono 44.1 kHz float32 clip ring contains about 5.9 MiB of sample storage; the old deque also stored an object for each sample.

## Limits

No real recordings or live input-device tests were used. Synthetic parity establishes preservation on the fixed windows and timestamps tested; it cannot prove all audio will produce identical outcomes. The live loop still sleeps and then computes, so faster processing can alter the exact windows reached under real thread scheduling. Playground shares the decision engine but its regularly spaced WAV windows do not emulate PortAudio capture batching, device latency, or the OS scheduler. Treat real-world latency and CPU measurements as follow-up checks during normal use.

Sensitivity tuning, new dropout rules, baseline adaptation changes, and ML remain dependent on representative recordings and are outside this change.

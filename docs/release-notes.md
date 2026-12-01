# Release Notes

## v1.0.0-rc.3 (draft)

### Highlights

- Playground is now a full simulation and diagnostics workflow with markers, baseline sidecars, live capture, and richer reports.
- Twitch command surface now includes production-friendly operations like `!choppy clip`, improved status output, and baseline rebuild flow.
- OBS automation and integration resilience were improved (multi-source refresh targets, better connection/watchdog behavior).
- Advanced tuning workflow is much faster with clipboard import/export and safer with smarter reset confirmation.

### Added

- `Playground` micro-dropouts (log only):
  - Brief, abrupt dropouts (40-600 ms that fall to near-silence and snap back) are found after each analysis and drawn as teal ticks across the middle of the timeline.
  - Reports include a `Micro-dropouts` summary line plus `micro_dropouts=` / `micro_dropout_points=` rows and how many user markers they line up with.
  - Saved in the marker sidecar under `detected_markers.dropout_ms`.
  - They never feed the detector, chat alerts, OBS refresh or restarts. Old samples alert exactly as before.
- Simpler Settings tab:
  - New `Alerts` section: a Low / Normal / High sensitivity level, a "Post to chat when" switch for each alert type (fast burst, standard, dropout burst, sustained dropouts), and the minimum time between chat alerts in minutes.
  - Presets only change how many hits it takes to post (`detections_for_alert`, `fast_alert_burst_detections`, `dropout_burst_min_count`). Low = 6 / 3 / 18, Normal = 4 / 2 / 15, High = 4 / 2 / 10. Hand edits on Advanced show as `Custom`.
  - Chat commands and permissions are folded away; auto-restart, logging, meter and clip-buffer options moved to Advanced.
- Advanced tab is hidden behind "Show advanced settings", grouped into sections (App and Logging, Alert Timing, Chat Delivery, Dropout Alerts, Baseline Learning, Detection Methods, Core Detector Thresholds, folded Experimental Detection Paths) with a filter box. Saving on either tab saves both.
- Dropout-rate chat alerts (live and Playground):
  - A chat alert fires when brief dropouts come in a burst: 15 or more within 20 s (about 45 per minute), the "helicopter" sound. Severity is moderate, or severe at twice the count.
  - A softer `[MINOR]` alert fires when dropouts stay at 45 or more within 3 minutes (about 15 per minute).
  - Scattered single dropouts stay logged only. The alert shares the normal alert cooldown and does not trigger OBS auto-refresh.
  - Thresholds are on the Advanced tab (`enable_dropout_rate_alerts`, `dropout_burst_window_seconds`, `dropout_burst_min_count`, `enable_dropout_sustained_alerts`, `dropout_sustained_window_seconds`, `dropout_sustained_min_count`).
  - Playground shows where it would fire as purple dots on the timeline; reports add a `dropout_rate_alert=` line.
  - Live, a dropout is counted about 2.5-3.5 s after it happens (the finder needs audio on both sides of it).
- WebSocket tab `Automation - Pause Detection`: list OBS scenes (comma-separated, any case) such as a BRB or offline scene. While OBS shows one, audio is not scored and no alerts are sent; detection resumes a moment after you switch away.
- `tools/replay_samples.py` replays every WAV in `../samples` (or `$CHOPPY_SAMPLES_DIR`) like the Playground and checks it against `tests/fixtures/sample_expectations.json`: clean files may not gain detections, glitchy files may not lose detections or their alert. `tests/test_sample_corpus.py` runs it when the samples are present and skips otherwise. Use `--update` to accept new results.
- Batch finalize lets you override auto-labeled expected outcomes (for example, to mark a tagged clip as a false positive).

### Fixed

- False alerts from looping BRB/offline-scene media ("Offline Alerts" samples):
  - A lone envelope dip shorter than 15 ms (`envelope_min_dip_ms`) is no longer an envelope break. A 7 ms splice blip in the loop scored 100%. Every real break in the samples has a dip of 31 ms or more.
  - The compact silence-gap promotion now needs a gap that is cut, not faded: the 10 ms beside it must be at least 18% of baseline (`silence_gap_min_edge_ratio`). Natural pauses and loop points fade out.
  - `modulation_burst_min_depth` and `modulation_mid_silence_min_depth` default to 0.90 (was 0.44). A voice reaction pulsing at ~21 Hz (depth 0.8) promoted to alerts; real glitch flutter in the samples measures 1.00. Saved settings still at 0.44 are moved to 0.90 once; other values are kept.
  - On the sample set this removes the detections on all 4 Offline Alerts clips, Sample 10 and Sample 3, and every glitchy sample keeps the same detections and alerts.
- Quiet game audio with a natural ~15-16 Hz pulse (Sample 9 Subnautica) no longer raises standard chat alerts: the mid-silence modulation promotion now ignores peaks below `modulation_mid_silence_min_freq_hz` (17 Hz, Advanced tab). Glitch flutter in the samples sits at 19-20 Hz on this path.
- The micro-dropout finder now needs the drop to start within 45 ms, so slow fade-outs such as game sound design are not counted.
- Micro-dropout times no longer drift by about 2 ms per second (5 ms frames are really 220 samples).
- Playground reports are saved in a `Reports` folder beside the analyzed WAV (falling back to the app settings folder). The packaged macOS app previously tried to write to `/Reports`, which failed.

- `Playground` marker workflow:
  - Add/remove choppy markers during preview.
  - Marker latency and marker match tolerance controls.
  - Marker sidecar load/save and marker-aware report analysis.
- `Playground` live capture workflow:
  - Record live WAV captures with paired baseline profile sidecar.
  - Optional immediate post-save analysis prompt.
- `!choppy clip` command:
  - Captures recent rolling audio into `Clips/`.
  - Saves clip metadata and baseline context for later review/training.
  - Clip buffer can be enabled/disabled in settings.
- Improved Twitch command responses:
  - `!choppy status` and `!choppy status full` now expose more runtime context.
  - Baseline rebuild command flow now reports clearer state transitions.
- OBS automation enhancements:
  - Multiple target sources can be stored and refreshed as a group.
  - Source list uses badge-style removable targets in UI.

### Changed

- Default detector tuning was updated to the latest tested profile (alert windowing, confidence gate, burst behavior, baseline lock policy, and corroboration guardrails).
- Baseline learning now uses clean-gated lock conditions and more explicit runtime reporting.
- Report generation was upgraded:
  - Timestamp-prefixed report filenames (history-friendly).
  - Paste-ready advanced settings block appended in report output.
  - Stronger human-readable summary section at top.
- `Playground` UI and controls were reorganized for faster iterative analysis:
  - Seekable preview timeline.
  - Streamlined single-row marker controls.
  - Better batch context summary text.
  - Optional full-tab scroll behavior to reduce nested scrolling friction.

### Fixed

- Fixed multiple runtime and UI issues discovered during long-session testing:
  - Advanced settings clipboard paste confirmation now reflects real changed-value count.
  - Advanced tab supports quick paste workflow for tuning iterations.
  - Reset defaults now confirms how many non-default settings will be reverted.
  - Improved resilience around stale callback/restart and device-change edge cases.
  - Fixed several Playground analysis/reporting edge-case crashes and state inconsistencies.
  - Addressed status badge/state sync issues observed with Twitch/OBS connectivity transitions.
  - Corrected packaging/runtime logging paths that could break background features in packaged builds.

### Refactor

- `app_gui.py` was split into smaller files so it is easier to maintain.
- Tab UI layout code now lives in `choppy_detector_gui/gui/tabs/*`.
- Runtime event handling now uses a router + presenter + pipeline flow.

### Known Limitations

- Detector behavior is still heuristic and environment-dependent; subtle/low-ambient glitch classes can require additional per-stream tuning.
- Windows UI responsiveness may vary during long/batch analysis on lower-throughput systems.
- macOS packaged `.app` builds are currently unsigned (no Apple Developer certificate).
- On some macOS versions, the packaged `.app` may still fail OBS WebSocket connections with `No route to host`, even when Local Network permission appears enabled.
- If that happens, use `run_gui.command` on macOS for now.

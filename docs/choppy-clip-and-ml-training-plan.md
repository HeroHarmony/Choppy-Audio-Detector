# Choppy Clip + ML Training Pipeline Plan

## Scope
Add a production-safe `!choppy clip` command to capture recent audio with metadata, then define a separate training workflow that uses those clips for human review and future ML.

## Goals
- Let trusted chat users capture evidence clips on demand.
- Preserve enough context (baseline + runtime knobs + requester/reviewer identity) for later analysis.
- Build a repeatable data pipeline for a separate ML-focused app/repo.

## Part A: `!choppy clip` in Main App

## User Experience
- Authorized user runs `!choppy clip` in Twitch chat.
- App saves last 30 seconds of monitored audio into `Clips/`.
- App saves sidecar metadata JSON next to the clip.
- App posts success/failure response to chat.
- Command is intentionally "somewhat spammable" but bounded by guardrails.

## Proposed Output Files
- WAV: `YYYYMMDD_HHMMSS_clip_<requester>.wav`
- Unified metadata: `YYYYMMDD_HHMMSS_clip_<requester>.meta.json`

## Metadata Schema (initial)
- `clip_version`
- `created_at_utc`
- `requester_twitch_name`
- `request_channel`
- `device_name`
- `sample_rate`
- `channels`
- `clip_seconds`
- `command_latency_ms` (time from command to persisted clip)
- `baseline_source`
- `settings_snapshot`:
  - alert config
  - thresholds
  - detection methods
- `runtime_snapshot`:
  - audio status badge state
  - stream restart/backoff state
  - websocket/obs/twitch status

## Technical Design
- Maintain an in-memory rolling PCM ring buffer for at least 35 seconds.
- Ring buffer continuously updated from the same callback feeding live detection.
- On command:
  - atomically snapshot last 30 seconds
  - enqueue background file write
  - include baseline and current settings snapshot in the same metadata JSON
- Keep command handling non-blocking for detection thread and GUI.

## Performance + Safety
- Expected overhead is low if implemented as a fixed-size ring buffer (no unbounded growth).
- Memory cost is predictable from sample rate, channel count, and clip seconds.
- Disk I/O happens only when command is used (not continuously).
- Add a user-facing master toggle in **General Settings**:
  - `Enable clip capture buffer` (default `Off`)
- If command is used while disabled, bot reply should say capture is switched off.

## Command Guardrails
- Whitelist-only command execution.
- Add configurable clip cooldown:
  - `clip_min_interval_seconds` (default 3-5s)
- Add configurable max concurrent writes:
  - `clip_max_pending_writes` (default 2-3)
- On guardrail rejection, send chat response explaining why.

## Chat Responses
- Success: include filename and duration.
- Failure: short reason (`capture_disabled`, `buffer_not_ready`, `cooldown_active`, `io_error`, `not_authorized`).

## Part B: Clip Review + Labeling Workflow

## Why
Current reports are great for tuning but weak as long-term labeled training data unless reviewer intent is captured.

## Review Flow
- Reviewer opens clip.
- Adds choppy markers.
- Saves review with reviewer identity and timestamp.
- Generates full analysis report with all detector methods included.

## Review Metadata Additions
- `reviews[]` array in unified metadata JSON:
  - `reviewer_name`
  - `reviewed_at_utc`
  - `marker_count`
  - `markers_ms`
  - `latency_compensation_ms`
  - optional `notes`
- Support multiple reviews per clip (personality/listener variance).

## Part C: Separate ML Training App (new repo)

## Repo Boundary
- Keep production detector repo focused on live reliability.
- Build a new repo for dataset curation/training experiments.
- Reuse report parsers + feature extractors as shared modules or copied utilities.

## Training App MVP
- Clip browser for `Clips/` folder.
- Preview/playback + seeking + marker editing.
- Side-by-side telemetry/report view.
- One-click dataset export for model training.

## Dataset Rows
- Window-level rows with:
  - file identifiers
  - marker overlap labels
  - detector features/outputs
  - baseline snapshots
  - reviewer identity metadata

## ML Strategy
- Start with tabular models (LogReg/GBDT/XGBoost/LightGBM).
- Compare to current rules as baseline.
- Optimize for:
  - low false positives on clean content
  - earlier useful alerts on real glitch content

## Phased Delivery
1. Implement `!choppy clip` with ring buffer and metadata sidecars.
2. Add clip cooldown/backpressure settings + UI exposure in Advanced.
3. Add marker review metadata persistence in current app.
4. Create new training-app repo and import sample clips/reviews.
5. Build exporter + first offline model benchmark.

## Open Questions
- Should requester identity be anonymized in exported datasets?
- Should clip storage have retention/auto-prune rules?
- Should clip command optionally include "reason tags" from chat command args?
- Do we allow manual clip capture from GUI with same metadata path?

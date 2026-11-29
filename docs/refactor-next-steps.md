# Refactor Next Steps

## Current State
- Tab UI builders are extracted into `choppy_detector_gui/gui/tabs/*`.
- Form/apply/dirty logic is extracted into controllers:
  - `settings_controller.py`
  - `responses_controller.py`
  - `advanced_controller.py`
  - `websocket_settings_controller.py`
- `app_gui.py` is now mostly orchestration glue, but still contains large runtime-event and UI-update flow.

## Next Steps (In Order)

1. Extract runtime event routing
- Create `choppy_detector_gui/runtime_event_router.py`.
- Move `handle_runtime_event` branching logic into router functions.
- Router should return structured UI actions (not touch Qt widgets directly).

2. Extract presenter layer
- Add presenters for status/event rendering concerns:
  - Twitch/OBS status label mapping
  - Console/event message display formatting
  - Monitoring status text updates
- Keep style/text decisions in presenters, not in `app_gui.py`.

3. Make `MainWindow` a composition root
- Keep `app_gui.py` focused on wiring:
  - receive runtime events
  - call router
  - apply actions via presenters
  - call services/controllers
- Minimize domain logic inside `MainWindow`.

4. Cleanup thin wrappers
- Decide and apply one policy consistently:
  - keep one-line wrappers for stable call sites/readability, or
  - remove wrappers and call module functions directly.
- Remove stale wrappers/imports after policy decision.

5. Tighten service boundaries
- Ensure services are cohesive and non-overlapping:
  - OBS connection flow
  - Twitch command lifecycle
  - Save/apply orchestration where needed
- Keep form state handling in controllers only.

6. Regression smoke pass
- Verify key flows end-to-end:
  - Twitch states (`Idle/Connecting/Connected/Disconnected`)
  - OBS connect/test/refresh/auto-refresh
  - Settings save/load and unsaved-change prompts
  - Chat command behavior and reconnect behavior
- Validate both launch paths on macOS:
  - `run_gui.command`
  - `/dist` app build

7. Documentation update
- Add a short “Refactor” summary to release notes after each major slice.
- Keep contributor-facing structure notes current.

## Optional Follow-up
- Add focused unit tests for router and controller functions that do not require full Qt window startup.

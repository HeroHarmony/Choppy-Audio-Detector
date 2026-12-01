"""Replay the real sample recordings through the live detector and check them.

The recordings live outside the repo (default: ../samples next to this
checkout, or $CHOPPY_SAMPLES_DIR). Each WAV is replayed with the app's default
settings, exactly like the Playground tab, and the number of counted
detections (>= 75%, deduplicated) is compared with
tests/fixtures/sample_expectations.json:

* clean files must not gain detections, and
* glitchy files must not lose detections or their alert.

Labels come from the file name: "[no glitch]" / "[no alert control]", or any
file under an "Offline Alerts" folder, is clean; "[...glitchy]" / "[viewer
choppy]" is glitchy; anything else is reported but not checked.

    python tools/replay_samples.py            # check against expectations
    python tools/replay_samples.py --update   # accept current results
"""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from choppy_detector_gui.playground_analysis import (  # noqa: E402
    _simulate_prod_alert_run,
    analyze_wav_file,
    load_baseline_sidecar,
    load_wav_file,
)
from choppy_detector_gui.settings import AppSettings  # noqa: E402

EXPECTATIONS_PATH = ROOT / "tests" / "fixtures" / "sample_expectations.json"
CLEAN_DIR_NAMES = ("offline alerts",)


def default_samples_dir() -> Path:
    return Path(os.environ.get("CHOPPY_SAMPLES_DIR") or ROOT.parent / "samples")


def label_for(path: Path) -> str:
    name = path.name.lower()
    if any(part.lower() in CLEAN_DIR_NAMES for part in path.parent.parts):
        return "clean"
    if "[no glitch]" in name or "[no alert control]" in name:
        return "clean"
    if "glitchy]" in name or "[viewer choppy]" in name:
        return "glitchy"
    return "unlabeled"


def baseline_for(path: Path) -> dict | None:
    """Baseline sidecar, or the baseline saved in an alert clip's .meta.json."""
    sidecar = load_baseline_sidecar(path)
    if sidecar:
        return sidecar
    match = re.match(r"(\d{8}_\d{6})_", path.name)
    if match:
        for meta_path in sorted(path.parent.glob(f"{match.group(1)}_*.meta.json")):
            try:
                baseline = json.loads(meta_path.read_text(encoding="utf-8")).get("baseline") or {}
                rms = float(baseline.get("rms") or 0.0)
            except (OSError, ValueError, TypeError, AttributeError):
                continue
            if rms > 0:
                return {"baseline": {"rms": rms, "established": 1}}
    return None


def replay(path: Path, settings: AppSettings) -> dict:
    alert = settings.advanced_alert_config
    loaded = load_wav_file(str(path))
    with redirect_stdout(io.StringIO()):
        result = analyze_wav_file(
            loaded, settings, channel_index=0,
            window_ms=int(alert.get("production_window_ms", 1000)),
            step_ms=int(alert.get("production_step_ms", 50)),
            warmup_ms=0, baseline_profile=baseline_for(path),
        )
    simulation, counted, _ = _simulate_prod_alert_run(result, settings)
    return {
        "counted": len(counted),
        "alert": simulation.mode,
        "detections": [
            f"{row.end_ms / 1000:.2f}s {row.confidence_pct:.0f}% {row.methods}" for row in counted
        ],
    }


def sample_files(samples_dir: Path) -> list[Path]:
    return sorted(path for path in samples_dir.rglob("*.wav") if not path.name.startswith("."))


def key_for(path: Path, samples_dir: Path) -> str:
    return path.relative_to(samples_dir).as_posix()


def check(key: str, label: str, actual: dict, expected: dict | None) -> str | None:
    if expected is None:
        return None
    if label == "clean" and actual["counted"] > expected["counted"]:
        return f"clean file gained detections ({expected['counted']} -> {actual['counted']})"
    if label == "glitchy":
        if actual["counted"] < expected["counted"]:
            return f"glitchy file lost detections ({expected['counted']} -> {actual['counted']})"
        if expected["alert"] != "none" and actual["alert"] == "none":
            return f"glitchy file no longer alerts (was {expected['alert']})"
    return None


def run(samples_dir: Path, *, update: bool = False, verbose: bool = False) -> int:
    if not samples_dir.is_dir():
        print(f"Samples folder not found: {samples_dir}")
        return 2
    settings = AppSettings(
        twitch_enabled=False, twitch_channel="replay", twitch_bot_username="replay",
        twitch_oauth_token="replay",
    ).normalize()
    expectations = {}
    if EXPECTATIONS_PATH.exists():
        expectations = json.loads(EXPECTATIONS_PATH.read_text(encoding="utf-8"))
    results: dict[str, dict] = {}
    failures: list[str] = []
    for path in sample_files(samples_dir):
        key = key_for(path, samples_dir)
        label = label_for(path)
        actual = replay(path, settings)
        results[key] = {"label": label, "counted": actual["counted"], "alert": actual["alert"]}
        problem = check(key, label, actual, expectations.get(key))
        status = "FAIL" if problem else ("new " if key not in expectations else "ok  ")
        print(f"{status} {label:9s} {actual['alert']:8s} counted={actual['counted']:3d}  {key}")
        if problem:
            print(f"     -> {problem}")
            failures.append(f"{key}: {problem}")
        if verbose or problem:
            for line in actual["detections"]:
                print(f"       {line}")
        if label == "clean" and actual["counted"] and not problem:
            print("     (known false detection; kept in expectations so it cannot get worse)")
    if update:
        merged = {**expectations, **results}
        EXPECTATIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        EXPECTATIONS_PATH.write_text(json.dumps(merged, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"Wrote {EXPECTATIONS_PATH}")
        return 0
    print(f"\n{len(results)} files, {len(failures)} regressions")
    return 1 if failures else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("samples_dir", nargs="?", type=Path, default=default_samples_dir())
    parser.add_argument("--update", action="store_true", help="write current results as the new expectations")
    parser.add_argument("-v", "--verbose", action="store_true", help="list every counted detection")
    args = parser.parse_args()
    return run(args.samples_dir, update=args.update, verbose=args.verbose)


if __name__ == "__main__":
    sys.exit(main())

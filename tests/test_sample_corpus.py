"""Replay the real sample recordings, when they are present on this machine.

The WAVs live outside the repo (../samples or $CHOPPY_SAMPLES_DIR), so this
test skips on machines without them. See tools/replay_samples.py.
"""

from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import replay_samples  # noqa: E402


@unittest.skipUnless(replay_samples.default_samples_dir().is_dir(), "sample recordings not available")
class SampleCorpusTests(unittest.TestCase):
    def test_no_regressions_against_expectations(self):
        output = io.StringIO()
        with redirect_stdout(output):
            code = replay_samples.run(replay_samples.default_samples_dir())
        self.assertEqual(code, 0, output.getvalue())


if __name__ == "__main__":
    unittest.main()

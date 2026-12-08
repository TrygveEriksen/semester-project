#!/usr/bin/env python3
"""Score NuRec (or other) val renders with run_eval.py's GT, masks and metrics.

Defers to ``instant_nurec.evaluate.score_renders.main``; see docs/evaluation.md.
"""

from __future__ import annotations

import sys

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))


from instant_nurec.evaluate.score_renders import main  # noqa: E402  (after the sys.path bootstrap)


if __name__ == "__main__":
    sys.exit(main())

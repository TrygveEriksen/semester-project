#!/usr/bin/env python3
"""Score Instant NuRec on held-out frames with the paper's metrics.

Invocation::

    python run_eval.py --ncore-path <sequence.json|list.lst> --output-dir <dir> \
        [--model pa-front] [--protocol chunk|storm] [--keep-movable]

Requires ``uv sync --extra render``. See docs/evaluation.md.

Defers to ``instant_nurec.evaluate.cli.main``.
"""

from __future__ import annotations

import sys

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))


from instant_nurec.evaluate.cli import main  # noqa: E402  (after the sys.path bootstrap)


if __name__ == "__main__":
    sys.exit(main())

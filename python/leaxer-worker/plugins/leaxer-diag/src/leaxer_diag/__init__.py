"""Diagnostic nodes for the worker runtime.

`LEAXER_DIAG_IMPORT_DELAY_S=<seconds>` makes importing this plugin sleep silently first, the way a first
import under an antivirus scan or on a cold disk does, so the host's start-up progress can be exercised."""

import os as _os
import time as _time


def _import_delay() -> float:
    try:
        return max(0.0, min(float(_os.environ.get("LEAXER_DIAG_IMPORT_DELAY_S", "0")), 600.0))
    except ValueError:
        return 0.0


_time.sleep(_import_delay())

from __future__ import annotations

import json
from collections.abc import Iterable

TIMEOUT_RETURN_CODE = 124
OOM_LIKE_RETURN_CODE = 137
MUX_RUN_FAILURE_MARKER = "[mux-run] ERROR: mux agent session failed"
RUNNER_EXIT_CONFIRMED_SUFFIX = " [mux-run exit confirmed]"


def mux_run_failure_marker(return_code: int) -> str:
    return f"{MUX_RUN_FAILURE_MARKER} (exit {return_code})"


def has_runner_exit_status(lines: Iterable[str], return_code: int) -> bool:
    for line in lines:
        if not line.startswith('{"type":"mux-run-status",'):
            continue
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue  # A killed process can leave a truncated final record.
        if isinstance(event, dict) and (
            event.get("type") == "mux-run-status"
            and event.get("finalized") is True
            and event.get("exit_code") == return_code
        ):
            return True
    return False

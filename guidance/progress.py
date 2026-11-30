"""Check-state transitions, the progress indicator, and the export gate (FR-27 to FR-29).

States live only in the browser session (NFR-10); nothing here touches disk.
"""

from __future__ import annotations

from dataclasses import replace

from audit.types import CheckState


def get_state(states: dict[str, CheckState], check_id: str) -> CheckState:
    """The state for a check, or a fresh 'unseen' state."""
    return states.get(check_id, CheckState(check_id))


def update_state(states: dict[str, CheckState], check_id: str, passed: bool,
                 misconception: str | None = None) -> dict[str, CheckState]:
    """Record one answer and return a new states dict.

    A passed check stays passed. A wrong answer marks it failed and remembers any
    misconception shown, so the user can retry.
    """
    current = get_state(states, check_id)
    shown = list(current.misconceptions_shown)
    if misconception and misconception not in shown:
        shown.append(misconception)
    status = "passed" if passed or current.status == "passed" else "failed"
    new = replace(current, status=status, attempts=current.attempts + 1, misconceptions_shown=shown)
    return {**states, check_id: new}


def skip(states: dict[str, CheckState], check_ids: list[str]) -> dict[str, CheckState]:
    """Mark unanswered checks as skipped (expert mode, FR-29). Passed checks stay passed."""
    out = dict(states)
    for cid in check_ids:
        current = get_state(out, cid)
        if current.status != "passed":
            out[cid] = replace(current, status="skipped")
    return out


def progress(states: dict[str, CheckState], check_ids: list[str]) -> dict[str, int]:
    """Counts per status for the given checks, for the progress indicator (FR-27)."""
    counts = {"passed": 0, "failed": 0, "skipped": 0, "unseen": 0}
    for cid in check_ids:
        counts[get_state(states, cid).status] += 1
    counts["total"] = len(check_ids)
    return counts


def export_allowed(states: dict[str, CheckState], report_metrics: list[str]) -> bool:
    """FR-28: export is allowed once every check guarding the report is passed or skipped.

    `report_metrics` lists the ids of the checks that guard the metrics in the report.
    Skipped checks (expert mode) count, and the report records that they were skipped.
    An override is handled by the caller and also recorded in the report.
    """
    return all(get_state(states, cid).status in ("passed", "skipped") for cid in report_metrics)

from __future__ import annotations

from dataclasses import replace

from audit.types import CheckState


def get_state(states: dict[str, CheckState], check_id: str) -> CheckState:
    return states.get(check_id, CheckState(check_id))


def update_state(states: dict[str, CheckState], check_id: str, passed: bool,
                 misconception: str | None = None) -> dict[str, CheckState]:
    current = get_state(states, check_id)
    shown = list(current.misconceptions_shown)
    if misconception and misconception not in shown:
        shown.append(misconception)
    status = "passed" if passed or current.status == "passed" else "failed"
    new = replace(current, status=status, attempts=current.attempts + 1, misconceptions_shown=shown)
    return {**states, check_id: new}


def skip(states: dict[str, CheckState], check_ids: list[str]) -> dict[str, CheckState]:
    out = dict(states)
    for cid in check_ids:
        current = get_state(out, cid)
        if current.status != "passed":
            out[cid] = replace(current, status="skipped")
    return out


def progress(states: dict[str, CheckState], check_ids: list[str]) -> dict[str, int]:
    counts = {"passed": 0, "failed": 0, "skipped": 0, "unseen": 0}
    for cid in check_ids:
        counts[get_state(states, cid).status] += 1
    counts["total"] = len(check_ids)
    return counts


def export_allowed(states: dict[str, CheckState], report_metrics: list[str]) -> bool:
    return all(get_state(states, cid).status in ("passed", "skipped") for cid in report_metrics)

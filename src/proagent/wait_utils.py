"""Wait-timer helpers (no heavy game imports)."""

from __future__ import annotations


def parse_wait_duration(action_string: str) -> int:
    """Parse wait / wait(N) into a positive integer timestep count."""
    s = (action_string or "").strip().lower()
    if s == "wait":
        return 1
    s = (
        s.replace("wait", "")
        .replace("(", "")
        .replace(")", "")
        .replace('"', "")
        .replace(".", "")
        .strip()
    )
    if s.isdigit():
        return max(1, int(s))
    return 1


def sync_wait_timer(agent, ml_action: str) -> None:
    """Set agent.time_to_wait when current MLA is a wait action."""
    if not ml_action or "wait" not in str(ml_action).lower():
        return
    n = parse_wait_duration(ml_action)
    layout = getattr(agent, "layout", "") or ""
    if layout == "forced_coordination":
        agent.time_to_wait = max(1, n)
    else:
        agent.time_to_wait = max(1, n)

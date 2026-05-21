"""Canonical medium-level actions for Overcooked ProAgent."""

from __future__ import annotations

import re
from enum import Enum
from typing import Optional


class MLAction(str, Enum):
    PICKUP_ONION = "pickup_onion"
    PUT_ONION_IN_POT = "put_onion_in_pot"
    PICKUP_DISH = "pickup_dish"
    FILL_SOUP = "fill_soup"
    DELIVER_SOUP = "deliver_soup"
    PLACE_OBJ_ON_COUNTER = "place_obj_on_counter"
    WAIT = "wait"
    UNKNOWN = "unknown"


_ALIASES = {
    "pickup_onion": MLAction.PICKUP_ONION,
    "pick_up_onion": MLAction.PICKUP_ONION,
    "get_onion": MLAction.PICKUP_ONION,
    "pickup(onion)": MLAction.PICKUP_ONION,
    "put_onion_in_pot": MLAction.PUT_ONION_IN_POT,
    "place_onion_in_pot": MLAction.PUT_ONION_IN_POT,
    "drop_onion_in_pot": MLAction.PUT_ONION_IN_POT,
    "put_onion_in_pot()": MLAction.PUT_ONION_IN_POT,
    "pickup_dish": MLAction.PICKUP_DISH,
    "pick_up_dish": MLAction.PICKUP_DISH,
    "get_dish": MLAction.PICKUP_DISH,
    "pickup(dish)": MLAction.PICKUP_DISH,
    "fill_soup": MLAction.FILL_SOUP,
    "fill_dish_with_soup": MLAction.FILL_SOUP,
    "fill_dish": MLAction.FILL_SOUP,
    "pickup_soup": MLAction.FILL_SOUP,
    "fill_dish_with_soup()": MLAction.FILL_SOUP,
    "deliver_soup": MLAction.DELIVER_SOUP,
    "serve_soup": MLAction.DELIVER_SOUP,
    "deliver": MLAction.DELIVER_SOUP,
    "deliver_soup()": MLAction.DELIVER_SOUP,
    "place_obj_on_counter": MLAction.PLACE_OBJ_ON_COUNTER,
    "put_on_counter": MLAction.PLACE_OBJ_ON_COUNTER,
    "place_obj_on_counter()": MLAction.PLACE_OBJ_ON_COUNTER,
    "wait": MLAction.WAIT,
    "stay": MLAction.WAIT,
    "noop": MLAction.WAIT,
}


def canonicalize_ml_action(raw_action: Optional[str]) -> MLAction:
    """Map parser / GPT output to MLAction without loose substring matching."""
    if raw_action is None:
        return MLAction.UNKNOWN

    a = str(raw_action).strip().lower().replace("-", "_")
    if not a:
        return MLAction.UNKNOWN

    if a.startswith("wait"):
        return MLAction.WAIT

    if a in _ALIASES:
        return _ALIASES[a]

    # wait(3) style
    if re.match(r"wait\(\d+\)", a):
        return MLAction.WAIT

    # Exact token after stripping parens
    base = re.sub(r"[()]", "", a).strip()
    if base in _ALIASES:
        return _ALIASES[base]

    return MLAction.UNKNOWN


def ml_action_to_executor_string(action: MLAction, wait_steps: int = 1) -> str:
    """Convert enum to strings expected by motion planner / validate."""
    if action == MLAction.WAIT or action == MLAction.UNKNOWN:
        return f"wait({max(1, int(wait_steps))})"
    if action == MLAction.FILL_SOUP:
        return "fill_dish_with_soup"
    return action.value

"""Structured joint state from real Overcooked env state (not prompt text)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Tuple


@dataclass
class PotStatus:
    num_onions: int = 0
    is_cooking: bool = False
    is_ready: bool = False
    is_empty: bool = True
    is_full: bool = False


@dataclass
class PotSlotStatus:
    """One pot slot for multi-pot awareness (observation only, not strategy)."""

    index: int = 0
    num_onions: int = 0
    is_cooking: bool = False
    is_ready: bool = False
    is_empty: bool = True
    cook_steps_remaining: Optional[int] = None


@dataclass
class MultiPotStatus:
    """All pots in layout — used for soft warnings, not forced routing."""

    pots: Tuple["PotSlotStatus", ...] = ()
    num_pots: int = 0
    num_cooking: int = 0
    num_ready: int = 0
    num_empty: int = 0
    num_partial: int = 0


@dataclass
class JointState:
    self_idx: int
    partner_idx: int
    self_held: str
    partner_held: str
    self_pos: Optional[Tuple[int, int]]
    partner_pos: Optional[Tuple[int, int]]
    pot: PotStatus


def normalize_held_object(obj: Any) -> str:
    """none | onion | dish | soup | unknown"""
    if obj is None:
        return "none"

    name = None
    if hasattr(obj, "name"):
        name = obj.name
    elif hasattr(obj, "object_type"):
        name = obj.object_type
    elif hasattr(obj, "type"):
        name = obj.type
    else:
        name = str(obj)

    name = str(name).lower()
    if "soup" in name:
        return "soup"
    if "dish" in name:
        return "dish"
    if "onion" in name or "tomato" in name:
        return "onion"
    return "unknown"


def held_from_player(player: Any) -> str:
    if hasattr(player, "has_object") and callable(player.has_object):
        if not player.has_object():
            return "none"
        if hasattr(player, "get_object"):
            return normalize_held_object(player.get_object())
    held = getattr(player, "held_object", None)
    if held is None:
        return "none"
    return normalize_held_object(held)


def extract_player_pos(player: Any) -> Optional[Tuple[int, int]]:
    if hasattr(player, "position"):
        pos = player.position
        return tuple(pos) if pos is not None else None
    if hasattr(player, "pos"):
        pos = player.pos
        return tuple(pos) if pos is not None else None
    return None


def extract_pot_status(
    state: Any,
    mdp: Any = None,
    pot_states: Any = None,
) -> PotStatus:
    status = PotStatus()
    try:
        if pot_states is None and mdp is not None and hasattr(mdp, "get_pot_states"):
            pot_states = mdp.get_pot_states(state)
    except Exception:
        pot_states = None

    if not isinstance(pot_states, dict):
        return status

    def _ingredient_lists(key: str):
        out = []
        for ingredient in ("onion", "tomato"):
            sub = pot_states.get(ingredient)
            if isinstance(sub, dict):
                out.extend(sub.get(key) or [])
        return out

    # overcooked_ai 1.1.0: top-level ready / cooking / empty
    ready = list(pot_states.get("ready") or pot_states.get("ready_pots") or [])
    cooking = list(pot_states.get("cooking") or pot_states.get("cooking_pots") or [])
    partial = list(
        pot_states.get("partially_full")
        or pot_states.get("partial")
        or pot_states.get("partially_full_pots")
        or []
    )
    empty = list(pot_states.get("empty") or pot_states.get("empty_pots") or [])

    # overcooked_ai 0.0.1: nested under onion / tomato
    if not ready and not cooking:
        ready = _ingredient_lists("ready")
        cooking = _ingredient_lists("cooking")
    if not partial:
        partial = _ingredient_lists("partially_full")
        for ingredient in ("onion", "tomato"):
            sub = pot_states.get(ingredient)
            if isinstance(sub, dict):
                for k, v in sub.items():
                    if k.endswith("_items") and v:
                        partial = list(partial) + list(v)
    if mdp is not None and hasattr(mdp, "get_partially_full_pots"):
        try:
            partial = list(partial) + list(mdp.get_partially_full_pots(pot_states) or [])
        except Exception:
            pass

    if ready:
        return PotStatus(
            num_onions=3,
            is_ready=True,
            is_cooking=False,
            is_empty=False,
            is_full=True,
        )
    if cooking:
        return PotStatus(
            num_onions=3,
            is_ready=False,
            is_cooking=True,
            is_empty=False,
            is_full=True,
        )
    if partial:
        # Best-effort: one partial pot -> infer count from state objects when possible
        n = _infer_partial_onion_count(state, partial)
        return PotStatus(
            num_onions=max(1, min(2, n)),
            is_ready=False,
            is_cooking=False,
            is_empty=False,
            is_full=False,
        )
    if empty:
        return PotStatus(num_onions=0, is_empty=True)
    return status


def _cook_steps_remaining_at_pos(state: Any, pos: Any, mdp: Any = None) -> Optional[int]:
    """Steps until soup is ready (0 when ready). Matches full ProAgent kitchen_state."""
    try:
        if state is None or not hasattr(state, "get_object"):
            return None
        obj = state.get_object(pos)
    except Exception:
        return None
    if obj is None:
        return None
    name = getattr(obj, "name", None)
    if name != "soup":
        return None
    if hasattr(obj, "cook_time_remaining"):
        try:
            return max(0, int(obj.cook_time_remaining))
        except (TypeError, ValueError):
            return None
    st = getattr(obj, "state", None)
    if st is None or mdp is None or not hasattr(mdp, "soup_cooking_time"):
        return None
    try:
        elapsed = int(st[2])
        total = int(mdp.soup_cooking_time)
        return max(0, total - elapsed)
    except (TypeError, ValueError, IndexError):
        return None


def _infer_partial_onion_count(state: Any, partial_positions: Any) -> int:
    """Try to count onions in a partially full pot from soup state."""
    try:
        objects = getattr(state, "objects", None) or {}
        best = 1
        positions = partial_positions if isinstance(partial_positions, list) else [partial_positions]
        for pos in positions:
            obj = objects.get(pos)
            if obj is None:
                continue
            ingredients = getattr(obj, "ingredients", None)
            if ingredients is not None:
                best = max(best, len(list(ingredients)))
            elif hasattr(obj, "state"):
                st = str(getattr(obj, "state", "")).lower()
                if "2" in st:
                    best = max(best, 2)
        return best
    except Exception:
        return 1


def extract_multi_pot_status(
    state: Any,
    mdp: Any = None,
    pot_states: Any = None,
) -> MultiPotStatus:
    """Best-effort per-pot snapshot for soft warnings (no forced pot choice)."""
    try:
        if pot_states is None and mdp is not None and hasattr(mdp, "get_pot_states"):
            pot_states = mdp.get_pot_states(state)
    except Exception:
        pot_states = None

    if not isinstance(pot_states, dict):
        return MultiPotStatus()

    def _lists(key: str) -> List[Any]:
        out: List[Any] = []
        for ingredient in ("onion", "tomato"):
            sub = pot_states.get(ingredient)
            if isinstance(sub, dict):
                out.extend(sub.get(key) or [])
        top = pot_states.get(key) or pot_states.get(f"{key}_pots") or []
        out.extend(top if isinstance(top, list) else [])
        return out

    ready = set(_lists("ready"))
    cooking = set(_lists("cooking"))
    partial = set(_lists("partially_full"))
    empty = set(_lists("empty"))
    all_pos = ready | cooking | partial | empty
    if not all_pos and mdp is not None and hasattr(mdp, "get_pot_locations"):
        try:
            all_pos = set(mdp.get_pot_locations() or [])
        except Exception:
            all_pos = set()

    slots: List[PotSlotStatus] = []
    for i, pos in enumerate(sorted(all_pos, key=str)):
        if pos in ready:
            slots.append(
                PotSlotStatus(
                    index=i, num_onions=3, is_ready=True, is_empty=False
                )
            )
        elif pos in cooking:
            steps_left = _cook_steps_remaining_at_pos(state, pos, mdp)
            slots.append(
                PotSlotStatus(
                    index=i,
                    num_onions=3,
                    is_cooking=True,
                    is_empty=False,
                    cook_steps_remaining=steps_left,
                )
            )
        elif pos in partial:
            n = _infer_partial_onion_count(state, [pos])
            slots.append(
                PotSlotStatus(
                    index=i,
                    num_onions=max(1, min(2, n)),
                    is_empty=False,
                )
            )
        else:
            slots.append(PotSlotStatus(index=i, is_empty=True))

    return MultiPotStatus(
        pots=tuple(slots),
        num_pots=len(slots),
        num_cooking=sum(1 for p in slots if p.is_cooking),
        num_ready=sum(1 for p in slots if p.is_ready),
        num_empty=sum(1 for p in slots if p.is_empty),
        num_partial=sum(
            1
            for p in slots
            if not p.is_empty and not p.is_cooking and not p.is_ready
        ),
    )


def build_joint_state(
    state: Any,
    agent_idx: int,
    mdp: Any = None,
    pot_states: Any = None,
) -> JointState:
    players = state.players
    partner_idx = 1 - agent_idx
    self_player = players[agent_idx]
    partner_player = players[partner_idx]

    return JointState(
        self_idx=agent_idx,
        partner_idx=partner_idx,
        self_held=held_from_player(self_player),
        partner_held=held_from_player(partner_player),
        self_pos=extract_player_pos(self_player),
        partner_pos=extract_player_pos(partner_player),
        pot=extract_pot_status(state, mdp=mdp, pot_states=pot_states),
    )

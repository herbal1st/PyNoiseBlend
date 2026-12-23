"""Shared deck stepping, clamping, and scaling helpers for Modes 5-7."""

from typing import TYPE_CHECKING, Tuple, TypeVar
from studio.tuners import matrix_tuner

if TYPE_CHECKING:
    from studio.state import StudioState

T = TypeVar("T")

LIGHT_ORBIT_SCALES: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 4.0)
NOISE_SCALE_ZOOM_RATE: float = 0.75
BUDGET_SCRUB_RATE: float = 0.50
MOUSE_BUDGET_SENSITIVITY: float = 0.0015
_LIGHT_TIME_RATE: float = 0.25


def step_cycle(
    values: Tuple[T, ...],
    current: T,
    direction: int,
    fallback_index: int = 0,
) -> T:
    """Steps forward or backward through a tuple of discrete options."""
    cur_idx = values.index(current) if current in values else fallback_index
    next_idx = (cur_idx + direction) % len(values)
    return values[next_idx]


def step_orbit_scale(state: "StudioState", direction: int) -> None:
    """Cycles solar orbit speed multiplier or forces pause if static."""
    if state.light_day_cycle <= 0.0:
        state.light_orbit_scale = 0.0
        return
    state.light_orbit_scale = step_cycle(
        LIGHT_ORBIT_SCALES, state.light_orbit_scale, direction
    )


def scrub_clamped(
    current: float,
    delta_unit: float,
    rate: float,
    min_val: float,
    max_val: float,
) -> float:
    """Adjusts a continuous parameter by delta_unit*rate within bounds."""
    return max(min_val, min(max_val, current + (delta_unit * rate)))


def scrub_time_ratio(state: "StudioState", delta_unit: float) -> None:
    """Adjusts normalized time-of-day ratio and marks clock dirty."""
    state.light_time_ratio = (
        state.light_time_ratio + (delta_unit * _LIGHT_TIME_RATE)
    ) % 1.0
    state.light_time_dirty = True


def scrub_world_scale(state: "StudioState", factor: float) -> None:
    """Scales active Mode 5-7 world source proportionally around cam."""
    if state.light_world_source_index == 0:
        matrix_tuner.scale_world_layers(state, factor, single_layer=False)
    else:
        state.scale_light_preset(state.active_light_world_label, factor)
    state.mark_scrubbing()

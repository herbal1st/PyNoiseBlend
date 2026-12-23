"""Solar Control Deck row definitions and tuning logic for Mode 5."""

import math
from typing import TYPE_CHECKING, Tuple
from studio.tuners.deck_helpers import (
    BUDGET_SCRUB_RATE,
    MOUSE_BUDGET_SENSITIVITY,
    NOISE_SCALE_ZOOM_RATE,
    scrub_clamped,
    scrub_time_ratio,
    scrub_world_scale,
    step_cycle,
    step_orbit_scale,
)

if TYPE_CHECKING:
    from studio.state import StudioState

LIGHT_ROW_PRESET: int = 0
LIGHT_ROW_WORLD: int = 1
LIGHT_ROW_SCALE: int = 2
LIGHT_ROW_AZIMUTH: int = 3
LIGHT_ROW_ALTITUDE: int = 4
LIGHT_ROW_CONTRAST: int = 5
LIGHT_ROW_SHADOW: int = 6
LIGHT_ROW_HIGHLIGHT: int = 7
LIGHT_ROW_AMBIENT: int = 8
LIGHT_ROW_ORBIT_SPEED: int = 9
LIGHT_ROW_DAY_CYCLE: int = 10
LIGHT_ROW_TIME: int = 11
LIGHT_ROW_EXPOSURE: int = 12
LIGHT_ROW_LM_SUB: int = 13
LIGHT_ROW_BUDGET: int = 14
LIGHT_MATRIX_ROW_COUNT: int = 15

LIGHT_SUB_SAMPLE_FACTORS: Tuple[int, ...] = (1, 2, 4, 8, 16)

_LIGHT_AZIMUTH_RATE: float = 90.0
_LIGHT_ALTITUDE_RATE: float = 45.0
_LIGHT_CONTRAST_MIN: float = 10.0
_LIGHT_CONTRAST_MAX: float = 400.0
_LIGHT_CONTRAST_RATE: float = 120.0
_LIGHT_AMBIENT_RATE: float = 0.50
_LIGHT_EXPOSURE_MIN: float = 0.50
_LIGHT_EXPOSURE_MAX: float = 1.00
_LIGHT_EXPOSURE_RATE: float = 0.25
_LIGHT_DAY_CYCLE_MIN: float = 10.0
_LIGHT_DAY_CYCLE_MAX: float = 300.0
_LIGHT_DAY_CYCLE_STEP: float = 5.0
_LIGHT_INTENSITY_RATE: float = 120.0

_DISCRETE_ROWS: Tuple[int, ...] = (
    LIGHT_ROW_PRESET,
    LIGHT_ROW_WORLD,
    LIGHT_ROW_ORBIT_SPEED,
    LIGHT_ROW_DAY_CYCLE,
    LIGHT_ROW_LM_SUB,
)


def is_discrete_row(row_id: int) -> bool:
    """Checks if a Solar Control Deck row uses discrete steps."""
    return row_id in _DISCRETE_ROWS


def move_row(state: "StudioState", direction: int) -> None:
    """Moves Solar Control Deck row selection up or down."""
    state.selected_light_row = (
        state.selected_light_row + direction
    ) % LIGHT_MATRIX_ROW_COUNT


def handle_mouse_down(
    state: "StudioState",
    button: int,
    pos: Tuple[int, int],
    shift_held: bool,
) -> Tuple[bool, bool]:
    """Handles Solar Control Deck clicks. Returns (handled, start_drag)."""
    for row_id, rect in state.light_hitboxes.items():
        if not rect.collidepoint(pos):
            continue

        state.selected_light_row = row_id
        direction = -1 if (button == 3 or shift_held) else 1
        if is_discrete_row(row_id):
            step_param(state, direction)
            return True, False
        return True, True

    return False, False


def handle_right_drag(
    state: "StudioState",
    dx: int,
    factor: float,
) -> None:
    """Handles right-mouse horizontal drag for Mode 5."""
    row = state.selected_light_row
    if row == LIGHT_ROW_SCALE:
        scrub_world_scale(state, factor)
    elif row == LIGHT_ROW_BUDGET:
        step_val = float(dx) * MOUSE_BUDGET_SENSITIVITY
        state.set_crust_budget(state.crust_budget + step_val)
    elif not is_discrete_row(row):
        scrub_param(state, float(dx) * 0.006)


def handle_wheel(state: "StudioState", delta_y: int) -> None:
    """Handles mousewheel scrolling on the focused Mode 5 row."""
    row = state.selected_light_row
    direction = 1 if delta_y > 0 else -1
    if row == LIGHT_ROW_SCALE:
        scrub_world_scale(state, math.pow(1.08, float(delta_y)))
    elif row == LIGHT_ROW_BUDGET:
        state.set_crust_budget(state.crust_budget + (float(delta_y) * 0.02))
    elif is_discrete_row(row):
        step_param(state, direction)
    else:
        scrub_param(state, float(delta_y) * 0.05)


def handle_held_key(
    state: "StudioState",
    direction: int,
    dt: float,
) -> None:
    """Handles continuous Left/Right held keys for Mode 5."""
    row = state.selected_light_row
    if row == LIGHT_ROW_SCALE:
        step_scale = 1.0 + (NOISE_SCALE_ZOOM_RATE * dt)
        factor = step_scale if direction > 0 else (1.0 / step_scale)
        scrub_world_scale(state, factor)
    elif row == LIGHT_ROW_BUDGET:
        step_val = float(direction) * BUDGET_SCRUB_RATE * dt
        state.set_crust_budget(state.crust_budget + step_val)
    elif not is_discrete_row(row):
        scrub_param(state, float(direction) * dt)


def step_param(state: "StudioState", direction: int) -> None:
    """Steps discrete Solar Control Deck parameters by one increment."""
    row = state.selected_light_row
    if row == LIGHT_ROW_PRESET:
        state.cycle_lighting_profile(direction)
    elif row == LIGHT_ROW_WORLD:
        state.cycle_light_world_source(direction)
    elif row == LIGHT_ROW_ORBIT_SPEED:
        step_orbit_scale(state, direction)
    elif row == LIGHT_ROW_DAY_CYCLE:
        _step_day_cycle(state, direction)
    elif row == LIGHT_ROW_LM_SUB:
        state.light_sub_sample = step_cycle(
            LIGHT_SUB_SAMPLE_FACTORS, state.light_sub_sample, direction
        )


def scrub_param(state: "StudioState", delta_unit: float) -> None:
    """Adjusts continuous Solar Control Deck parameters smoothly."""
    row = state.selected_light_row
    if row == LIGHT_ROW_AZIMUTH:
        state.light_azimuth_deg = (
            state.light_azimuth_deg + (delta_unit * _LIGHT_AZIMUTH_RATE)
        ) % 360.0
    elif row == LIGHT_ROW_ALTITUDE:
        state.light_altitude_deg = scrub_clamped(
            state.light_altitude_deg,
            delta_unit,
            _LIGHT_ALTITUDE_RATE,
            0.0,
            90.0,
        )
    elif row == LIGHT_ROW_CONTRAST:
        state.light_contrast = scrub_clamped(
            state.light_contrast,
            delta_unit,
            _LIGHT_CONTRAST_RATE,
            _LIGHT_CONTRAST_MIN,
            _LIGHT_CONTRAST_MAX,
        )
    elif row == LIGHT_ROW_SHADOW:
        state.light_shadow_intensity = scrub_clamped(
            state.light_shadow_intensity,
            delta_unit,
            _LIGHT_INTENSITY_RATE,
            0.0,
            255.0,
        )
    elif row == LIGHT_ROW_HIGHLIGHT:
        state.light_highlight_intensity = scrub_clamped(
            state.light_highlight_intensity,
            delta_unit,
            _LIGHT_INTENSITY_RATE,
            0.0,
            255.0,
        )
    elif row == LIGHT_ROW_AMBIENT:
        state.light_ambient_ratio = scrub_clamped(
            state.light_ambient_ratio,
            delta_unit,
            _LIGHT_AMBIENT_RATE,
            0.0,
            1.0,
        )
    elif row == LIGHT_ROW_TIME:
        scrub_time_ratio(state, delta_unit)
    elif row == LIGHT_ROW_EXPOSURE:
        state.light_exposure = scrub_clamped(
            state.light_exposure,
            delta_unit,
            _LIGHT_EXPOSURE_RATE,
            _LIGHT_EXPOSURE_MIN,
            _LIGHT_EXPOSURE_MAX,
        )


def _step_day_cycle(state: "StudioState", direction: int) -> None:
    """Steps day cycle duration, jumping between static (0s) and min."""
    step = _LIGHT_DAY_CYCLE_STEP
    if direction > 0:
        if state.light_day_cycle <= 0.0:
            state.light_day_cycle = _LIGHT_DAY_CYCLE_MIN
        else:
            state.light_day_cycle = min(
                _LIGHT_DAY_CYCLE_MAX,
                state.light_day_cycle + step,
            )
        return

    if state.light_day_cycle <= _LIGHT_DAY_CYCLE_MIN:
        state.light_day_cycle = 0.0
        state.light_orbit_scale = 0.0
    else:
        state.light_day_cycle = max(
            _LIGHT_DAY_CYCLE_MIN,
            state.light_day_cycle - step,
        )

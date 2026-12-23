"""Ocean Control Deck row definitions and tuning logic for Mode 7."""

import math
from typing import TYPE_CHECKING, Tuple
from studio.tuners.deck_helpers import (
    NOISE_SCALE_ZOOM_RATE,
    scrub_clamped,
    scrub_time_ratio,
    scrub_world_scale,
    step_cycle,
    step_orbit_scale,
)
from world.ocean.ocean_profile import (
    OCEAN_CLOUD_SURF_MAX,
    OCEAN_CLOUD_SURF_MIN,
    OCEAN_FOAM_STR_MAX,
    OCEAN_FOAM_STR_MIN,
    OCEAN_FOAM_WIDTH_MAX,
    OCEAN_FOAM_WIDTH_MIN,
    OCEAN_SURF_FREQ_MAX,
    OCEAN_SURF_FREQ_MIN,
    OCEAN_SWASH_STR_MAX,
    OCEAN_SWASH_STR_MIN,
    OCEAN_SWASH_WIDTH_MAX,
    OCEAN_SWASH_WIDTH_MIN,
    OCEAN_WATER_LEVEL_MAX,
    OCEAN_WATER_LEVEL_MIN,
    OCEAN_WAVE_SPEED_MAX,
    OCEAN_WAVE_SPEED_MIN,
)

if TYPE_CHECKING:
    from studio.state import StudioState

OCEAN_ROW_PRESET: int = 0
OCEAN_ROW_WORLD: int = 1
OCEAN_ROW_SCALE: int = 2
OCEAN_ROW_CLOUDS: int = 3
OCEAN_ROW_WATER: int = 4
OCEAN_ROW_SEA_SHADE: int = 5
OCEAN_ROW_WATER_SUB: int = 6
OCEAN_ROW_WATER_LVL: int = 7
OCEAN_ROW_WAVE_SPD: int = 8
OCEAN_ROW_FOAM_STR: int = 9
OCEAN_ROW_FOAM_WDT: int = 10
OCEAN_ROW_SURF_FRQ: int = 11
OCEAN_ROW_SWASH_WDT: int = 12
OCEAN_ROW_SWASH_STR: int = 13
OCEAN_ROW_CLD_SURF: int = 14
OCEAN_ROW_ORBIT_SPD: int = 15
OCEAN_ROW_TIME: int = 16
OCEAN_MATRIX_ROW_COUNT: int = 17

OCEAN_WATER_SUB_SAMPLE_FACTORS: Tuple[int, ...] = (1, 2, 4, 8)

_OCEAN_WATER_LEVEL_RATE: float = 0.30
_OCEAN_WAVE_SPEED_RATE: float = 2.0
_OCEAN_FOAM_STR_RATE: float = 0.50
_OCEAN_FOAM_WIDTH_RATE: float = 0.030
_OCEAN_SURF_FREQ_RATE: float = 80.0
_OCEAN_SWASH_WIDTH_RATE: float = 0.35
_OCEAN_SWASH_STR_RATE: float = 0.50
_OCEAN_CLOUD_SURF_RATE: float = 0.50

_DISCRETE_ROWS: Tuple[int, ...] = (
    OCEAN_ROW_PRESET,
    OCEAN_ROW_WORLD,
    OCEAN_ROW_CLOUDS,
    OCEAN_ROW_WATER,
    OCEAN_ROW_SEA_SHADE,
    OCEAN_ROW_WATER_SUB,
    OCEAN_ROW_ORBIT_SPD,
)


def is_discrete_row(row_id: int) -> bool:
    """Checks if an Ocean Control Deck row uses discrete steps."""
    return row_id in _DISCRETE_ROWS


def move_row(state: "StudioState", direction: int) -> None:
    """Moves Ocean Control Deck row selection up or down."""
    state.selected_ocean_row = (
        state.selected_ocean_row + direction
    ) % OCEAN_MATRIX_ROW_COUNT


def handle_mouse_down(
    state: "StudioState",
    button: int,
    pos: Tuple[int, int],
    shift_held: bool,
) -> Tuple[bool, bool]:
    """Handles Ocean Control Deck clicks. Returns (handled, drag)."""
    for row_id, rect in state.ocean_hitboxes.items():
        if not rect.collidepoint(pos):
            continue

        state.selected_ocean_row = row_id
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
    """Handles right-mouse horizontal drag for Mode 7."""
    row = state.selected_ocean_row
    if row == OCEAN_ROW_SCALE:
        scrub_world_scale(state, factor)
    elif not is_discrete_row(row):
        scrub_param(state, float(dx) * 0.006)


def handle_wheel(state: "StudioState", delta_y: int) -> None:
    """Handles mousewheel scrolling on the focused Mode 7 row."""
    row = state.selected_ocean_row
    direction = 1 if delta_y > 0 else -1
    if row == OCEAN_ROW_SCALE:
        scrub_world_scale(state, math.pow(1.08, float(delta_y)))
    elif is_discrete_row(row):
        step_param(state, direction)
    else:
        scrub_param(state, float(delta_y) * 0.05)


def handle_held_key(
    state: "StudioState",
    direction: int,
    dt: float,
) -> None:
    """Handles continuous Left/Right held keys for Mode 7."""
    row = state.selected_ocean_row
    if row == OCEAN_ROW_SCALE:
        step_scale = 1.0 + (NOISE_SCALE_ZOOM_RATE * dt)
        factor = step_scale if direction > 0 else (1.0 / step_scale)
        scrub_world_scale(state, factor)
    elif not is_discrete_row(row):
        scrub_param(state, float(direction) * dt)


def step_param(state: "StudioState", direction: int) -> None:
    """Steps discrete Ocean Control Deck parameters."""
    row = state.selected_ocean_row
    if row == OCEAN_ROW_PRESET:
        state.cycle_ocean_profile(direction)
    elif row == OCEAN_ROW_WORLD:
        state.cycle_light_world_source(direction)
    elif row == OCEAN_ROW_CLOUDS:
        state.ocean_clouds_preview = not state.ocean_clouds_preview
    elif row == OCEAN_ROW_WATER:
        state.ocean_water_enabled = not state.ocean_water_enabled
    elif row == OCEAN_ROW_SEA_SHADE:
        state.ocean_sea_shade = not state.ocean_sea_shade
    elif row == OCEAN_ROW_WATER_SUB:
        state.ocean_water_sub_sample = step_cycle(
            OCEAN_WATER_SUB_SAMPLE_FACTORS,
            state.ocean_water_sub_sample,
            direction,
        )
    elif row == OCEAN_ROW_ORBIT_SPD:
        step_orbit_scale(state, direction)


def scrub_param(state: "StudioState", delta_unit: float) -> None:
    """Adjusts continuous Ocean Control Deck parameters."""
    row = state.selected_ocean_row
    if row == OCEAN_ROW_WATER_LVL:
        state.ocean_water_level = scrub_clamped(
            state.ocean_water_level,
            delta_unit,
            _OCEAN_WATER_LEVEL_RATE,
            OCEAN_WATER_LEVEL_MIN,
            OCEAN_WATER_LEVEL_MAX,
        )
    elif row == OCEAN_ROW_WAVE_SPD:
        state.ocean_wave_speed = scrub_clamped(
            state.ocean_wave_speed,
            delta_unit,
            _OCEAN_WAVE_SPEED_RATE,
            OCEAN_WAVE_SPEED_MIN,
            OCEAN_WAVE_SPEED_MAX,
        )
    elif row == OCEAN_ROW_FOAM_STR:
        state.ocean_foam_strength = scrub_clamped(
            state.ocean_foam_strength,
            delta_unit,
            _OCEAN_FOAM_STR_RATE,
            OCEAN_FOAM_STR_MIN,
            OCEAN_FOAM_STR_MAX,
        )
    elif row == OCEAN_ROW_FOAM_WDT:
        state.ocean_foam_width = scrub_clamped(
            state.ocean_foam_width,
            delta_unit,
            _OCEAN_FOAM_WIDTH_RATE,
            OCEAN_FOAM_WIDTH_MIN,
            OCEAN_FOAM_WIDTH_MAX,
        )
    elif row == OCEAN_ROW_SURF_FRQ:
        state.ocean_surf_freq = scrub_clamped(
            state.ocean_surf_freq,
            delta_unit,
            _OCEAN_SURF_FREQ_RATE,
            OCEAN_SURF_FREQ_MIN,
            OCEAN_SURF_FREQ_MAX,
        )
    elif row == OCEAN_ROW_SWASH_WDT:
        state.ocean_swash_width = scrub_clamped(
            state.ocean_swash_width,
            delta_unit,
            _OCEAN_SWASH_WIDTH_RATE,
            OCEAN_SWASH_WIDTH_MIN,
            OCEAN_SWASH_WIDTH_MAX,
        )
    elif row == OCEAN_ROW_SWASH_STR:
        state.ocean_swash_strength = scrub_clamped(
            state.ocean_swash_strength,
            delta_unit,
            _OCEAN_SWASH_STR_RATE,
            OCEAN_SWASH_STR_MIN,
            OCEAN_SWASH_STR_MAX,
        )
    elif row == OCEAN_ROW_CLD_SURF:
        state.ocean_cloud_surf = scrub_clamped(
            state.ocean_cloud_surf,
            delta_unit,
            _OCEAN_CLOUD_SURF_RATE,
            OCEAN_CLOUD_SURF_MIN,
            OCEAN_CLOUD_SURF_MAX,
        )
    elif row == OCEAN_ROW_TIME:
        scrub_time_ratio(state, delta_unit)

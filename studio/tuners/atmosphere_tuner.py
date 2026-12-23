"""Atmosphere Control Deck row definitions and tuning logic for Mode 6."""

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
from world.atmosphere.atmosphere_profile import (
    ATMO_ALTITUDE_MAX,
    ATMO_ALTITUDE_MIN,
    ATMO_CLOUD_SCALE_MAX,
    ATMO_CLOUD_SCALE_MIN,
    ATMO_COVERAGE_MAX,
    ATMO_COVERAGE_MIN,
    ATMO_OPACITY_MAX,
    ATMO_OPACITY_MIN,
    ATMO_SELF_SHADE_MAX,
    ATMO_SELF_SHADE_MIN,
    ATMO_SHADOW_STR_MAX,
    ATMO_SHADOW_STR_MIN,
    ATMO_SHARPNESS_MAX,
    ATMO_SHARPNESS_MIN,
    ATMO_WEIGHT_MAX,
    ATMO_WEIGHT_MIN,
    ATMO_WIND_CHANGE_MAX,
    ATMO_WIND_CHANGE_MIN,
    ATMO_WIND_SPEED_MAX,
    ATMO_WIND_SPEED_MIN,
    ATMO_WIND_VEER_MAX,
    ATMO_WIND_VEER_MIN,
)

if TYPE_CHECKING:
    from studio.state import StudioState

ATMO_ROW_PRESET: int = 0
ATMO_ROW_WORLD: int = 1
ATMO_ROW_SCALE: int = 2
ATMO_ROW_SUB_SMP: int = 3
ATMO_ROW_CLOUDS: int = 4
ATMO_ROW_SHADOWS: int = 5
ATMO_ROW_CLOUD_SCL: int = 6
ATMO_ROW_OCTAVES: int = 7
ATMO_ROW_COVERAGE: int = 8
ATMO_ROW_SHARPNESS: int = 9
ATMO_ROW_OPACITY: int = 10
ATMO_ROW_SELF_SHADE: int = 11
ATMO_ROW_WIND_SPD: int = 12
ATMO_ROW_WIND_ANG: int = 13
ATMO_ROW_WIND_VEER: int = 14
ATMO_ROW_WIND_CHNG: int = 15
ATMO_ROW_ALTITUDE: int = 16
ATMO_ROW_SHD_STR: int = 17
ATMO_ROW_MOISTURE: int = 18
ATMO_ROW_UPLIFT: int = 19
ATMO_ROW_ORBIT_SPD: int = 20
ATMO_ROW_TIME: int = 21
ATMO_MATRIX_ROW_COUNT: int = 22

ATMO_SUB_SAMPLE_FACTORS: Tuple[int, ...] = (2, 4, 8)

_ATMO_CLOUD_SCALE_RATE: float = 220.0
_ATMO_COVERAGE_RATE: float = 0.40
_ATMO_SHARPNESS_RATE: float = 3.5
_ATMO_OPACITY_RATE: float = 0.40
_ATMO_SELF_SHADE_RATE: float = 0.50
_ATMO_WIND_SPEED_RATE: float = 80.0
_ATMO_WIND_ANGLE_RATE: float = 90.0
_ATMO_WIND_VEER_RATE: float = 45.0
_ATMO_WIND_CHANGE_RATE: float = 0.15
_ATMO_ALTITUDE_RATE: float = 120.0
_ATMO_SHADOW_STR_RATE: float = 0.50
_ATMO_WEIGHT_RATE: float = 0.40

_DISCRETE_ROWS: Tuple[int, ...] = (
    ATMO_ROW_PRESET,
    ATMO_ROW_WORLD,
    ATMO_ROW_SUB_SMP,
    ATMO_ROW_CLOUDS,
    ATMO_ROW_SHADOWS,
    ATMO_ROW_OCTAVES,
    ATMO_ROW_ORBIT_SPD,
)


def is_discrete_row(row_id: int) -> bool:
    """Checks if an Atmosphere Control Deck row uses discrete steps."""
    return row_id in _DISCRETE_ROWS


def move_row(state: "StudioState", direction: int) -> None:
    """Moves Atmosphere Control Deck row selection up or down."""
    state.selected_atmo_row = (
        state.selected_atmo_row + direction
    ) % ATMO_MATRIX_ROW_COUNT


def handle_mouse_down(
    state: "StudioState",
    button: int,
    pos: Tuple[int, int],
    shift_held: bool,
) -> Tuple[bool, bool]:
    """Handles Atmosphere Control Deck clicks. Returns (handled, drag)."""
    for row_id, rect in state.atmo_hitboxes.items():
        if not rect.collidepoint(pos):
            continue

        state.selected_atmo_row = row_id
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
    """Handles right-mouse horizontal drag for Mode 6."""
    row = state.selected_atmo_row
    if row == ATMO_ROW_SCALE:
        scrub_world_scale(state, factor)
    elif not is_discrete_row(row):
        scrub_param(state, float(dx) * 0.006)


def handle_wheel(state: "StudioState", delta_y: int) -> None:
    """Handles mousewheel scrolling on the focused Mode 6 row."""
    row = state.selected_atmo_row
    direction = 1 if delta_y > 0 else -1
    if row == ATMO_ROW_SCALE:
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
    """Handles continuous Left/Right held keys for Mode 6."""
    row = state.selected_atmo_row
    if row == ATMO_ROW_SCALE:
        step_scale = 1.0 + (NOISE_SCALE_ZOOM_RATE * dt)
        factor = step_scale if direction > 0 else (1.0 / step_scale)
        scrub_world_scale(state, factor)
    elif not is_discrete_row(row):
        scrub_param(state, float(direction) * dt)


def step_param(state: "StudioState", direction: int) -> None:
    """Steps discrete Atmosphere Control Deck parameters."""
    row = state.selected_atmo_row
    if row == ATMO_ROW_PRESET:
        state.cycle_atmosphere_profile(direction)
    elif row == ATMO_ROW_WORLD:
        state.cycle_light_world_source(direction)
    elif row == ATMO_ROW_SUB_SMP:
        state.atmo_sub_sample = step_cycle(
            ATMO_SUB_SAMPLE_FACTORS,
            state.atmo_sub_sample,
            direction,
            fallback_index=1,
        )
    elif row == ATMO_ROW_CLOUDS:
        state.atmo_clouds_enabled = not state.atmo_clouds_enabled
    elif row == ATMO_ROW_SHADOWS:
        state.atmo_shadows_enabled = not state.atmo_shadows_enabled
    elif row == ATMO_ROW_OCTAVES:
        state.atmo_cloud_octaves = max(
            1, min(3, state.atmo_cloud_octaves + direction)
        )
    elif row == ATMO_ROW_ORBIT_SPD:
        step_orbit_scale(state, direction)


def scrub_param(state: "StudioState", delta_unit: float) -> None:
    """Adjusts continuous Atmosphere Control Deck parameters."""
    row = state.selected_atmo_row
    if row == ATMO_ROW_CLOUD_SCL:
        state.atmo_cloud_scale = scrub_clamped(
            state.atmo_cloud_scale,
            delta_unit,
            _ATMO_CLOUD_SCALE_RATE,
            ATMO_CLOUD_SCALE_MIN,
            ATMO_CLOUD_SCALE_MAX,
        )
    elif row == ATMO_ROW_COVERAGE:
        state.atmo_coverage = scrub_clamped(
            state.atmo_coverage,
            delta_unit,
            _ATMO_COVERAGE_RATE,
            ATMO_COVERAGE_MIN,
            ATMO_COVERAGE_MAX,
        )
    elif row == ATMO_ROW_SHARPNESS:
        state.atmo_sharpness = scrub_clamped(
            state.atmo_sharpness,
            delta_unit,
            _ATMO_SHARPNESS_RATE,
            ATMO_SHARPNESS_MIN,
            ATMO_SHARPNESS_MAX,
        )
    elif row == ATMO_ROW_OPACITY:
        state.atmo_opacity = scrub_clamped(
            state.atmo_opacity,
            delta_unit,
            _ATMO_OPACITY_RATE,
            ATMO_OPACITY_MIN,
            ATMO_OPACITY_MAX,
        )
    elif row == ATMO_ROW_SELF_SHADE:
        state.atmo_self_shade = scrub_clamped(
            state.atmo_self_shade,
            delta_unit,
            _ATMO_SELF_SHADE_RATE,
            ATMO_SELF_SHADE_MIN,
            ATMO_SELF_SHADE_MAX,
        )
    elif row == ATMO_ROW_WIND_SPD:
        state.atmo_wind_speed = scrub_clamped(
            state.atmo_wind_speed,
            delta_unit,
            _ATMO_WIND_SPEED_RATE,
            ATMO_WIND_SPEED_MIN,
            ATMO_WIND_SPEED_MAX,
        )
    elif row == ATMO_ROW_WIND_ANG:
        state.atmo_wind_angle_deg = (
            state.atmo_wind_angle_deg + (delta_unit * _ATMO_WIND_ANGLE_RATE)
        ) % 360.0
    elif row == ATMO_ROW_WIND_VEER:
        state.atmo_wind_veer_rate = scrub_clamped(
            state.atmo_wind_veer_rate,
            delta_unit,
            _ATMO_WIND_VEER_RATE,
            ATMO_WIND_VEER_MIN,
            ATMO_WIND_VEER_MAX,
        )
    elif row == ATMO_ROW_WIND_CHNG:
        state.atmo_wind_change_rate = scrub_clamped(
            state.atmo_wind_change_rate,
            delta_unit,
            _ATMO_WIND_CHANGE_RATE,
            ATMO_WIND_CHANGE_MIN,
            ATMO_WIND_CHANGE_MAX,
        )
    elif row == ATMO_ROW_ALTITUDE:
        state.atmo_altitude = scrub_clamped(
            state.atmo_altitude,
            delta_unit,
            _ATMO_ALTITUDE_RATE,
            ATMO_ALTITUDE_MIN,
            ATMO_ALTITUDE_MAX,
        )
    elif row == ATMO_ROW_SHD_STR:
        state.atmo_shadow_strength = scrub_clamped(
            state.atmo_shadow_strength,
            delta_unit,
            _ATMO_SHADOW_STR_RATE,
            ATMO_SHADOW_STR_MIN,
            ATMO_SHADOW_STR_MAX,
        )
    elif row == ATMO_ROW_MOISTURE:
        state.atmo_moisture_weight = scrub_clamped(
            state.atmo_moisture_weight,
            delta_unit,
            _ATMO_WEIGHT_RATE,
            ATMO_WEIGHT_MIN,
            ATMO_WEIGHT_MAX,
        )
    elif row == ATMO_ROW_UPLIFT:
        state.atmo_uplift_weight = scrub_clamped(
            state.atmo_uplift_weight,
            delta_unit,
            _ATMO_WEIGHT_RATE,
            ATMO_WEIGHT_MIN,
            ATMO_WEIGHT_MAX,
        )
    elif row == ATMO_ROW_TIME:
        scrub_time_ratio(state, delta_unit)

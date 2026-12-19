"""Event processing and continuous input handling for the studio."""

import math
from typing import Tuple
import pygame
import config
from studio import matrix_tuner, wave_tuner
from studio.matrix_tuner import (
    ROW_BUDGET,
    ROW_SEED,
    ROW_WORLD_SEED,
    is_discrete_matrix_row,
)
from studio.renderers.renderer_atmosphere import (
    ATMO_MATRIX_ROW_COUNT,
    ATMO_ROW_ALTITUDE,
    ATMO_ROW_CLD_SURF,
    ATMO_ROW_CLOUDS,
    ATMO_ROW_CLOUD_SCL,
    ATMO_ROW_COVERAGE,
    ATMO_ROW_FOAM_STR,
    ATMO_ROW_FOAM_WDT,
    ATMO_ROW_MOISTURE,
    ATMO_ROW_OCTAVES,
    ATMO_ROW_OPACITY,
    ATMO_ROW_ORBIT_SPD,
    ATMO_ROW_PRESET,
    ATMO_ROW_SCALE,
    ATMO_ROW_SELF_SHADE,
    ATMO_ROW_SHADOWS,
    ATMO_ROW_SHARPNESS,
    ATMO_ROW_SHD_STR,
    ATMO_ROW_SUB_SMP,
    ATMO_ROW_SURF_FRQ,
    ATMO_ROW_SWASH_STR,
    ATMO_ROW_SWASH_WDT,
    ATMO_ROW_TIME,
    ATMO_ROW_UPLIFT,
    ATMO_ROW_WATER,
    ATMO_ROW_WATER_LVL,
    ATMO_ROW_WATER_SUB,
    ATMO_ROW_WAVE_SPD,
    ATMO_ROW_WIND_ANG,
    ATMO_ROW_WIND_SPD,
    ATMO_ROW_WORLD,
    ATMO_SUB_SAMPLE_FACTORS,
    ATMO_WATER_SUB_SAMPLE_FACTORS,
)
from studio.renderers.renderer_lighting import (
    LIGHT_MATRIX_ROW_COUNT,
    LIGHT_ORBIT_SCALES,
    LIGHT_ROW_ALTITUDE,
    LIGHT_ROW_AMBIENT,
    LIGHT_ROW_AZIMUTH,
    LIGHT_ROW_BUDGET,
    LIGHT_ROW_CONTRAST,
    LIGHT_ROW_DAY_CYCLE,
    LIGHT_ROW_EXPOSURE,
    LIGHT_ROW_HIGHLIGHT,
    LIGHT_ROW_LM_SUB,
    LIGHT_ROW_ORBIT_SPEED,
    LIGHT_ROW_PRESET,
    LIGHT_ROW_SCALE,
    LIGHT_ROW_SHADOW,
    LIGHT_ROW_TIME,
    LIGHT_ROW_WORLD,
    LIGHT_SUB_SAMPLE_FACTORS,
)
from studio.state import StudioState


class InputHandler:
    """Handles keyboard events, unified mouse drags, tuning, and panning."""

    def __init__(self) -> None:
        """Initializes active mouse drag button and cursor tracking."""
        self.active_mouse_button: int = 0
        self.drag_start: Tuple[int, int] = (0, 0)

    def handle_input(self, state: StudioState, dt: float) -> bool:
        """Processes discrete events and continuous held keys. False quits."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if state.is_editing_seed:
                if not self._handle_seed_text_event(state, event):
                    return False
                continue

            if event.type == pygame.KEYDOWN:
                if not self._handle_key_down(state, event):
                    return False
            elif (
                event.type == pygame.MOUSEBUTTONDOWN
                and event.button in (1, 3)
                and self.active_mouse_button == 0
            ):
                self._handle_mouse_down(state, event.button, event.pos)
            elif (
                event.type == pygame.MOUSEBUTTONUP
                and event.button == self.active_mouse_button
            ):
                self.active_mouse_button = 0
                keys = pygame.key.get_pressed()
                if not (keys[pygame.K_LEFT] or keys[pygame.K_RIGHT]):
                    state.settle_scrubbing()
            elif (
                event.type == pygame.MOUSEMOTION
                and self.active_mouse_button != 0
            ):
                self._handle_mouse_motion(state, event.pos, dt)
            elif event.type == pygame.MOUSEWHEEL and event.y != 0:
                self._handle_mouse_wheel(state, event.y)

        if not state.is_editing_seed:
            self._handle_held_keys(state, dt)

        return True

    def _handle_seed_text_event(
        self,
        state: StudioState,
        event: pygame.event.Event,
    ) -> bool:
        """Captures alphanumeric keyboard input while seed field is active."""
        if event.type != pygame.KEYDOWN:
            return True

        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            state.commit_seed_editing()
        elif event.key == pygame.K_ESCAPE:
            state.cancel_seed_editing()
        elif event.key == pygame.K_BACKSPACE:
            state.seed_input_buffer = state.seed_input_buffer[:-1]
        elif event.unicode.isdigit() and len(state.seed_input_buffer) < 10:
            state.seed_input_buffer += event.unicode

        return True

    def _handle_key_down(
        self,
        state: StudioState,
        event: pygame.event.Event,
    ) -> bool:
        """Routes discrete key press events."""
        if event.key == pygame.K_ESCAPE:
            return False

        mods = pygame.key.get_mods()
        shift_held = bool(mods & pygame.KMOD_SHIFT)
        mode_keys = (
            pygame.K_1,
            pygame.K_2,
            pygame.K_3,
            pygame.K_4,
            pygame.K_5,
            pygame.K_6,
        )

        if event.key in mode_keys:
            state.sync_to_mode(int(event.unicode))
            self._clamp_focus_for_active_mode(state)
        elif event.key == pygame.K_SPACE:
            state.step_tile_size(-1 if shift_held else 1)
        elif event.key == pygame.K_TAB:
            direction = -1 if shift_held else 1
            if state.active_mode in (1, 4):
                state.cycle_formula_1d(direction)
                self._clamp_focus_for_active_mode(state)
            elif state.active_mode == 2:
                state.cycle_formula_2d(direction)
                self._clamp_focus_for_active_mode(state)
            elif state.active_mode in (5, 6):
                state.cycle_light_world_source(direction)
        elif event.key == pygame.K_b:
            direction = -1 if shift_held else 1
            if state.active_mode == 3:
                state.cycle_noise_profile(direction)
            elif state.active_mode == 4:
                state.cycle_world_profile(direction)
            elif state.active_mode == 5:
                state.cycle_lighting_profile(direction)
            elif state.active_mode == 6:
                state.cycle_atmosphere_profile(direction)
        elif event.key == pygame.K_c:
            state.cycle_palette(-1 if shift_held else 1)
        elif event.key == pygame.K_i:
            state.toggle_inversion()
        elif event.key == pygame.K_p:
            if state.active_mode == 2:
                state.toggle_perspective()
        elif event.key == pygame.K_n:
            state.toggle_net_mode()
        elif event.key == pygame.K_r:
            self._reset_tuning(state, mods)
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if state.active_mode in (3, 4):
                is_seed = state.selected_matrix_row in (
                    ROW_SEED,
                    ROW_WORLD_SEED,
                )
                if is_seed:
                    state.start_seed_editing(
                        state.selected_matrix_row, state.selected_matrix_col
                    )
        elif event.key in (pygame.K_UP, pygame.K_DOWN):
            direction = -1 if event.key == pygame.K_UP else 1
            if state.active_mode == 6:
                state.selected_atmo_row = (
                    state.selected_atmo_row + direction
                ) % ATMO_MATRIX_ROW_COUNT
            elif state.active_mode == 5:
                state.selected_light_row = (
                    state.selected_light_row + direction
                ) % LIGHT_MATRIX_ROW_COUNT
            elif state.active_mode in (3, 4):
                if shift_held:
                    matrix_tuner.move_matrix_column(state, direction)
                else:
                    matrix_tuner.move_matrix_row(state, direction)
            elif state.active_mode == 2:
                if shift_held:
                    wave_tuner.cycle_layer_channel_focus(state, direction)
                else:
                    wave_tuner.move_channel_focus(state, direction)
            else:
                wave_tuner.move_channel_focus(state, direction)
        elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
            direction = 1 if event.key == pygame.K_RIGHT else -1
            if state.active_mode == 6:
                if self._is_discrete_atmo_row(state.selected_atmo_row):
                    self._step_atmo_param(state, direction)
            elif state.active_mode == 5:
                if self._is_discrete_light_row(state.selected_light_row):
                    self._step_light_param(state, direction)
            elif state.active_mode in (3, 4):
                if is_discrete_matrix_row(state.selected_matrix_row):
                    matrix_tuner.step_matrix_param(state, direction)

        return True

    def _handle_mouse_down(
        self,
        state: StudioState,
        button: int,
        pos: Tuple[int, int],
    ) -> None:
        """Selects clicked cell, toggles parameters, or engages drag."""
        shift_held = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)

        if state.active_mode == 6:
            handled, start_drag = self._handle_atmo_mouse_down(
                state, button, pos, shift_held
            )
            if handled:
                if start_drag:
                    self.active_mouse_button = button
                    self.drag_start = pos
                return

        if state.active_mode == 5:
            handled, start_drag = self._handle_light_mouse_down(
                state, button, pos, shift_held
            )
            if handled:
                if start_drag:
                    self.active_mouse_button = button
                    self.drag_start = pos
                return

        if state.active_mode in (3, 4):
            handled, start_drag = self._handle_matrix_mouse_down(
                state, button, pos, shift_held
            )
            if handled:
                if start_drag:
                    self.active_mouse_button = button
                    self.drag_start = pos
                return

        if state.active_mode == 1:
            panel_h = config.SCREEN_HEIGHT // 4
            panel_idx = min(3, max(0, pos[1] // panel_h))
            if panel_idx not in wave_tuner.get_valid_channels(state):
                return
            if state.selected_panel_index != panel_idx:
                state.selected_panel_index = panel_idx
                state.needs_rebuild_1d = True
            self.active_mouse_button = button
            self.drag_start = pos
            return

        if state.active_mode == 2:
            for channel_idx, rect in state.channel_hitboxes.items():
                if rect.collidepoint(pos):
                    state.selected_panel_index = channel_idx
                    state.needs_rebuild_2d = True
                    self.active_mouse_button = button
                    self.drag_start = pos
                    return

        self.active_mouse_button = button
        self.drag_start = pos

    def _handle_atmo_mouse_down(
        self,
        state: StudioState,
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
            if self._is_discrete_atmo_row(row_id):
                self._step_atmo_param(state, direction)
                return True, False
            return True, True

        return False, False

    def _handle_light_mouse_down(
        self,
        state: StudioState,
        button: int,
        pos: Tuple[int, int],
        shift_held: bool,
    ) -> Tuple[bool, bool]:
        """Handles Solar Control Deck clicks. Returns (handled, drag)."""
        for row_id, rect in state.light_hitboxes.items():
            if not rect.collidepoint(pos):
                continue

            state.selected_light_row = row_id
            direction = -1 if (button == 3 or shift_held) else 1
            if self._is_discrete_light_row(row_id):
                self._step_light_param(state, direction)
                return True, False
            return True, True

        return False, False

    def _handle_matrix_mouse_down(
        self,
        state: StudioState,
        button: int,
        pos: Tuple[int, int],
        shift_held: bool,
    ) -> Tuple[bool, bool]:
        """Handles matrix cell and tab clicks. Returns (handled, drag)."""
        for (row, col), rect in state.matrix_hitboxes.items():
            if not rect.collidepoint(pos):
                continue

            state.selected_matrix_row = row
            state.selected_matrix_col = col
            state.selected_panel_index = col
            direction = -1 if (button == 3 or shift_held) else 1

            if row in (ROW_SEED, ROW_WORLD_SEED):
                if button == 1 and not shift_held:
                    state.start_seed_editing(row, col)
                else:
                    matrix_tuner.step_matrix_param(state, direction)
                return True, False

            if is_discrete_matrix_row(row):
                matrix_tuner.step_matrix_param(state, direction)
                return True, False

            return True, True

        for col_idx, rect in state.channel_hitboxes.items():
            if rect.collidepoint(pos):
                state.selected_matrix_col = col_idx
                state.selected_panel_index = col_idx
                return True, False

        return False, False

    def _handle_mouse_motion(
        self,
        state: StudioState,
        pos: Tuple[int, int],
        dt: float,
    ) -> None:
        """Dispatches active left or right mouse drag deltas."""
        dx = pos[0] - self.drag_start[0]
        dy = pos[1] - self.drag_start[1]
        self.drag_start = pos
        if dx == 0 and dy == 0:
            return

        shift_held = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)

        if self.active_mouse_button == 1:
            self._handle_left_drag(state, dx, dy, shift_held)
        elif self.active_mouse_button == 3 and dx != 0:
            factor = math.exp(float(dx) * config.MOUSE_ZOOM_SENSITIVITY)
            if state.active_mode == 6:
                if state.selected_atmo_row == ATMO_ROW_SCALE:
                    self._scrub_light_scale(state, factor)
                elif not self._is_discrete_atmo_row(state.selected_atmo_row):
                    self._scrub_atmo_param(state, float(dx) * 0.006)
                return

            if state.active_mode == 5:
                if state.selected_light_row == LIGHT_ROW_SCALE:
                    self._scrub_light_scale(state, factor)
                elif state.selected_light_row == LIGHT_ROW_BUDGET:
                    step_val = float(dx) * config.MOUSE_BUDGET_SENSITIVITY
                    state.set_crust_budget(state.crust_budget + step_val)
                elif not self._is_discrete_light_row(state.selected_light_row):
                    self._scrub_light_param(state, float(dx) * 0.006)
                return

            if state.active_mode in (3, 4):
                if not is_discrete_matrix_row(state.selected_matrix_row):
                    if (
                        state.active_mode == 4
                        and state.selected_matrix_row == ROW_BUDGET
                    ):
                        step_val = float(dx) * config.MOUSE_BUDGET_SENSITIVITY
                        state.set_crust_budget(state.crust_budget + step_val)
                    else:
                        direction = 1 if dx > 0 else -1
                        matrix_tuner.step_matrix_param(
                            state,
                            direction,
                            factor=factor,
                            dt=dt,
                            single_layer=shift_held,
                        )
            elif state.active_mode in (1, 2) and state.selected_panel_index == 3:
                step_val = float(dx) * config.MOUSE_BUDGET_SENSITIVITY
                state.set_crust_budget(state.crust_budget + step_val)
            else:
                wave_tuner.scale_wave_cycles(
                    state, factor, single_layer=shift_held
                )
                state.mark_scrubbing()

    def _handle_mouse_wheel(
        self,
        state: StudioState,
        delta_y: int,
    ) -> None:
        """Scales focused parameter or layer on mousewheel scroll."""
        shift_held = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        direction = 1 if delta_y > 0 else -1

        if state.active_mode in (1, 2):
            if state.selected_panel_index == 3:
                step_val = float(delta_y) * 0.02
                state.set_crust_budget(state.crust_budget + step_val)
            else:
                factor = math.pow(1.08, float(delta_y))
                wave_tuner.scale_wave_cycles(
                    state, factor, single_layer=shift_held
                )
                state.mark_scrubbing()
            return

        if state.active_mode in (3, 4):
            row = state.selected_matrix_row
            if is_discrete_matrix_row(row):
                matrix_tuner.step_matrix_param(state, direction)
            elif state.active_mode == 4 and row == ROW_BUDGET:
                step_val = float(delta_y) * 0.02
                state.set_crust_budget(state.crust_budget + step_val)
            else:
                factor = math.pow(1.08, float(delta_y))
                matrix_tuner.step_matrix_param(
                    state,
                    direction,
                    factor=factor,
                    dt=0.04 * float(abs(delta_y)),
                    single_layer=shift_held,
                )
            return

        if state.active_mode == 5:
            row = state.selected_light_row
            discrete_light = (
                LIGHT_ROW_PRESET,
                LIGHT_ROW_WORLD,
                LIGHT_ROW_ORBIT_SPEED,
                LIGHT_ROW_DAY_CYCLE,
                LIGHT_ROW_LM_SUB,
            )
            if row == LIGHT_ROW_SCALE:
                factor = math.pow(1.08, float(delta_y))
                self._scrub_light_scale(state, factor)
            elif row == LIGHT_ROW_BUDGET:
                step_val = float(delta_y) * 0.02
                state.set_crust_budget(state.crust_budget + step_val)
            elif row in discrete_light:
                self._step_light_param(state, direction)
            else:
                self._scrub_light_param(state, float(delta_y) * 0.05)
            return

        if state.active_mode == 6:
            row = state.selected_atmo_row
            if row == ATMO_ROW_SCALE:
                factor = math.pow(1.08, float(delta_y))
                self._scrub_light_scale(state, factor)
            elif self._is_discrete_atmo_row(row):
                self._step_atmo_param(state, direction)
            else:
                self._scrub_atmo_param(state, float(delta_y) * 0.05)

    def _handle_left_drag(
        self,
        state: StudioState,
        dx: int,
        dy: int,
        shift_held: bool,
    ) -> None:
        """Moves all layers together, or only focused layer with SHIFT."""
        if state.active_mode in (1, 2):
            ndx = float(dx) / float(config.SCREEN_WIDTH)
            ndy = float(dy) / float(config.SCREEN_HEIGHT)
            single_layer = shift_held and state.selected_panel_index != 3
            wave_tuner.shift_wave_offsets(state, ndx, ndy, single_layer)
            state.mark_scrubbing()
            return

        if state.active_mode in (5, 6) or not shift_held:
            state.cam_x -= float(dx)
            state.cam_y -= float(dy)
            return

        if state.active_mode == 3:
            state.noise_offset_x += float(dx)
            state.noise_offset_y += float(dy)
        elif state.active_mode == 4:
            matrix_tuner.shift_world_offsets(state, float(dx), float(dy))

        state.mark_scrubbing()

    def _handle_held_keys(self, state: StudioState, dt: float) -> None:
        """Processes held keys for camera panning and continuous scaling."""
        keys = pygame.key.get_pressed()

        if state.active_mode in (3, 4, 5, 6):
            step = config.TEST_PAN_SPEED * dt
            if keys[pygame.K_w]:
                state.cam_y -= step
            if keys[pygame.K_s]:
                state.cam_y += step
            if keys[pygame.K_a]:
                state.cam_x -= step
            if keys[pygame.K_d]:
                state.cam_x += step

        move_left = keys[pygame.K_LEFT]
        move_right = keys[pygame.K_RIGHT]
        if move_left == move_right or dt <= 0.0:
            return

        direction = 1 if move_right else -1
        shift_held = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)

        if state.active_mode == 6:
            if state.selected_atmo_row == ATMO_ROW_SCALE:
                step_scale = 1.0 + (config.NOISE_SCALE_ZOOM_RATE * dt)
                factor = step_scale if move_right else (1.0 / step_scale)
                self._scrub_light_scale(state, factor)
            elif not self._is_discrete_atmo_row(state.selected_atmo_row):
                self._scrub_atmo_param(state, float(direction) * dt)
            return

        if state.active_mode == 5:
            if state.selected_light_row == LIGHT_ROW_SCALE:
                step_scale = 1.0 + (config.NOISE_SCALE_ZOOM_RATE * dt)
                factor = step_scale if move_right else (1.0 / step_scale)
                self._scrub_light_scale(state, factor)
            elif state.selected_light_row == LIGHT_ROW_BUDGET:
                step_val = float(direction) * config.BUDGET_SCRUB_RATE * dt
                state.set_crust_budget(state.crust_budget + step_val)
            elif not self._is_discrete_light_row(state.selected_light_row):
                self._scrub_light_param(state, float(direction) * dt)
            return

        if state.active_mode in (3, 4):
            if is_discrete_matrix_row(state.selected_matrix_row):
                return
            if (
                state.active_mode == 4
                and state.selected_matrix_row == ROW_BUDGET
            ):
                step_val = float(direction) * config.BUDGET_SCRUB_RATE * dt
                state.set_crust_budget(state.crust_budget + step_val)
                return

            step_scale = 1.0 + (config.NOISE_SCALE_ZOOM_RATE * dt)
            factor = step_scale if move_right else (1.0 / step_scale)
            matrix_tuner.step_matrix_param(
                state,
                direction,
                factor=factor,
                dt=dt,
                single_layer=shift_held,
            )
            return

        if state.active_mode in (1, 2) and state.selected_panel_index == 3:
            step_val = float(direction) * config.BUDGET_SCRUB_RATE * dt
            state.set_crust_budget(state.crust_budget + step_val)
            return

        step_scale = 1.0 + (config.CYCLE_ZOOM_RATE * dt)
        factor = step_scale if move_right else (1.0 / step_scale)
        wave_tuner.scale_wave_cycles(state, factor, single_layer=shift_held)
        state.mark_scrubbing()

    @staticmethod
    def _scrub_light_scale(state: StudioState, factor: float) -> None:
        """Scales active Mode 5/6 world source proportionally around cam."""
        if state.light_world_source_index == 0:
            matrix_tuner.scale_world_layers(
                state, factor, single_layer=False
            )
        else:
            state.scale_light_preset(
                state.active_light_world_label, factor
            )
        state.mark_scrubbing()

    @staticmethod
    def _is_discrete_atmo_row(row_id: int) -> bool:
        """Checks if an Atmosphere Control Deck row uses discrete steps."""
        return row_id in (
            ATMO_ROW_PRESET,
            ATMO_ROW_WORLD,
            ATMO_ROW_SUB_SMP,
            ATMO_ROW_CLOUDS,
            ATMO_ROW_SHADOWS,
            ATMO_ROW_OCTAVES,
            ATMO_ROW_WATER,
            ATMO_ROW_WATER_SUB,
            ATMO_ROW_ORBIT_SPD,
        )

    @staticmethod
    def _step_atmo_param(state: StudioState, direction: int) -> None:
        """Steps discrete Atmosphere Control Deck parameters."""
        row = state.selected_atmo_row
        if row == ATMO_ROW_PRESET:
            state.cycle_atmosphere_profile(direction)
        elif row == ATMO_ROW_WORLD:
            state.cycle_light_world_source(direction)
        elif row == ATMO_ROW_SUB_SMP:
            factors = ATMO_SUB_SAMPLE_FACTORS
            cur_idx = (
                factors.index(state.atmo_sub_sample)
                if state.atmo_sub_sample in factors
                else 1
            )
            next_idx = (cur_idx + direction) % len(factors)
            state.atmo_sub_sample = factors[next_idx]
        elif row == ATMO_ROW_CLOUDS:
            state.atmo_clouds_enabled = not state.atmo_clouds_enabled
        elif row == ATMO_ROW_SHADOWS:
            state.atmo_shadows_enabled = not state.atmo_shadows_enabled
        elif row == ATMO_ROW_OCTAVES:
            state.atmo_cloud_octaves = max(
                1, min(3, state.atmo_cloud_octaves + direction)
            )
        elif row == ATMO_ROW_WATER:
            state.atmo_water_enabled = not state.atmo_water_enabled
        elif row == ATMO_ROW_WATER_SUB:
            factors = ATMO_WATER_SUB_SAMPLE_FACTORS
            cur_idx = (
                factors.index(state.atmo_water_sub_sample)
                if state.atmo_water_sub_sample in factors
                else 0
            )
            next_idx = (cur_idx + direction) % len(factors)
            state.atmo_water_sub_sample = factors[next_idx]
        elif row == ATMO_ROW_ORBIT_SPD:
            if state.light_day_cycle <= 0.0:
                state.light_orbit_scale = 0.0
                return
            scales = LIGHT_ORBIT_SCALES
            cur_idx = (
                scales.index(state.light_orbit_scale)
                if state.light_orbit_scale in scales
                else 0
            )
            next_idx = (cur_idx + direction) % len(scales)
            state.light_orbit_scale = scales[next_idx]

    @staticmethod
    def _scrub_atmo_param(state: StudioState, delta_unit: float) -> None:
        """Adjusts continuous Atmosphere Control Deck parameters."""
        row = state.selected_atmo_row
        if row == ATMO_ROW_CLOUD_SCL:
            state.atmo_cloud_scale = max(
                config.ATMO_CLOUD_SCALE_MIN,
                min(
                    config.ATMO_CLOUD_SCALE_MAX,
                    state.atmo_cloud_scale
                    + (delta_unit * config.ATMO_CLOUD_SCALE_RATE),
                ),
            )
        elif row == ATMO_ROW_COVERAGE:
            state.atmo_coverage = max(
                config.ATMO_COVERAGE_MIN,
                min(
                    config.ATMO_COVERAGE_MAX,
                    state.atmo_coverage
                    + (delta_unit * config.ATMO_COVERAGE_RATE),
                ),
            )
        elif row == ATMO_ROW_SHARPNESS:
            state.atmo_sharpness = max(
                config.ATMO_SHARPNESS_MIN,
                min(
                    config.ATMO_SHARPNESS_MAX,
                    state.atmo_sharpness
                    + (delta_unit * config.ATMO_SHARPNESS_RATE),
                ),
            )
        elif row == ATMO_ROW_OPACITY:
            state.atmo_opacity = max(
                config.ATMO_OPACITY_MIN,
                min(
                    config.ATMO_OPACITY_MAX,
                    state.atmo_opacity
                    + (delta_unit * config.ATMO_OPACITY_RATE),
                ),
            )
        elif row == ATMO_ROW_SELF_SHADE:
            state.atmo_self_shade = max(
                config.ATMO_SELF_SHADE_MIN,
                min(
                    config.ATMO_SELF_SHADE_MAX,
                    state.atmo_self_shade
                    + (delta_unit * config.ATMO_SELF_SHADE_RATE),
                ),
            )
        elif row == ATMO_ROW_WIND_SPD:
            state.atmo_wind_speed = max(
                config.ATMO_WIND_SPEED_MIN,
                min(
                    config.ATMO_WIND_SPEED_MAX,
                    state.atmo_wind_speed
                    + (delta_unit * config.ATMO_WIND_SPEED_RATE),
                ),
            )
        elif row == ATMO_ROW_WIND_ANG:
            state.atmo_wind_angle_deg = (
                state.atmo_wind_angle_deg
                + (delta_unit * config.ATMO_WIND_ANGLE_RATE)
            ) % 360.0
        elif row == ATMO_ROW_ALTITUDE:
            state.atmo_altitude = max(
                config.ATMO_ALTITUDE_MIN,
                min(
                    config.ATMO_ALTITUDE_MAX,
                    state.atmo_altitude
                    + (delta_unit * config.ATMO_ALTITUDE_RATE),
                ),
            )
        elif row == ATMO_ROW_SHD_STR:
            state.atmo_shadow_strength = max(
                config.ATMO_SHADOW_STR_MIN,
                min(
                    config.ATMO_SHADOW_STR_MAX,
                    state.atmo_shadow_strength
                    + (delta_unit * config.ATMO_SHADOW_STR_RATE),
                ),
            )
        elif row == ATMO_ROW_MOISTURE:
            state.atmo_moisture_weight = max(
                config.ATMO_WEIGHT_MIN,
                min(
                    config.ATMO_WEIGHT_MAX,
                    state.atmo_moisture_weight
                    + (delta_unit * config.ATMO_WEIGHT_RATE),
                ),
            )
        elif row == ATMO_ROW_UPLIFT:
            state.atmo_uplift_weight = max(
                config.ATMO_WEIGHT_MIN,
                min(
                    config.ATMO_WEIGHT_MAX,
                    state.atmo_uplift_weight
                    + (delta_unit * config.ATMO_WEIGHT_RATE),
                ),
            )
        elif row == ATMO_ROW_WATER_LVL:
            state.atmo_water_level = max(
                config.ATMO_WATER_LEVEL_MIN,
                min(
                    config.ATMO_WATER_LEVEL_MAX,
                    state.atmo_water_level
                    + (delta_unit * config.ATMO_WATER_LEVEL_RATE),
                ),
            )
        elif row == ATMO_ROW_WAVE_SPD:
            state.atmo_wave_speed = max(
                config.ATMO_WAVE_SPEED_MIN,
                min(
                    config.ATMO_WAVE_SPEED_MAX,
                    state.atmo_wave_speed
                    + (delta_unit * config.ATMO_WAVE_SPEED_RATE),
                ),
            )
        elif row == ATMO_ROW_FOAM_STR:
            state.atmo_foam_strength = max(
                config.ATMO_FOAM_STR_MIN,
                min(
                    config.ATMO_FOAM_STR_MAX,
                    state.atmo_foam_strength
                    + (delta_unit * config.ATMO_FOAM_STR_RATE),
                ),
            )
        elif row == ATMO_ROW_FOAM_WDT:
            state.atmo_foam_width = max(
                config.ATMO_FOAM_WIDTH_MIN,
                min(
                    config.ATMO_FOAM_WIDTH_MAX,
                    state.atmo_foam_width
                    + (delta_unit * config.ATMO_FOAM_WIDTH_RATE),
                ),
            )
        elif row == ATMO_ROW_SURF_FRQ:
            state.atmo_surf_freq = max(
                config.ATMO_SURF_FREQ_MIN,
                min(
                    config.ATMO_SURF_FREQ_MAX,
                    state.atmo_surf_freq
                    + (delta_unit * config.ATMO_SURF_FREQ_RATE),
                ),
            )
        elif row == ATMO_ROW_SWASH_WDT:
            state.atmo_swash_width = max(
                config.ATMO_SWASH_WIDTH_MIN,
                min(
                    config.ATMO_SWASH_WIDTH_MAX,
                    state.atmo_swash_width
                    + (delta_unit * config.ATMO_SWASH_WIDTH_RATE),
                ),
            )
        elif row == ATMO_ROW_SWASH_STR:
            state.atmo_swash_strength = max(
                config.ATMO_SWASH_STR_MIN,
                min(
                    config.ATMO_SWASH_STR_MAX,
                    state.atmo_swash_strength
                    + (delta_unit * config.ATMO_SWASH_STR_RATE),
                ),
            )
        elif row == ATMO_ROW_CLD_SURF:
            state.atmo_cloud_surf = max(
                config.ATMO_CLOUD_SURF_MIN,
                min(
                    config.ATMO_CLOUD_SURF_MAX,
                    state.atmo_cloud_surf
                    + (delta_unit * config.ATMO_CLOUD_SURF_RATE),
                ),
            )
        elif row == ATMO_ROW_TIME:
            state.light_time_ratio = (
                state.light_time_ratio
                + (delta_unit * config.LIGHT_TIME_RATE)
            ) % 1.0
            state.light_time_dirty = True

    @staticmethod
    def _is_discrete_light_row(row_id: int) -> bool:
        """Checks if a Solar Control Deck row uses discrete steps."""
        return row_id in (
            LIGHT_ROW_PRESET,
            LIGHT_ROW_WORLD,
            LIGHT_ROW_ORBIT_SPEED,
            LIGHT_ROW_DAY_CYCLE,
            LIGHT_ROW_LM_SUB,
        )

    @staticmethod
    def _step_light_param(state: StudioState, direction: int) -> None:
        """Steps discrete Solar Control Deck parameters by one increment."""
        row = state.selected_light_row
        if row == LIGHT_ROW_PRESET:
            state.cycle_lighting_profile(direction)
        elif row == LIGHT_ROW_WORLD:
            state.cycle_light_world_source(direction)
        elif row == LIGHT_ROW_ORBIT_SPEED:
            if state.light_day_cycle <= 0.0:
                state.light_orbit_scale = 0.0
                return
            scales = LIGHT_ORBIT_SCALES
            cur_idx = (
                scales.index(state.light_orbit_scale)
                if state.light_orbit_scale in scales
                else 0
            )
            next_idx = (cur_idx + direction) % len(scales)
            state.light_orbit_scale = scales[next_idx]
        elif row == LIGHT_ROW_DAY_CYCLE:
            step = config.LIGHT_DAY_CYCLE_STEP
            if direction > 0:
                if state.light_day_cycle <= 0.0:
                    state.light_day_cycle = config.LIGHT_DAY_CYCLE_MIN
                else:
                    state.light_day_cycle = min(
                        config.LIGHT_DAY_CYCLE_MAX,
                        state.light_day_cycle + step,
                    )
            else:
                if state.light_day_cycle <= config.LIGHT_DAY_CYCLE_MIN:
                    state.light_day_cycle = 0.0
                    state.light_orbit_scale = 0.0
                else:
                    state.light_day_cycle = max(
                        config.LIGHT_DAY_CYCLE_MIN,
                        state.light_day_cycle - step,
                    )
        elif row == LIGHT_ROW_LM_SUB:
            factors = LIGHT_SUB_SAMPLE_FACTORS
            cur_idx = (
                factors.index(state.light_sub_sample)
                if state.light_sub_sample in factors
                else 0
            )
            next_idx = (cur_idx + direction) % len(factors)
            state.light_sub_sample = factors[next_idx]

    @staticmethod
    def _scrub_light_param(state: StudioState, delta_unit: float) -> None:
        """Adjusts continuous Solar Control Deck parameters smoothly."""
        row = state.selected_light_row
        if row == LIGHT_ROW_AZIMUTH:
            state.light_azimuth_deg = (
                state.light_azimuth_deg
                + (delta_unit * config.LIGHT_AZIMUTH_RATE)
            ) % 360.0
        elif row == LIGHT_ROW_ALTITUDE:
            state.light_altitude_deg = max(
                0.0,
                min(
                    90.0,
                    state.light_altitude_deg
                    + (delta_unit * config.LIGHT_ALTITUDE_RATE),
                ),
            )
        elif row == LIGHT_ROW_CONTRAST:
            state.light_contrast = max(
                config.LIGHT_CONTRAST_MIN,
                min(
                    config.LIGHT_CONTRAST_MAX,
                    state.light_contrast
                    + (delta_unit * config.LIGHT_CONTRAST_RATE),
                ),
            )
        elif row == LIGHT_ROW_SHADOW:
            state.light_shadow_intensity = max(
                0.0,
                min(
                    255.0,
                    state.light_shadow_intensity
                    + (delta_unit * config.LIGHT_INTENSITY_RATE),
                ),
            )
        elif row == LIGHT_ROW_HIGHLIGHT:
            state.light_highlight_intensity = max(
                0.0,
                min(
                    255.0,
                    state.light_highlight_intensity
                    + (delta_unit * config.LIGHT_INTENSITY_RATE),
                ),
            )
        elif row == LIGHT_ROW_AMBIENT:
            state.light_ambient_ratio = max(
                0.0,
                min(
                    1.0,
                    state.light_ambient_ratio
                    + (delta_unit * config.LIGHT_AMBIENT_RATE),
                ),
            )
        elif row == LIGHT_ROW_TIME:
            state.light_time_ratio = (
                state.light_time_ratio
                + (delta_unit * config.LIGHT_TIME_RATE)
            ) % 1.0
            state.light_time_dirty = True
        elif row == LIGHT_ROW_EXPOSURE:
            state.light_exposure = max(
                config.LIGHT_EXPOSURE_MIN,
                min(
                    config.LIGHT_EXPOSURE_MAX,
                    state.light_exposure
                    + (delta_unit * config.LIGHT_EXPOSURE_RATE),
                ),
            )

    def _clamp_focus_for_active_mode(self, state: StudioState) -> None:
        """Clamps channel or matrix column focus for the active mode."""
        wave_tuner.clamp_channel_focus(state)
        if state.active_mode == 4:
            matrix_tuner.move_matrix_column(state, 0)

    def _reset_tuning(self, state: StudioState, mods: int) -> None:
        """Resets all parameters, or only the focused layer with SHIFT."""
        reset_all = not bool(mods & pygame.KMOD_SHIFT)
        if reset_all:
            state.cam_x = 0.0
            state.cam_y = 0.0

        if state.active_mode == 3:
            matrix_tuner.reset_noise_tuning(state)
        elif state.active_mode == 4:
            matrix_tuner.reset_world_tuning(state, reset_all=reset_all)
        elif state.active_mode == 5:
            state.reset_lighting_tuning()
        elif state.active_mode == 6:
            state.reset_atmosphere_tuning()
        else:
            state.reset_wave_channels(reset_all=reset_all)

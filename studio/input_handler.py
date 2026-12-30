"""Event processing and continuous input routing for the studio."""

import math
from typing import Tuple
import pygame
import config
from studio.state import StudioState
from studio.tuners import (
    atmosphere_tuner,
    lighting_tuner,
    matrix_tuner,
    ocean_tuner,
    wave_tuner,
)
from studio.tuners.deck_helpers import (
    BUDGET_SCRUB_RATE,
    MOUSE_BUDGET_SENSITIVITY,
    NOISE_SCALE_ZOOM_RATE,
)
from studio.tuners.matrix_tuner import (
    ROW_BUDGET,
    ROW_SEED,
    ROW_WORLD_SEED,
    is_discrete_matrix_row,
)
from studio.tuners.wave_tuner import CYCLE_ZOOM_RATE


class InputHandler:
    """Routes Pygame events, mouse drags, wheel scrolls, and held keys."""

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

            if state.modal.is_open:
                state.modal.handle_event(event, state)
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

        if not state.is_editing_seed and not state.modal.is_open:
            self._handle_held_keys(state, dt)

        return True

    def _handle_seed_text_event(
        self,
        state: StudioState,
        event: pygame.event.Event,
    ) -> bool:
        """Captures numeric keyboard input while seed field is active."""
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
        ctrl_held = bool(mods & pygame.KMOD_CTRL)
        if ctrl_held and event.key == pygame.K_s:
            state.modal.open_save(state)
            return True
        if ctrl_held and event.key == pygame.K_l:
            state.modal.open_load()
            return True

        shift_held = bool(mods & pygame.KMOD_SHIFT)
        mode_keys = (
            pygame.K_1,
            pygame.K_2,
            pygame.K_3,
            pygame.K_4,
            pygame.K_5,
            pygame.K_6,
            pygame.K_7,
        )

        if event.key in mode_keys:
            state.sync_to_mode(int(event.unicode))
            self._clamp_focus_for_active_mode(state)
        elif event.key in (pygame.K_BACKSPACE, pygame.K_HOME):
            state.cam_x = 0.0
            state.cam_y = 0.0
            state.mark_discrete_change()
        elif event.key == pygame.K_SPACE:
            state.step_tile_size(-1 if shift_held else 1)
        elif event.key == pygame.K_t:
            state.toggle_chamfer_mode()
        elif event.key == pygame.K_f:
            self._handle_formula_key(state, -1 if shift_held else 1)
        elif event.key == pygame.K_TAB:
            self._handle_tab_key(state, -1 if shift_held else 1)
        elif event.key == pygame.K_b:
            self._handle_profile_cycle_key(state, -1 if shift_held else 1)
        elif event.key == pygame.K_c:
            state.cycle_palette(-1 if shift_held else 1)
        elif event.key == pygame.K_i:
            state.toggle_inversion()
        elif event.key == pygame.K_g:
            state.toggle_banded_mode()
        elif event.key == pygame.K_p:
            if state.active_mode == 2:
                state.toggle_perspective()
        elif event.key == pygame.K_n:
            state.toggle_net_mode()
        elif event.key == pygame.K_r:
            self._reset_tuning(state, mods)
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if state.active_mode in (3, 4):
                if state.selected_matrix_row in (ROW_SEED, ROW_WORLD_SEED):
                    state.start_seed_editing(
                        state.selected_matrix_row, state.selected_matrix_col
                    )
        elif event.key in (pygame.K_UP, pygame.K_DOWN):
            direction = -1 if event.key == pygame.K_UP else 1
            self._handle_vertical_nav(state, direction, shift_held)
        elif event.key in (pygame.K_LEFT, pygame.K_RIGHT):
            direction = 1 if event.key == pygame.K_RIGHT else -1
            self._handle_discrete_step_key(state, direction)

        return True

    def _handle_formula_key(
        self,
        state: StudioState,
        direction: int,
    ) -> None:
        """Cycles active mathematical formula on F key press."""
        if state.active_mode in (1, 4):
            state.cycle_formula_1d(direction)
            self._clamp_focus_for_active_mode(state)
        elif state.active_mode == 2:
            state.cycle_formula_2d(direction)
            self._clamp_focus_for_active_mode(state)

    def _handle_tab_key(self, state: StudioState, direction: int) -> None:
        """Cycles active world build or source on TAB key press."""
        if state.active_mode == 4:
            state.cycle_world_profile(direction)
        elif state.active_mode in (5, 6, 7):
            state.cycle_light_world_source(direction)

    def _handle_profile_cycle_key(
        self,
        state: StudioState,
        direction: int,
    ) -> None:
        """Cycles active domain profile on B key press."""
        if state.active_mode == 3:
            state.cycle_noise_profile(direction)
        elif state.active_mode == 5:
            state.cycle_lighting_profile(direction)
        elif state.active_mode == 6:
            state.cycle_atmosphere_profile(direction)
        elif state.active_mode == 7:
            state.cycle_ocean_profile(direction)

    def _handle_vertical_nav(
        self,
        state: StudioState,
        direction: int,
        shift_held: bool,
    ) -> None:
        """Routes Up/Down focus navigation across all 7 studio modes."""
        if state.active_mode == 7:
            ocean_tuner.move_row(state, direction)
        elif state.active_mode == 6:
            atmosphere_tuner.move_row(state, direction)
        elif state.active_mode == 5:
            lighting_tuner.move_row(state, direction)
        elif state.active_mode in (3, 4):
            if shift_held:
                matrix_tuner.move_matrix_column(state, direction)
            else:
                matrix_tuner.move_matrix_row(state, direction)
        elif state.active_mode == 2 and shift_held:
            wave_tuner.cycle_layer_channel_focus(state, direction)
        else:
            wave_tuner.move_channel_focus(state, direction)

    def _handle_discrete_step_key(
        self,
        state: StudioState,
        direction: int,
    ) -> None:
        """Routes single-tap Left/Right steps for discrete deck rows."""
        if state.active_mode == 7:
            if ocean_tuner.is_discrete_row(state.selected_ocean_row):
                ocean_tuner.step_param(state, direction)
        elif state.active_mode == 6:
            if atmosphere_tuner.is_discrete_row(state.selected_atmo_row):
                atmosphere_tuner.step_param(state, direction)
        elif state.active_mode == 5:
            if lighting_tuner.is_discrete_row(state.selected_light_row):
                lighting_tuner.step_param(state, direction)
        elif state.active_mode in (3, 4):
            if is_discrete_matrix_row(state.selected_matrix_row):
                matrix_tuner.step_matrix_param(state, direction)

    def _handle_mouse_down(
        self,
        state: StudioState,
        button: int,
        pos: Tuple[int, int],
    ) -> None:
        """Selects clicked tab/cell, toggles parameters, or drags."""
        if button == 1:
            if (
                state.modal.save_btn_rect is not None
                and state.modal.save_btn_rect.collidepoint(pos)
            ):
                state.modal.open_save(state)
                return
            if (
                state.modal.load_btn_rect is not None
                and state.modal.load_btn_rect.collidepoint(pos)
            ):
                state.modal.open_load()
                return
            for mode_id, rect in state.mode_hitboxes.items():
                if rect.collidepoint(pos):
                    state.sync_to_mode(mode_id)
                    self._clamp_focus_for_active_mode(state)
                    return

        shift_held = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        deck_handlers = {
            5: lighting_tuner.handle_mouse_down,
            6: atmosphere_tuner.handle_mouse_down,
            7: ocean_tuner.handle_mouse_down,
        }
        handler = deck_handlers.get(state.active_mode)
        if handler is not None:
            handled, start_drag = handler(state, button, pos, shift_held)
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
            return

        if self.active_mouse_button != 3 or dx == 0:
            return

        factor = math.exp(float(dx) * config.MOUSE_ZOOM_SENSITIVITY)
        if state.active_mode == 7:
            ocean_tuner.handle_right_drag(state, dx, factor)
        elif state.active_mode == 6:
            atmosphere_tuner.handle_right_drag(state, dx, factor)
        elif state.active_mode == 5:
            lighting_tuner.handle_right_drag(state, dx, factor)
        elif state.active_mode in (3, 4):
            self._handle_matrix_right_drag(state, dx, factor, dt, shift_held)
        elif state.active_mode in (1, 2) and state.selected_panel_index == 3:
            step_val = float(dx) * MOUSE_BUDGET_SENSITIVITY
            state.set_crust_budget(state.crust_budget + step_val)
        else:
            wave_tuner.scale_wave_cycles(
                state, factor, single_layer=shift_held
            )
            state.mark_scrubbing()

    @staticmethod
    def _handle_matrix_right_drag(
        state: StudioState,
        dx: int,
        factor: float,
        dt: float,
        shift_held: bool,
    ) -> None:
        """Handles right-mouse horizontal drag in Modes 3 and 4."""
        if is_discrete_matrix_row(state.selected_matrix_row):
            return
        if state.active_mode == 4 and state.selected_matrix_row == ROW_BUDGET:
            step_val = float(dx) * MOUSE_BUDGET_SENSITIVITY
            state.set_crust_budget(state.crust_budget + step_val)
            return

        direction = 1 if dx > 0 else -1
        matrix_tuner.step_matrix_param(
            state,
            direction,
            factor=factor,
            dt=dt,
            single_layer=shift_held,
        )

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
                state.set_crust_budget(
                    state.crust_budget + (float(delta_y) * 0.02)
                )
            else:
                factor = math.pow(1.08, float(delta_y))
                wave_tuner.scale_wave_cycles(
                    state, factor, single_layer=shift_held
                )
                state.mark_scrubbing()
        elif state.active_mode in (3, 4):
            row = state.selected_matrix_row
            if is_discrete_matrix_row(row):
                matrix_tuner.step_matrix_param(state, direction)
            elif state.active_mode == 4 and row == ROW_BUDGET:
                state.set_crust_budget(
                    state.crust_budget + (float(delta_y) * 0.02)
                )
            else:
                factor = math.pow(1.08, float(delta_y))
                matrix_tuner.step_matrix_param(
                    state,
                    direction,
                    factor=factor,
                    dt=0.04 * float(abs(delta_y)),
                    single_layer=shift_held,
                )
        elif state.active_mode == 5:
            lighting_tuner.handle_wheel(state, delta_y)
        elif state.active_mode == 6:
            atmosphere_tuner.handle_wheel(state, delta_y)
        elif state.active_mode == 7:
            ocean_tuner.handle_wheel(state, delta_y)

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

        if state.active_mode in (5, 6, 7) or not shift_held:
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
        mods = pygame.key.get_mods()
        ctrl_held = bool(mods & pygame.KMOD_CTRL)

        if state.active_mode in (3, 4, 5, 6, 7) and not ctrl_held:
            step = config.TEST_PAN_SPEED * dt
            if keys[pygame.K_w]:
                state.cam_y -= step
            if keys[pygame.K_s]:
                state.cam_y += step
            if keys[pygame.K_a]:
                state.cam_x -= step
            if keys[pygame.K_d]:
                state.cam_x += step

        if state.is_chamfer_active and dt > 0.0:
            shrink_chm = keys[pygame.K_COMMA]
            grow_chm = keys[pygame.K_PERIOD]
            if shrink_chm != grow_chm:
                chm_dir = 1.0 if grow_chm else -1.0
                state.adjust_chamfer_ratio(chm_dir * 0.25 * dt)

        move_left = keys[pygame.K_LEFT]
        move_right = keys[pygame.K_RIGHT]
        if move_left == move_right or dt <= 0.0:
            return

        direction = 1 if move_right else -1
        shift_held = bool(mods & pygame.KMOD_SHIFT)

        if state.active_mode == 7:
            ocean_tuner.handle_held_key(state, direction, dt)
        elif state.active_mode == 6:
            atmosphere_tuner.handle_held_key(state, direction, dt)
        elif state.active_mode == 5:
            lighting_tuner.handle_held_key(state, direction, dt)
        elif state.active_mode in (3, 4):
            self._handle_matrix_held_key(state, direction, dt, shift_held)
        elif state.active_mode in (1, 2) and state.selected_panel_index == 3:
            step_val = float(direction) * BUDGET_SCRUB_RATE * dt
            state.set_crust_budget(state.crust_budget + step_val)
        else:
            step_scale = 1.0 + (CYCLE_ZOOM_RATE * dt)
            factor = step_scale if move_right else (1.0 / step_scale)
            wave_tuner.scale_wave_cycles(
                state, factor, single_layer=shift_held
            )
            state.mark_scrubbing()

    @staticmethod
    def _handle_matrix_held_key(
        state: StudioState,
        direction: int,
        dt: float,
        shift_held: bool,
    ) -> None:
        """Handles continuous Left/Right held keys in Modes 3 and 4."""
        if is_discrete_matrix_row(state.selected_matrix_row):
            return
        if state.active_mode == 4 and state.selected_matrix_row == ROW_BUDGET:
            step_val = float(direction) * BUDGET_SCRUB_RATE * dt
            state.set_crust_budget(state.crust_budget + step_val)
            return

        step_scale = 1.0 + (NOISE_SCALE_ZOOM_RATE * dt)
        factor = step_scale if direction > 0 else (1.0 / step_scale)
        matrix_tuner.step_matrix_param(
            state,
            direction,
            factor=factor,
            dt=dt,
            single_layer=shift_held,
        )

    def _clamp_focus_for_active_mode(self, state: StudioState) -> None:
        """Clamps channel or matrix column focus for the active mode."""
        wave_tuner.clamp_channel_focus(state)
        if state.active_mode == 4:
            matrix_tuner.move_matrix_column(state, 0)

    def _reset_tuning(self, state: StudioState, mods: int) -> None:
        """Resets all parameters, or only the focused layer with SHIFT."""
        reset_all = not bool(mods & pygame.KMOD_SHIFT)

        if state.active_mode == 3:
            matrix_tuner.reset_noise_tuning(state)
        elif state.active_mode == 4:
            matrix_tuner.reset_world_tuning(state, reset_all=reset_all)
        elif state.active_mode == 5:
            state.reset_lighting_tuning()
        elif state.active_mode == 6:
            state.reset_atmosphere_tuning(reset_all=reset_all)
        elif state.active_mode == 7:
            state.reset_ocean_tuning(reset_all=reset_all)
        else:
            state.reset_wave_channels(reset_all=reset_all)

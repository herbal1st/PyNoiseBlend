"""Renderer for Mode 5 dynamic solar lighting and hillshading studio."""

from typing import List, Tuple
import pygame
import config
from studio import theme
from studio.renderers.base_world_lighting_renderer import (
    BaseWorldLightingRenderer,
)
from studio.state import StudioState
from studio.tuners.lighting_tuner import (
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
)

_SOLAR_ROWS: Tuple[Tuple[int, str], ...] = (
    (LIGHT_ROW_PRESET, "PRESET    :"),
    (LIGHT_ROW_WORLD, "WORLD     :"),
    (LIGHT_ROW_SCALE, "SCALE     :"),
    (LIGHT_ROW_AZIMUTH, "AZIMUTH   :"),
    (LIGHT_ROW_ALTITUDE, "ALTITUDE  :"),
    (LIGHT_ROW_CONTRAST, "CONTRAST  :"),
    (LIGHT_ROW_SHADOW, "SHADOW INT:"),
    (LIGHT_ROW_HIGHLIGHT, "HIGHLIGHT :"),
    (LIGHT_ROW_AMBIENT, "AMBIENT   :"),
    (LIGHT_ROW_ORBIT_SPEED, "ORBIT SPD :"),
    (LIGHT_ROW_DAY_CYCLE, "DAY CYCLE :"),
    (LIGHT_ROW_TIME, "TIME/DAY  :"),
    (LIGHT_ROW_EXPOSURE, "EXPOSURE  :"),
    (LIGHT_ROW_LM_SUB, "LM SUB-SMP:"),
    (LIGHT_ROW_BUDGET, "BUDGET    :"),
)


class RendererLighting(BaseWorldLightingRenderer):
    """Renders composite terrain under 3D solar hillshading and ambient."""

    def update(self, state: StudioState, dt: float) -> None:
        """Advances solar orbit clock and synchronizes lighting preset."""
        self._update_solar_clock(state, dt)

    def render(self, state: StudioState, fps: float) -> None:
        """Syncs world chunks, applies unified lightmap, and draws HUD."""
        self._sync_provider_state(state)
        self._render_chunks_pipeline(state, self.provider)
        self._draw_lighting_overlay(state)

        self._draw_hud(state, fps)
        self.draw_studio_footer(
            active_mode=5,
            extra_ctrl="[WASD]: Pan",
            mode_hitboxes=state.mode_hitboxes,
        )

    def _draw_lighting_overlay(self, state: StudioState) -> None:
        """Selects scrub-field or hybrid chunk-sampled lightmap path."""
        tile_sz = state.tile_size if state.tile_stepping_enabled else 0
        sh_int = int(round(state.light_shadow_intensity))
        hl_int = int(round(state.light_highlight_intensity))

        if state.is_scrubbing and self._last_scrub_field is not None:
            step_scale = (
                float(tile_sz)
                if tile_sz > 1
                else float(config.SCRUB_SUB_SAMPLE_FACTOR)
            )
            self.atmosphere.draw_overlay_from_field(
                target_surface=self.screen,
                field=self._last_scrub_field,
                step_scale=step_scale,
                azimuth_deg=state.light_azimuth_deg,
                altitude_deg=state.light_altitude_deg,
                steepness=state.light_contrast,
                ambient_ratio=state.light_ambient_ratio,
                neutral_exposure=state.light_exposure,
                tile_size=tile_sz,
                focus_x=state.cam_x,
                focus_y=state.cam_y,
                field_origin=(
                    self._preview_origin_x,
                    self._preview_origin_y,
                ),
                shadow_intensity=sh_int,
                highlight_intensity=hl_int,
            )
            return

        fb_field = (
            self._last_scrub_field
            if (self._is_refining and self._last_scrub_field is not None)
            else None
        )
        self.atmosphere.draw_overlay(
            target_surface=self.screen,
            focus_x=state.cam_x,
            focus_y=state.cam_y,
            chunk_manager=self.chunk_manager,
            azimuth_deg=state.light_azimuth_deg,
            altitude_deg=state.light_altitude_deg,
            steepness=state.light_contrast,
            ambient_ratio=state.light_ambient_ratio,
            neutral_exposure=state.light_exposure,
            sub_sample_override=state.light_sub_sample,
            tile_size=tile_sz,
            fallback_field=fb_field,
            fallback_origin=(
                self._preview_origin_x,
                self._preview_origin_y,
            ),
            fallback_step=self._preview_step_scale,
            shadow_intensity=sh_int,
            highlight_intensity=hl_int,
        )

    def _draw_hud(self, state: StudioState, fps: float) -> None:
        """Renders lighting metadata card and Solar Control Deck."""
        lp = state.profiles.active_lighting
        pal_name, _ = state.active_palette

        chm_tag = " +CHM" if state.is_chamfer_active else ""
        step_tag = (
            f"ACTIVE ({state.tile_size}px{chm_tag})"
            if state.tile_stepping_enabled
            else "OFF (Smooth)"
        )
        net_tag = "ACTIVE" if state.net_enabled else "OFF"

        hud_lines: List[Tuple[str, Tuple[int, int, int]]] = [
            (
                f"MODE 5: SOLAR LIGHTING STUDIO | TILE: {step_tag} | "
                f"NET: {net_tag}",
                theme.COLOR_HUD_TEXT_ACTIVE,
            ),
            (
                f"LIGHT : {lp.profile_name} | "
                f"WORLD: {state.active_light_world_label}",
                theme.COLOR_HUD_TEXT_NORMAL,
            ),
            (
                f"PALETTE: {pal_name} | "
                f"POS: ({state.cam_x:.1f}, {state.cam_y:.1f})",
                theme.COLOR_HUD_TEXT_NORMAL,
            ),
            (
                f"CHUNKS : {len(self.chunk_manager.chunks)} | "
                f"FPS: {fps:.1f}",
                theme.COLOR_HUD_TEXT_NORMAL,
            ),
        ]

        card1_h = self.draw_card(
            x=10,
            y=10,
            lines=hud_lines,
            bg_rgba=theme.COLOR_HUD_CARD_2D,
            pad=8,
        )
        self._draw_control_deck(
            title="SOLAR CONTROL DECK",
            rows=_SOLAR_ROWS,
            selected_row=state.selected_light_row,
            hitboxes=state.light_hitboxes,
            format_value=lambda r: self._format_solar_value(state, r),
            x=10,
            y=10 + card1_h + 6,
        )

    def _format_solar_value(self, state: StudioState, row_id: int) -> str:
        """Formats display string for each Solar Control Deck row."""
        if row_id == LIGHT_ROW_PRESET:
            return f"[ {state.profiles.active_lighting.profile_name} ]"
        if row_id == LIGHT_ROW_WORLD:
            return f"[ {state.active_light_world_label} ]"
        if row_id == LIGHT_ROW_AZIMUTH:
            return f"[ {state.light_azimuth_deg:.1f} deg ]"
        if row_id == LIGHT_ROW_ALTITUDE:
            return f"[ {state.light_altitude_deg:.1f} deg ]"
        if row_id == LIGHT_ROW_CONTRAST:
            return f"[ {state.light_contrast:.1f} ]"
        if row_id == LIGHT_ROW_SHADOW:
            return f"[ {int(round(state.light_shadow_intensity))} ]"
        if row_id == LIGHT_ROW_HIGHLIGHT:
            return f"[ {int(round(state.light_highlight_intensity))} ]"
        if row_id == LIGHT_ROW_AMBIENT:
            return f"[ {state.light_ambient_ratio:.2f} ]"
        if row_id == LIGHT_ROW_ORBIT_SPEED:
            if state.light_orbit_scale <= 0.0:
                return "[ PAUSED ]"
            return f"[ {state.light_orbit_scale:.1f}x ]"
        if row_id == LIGHT_ROW_DAY_CYCLE:
            if state.light_day_cycle <= 0.0:
                return "[ STATIC (0.0s) ]"
            return f"[ {state.light_day_cycle:.1f} s ]"
        if row_id == LIGHT_ROW_TIME:
            return f"[ {state.light_time_ratio:.2f} ]"
        if row_id == LIGHT_ROW_EXPOSURE:
            return f"[ {state.light_exposure:.2f} ]"
        if row_id == LIGHT_ROW_LM_SUB:
            return f"[ {state.light_sub_sample}x ]"
        if row_id == LIGHT_ROW_BUDGET:
            return (
                f"[ {state.crust_budget:.2f} C / {state.relief_budget:.2f} R ]"
            )
        if row_id == LIGHT_ROW_SCALE:
            _, _, profiles, b_k, _, _, _, zoom_r = self._resolve_world_source(
                state
            )
            b_prof = profiles.get(b_k)
            eff_scale = (b_prof.scale * zoom_r) if b_prof else 0.0
            return f"[ {eff_scale:.1f} px ]"
        return "[ - ]"

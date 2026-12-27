"""Renderer for Mode 6 animated clouds, shadows, and wind dynamics."""

from typing import List, Tuple
import pygame

from studio import theme
from studio.renderers.base_world_lighting_renderer import (
    BaseWorldLightingRenderer,
)
from studio.state import StudioState
from studio.tuners.atmosphere_tuner import (
    ATMO_ROW_ALTITUDE,
    ATMO_ROW_CLOUDS,
    ATMO_ROW_CLOUD_SCL,
    ATMO_ROW_COVERAGE,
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
    ATMO_ROW_TIME,
    ATMO_ROW_UPLIFT,
    ATMO_ROW_WIND_ANG,
    ATMO_ROW_WIND_CHNG,
    ATMO_ROW_WIND_SPD,
    ATMO_ROW_WIND_VEER,
    ATMO_ROW_WORLD,
)
from world.atmosphere.cloud_engine import CloudEngine

_ATMO_ROWS: Tuple[Tuple[int, str], ...] = (
    (ATMO_ROW_PRESET, "PRESET    :"),
    (ATMO_ROW_WORLD, "WORLD     :"),
    (ATMO_ROW_SCALE, "SCALE     :"),
    (ATMO_ROW_SUB_SMP, "SUB-SMP   :"),
    (ATMO_ROW_CLOUDS, "CLOUDS    :"),
    (ATMO_ROW_SHADOWS, "SHADOWS   :"),
    (ATMO_ROW_CLOUD_SCL, "CLOUD SCL :"),
    (ATMO_ROW_OCTAVES, "OCTAVES   :"),
    (ATMO_ROW_COVERAGE, "COVERAGE  :"),
    (ATMO_ROW_SHARPNESS, "SHARPNESS :"),
    (ATMO_ROW_OPACITY, "OPACITY   :"),
    (ATMO_ROW_SELF_SHADE, "SELF SHADE:"),
    (ATMO_ROW_WIND_SPD, "WIND SPD  :"),
    (ATMO_ROW_WIND_ANG, "WIND ANG  :"),
    (ATMO_ROW_WIND_VEER, "WIND VEER :"),
    (ATMO_ROW_WIND_CHNG, "WIND CHNG :"),
    (ATMO_ROW_ALTITUDE, "ALTITUDE  :"),
    (ATMO_ROW_SHD_STR, "SHD STR   :"),
    (ATMO_ROW_MOISTURE, "MOISTURE  :"),
    (ATMO_ROW_UPLIFT, "UPLIFT    :"),
    (ATMO_ROW_ORBIT_SPD, "ORBIT SPD :"),
    (ATMO_ROW_TIME, "TIME/DAY  :"),
)


class RendererAtmosphere(BaseWorldLightingRenderer):
    """Renders composite terrain with animated clouds, shadows, and wind."""

    def __init__(self, screen: pygame.Surface, state: StudioState) -> None:
        """Initializes world lighting base and volumetric cloud engine."""
        super().__init__(screen, state)
        ap = state.profiles.active_atmosphere
        self.cloud_engine: CloudEngine = CloudEngine(ap)
        self._last_atmo_key: str = ap.profile_name

    def update(self, state: StudioState, dt: float) -> None:
        """Advances solar clock, wind veering, and cloud drift."""
        ap = state.profiles.active_atmosphere
        if ap.profile_name != self._last_atmo_key:
            self.cloud_engine.set_profile(ap)
            self._last_atmo_key = ap.profile_name

        self._update_solar_clock(state, dt)

        if state.atmo_clouds_enabled or state.atmo_shadows_enabled:
            if abs(state.atmo_wind_veer_rate) > 1e-4:
                veer_step = (state.atmo_wind_veer_rate / 60.0) * dt
                state.atmo_wind_angle_deg = (
                    state.atmo_wind_angle_deg + veer_step
                ) % 360.0

            self.cloud_engine.update(
                dt,
                state.atmo_wind_speed,
                state.atmo_wind_angle_deg,
                state.atmo_wind_change_rate,
            )

    def render(self, state: StudioState, fps: float) -> None:
        """Executes terrain, lightmap+shadows, clouds, and HUD."""
        self._sync_provider_state(state)
        self._render_chunks_pipeline(state, self.provider)
        self._render_atmosphere_stack(state)

        self._draw_hud(state, fps)
        self.draw_studio_footer(
            active_mode=6, mode_hitboxes=state.mode_hitboxes
        )

    def _render_atmosphere_stack(self, state: StudioState) -> None:
        """Evaluates unified lightmap+shadows and cloud overlay."""
        tile_sz = state.tile_size if state.tile_stepping_enabled else 0
        sh_int = int(round(state.light_shadow_intensity))
        hl_int = int(round(state.light_highlight_intensity))

        gx, gy, _, elev_cld, ox_c, oy_c, step_c, shift_x, shift_y = (
            self._sample_lighting_and_cloud_grids(state, tile_sz)
        )
        grid_h, grid_w = elev_cld.shape
        ambient_rgb = self.atmosphere.get_ambient_rgb()

        cloud_frame = self.cloud_engine.evaluate(
            origin_x=ox_c,
            origin_y=oy_c,
            grid_w=grid_w,
            grid_h=grid_h,
            step=step_c,
            elevation_grid=elev_cld,
            clouds_enabled=state.atmo_clouds_enabled,
            shadows_enabled=state.atmo_shadows_enabled,
            coverage=state.atmo_coverage,
            cloud_altitude=state.atmo_altitude,
            shadow_strength=state.atmo_shadow_strength,
            azimuth_deg=state.light_azimuth_deg,
            altitude_deg=state.light_altitude_deg,
            ambient_rgb=ambient_rgb,
            cloud_scale=state.atmo_cloud_scale,
            cloud_octaves=state.atmo_cloud_octaves,
            sharpness=state.atmo_sharpness,
            opacity=state.atmo_opacity,
            self_shade=state.atmo_self_shade,
            moisture_weight=state.atmo_moisture_weight,
            uplift_weight=state.atmo_uplift_weight,
        )

        aligned_shadows = self._align_shadow_mask(
            cloud_frame.shadow_mask, gx
        )
        self.atmosphere.render_lightmap(
            target_surface=self.screen,
            gx=gx,
            gy=gy,
            azimuth_deg=state.light_azimuth_deg,
            altitude_deg=state.light_altitude_deg,
            steepness=state.light_contrast,
            ambient_ratio=state.light_ambient_ratio,
            neutral_exposure=state.light_exposure,
            tile_size=tile_sz,
            shift_x=shift_x,
            shift_y=shift_y,
            shadow_intensity=sh_int,
            highlight_intensity=hl_int,
            cloud_shadow_mask=aligned_shadows,
        )

        if cloud_frame.surface is not None:
            self._blit_rgba_overlay(
                cloud_frame.surface, tile_sz, shift_x, shift_y
            )

    def _draw_hud(self, state: StudioState, fps: float) -> None:
        """Renders atmosphere metadata card and Control Deck."""
        ap = state.profiles.active_atmosphere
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
                f"MODE 6: ATMOSPHERE & WEATHER | TILE: {step_tag} | "
                f"NET: {net_tag}",
                theme.COLOR_HUD_TEXT_ACTIVE,
            ),
            (
                f"ATMO  : {ap.profile_name} | "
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
            title="ATMOSPHERE CONTROL DECK",
            rows=_ATMO_ROWS,
            selected_row=state.selected_atmo_row,
            hitboxes=state.atmo_hitboxes,
            format_value=lambda r: self._format_atmo_value(state, r),
            x=10,
            y=10 + card1_h + 6,
        )

    def _format_atmo_value(self, state: StudioState, row_id: int) -> str:
        """Formats display string for each Atmosphere Control Deck row."""
        if row_id == ATMO_ROW_PRESET:
            return f"[ {state.profiles.active_atmosphere.profile_name} ]"
        if row_id == ATMO_ROW_WORLD:
            return f"[ {state.active_light_world_label} ]"
        if row_id == ATMO_ROW_SCALE:
            _, _, profiles, b_k, _, _, _, zoom_r = self._resolve_world_source(
                state
            )
            b_prof = profiles.get(b_k)
            eff_scale = (b_prof.scale * zoom_r) if b_prof else 0.0
            return f"[ {eff_scale:.1f} px ]"
        if row_id == ATMO_ROW_SUB_SMP:
            return f"[ {state.atmo_sub_sample}x ]"
        if row_id == ATMO_ROW_CLOUDS:
            return "[ ON ]" if state.atmo_clouds_enabled else "[ OFF ]"
        if row_id == ATMO_ROW_SHADOWS:
            return "[ ON ]" if state.atmo_shadows_enabled else "[ OFF ]"
        if row_id == ATMO_ROW_CLOUD_SCL:
            return f"[ {state.atmo_cloud_scale:.1f} px ]"
        if row_id == ATMO_ROW_OCTAVES:
            return f"[ {state.atmo_cloud_octaves} ]"
        if row_id == ATMO_ROW_COVERAGE:
            return f"[ {state.atmo_coverage:.2f} ]"
        if row_id == ATMO_ROW_SHARPNESS:
            return f"[ {state.atmo_sharpness:.1f} ]"
        if row_id == ATMO_ROW_OPACITY:
            return f"[ {state.atmo_opacity:.2f} ]"
        if row_id == ATMO_ROW_SELF_SHADE:
            return f"[ {state.atmo_self_shade:.2f} ]"
        if row_id == ATMO_ROW_WIND_SPD:
            return f"[ {state.atmo_wind_speed:.1f} px/s ]"
        if row_id == ATMO_ROW_WIND_ANG:
            return f"[ {state.atmo_wind_angle_deg:.1f} deg ]"
        if row_id == ATMO_ROW_WIND_VEER:
            return f"[ {state.atmo_wind_veer_rate:+.1f} deg/m ]"
        if row_id == ATMO_ROW_WIND_CHNG:
            return f"[ {state.atmo_wind_change_rate:.3f} rad/s ]"
        if row_id == ATMO_ROW_ALTITUDE:
            return f"[ {state.atmo_altitude:.1f} px ]"
        if row_id == ATMO_ROW_SHD_STR:
            return f"[ {state.atmo_shadow_strength:.2f} ]"
        if row_id == ATMO_ROW_MOISTURE:
            return f"[ {state.atmo_moisture_weight:.2f} ]"
        if row_id == ATMO_ROW_UPLIFT:
            return f"[ {state.atmo_uplift_weight:.2f} ]"
        if row_id == ATMO_ROW_ORBIT_SPD:
            if state.light_orbit_scale <= 0.0:
                return "[ PAUSED ]"
            return f"[ {state.light_orbit_scale:.1f}x ]"
        if row_id == ATMO_ROW_TIME:
            return f"[ {state.light_time_ratio:.2f} ]"
        return "[ - ]"

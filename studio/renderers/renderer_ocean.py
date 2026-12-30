"""Renderer for Mode 7 ocean shoreline surf and coastal hydrology."""

from typing import List, Tuple
import numpy as np
import pygame

from studio import theme
from studio.renderers.base_world_lighting_renderer import (
    BaseWorldLightingRenderer,
)
from studio.state import StudioState
from studio.tuners.ocean_tuner import (
    OCEAN_ROW_CLD_SURF,
    OCEAN_ROW_CLOUDS,
    OCEAN_ROW_FOAM_STR,
    OCEAN_ROW_FOAM_WDT,
    OCEAN_ROW_ORBIT_SPD,
    OCEAN_ROW_PRESET,
    OCEAN_ROW_SCALE,
    OCEAN_ROW_SEA_SHADE,
    OCEAN_ROW_SURF_FRQ,
    OCEAN_ROW_SWASH_STR,
    OCEAN_ROW_SWASH_WDT,
    OCEAN_ROW_TIME,
    OCEAN_ROW_WATER,
    OCEAN_ROW_WATER_LVL,
    OCEAN_ROW_WATER_SUB,
    OCEAN_ROW_WAVE_SPD,
    OCEAN_ROW_WORLD,
)
from world.atmosphere.cloud_engine import CloudEngine
from world.ocean.water_engine import WaterEngine

_OCEAN_ROWS: Tuple[Tuple[int, str], ...] = (
    (OCEAN_ROW_PRESET, "PRESET    :"),
    (OCEAN_ROW_WORLD, "WORLD     :"),
    (OCEAN_ROW_SCALE, "SCALE     :"),
    (OCEAN_ROW_CLOUDS, "CLOUDS    :"),
    (OCEAN_ROW_WATER, "WATER     :"),
    (OCEAN_ROW_SEA_SHADE, "SEA SHADE :"),
    (OCEAN_ROW_WATER_SUB, "WATER SUB :"),
    (OCEAN_ROW_WATER_LVL, "WATER LVL :"),
    (OCEAN_ROW_WAVE_SPD, "WAVE SPD  :"),
    (OCEAN_ROW_FOAM_STR, "FOAM STR  :"),
    (OCEAN_ROW_FOAM_WDT, "FOAM WDT  :"),
    (OCEAN_ROW_SURF_FRQ, "SURF FRQ  :"),
    (OCEAN_ROW_SWASH_WDT, "SWASH WDT :"),
    (OCEAN_ROW_SWASH_STR, "SWASH STR :"),
    (OCEAN_ROW_CLD_SURF, "CLD SURF  :"),
    (OCEAN_ROW_ORBIT_SPD, "ORBIT SPD :"),
    (OCEAN_ROW_TIME, "TIME/DAY  :"),
)


class RendererOcean(BaseWorldLightingRenderer):
    """Renders terrain, solar lighting, coastal surf, and optional clouds."""

    def __init__(
        self,
        screen: pygame.Surface,
        state: StudioState,
        cloud_engine: CloudEngine,
    ) -> None:
        """Initializes world lighting base, water engine, and shared clouds."""
        super().__init__(screen, state)
        self.cloud_engine: CloudEngine = cloud_engine
        op = state.profiles.active_ocean
        ap = state.profiles.active_atmosphere
        self.water_engine: WaterEngine = WaterEngine(op)
        self._last_ocean_key: str = op.profile_name
        self._last_atmo_key: str = ap.profile_name

    def update(self, state: StudioState, dt: float) -> None:
        """Advances solar clock, cloud drift, and coastal surf."""
        op = state.profiles.active_ocean
        if op.profile_name != self._last_ocean_key:
            self.water_engine.set_profile(op)
            self._last_ocean_key = op.profile_name

        ap = state.profiles.active_atmosphere
        if ap.profile_name != self._last_atmo_key:
            self.cloud_engine.set_profile(ap)
            self._last_atmo_key = ap.profile_name

        self._update_solar_clock(state, dt)

        need_clouds = (
            state.ocean_clouds_preview or state.ocean_cloud_surf > 0.001
        )
        if need_clouds:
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

        if state.ocean_water_enabled and not state.net_enabled:
            self.water_engine.update(dt, wave_speed=state.ocean_wave_speed)

    def render(self, state: StudioState, fps: float) -> None:
        """Executes terrain, water, lightmap, optional clouds, and HUD."""
        self._sync_provider_state(state)
        self._render_chunks_pipeline(state, self.provider)
        self._render_ocean_stack(state)

        self._draw_hud(state, fps)
        self.draw_studio_footer(
            active_mode=7, mode_hitboxes=state.mode_hitboxes
        )

    def _render_ocean_stack(self, state: StudioState) -> None:
        """Evaluates surf, lightmap, and optional live cloud overlay."""
        tile_sz = state.tile_size if state.tile_stepping_enabled else 0
        sh_int = int(round(state.light_shadow_intensity))
        hl_int = int(round(state.light_highlight_intensity))

        gx, gy, elev_lm, elev_cld, ox_c, oy_c, step_c, shift_x, shift_y = (
            self._sample_lighting_and_cloud_grids(state, tile_sz)
        )
        grid_h, grid_w = elev_cld.shape
        ambient_rgb = self.atmosphere.get_ambient_rgb()

        show_clouds = state.ocean_clouds_preview and state.atmo_clouds_enabled
        show_shadows = (
            state.ocean_clouds_preview and state.atmo_shadows_enabled
        )
        cloud_frame = self.cloud_engine.evaluate(
            origin_x=ox_c,
            origin_y=oy_c,
            grid_w=grid_w,
            grid_h=grid_h,
            step=step_c,
            elevation_grid=elev_cld,
            clouds_enabled=show_clouds,
            shadows_enabled=show_shadows,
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
            need_raw_noise=(state.ocean_cloud_surf > 0.001),
        )

        render_water = state.ocean_water_enabled and not state.net_enabled
        if render_water:
            is_native_1x = (
                tile_sz <= 1
                and not state.is_scrubbing
                and state.ocean_water_sub_sample == 1
            )
            if (
                tile_sz > 1
                or state.is_scrubbing
                or state.ocean_water_sub_sample == state.atmo_sub_sample
            ):
                water_elev = elev_cld
                w_ox, w_oy, w_step = ox_c, oy_c, step_c
            elif state.ocean_water_sub_sample == state.light_sub_sample:
                water_elev = elev_lm
                w_ox = state.cam_x - (float(self.width) / 2.0)
                w_oy = state.cam_y - (float(self.height) / 2.0)
                w_step = float(max(1, self.width - 1)) / float(
                    max(1, water_elev.shape[1] - 1)
                )
            else:
                fb_field = (
                    self._last_scrub_field
                    if (
                        self._is_refining
                        and self._last_scrub_field is not None
                    )
                    else None
                )
                water_elev = self.atmosphere.sample_water_elevation(
                    target_surface=self.screen,
                    focus_x=state.cam_x,
                    focus_y=state.cam_y,
                    chunk_manager=self.chunk_manager,
                    sub_sample=state.ocean_water_sub_sample,
                    fallback_field=fb_field,
                    fallback_origin=(
                        self._preview_origin_x,
                        self._preview_origin_y,
                    ),
                    fallback_step=self._preview_step_scale,
                )
                w_ox = state.cam_x - (float(self.width) / 2.0)
                w_oy = state.cam_y - (float(self.height) / 2.0)
                w_step = float(max(1, self.width - 1)) / float(
                    max(1, water_elev.shape[1] - 1)
                )

            bbox_pad = 0 if (is_native_1x or tile_sz > 1) else 1
            water_res = self.water_engine.evaluate(
                elevation_grid=water_elev,
                water_level=state.ocean_water_level,
                origin_x=w_ox,
                origin_y=w_oy,
                step=w_step,
                foam_width=state.ocean_foam_width,
                foam_strength=state.ocean_foam_strength,
                wave_freq=state.ocean_surf_freq,
                swash_width=state.ocean_swash_width,
                swash_strength=state.ocean_swash_strength,
                cloud_surf_boost=state.ocean_cloud_surf,
                cloud_noise=cloud_frame.raw_noise,
                use_tight_bbox=True,
                bbox_pad=bbox_pad,
                is_inverted=state.is_inverted,
            )
            if water_res is not None:
                water_surf, wx0, wy0 = water_res
                sub_w, sub_h = water_surf.get_size()
                if is_native_1x:
                    self.screen.blit(water_surf, (wx0, wy0))
                elif tile_sz > 1:
                    scaled = pygame.transform.scale(
                        water_surf, (sub_w * tile_sz, sub_h * tile_sz)
                    )
                    self.screen.blit(
                        scaled,
                        ((wx0 * tile_sz) - shift_x, (wy0 * tile_sz) - shift_y),
                    )
                else:
                    w_gh, w_gw = water_elev.shape
                    sx = float(self.width) / float(w_gw)
                    sy = float(self.height) / float(w_gh)
                    dx0 = int(round(float(wx0) * sx))
                    dy0 = int(round(float(wy0) * sy))
                    dx1 = int(round(float(wx0 + sub_w) * sx))
                    dy1 = int(round(float(wy0 + sub_h) * sy))
                    dw = max(1, min(self.width - dx0, dx1 - dx0))
                    dh = max(1, min(self.height - dy0, dy1 - dy0))
                    dst_sub = self._rgba_scaled_surf.subsurface((0, 0, dw, dh))
                    pygame.transform.smoothscale(water_surf, (dw, dh), dst_sub)
                    self.screen.blit(dst_sub, (dx0, dy0))

        if not state.ocean_sea_shade and state.ocean_water_level > 0.001:
            fade_band = np.float32(0.02)
            if state.is_inverted:
                shore_dist = (
                    np.float32(1.0 - state.ocean_water_level) - elev_lm
                )
            else:
                shore_dist = elev_lm - np.float32(state.ocean_water_level)
            land_weight = np.clip(
                shore_dist / fade_band, np.float32(0.0), np.float32(1.0)
            )
            gx = (gx * land_weight).astype(np.float32)
            gy = (gy * land_weight).astype(np.float32)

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
        """Renders ocean metadata card and Control Deck."""
        op = state.profiles.active_ocean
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
                f"MODE 7: OCEAN & HYDROLOGY | TILE: {step_tag} | "
                f"NET: {net_tag}",
                theme.COLOR_HUD_TEXT_ACTIVE,
            ),
            (
                f"OCEAN : {op.profile_name} | "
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
            title="OCEAN CONTROL DECK",
            rows=_OCEAN_ROWS,
            selected_row=state.selected_ocean_row,
            hitboxes=state.ocean_hitboxes,
            format_value=lambda r: self._format_ocean_value(state, r),
            x=10,
            y=10 + card1_h + 6,
        )

    def _format_ocean_value(self, state: StudioState, row_id: int) -> str:
        """Formats display string for each Ocean Control Deck row."""
        if row_id == OCEAN_ROW_PRESET:
            return f"[ {state.profiles.active_ocean.profile_name} ]"
        if row_id == OCEAN_ROW_WORLD:
            return f"[ {state.active_light_world_label} ]"
        if row_id == OCEAN_ROW_SCALE:
            _, _, profiles, b_k, _, _, _, zoom_r = self._resolve_world_source(
                state
            )
            b_prof = profiles.get(b_k)
            eff_scale = (b_prof.scale * zoom_r) if b_prof else 0.0
            return f"[ {eff_scale:.1f} px ]"
        if row_id == OCEAN_ROW_CLOUDS:
            return "[ ON ]" if state.ocean_clouds_preview else "[ OFF ]"
        if row_id == OCEAN_ROW_WATER:
            return "[ ON ]" if state.ocean_water_enabled else "[ OFF ]"
        if row_id == OCEAN_ROW_SEA_SHADE:
            return "[ ON ]" if state.ocean_sea_shade else "[ OFF ]"
        if row_id == OCEAN_ROW_WATER_SUB:
            return f"[ {state.ocean_water_sub_sample}x ]"
        if row_id == OCEAN_ROW_WATER_LVL:
            return f"[ {state.ocean_water_level:.2f} ]"
        if row_id == OCEAN_ROW_WAVE_SPD:
            return f"[ {state.ocean_wave_speed:.1f}x ]"
        if row_id == OCEAN_ROW_FOAM_STR:
            return f"[ {state.ocean_foam_strength:.2f} ]"
        if row_id == OCEAN_ROW_FOAM_WDT:
            return f"[ {state.ocean_foam_width:.3f} ]"
        if row_id == OCEAN_ROW_SURF_FRQ:
            return f"[ {state.ocean_surf_freq:.0f} ]"
        if row_id == OCEAN_ROW_SWASH_WDT:
            return f"[ {state.ocean_swash_width:.2f} ]"
        if row_id == OCEAN_ROW_SWASH_STR:
            return f"[ {state.ocean_swash_strength:.2f} ]"
        if row_id == OCEAN_ROW_CLD_SURF:
            return f"[ {state.ocean_cloud_surf:.2f} ]"
        if row_id == OCEAN_ROW_ORBIT_SPD:
            if state.light_orbit_scale <= 0.0:
                return "[ PAUSED ]"
            return f"[ {state.light_orbit_scale:.1f}x ]"
        if row_id == OCEAN_ROW_TIME:
            return f"[ {state.light_time_ratio:.2f} ]"
        return "[ - ]"

"""Renderer for Mode 6 animated clouds, shadows, and ocean waves."""

from typing import Dict, List, Tuple
import numpy as np
from numpy.typing import NDArray
import pygame

import config
from studio.renderers.base_chunk_renderer import BaseChunkRenderer
from studio.state import StudioState
from utils.noise.noise_generator import NoiseProfile
from world.atmosphere.cloud_engine import CloudEngine
from world.atmosphere.water_engine import WaterEngine
from world.chunks.chunk_manager import ChunkManager
from world.chunks.providers.world_chunk_provider import WorldChunkProvider
from world.chunks.world_profile import WorldProfile
from world.lighting.atmosphere_overlay import AtmosphereOverlayManager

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
ATMO_ROW_ALTITUDE: int = 14
ATMO_ROW_SHD_STR: int = 15
ATMO_ROW_MOISTURE: int = 16
ATMO_ROW_UPLIFT: int = 17
ATMO_ROW_WATER: int = 18
ATMO_ROW_WATER_SUB: int = 19
ATMO_ROW_WATER_LVL: int = 20
ATMO_ROW_WAVE_SPD: int = 21
ATMO_ROW_FOAM_STR: int = 22
ATMO_ROW_FOAM_WDT: int = 23
ATMO_ROW_SURF_FRQ: int = 24
ATMO_ROW_SWASH_WDT: int = 25
ATMO_ROW_SWASH_STR: int = 26
ATMO_ROW_CLD_SURF: int = 27
ATMO_ROW_ORBIT_SPD: int = 28
ATMO_ROW_TIME: int = 29
ATMO_MATRIX_ROW_COUNT: int = 30

ATMO_SUB_SAMPLE_FACTORS: Tuple[int, ...] = (2, 4, 8, 16)
ATMO_WATER_SUB_SAMPLE_FACTORS: Tuple[int, ...] = (1, 2, 4, 8)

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
    (ATMO_ROW_ALTITUDE, "ALTITUDE  :"),
    (ATMO_ROW_SHD_STR, "SHD STR   :"),
    (ATMO_ROW_MOISTURE, "MOISTURE  :"),
    (ATMO_ROW_UPLIFT, "UPLIFT    :"),
    (ATMO_ROW_WATER, "WATER     :"),
    (ATMO_ROW_WATER_SUB, "WATER SUB :"),
    (ATMO_ROW_WATER_LVL, "WATER LVL :"),
    (ATMO_ROW_WAVE_SPD, "WAVE SPD  :"),
    (ATMO_ROW_FOAM_STR, "FOAM STR  :"),
    (ATMO_ROW_FOAM_WDT, "FOAM WDT  :"),
    (ATMO_ROW_SURF_FRQ, "SURF FRQ  :"),
    (ATMO_ROW_SWASH_WDT, "SWASH WDT :"),
    (ATMO_ROW_SWASH_STR, "SWASH STR :"),
    (ATMO_ROW_CLD_SURF, "CLD SURF  :"),
    (ATMO_ROW_ORBIT_SPD, "ORBIT SPD :"),
    (ATMO_ROW_TIME, "TIME/DAY  :"),
)


class RendererAtmosphere(BaseChunkRenderer):
    """Renders composite terrain with animated clouds, shadows, and waves."""

    def __init__(self, screen: pygame.Surface, state: StudioState) -> None:
        """Initializes chunk provider, lighting, cloud, and water engines."""
        pal_name, active_lut = state.active_palette
        self.provider: WorldChunkProvider = self._build_provider(
            state, active_lut
        )
        super().__init__(screen, ChunkManager(self.provider))

        self.atmosphere: AtmosphereOverlayManager = AtmosphereOverlayManager(
            state.active_lighting_profile
        )
        self.cloud_engine: CloudEngine = CloudEngine(
            state.active_atmosphere_profile
        )
        self.water_engine: WaterEngine = WaterEngine(
            state.active_atmosphere_profile
        )
        self._rgba_scaled_surf: pygame.Surface = pygame.Surface(
            (self.width, self.height), pygame.SRCALPHA
        )
        self._tile_rgba_cache: Dict[Tuple[int, int], pygame.Surface] = {}

        self._last_atmo_key: str = state.active_atmosphere_profile.profile_name
        self._last_lighting_key: str = (
            state.active_lighting_profile.profile_name
        )
        self._last_palette_name: str = pal_name
        self._last_net_enabled: bool = state.net_enabled
        self._last_tile_size: int = state.tile_size
        self._last_tile_stepping: bool = state.tile_stepping_enabled
        self._last_crust_budget: float = state.crust_budget
        self._last_relief_budget: float = state.relief_budget
        self._last_struct_sig: Tuple = self._compute_struct_signature(state)
        self._last_scale_sig: Tuple = self._compute_scale_signature(state)

    def update(self, state: StudioState, dt: float) -> None:
        """Advances solar clock, cloud drift, and ocean wave animation."""
        ap = state.active_atmosphere_profile
        if ap.profile_name != self._last_atmo_key:
            self.cloud_engine.set_profile(ap)
            self.water_engine.set_profile(ap)
            self._last_atmo_key = ap.profile_name

        lp = state.active_lighting_profile
        if lp.profile_name != self._last_lighting_key:
            self.atmosphere.set_profile(lp)
            self._last_lighting_key = lp.profile_name

        clock = self.atmosphere.clock
        if abs(clock.day_cycle_duration - state.light_day_cycle) > 1e-4:
            clock.set_cycle_duration(state.light_day_cycle)
        if state.light_day_cycle <= 0.0:
            state.light_orbit_scale = 0.0
        if state.light_time_dirty:
            clock.set_normalized_time(state.light_time_ratio)
            state.light_time_dirty = False

        clock.time_scale = state.light_orbit_scale
        clock.is_paused = state.light_orbit_scale <= 0.0
        self.atmosphere.update(dt)

        if not clock.is_paused and state.light_day_cycle > 0.0:
            state.light_time_ratio = clock.normalized_time
            deg_step = (
                360.0 * dt * state.light_orbit_scale / state.light_day_cycle
            )
            state.light_azimuth_deg = (
                state.light_azimuth_deg - deg_step
            ) % 360.0

        if state.atmo_clouds_enabled or state.atmo_shadows_enabled:
            self.cloud_engine.update(
                dt, state.atmo_wind_speed, state.atmo_wind_angle_deg
            )
        if state.atmo_water_enabled:
            self.water_engine.update(dt, wave_speed=state.atmo_wave_speed)

    def render(self, state: StudioState, fps: float) -> None:
        """Executes terrain, water, lightmap+shadows, clouds, and HUD."""
        self._sync_provider_state(state)
        self._render_chunks_pipeline(state, self.provider)
        self._render_atmosphere_stack(state)

        self._draw_hud(state, fps)
        self.draw_studio_footer(
            active_mode=6,
            extra_ctrl="[WASD]: Pan",
        )

    def _render_atmosphere_stack(self, state: StudioState) -> None:
        """Evaluates water, unified lightmap+shadows, and cloud overlay."""
        tile_sz = state.tile_size if state.tile_stepping_enabled else 0
        sh_int = int(round(state.light_shadow_intensity))
        hl_int = int(round(state.light_highlight_intensity))

        gx, gy, elev, ox, oy, step, shift_x, shift_y = (
            self._sample_atmosphere_grid(state, tile_sz)
        )
        grid_h, grid_w = elev.shape
        ambient_rgb = self.atmosphere.get_ambient_rgb()

        cloud_frame = self.cloud_engine.evaluate(
            origin_x=ox,
            origin_y=oy,
            grid_w=grid_w,
            grid_h=grid_h,
            step=step,
            elevation_grid=elev,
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

        if state.atmo_water_enabled:
            is_native_1x = (
                tile_sz <= 1
                and not state.is_scrubbing
                and state.atmo_water_sub_sample == 1
            )
            if (
                tile_sz > 1
                or state.is_scrubbing
                or state.atmo_water_sub_sample == state.atmo_sub_sample
            ):
                water_elev = elev
                w_ox, w_oy, w_step = ox, oy, step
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
                    sub_sample=state.atmo_water_sub_sample,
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

            water_res = self.water_engine.evaluate(
                elevation_grid=water_elev,
                water_level=state.atmo_water_level,
                origin_x=w_ox,
                origin_y=w_oy,
                step=w_step,
                foam_width=state.atmo_foam_width,
                foam_strength=state.atmo_foam_strength,
                wave_freq=state.atmo_surf_freq,
                swash_width=state.atmo_swash_width,
                swash_strength=state.atmo_swash_strength,
                cloud_surf_boost=state.atmo_cloud_surf,
                cloud_noise=cloud_frame.raw_noise,
                use_tight_bbox=is_native_1x,
            )
            if water_res is not None:
                water_surf, wx0, wy0 = water_res
                if is_native_1x:
                    self.screen.blit(water_surf, (wx0, wy0))
                else:
                    self._blit_rgba_overlay(
                        water_surf, tile_sz, shift_x, shift_y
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
            cloud_shadow_mask=cloud_frame.shadow_mask,
        )

        if cloud_frame.surface is not None:
            self._blit_rgba_overlay(
                cloud_frame.surface, tile_sz, shift_x, shift_y
            )

    def _sample_atmosphere_grid(
        self,
        state: StudioState,
        tile_sz: int,
    ) -> Tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        float,
        float,
        float,
        int,
        int,
    ]:
        """Returns slopes, elevation, and alignment for scrub or chunks."""
        if state.is_scrubbing and self._last_scrub_field is not None:
            elev = self._last_scrub_field
            step = (
                float(tile_sz)
                if tile_sz > 1
                else float(config.SCRUB_SUB_SAMPLE_FACTOR)
            )
            gx_s, gy_s = self.atmosphere._compute_field_gradients(elev, step)
            if gx_s is None or gy_s is None:
                zeros = np.zeros_like(elev)
                gx_s, gy_s = zeros, zeros

            shift_x, shift_y = 0, 0
            if tile_sz > 1:
                _, _, shift_x, shift_y = self.atmosphere._compute_tile_snap(
                    state.cam_x, state.cam_y, self.width, self.height, tile_sz
                )
            return (
                gx_s,
                gy_s,
                elev,
                self._preview_origin_x,
                self._preview_origin_y,
                step,
                shift_x,
                shift_y,
            )

        fb_field = (
            self._last_scrub_field
            if (self._is_refining and self._last_scrub_field is not None)
            else None
        )
        return self.atmosphere.sample_overlay_state(
            target_surface=self.screen,
            focus_x=state.cam_x,
            focus_y=state.cam_y,
            chunk_manager=self.chunk_manager,
            sub_sample_override=state.atmo_sub_sample,
            tile_size=tile_sz,
            fallback_field=fb_field,
            fallback_origin=(self._preview_origin_x, self._preview_origin_y),
            fallback_step=self._preview_step_scale,
        )

    def _blit_rgba_overlay(
        self,
        compact_surf: pygame.Surface,
        tile_size: int,
        shift_x: int,
        shift_y: int,
    ) -> None:
        """Scales compact RGBA surface to screen and alpha-blits."""
        src_w, src_h = compact_surf.get_size()
        if src_w <= 1 or src_h <= 1:
            return

        if tile_size > 1:
            full_w = src_w * tile_size
            full_h = src_h * tile_size
            tile_surf = self._tile_rgba_cache.get((full_w, full_h))
            if tile_surf is None:
                if len(self._tile_rgba_cache) >= 4:
                    self._tile_rgba_cache.clear()
                tile_surf = pygame.Surface(
                    (full_w, full_h), pygame.SRCALPHA
                )
                self._tile_rgba_cache[(full_w, full_h)] = tile_surf

            pygame.transform.scale(compact_surf, (full_w, full_h), tile_surf)
            self.screen.blit(tile_surf, (-shift_x, -shift_y))
            return

        if (src_w, src_h) == (self.width, self.height):
            self.screen.blit(compact_surf, (0, 0))
            return

        pygame.transform.smoothscale(
            compact_surf, (self.width, self.height), self._rgba_scaled_surf
        )
        self.screen.blit(self._rgba_scaled_surf, (0, 0))

    def _resolve_world_source(
        self, state: StudioState
    ) -> Tuple[
        WorldProfile,
        int,
        Dict[str, NoiseProfile],
        str,
        str,
        str,
        Tuple[float, float, float, float, float, float],
        float,
    ]:
        """Resolves active Mode 4 live state or baseline world.yaml build."""
        if state.light_world_source_index == 0:
            return (
                state.active_world_profile,
                state.world_seed,
                state.working_noise_profiles,
                state.world_base_profile_key,
                state.world_macro_profile_key,
                state.world_crust_profile_key,
                (
                    state.world_base_offset_x,
                    state.world_base_offset_y,
                    state.world_macro_offset_x,
                    state.world_macro_offset_y,
                    state.world_crust_offset_x,
                    state.world_crust_offset_y,
                ),
                1.0,
            )

        idx = (state.light_world_source_index - 1) % len(state.world_keys)
        wp = state.world_profiles[state.world_keys[idx]]
        zoom_ratio, ox, oy = state.get_light_preset_transform(wp.profile_name)
        return (
            wp,
            wp.world_seed,
            state.default_noise_profiles,
            wp.base_noise_profile,
            wp.macro_noise_profile,
            wp.crust_noise_profile,
            (ox, oy, ox, oy, ox, oy),
            zoom_ratio,
        )

    def _compute_struct_signature(self, state: StudioState) -> Tuple:
        """Captures structural world identity excluding scale and offsets."""
        wp, seed, profiles, b_k, m_k, c_k, _, _ = self._resolve_world_source(
            state
        )
        layer_snaps = []
        for key in (b_k, m_k, c_k):
            prof = profiles.get(key)
            if prof is not None:
                layer_snaps.append((
                    key,
                    prof.noise_type,
                    prof.seed,
                    prof.octaves,
                    round(prof.decay, 4),
                    round(prof.lacunarity, 4),
                    prof.sub_sample_factor,
                ))
        return (
            state.light_world_source_index,
            wp.profile_name,
            state.formula.name,
            seed,
            tuple(layer_snaps),
        )

    def _compute_scale_signature(self, state: StudioState) -> Tuple:
        """Captures current layer scales and offsets for in-place sync."""
        _, _, profiles, b_k, m_k, c_k, offsets, zoom_r = (
            self._resolve_world_source(state)
        )
        scales = []
        for key in (b_k, m_k, c_k):
            prof = profiles.get(key)
            scales.append(round(prof.scale * zoom_r, 4) if prof else 0.0)
        return (tuple(scales), tuple(round(v, 4) for v in offsets))

    def _build_provider(
        self,
        state: StudioState,
        active_lut: NDArray[np.uint8],
    ) -> WorldChunkProvider:
        """Constructs gradient-enabled WorldChunkProvider for Mode 6."""
        wp, seed, profiles, b_k, m_k, c_k, offsets, zoom_r = (
            self._resolve_world_source(state)
        )
        provider = WorldChunkProvider(
            world_profile=wp,
            chunk_profile=state.active_chunk_profile,
            noise_profiles=profiles,
            strata_lut=active_lut,
            crust_budget=state.crust_budget,
            relief_budget=state.relief_budget,
            formula_override=state.formula,
            world_seed_override=seed,
            base_profile_key=b_k,
            macro_profile_key=m_k,
            crust_profile_key=c_k,
            net_enabled=state.net_enabled,
            net_intervals=state.net_intervals,
            net_bandwidth=state.net_bandwidth,
            tile_stepping_enabled=state.tile_stepping_enabled,
            tile_size=state.tile_size,
            compute_gradients=True,
        )
        b_p = profiles.get(b_k)
        m_p = profiles.get(m_k)
        c_p = profiles.get(c_k)
        provider.set_layer_scales(
            (b_p.scale * zoom_r) if b_p else 100.0,
            (m_p.scale * zoom_r) if m_p else 100.0,
            (c_p.scale * zoom_r) if c_p else 100.0,
        )
        provider.set_layer_offsets(*offsets)
        return provider

    def _sync_provider_state(self, state: StudioState) -> None:
        """Synchronizes world source, scales, offsets, visuals, and LUTs."""
        pal_name, active_lut = state.active_palette
        tile_changed = (
            state.tile_size != self._last_tile_size
            or state.tile_stepping_enabled != self._last_tile_stepping
        )
        net_changed = state.net_enabled != self._last_net_enabled
        palette_changed = pal_name != self._last_palette_name
        budget_changed = (
            abs(state.crust_budget - self._last_crust_budget) > 1e-4
            or abs(state.relief_budget - self._last_relief_budget) > 1e-4
        )

        struct_sig = self._compute_struct_signature(state)
        if struct_sig != self._last_struct_sig:
            self.provider = self._build_provider(state, active_lut)
            self.chunk_manager.set_provider(self.provider)
            self._invalidate_preview()
            self.atmosphere.clear_fallback_cache()
            self._last_struct_sig = struct_sig
            self._last_scale_sig = self._compute_scale_signature(state)
            self._last_palette_name = pal_name
            self._last_net_enabled = state.net_enabled
            self._last_tile_size = state.tile_size
            self._last_tile_stepping = state.tile_stepping_enabled
            self._last_crust_budget = state.crust_budget
            self._last_relief_budget = state.relief_budget
            return

        if budget_changed:
            self.provider.set_budget(state.crust_budget, state.relief_budget)
            self._last_crust_budget = state.crust_budget
            self._last_relief_budget = state.relief_budget
            if not state.is_scrubbing:
                self._mark_chunks_stale()

        scale_sig = self._compute_scale_signature(state)
        if scale_sig != self._last_scale_sig:
            _, _, profiles, b_k, m_k, c_k, offsets, zoom_r = (
                self._resolve_world_source(state)
            )
            b_p = profiles.get(b_k)
            m_p = profiles.get(m_k)
            c_p = profiles.get(c_k)
            self.provider.set_layer_scales(
                (b_p.scale * zoom_r) if b_p else 100.0,
                (m_p.scale * zoom_r) if m_p else 100.0,
                (c_p.scale * zoom_r) if c_p else 100.0,
            )
            self.provider.set_layer_offsets(*offsets)
            self._last_scale_sig = scale_sig
            if not state.is_scrubbing:
                self._mark_chunks_stale()

        if tile_changed or net_changed:
            self.provider.update_visual_settings(
                net_enabled=state.net_enabled,
                net_intervals=state.net_intervals,
                net_bandwidth=state.net_bandwidth,
                tile_stepping_enabled=state.tile_stepping_enabled,
                tile_size=state.tile_size,
            )
            self._last_net_enabled = state.net_enabled
            self._last_tile_size = state.tile_size
            self._last_tile_stepping = state.tile_stepping_enabled

        if palette_changed:
            self.provider.set_color_lut(active_lut)
            self._last_palette_name = pal_name

        needs_tile_regen = state.tile_stepping_enabled and (
            net_changed or (palette_changed and state.net_enabled)
        )
        if tile_changed or needs_tile_regen:
            self._invalidate_preview()
            self.atmosphere.clear_fallback_cache()
            self.chunk_manager.clear()
        elif net_changed or palette_changed:
            self._has_preview = False
            self.chunk_manager.rebake_all_surfaces(active_lut)

    def _draw_hud(self, state: StudioState, fps: float) -> None:
        """Renders atmosphere metadata card and Control Deck."""
        ap = state.active_atmosphere_profile
        pal_name, _ = state.active_palette

        step_tag = (
            f"ACTIVE ({state.tile_size}px)"
            if state.tile_stepping_enabled
            else "OFF (Smooth)"
        )
        net_tag = "ACTIVE" if state.net_enabled else "OFF"

        hud_lines: List[Tuple[str, Tuple[int, int, int]]] = [
            (
                f"MODE 6: ATMOSPHERE & OCEAN | TILE: {step_tag} | "
                f"NET: {net_tag}",
                config.COLOR_HUD_TEXT_ACTIVE,
            ),
            (
                f"ATMO  : {ap.profile_name} | "
                f"WORLD: {state.active_light_world_label}",
                config.COLOR_HUD_TEXT_NORMAL,
            ),
            (
                f"PALETTE: {pal_name} | "
                f"POS: ({state.cam_x:.1f}, {state.cam_y:.1f})",
                config.COLOR_HUD_TEXT_NORMAL,
            ),
            (
                f"CHUNKS : {len(self.chunk_manager.chunks)} | "
                f"FPS: {fps:.1f}",
                config.COLOR_HUD_TEXT_NORMAL,
            ),
        ]

        card1_h = self.draw_card(
            x=10,
            y=10,
            lines=hud_lines,
            bg_rgba=config.COLOR_HUD_CARD_2D,
            pad=8,
        )
        self._draw_atmo_control_deck(state, x=10, y=10 + card1_h + 6)

    def _draw_atmo_control_deck(
        self,
        state: StudioState,
        x: int,
        y: int,
    ) -> None:
        """Renders interactive atmosphere parameter table and hitboxes."""
        pad = 8
        line_h = self.font.get_linesize() + 2
        lbl_w = 110
        val_w = 195
        box_w = pad + lbl_w + val_w + pad
        box_h = pad + ((len(_ATMO_ROWS) + 1) * line_h) + pad

        bg_surf = self.get_translucent_card_surface(
            box_w, box_h, config.COLOR_HUD_CARD_2D
        )
        self.screen.blit(bg_surf, (x, y))
        pygame.draw.rect(
            self.screen,
            config.COLOR_SELECTION,
            (x, y, box_w, box_h),
            2,
        )

        hdr_surf = self.font.render(
            "ATMOSPHERE CONTROL DECK", True, config.COLOR_HUD_TEXT_ACTIVE
        )
        self.screen.blit(hdr_surf, (x + pad, y + pad))

        state.atmo_hitboxes.clear()
        for idx, (row_id, row_lbl) in enumerate(_ATMO_ROWS):
            ry = y + pad + ((idx + 1) * line_h)
            lbl_surf = self.font.render(
                row_lbl, True, config.COLOR_HUD_TEXT_NORMAL
            )
            self.screen.blit(lbl_surf, (x + pad, ry))

            cx = x + pad + lbl_w
            cell_rect = pygame.Rect(cx, ry - 1, val_w - 4, line_h - 1)
            state.atmo_hitboxes[row_id] = cell_rect

            is_focused = state.selected_atmo_row == row_id
            if is_focused:
                pygame.draw.rect(
                    self.screen,
                    config.COLOR_SELECTION,
                    cell_rect,
                    2,
                )

            val_str = self._format_atmo_value(state, row_id)
            val_col = (
                config.COLOR_INPUT_ACTIVE
                if is_focused
                else config.COLOR_HUD_TEXT_NORMAL
            )
            val_surf = self.font.render(val_str, True, val_col)
            self.screen.blit(val_surf, (cx + 4, ry))

    def _format_atmo_value(self, state: StudioState, row_id: int) -> str:
        """Formats display string for each Atmosphere Control Deck row."""
        if row_id == ATMO_ROW_PRESET:
            return f"[ {state.active_atmosphere_profile.profile_name} ]"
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
        if row_id == ATMO_ROW_ALTITUDE:
            return f"[ {state.atmo_altitude:.1f} px ]"
        if row_id == ATMO_ROW_SHD_STR:
            return f"[ {state.atmo_shadow_strength:.2f} ]"
        if row_id == ATMO_ROW_MOISTURE:
            return f"[ {state.atmo_moisture_weight:.2f} ]"
        if row_id == ATMO_ROW_UPLIFT:
            return f"[ {state.atmo_uplift_weight:.2f} ]"
        if row_id == ATMO_ROW_WATER:
            return "[ ON ]" if state.atmo_water_enabled else "[ OFF ]"
        if row_id == ATMO_ROW_WATER_SUB:
            return f"[ {state.atmo_water_sub_sample}x ]"
        if row_id == ATMO_ROW_WATER_LVL:
            return f"[ {state.atmo_water_level:.2f} ]"
        if row_id == ATMO_ROW_WAVE_SPD:
            return f"[ {state.atmo_wave_speed:.1f}x ]"
        if row_id == ATMO_ROW_FOAM_STR:
            return f"[ {state.atmo_foam_strength:.2f} ]"
        if row_id == ATMO_ROW_FOAM_WDT:
            return f"[ {state.atmo_foam_width:.3f} ]"
        if row_id == ATMO_ROW_SURF_FRQ:
            return f"[ {state.atmo_surf_freq:.0f} ]"
        if row_id == ATMO_ROW_SWASH_WDT:
            return f"[ {state.atmo_swash_width:.2f} ]"
        if row_id == ATMO_ROW_SWASH_STR:
            return f"[ {state.atmo_swash_strength:.2f} ]"
        if row_id == ATMO_ROW_CLD_SURF:
            return f"[ {state.atmo_cloud_surf:.2f} ]"
        if row_id == ATMO_ROW_ORBIT_SPD:
            if state.light_orbit_scale <= 0.0:
                return "[ PAUSED ]"
            return f"[ {state.light_orbit_scale:.1f}x ]"
        if row_id == ATMO_ROW_TIME:
            return f"[ {state.light_time_ratio:.2f} ]"
        return "[ - ]"

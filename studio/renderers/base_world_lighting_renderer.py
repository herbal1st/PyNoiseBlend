"""Shared world-streaming, solar-clock, and deck base for Modes 5-7."""

from typing import Callable, Dict, Optional, Tuple
import numpy as np
from numpy.typing import NDArray
import pygame
import config
from studio import theme
from studio.renderers.base_chunk_renderer import BaseChunkRenderer
from studio.state import StudioState
from utils.noise.noise_generator import NoiseProfile
from utils.resampler import bilinear_resample_2d
from world.chunks.chunk_manager import ChunkManager
from world.chunks.providers.world_chunk_provider import WorldChunkProvider
from world.chunks.world_profile import WorldProfile
from world.lighting.atmosphere_overlay import AtmosphereOverlayManager


class BaseWorldLightingRenderer(BaseChunkRenderer):
    """Unifies world syncing, solar orbit updates, and deck rendering."""

    def __init__(self, screen: pygame.Surface, state: StudioState) -> None:
        """Initializes gradient-enabled provider, chunks, and atmosphere."""
        pal_name, active_lut = state.active_palette
        self.provider: WorldChunkProvider = self._build_provider(
            state, active_lut
        )
        super().__init__(screen, ChunkManager(self.provider))

        lp = state.profiles.active_lighting
        self.atmosphere: AtmosphereOverlayManager = AtmosphereOverlayManager(
            lp
        )
        self._rgba_scaled_surf: pygame.Surface = pygame.Surface(
            (self.width, self.height), pygame.SRCALPHA
        )
        self._tile_rgba_cache: Dict[Tuple[int, int], pygame.Surface] = {}

        self._last_lighting_key: str = lp.profile_name
        self._last_palette_name: str = pal_name
        self._last_net_enabled: bool = state.net_enabled
        self._last_tile_size: int = state.tile_size
        self._last_tile_stepping: bool = state.tile_stepping_enabled
        self._last_chamfer_active: bool = state.is_chamfer_active
        self._last_chamfer_ratio: float = state.chamfer_ratio
        self._last_crust_budget: float = state.crust_budget
        self._last_relief_budget: float = state.relief_budget
        self._last_struct_sig: Tuple = self._compute_struct_signature(state)
        self._last_scale_sig: Tuple = self._compute_scale_signature(state)

    def _update_solar_clock(self, state: StudioState, dt: float) -> None:
        """Advances solar orbit clock and synchronizes lighting preset."""
        lp = state.profiles.active_lighting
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

    def _sample_overlay_grid(
        self,
        state: StudioState,
        tile_sz: int,
        sub_sample: int,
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
            sub_sample_override=sub_sample,
            tile_size=tile_sz,
            fallback_field=fb_field,
            fallback_origin=(self._preview_origin_x, self._preview_origin_y),
            fallback_step=self._preview_step_scale,
        )

    def _sample_lighting_and_cloud_grids(
        self,
        state: StudioState,
        tile_sz: int,
    ) -> Tuple[
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        NDArray[np.float32],
        float,
        float,
        float,
        int,
        int,
    ]:
        """Samples lightmap slopes at light_sub_sample and clouds separately."""
        gx, gy, elev_lm, ox_lm, oy_lm, step_lm, shift_x, shift_y = (
            self._sample_overlay_grid(state, tile_sz, state.light_sub_sample)
        )
        if (
            tile_sz > 1
            or state.is_scrubbing
            or state.atmo_sub_sample == state.light_sub_sample
        ):
            return (
                gx,
                gy,
                elev_lm,
                elev_lm,
                ox_lm,
                oy_lm,
                step_lm,
                shift_x,
                shift_y,
            )

        fb_field = (
            self._last_scrub_field
            if (self._is_refining and self._last_scrub_field is not None)
            else None
        )
        elev_cld = self.atmosphere.sample_water_elevation(
            target_surface=self.screen,
            focus_x=state.cam_x,
            focus_y=state.cam_y,
            chunk_manager=self.chunk_manager,
            sub_sample=state.atmo_sub_sample,
            fallback_field=fb_field,
            fallback_origin=(self._preview_origin_x, self._preview_origin_y),
            fallback_step=self._preview_step_scale,
        )
        ox_cld = state.cam_x - (float(self.width) / 2.0)
        oy_cld = state.cam_y - (float(self.height) / 2.0)
        step_cld = float(max(1, self.width - 1)) / float(
            max(1, elev_cld.shape[1] - 1)
        )
        return (
            gx,
            gy,
            elev_lm,
            elev_cld,
            ox_cld,
            oy_cld,
            step_cld,
            shift_x,
            shift_y,
        )

    @staticmethod
    def _align_shadow_mask(
        shadow_mask: Optional[NDArray[np.float32]],
        gx: NDArray[np.float32],
    ) -> Optional[NDArray[np.float32]]:
        """Resamples cloud shadow mask when lightmap and cloud grids differ."""
        if shadow_mask is None or shadow_mask.shape == gx.shape:
            return shadow_mask
        return bilinear_resample_2d(shadow_mask, gx.shape[0], gx.shape[1])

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

    def _draw_control_deck(
        self,
        title: str,
        rows: Tuple[Tuple[int, str], ...],
        selected_row: int,
        hitboxes: Dict[int, pygame.Rect],
        format_value: Callable[[int], str],
        x: int,
        y: int,
    ) -> None:
        """Renders interactive parameter deck table and records hitboxes."""
        pad = 8
        line_h = self.font.get_linesize() + 2
        lbl_w = 110
        max_val_w = max(
            (self.font.size(format_value(r_id))[0] for r_id, _ in rows),
            default=0,
        )
        val_w = max(195, max_val_w + 14)
        box_w = pad + lbl_w + val_w + pad
        box_h = pad + ((len(rows) + 1) * line_h) + pad

        bg_surf = self.get_translucent_card_surface(
            box_w, box_h, theme.COLOR_HUD_CARD_2D
        )
        self.screen.blit(bg_surf, (x, y))
        pygame.draw.rect(
            self.screen,
            theme.COLOR_SELECTION,
            (x, y, box_w, box_h),
            2,
        )

        hdr_surf = self.render_text(title, theme.COLOR_HUD_TEXT_ACTIVE)
        self.screen.blit(hdr_surf, (x + pad, y + pad))

        hitboxes.clear()
        for idx, (row_id, row_lbl) in enumerate(rows):
            ry = y + pad + ((idx + 1) * line_h)
            lbl_surf = self.render_text(row_lbl, theme.COLOR_HUD_TEXT_NORMAL)
            self.screen.blit(lbl_surf, (x + pad, ry))

            cx = x + pad + lbl_w
            cell_rect = pygame.Rect(cx, ry - 1, val_w - 4, line_h - 1)
            hitboxes[row_id] = cell_rect

            is_focused = selected_row == row_id
            if is_focused:
                pygame.draw.rect(
                    self.screen,
                    theme.COLOR_SELECTION,
                    cell_rect,
                    2,
                )

            val_str = format_value(row_id)
            val_col = (
                theme.COLOR_INPUT_ACTIVE
                if is_focused
                else theme.COLOR_HUD_TEXT_NORMAL
            )
            val_surf = self.render_text(val_str, val_col)
            self.screen.blit(val_surf, (cx + 4, ry))

    def _resolve_world_source(
        self,
        state: StudioState,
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
                state.profiles.active_world,
                state.world_seed,
                state.profiles.working_noise,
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

        world_keys = state.profiles.world_keys
        idx = (state.light_world_source_index - 1) % len(world_keys)
        wp = state.profiles.world[world_keys[idx]]
        zoom_ratio, ox, oy = state.get_light_preset_transform(wp.profile_name)
        return (
            wp,
            wp.world_seed,
            state.profiles.default_noise,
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
        """Constructs gradient-enabled WorldChunkProvider for Modes 5-7."""
        wp, seed, profiles, b_k, m_k, c_k, offsets, zoom_r = (
            self._resolve_world_source(state)
        )
        provider = WorldChunkProvider(
            world_profile=wp,
            chunk_profile=state.profiles.active_chunk,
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
            net_line_width=state.net_line_width,
            tile_stepping_enabled=state.tile_stepping_enabled,
            tile_size=state.tile_size,
            compute_gradients=True,
            chamfer_enabled=state.is_chamfer_active,
            chamfer_ratio=state.chamfer_ratio,
            band_id_lut=state.active_band_id_lut,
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
        chamfer_active = state.is_chamfer_active
        tile_changed = (
            state.tile_size != self._last_tile_size
            or state.tile_stepping_enabled != self._last_tile_stepping
        )
        net_changed = state.net_enabled != self._last_net_enabled
        chamfer_changed = chamfer_active != self._last_chamfer_active
        ratio_changed = (
            abs(state.chamfer_ratio - self._last_chamfer_ratio) > 1e-4
        )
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
            self._last_chamfer_active = chamfer_active
            self._last_chamfer_ratio = state.chamfer_ratio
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

        if (
            tile_changed
            or net_changed
            or chamfer_changed
            or ratio_changed
            or palette_changed
        ):
            self.provider.update_visual_settings(
                net_enabled=state.net_enabled,
                net_intervals=state.net_intervals,
                net_line_width=state.net_line_width,
                tile_stepping_enabled=state.tile_stepping_enabled,
                tile_size=state.tile_size,
                chamfer_enabled=chamfer_active,
                chamfer_ratio=state.chamfer_ratio,
                band_id_lut=state.active_band_id_lut,
            )
            self._last_net_enabled = state.net_enabled
            self._last_tile_size = state.tile_size
            self._last_tile_stepping = state.tile_stepping_enabled
            self._last_chamfer_active = chamfer_active
            self._last_chamfer_ratio = state.chamfer_ratio

        if palette_changed:
            self.provider.set_color_lut(active_lut)
            self._last_palette_name = pal_name

        needs_tile_regen = state.tile_stepping_enabled and (
            net_changed
            or chamfer_changed
            or (palette_changed and (state.net_enabled or chamfer_active))
        )
        if tile_changed or needs_tile_regen:
            self._invalidate_preview()
            self.atmosphere.clear_fallback_cache()
            self.chunk_manager.clear()
        elif ratio_changed and not state.is_scrubbing:
            self._mark_chunks_stale()
        elif net_changed or palette_changed:
            self._has_preview = False
            self.chunk_manager.rebake_all_surfaces(active_lut)

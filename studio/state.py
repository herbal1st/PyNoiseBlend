"""Mutable runtime selections and studio tuning state machine."""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import numpy as np
from numpy.typing import NDArray
import pygame
import config
from core.formulas import FORMULA_CATALOG, PRESETS_2D, FormulaPreset, Preset2D
from studio.modal_controller import ModalController
from studio.profile_registry import ProfileRegistry
from studio.tuners.matrix_tuner import ROW_WORLD_SEED
from utils.noise.noise_generator import (
    NOISE_MAX_SCALE,
    NOISE_MIN_SCALE,
    NoiseProfile,
)
from world.atmosphere.atmosphere_profile import AtmosphereProfile
from world.ocean.ocean_profile import OceanProfile

_CRUST_BUDGET_MIN: float = 0.05
_CRUST_BUDGET_MAX: float = 0.95


@dataclass(slots=True)
class StudioState:
    """Coordinates shared formula, palette, camera, and viewport state."""

    profiles: ProfileRegistry = field(default_factory=ProfileRegistry)

    active_mode: int = config.DEFAULT_VIEW_MODE
    composite_index: int = 0
    preset_index_2d: int = 3
    selected_panel_index: int = 0

    selected_matrix_row: int = 1
    selected_matrix_col: int = 0

    crust_budget: float = config.CRUST_BUDGET
    relief_budget: float = config.RELIEF_BUDGET

    base_cycles: float = config.DEFAULT_BASE_CYCLES
    relief_cycles: float = config.DEFAULT_RELIEF_CYCLES
    crust_cycles: float = config.DEFAULT_CRUST_CYCLES

    base_offset_x: float = 0.0
    base_offset_y: float = 0.0
    relief_offset_x: float = 0.0
    relief_offset_y: float = 0.0
    crust_offset_x: float = 0.0
    crust_offset_y: float = 0.0

    noise_offset_x: float = 0.0
    noise_offset_y: float = 0.0

    world_base_offset_x: float = 0.0
    world_base_offset_y: float = 0.0
    world_macro_offset_x: float = 0.0
    world_macro_offset_y: float = 0.0
    world_crust_offset_x: float = 0.0
    world_crust_offset_y: float = 0.0

    world_seed: int = 101
    world_base_profile_key: str = "MICRO_SIMPLEX"
    world_macro_profile_key: str = "MID_VALUE"
    world_crust_profile_key: str = "MACRO_VALUE"

    is_editing_seed: bool = False
    seed_input_buffer: str = ""
    editing_seed_coord: Tuple[int, int] = (-1, -1)

    tile_stepping_enabled: bool = False
    tile_size: int = config.DEFAULT_TILE_SIZE
    net_enabled: bool = config.DEFAULT_NET_ENABLED
    net_intervals: float = config.DEFAULT_NET_INTERVALS
    net_line_width: float = config.DEFAULT_NET_LINE_WIDTH
    is_inverted: bool = False
    is_banded: bool = config.DEFAULT_BANDED_PALETTE
    chamfer_enabled: bool = config.DEFAULT_CHAMFER_ENABLED
    chamfer_ratio: float = config.DEFAULT_CHAMFER_RATIO
    is_warped: bool = False
    compute_gradients: bool = config.ENABLE_SLOPE_GRADIENTS

    cam_x: float = 0.0
    cam_y: float = 0.0

    needs_rebuild_1d: bool = True
    needs_rebuild_2d: bool = True
    needs_refine_chunks: bool = False
    is_scrubbing: bool = False
    scrub_timer: float = 0.0

    selected_light_row: int = 2
    light_azimuth_deg: float = 90.0
    light_altitude_deg: float = 10.0
    light_contrast: float = 135.0
    light_shadow_intensity: float = 170.0
    light_highlight_intensity: float = 120.0
    light_ambient_ratio: float = 0.25
    light_orbit_scale: float = 1.0
    light_day_cycle: float = 60.0
    light_time_ratio: float = 0.30
    light_exposure: float = 0.85
    light_sub_sample: int = 4
    light_time_dirty: bool = False
    light_world_source_index: int = 0
    light_preset_transforms: Dict[str, Tuple[float, float, float]] = field(
        default_factory=dict
    )
    light_hitboxes: Dict[int, pygame.Rect] = field(default_factory=dict)

    selected_atmo_row: int = 2
    atmo_clouds_enabled: bool = True
    atmo_shadows_enabled: bool = True
    atmo_sub_sample: int = 4
    atmo_cloud_scale: float = 380.0
    atmo_cloud_octaves: int = 2
    atmo_coverage: float = 0.36
    atmo_sharpness: float = 6.2
    atmo_opacity: float = 0.88
    atmo_self_shade: float = 0.72
    atmo_wind_speed: float = 28.0
    atmo_wind_angle_deg: float = 35.0
    atmo_wind_veer_rate: float = 12.0
    atmo_wind_change_rate: float = 0.08
    atmo_altitude: float = 85.0
    atmo_shadow_strength: float = 0.75
    atmo_moisture_weight: float = 0.22
    atmo_uplift_weight: float = 0.16
    atmo_hitboxes: Dict[int, pygame.Rect] = field(default_factory=dict)

    selected_ocean_row: int = 2
    ocean_clouds_preview: bool = False
    ocean_water_enabled: bool = True
    ocean_sea_shade: bool = False
    ocean_water_sub_sample: int = 2
    ocean_water_level: float = 0.15
    ocean_wave_speed: float = 2.2
    ocean_foam_strength: float = 0.70
    ocean_foam_width: float = 0.032
    ocean_surf_freq: float = 185.0
    ocean_swash_width: float = 0.38
    ocean_swash_strength: float = 0.55
    ocean_cloud_surf: float = 0.45
    ocean_hitboxes: Dict[int, pygame.Rect] = field(default_factory=dict)

    channel_hitboxes: Dict[int, pygame.Rect] = field(default_factory=dict)
    matrix_hitboxes: Dict[Tuple[int, int], pygame.Rect] = field(
        default_factory=dict
    )
    mode_hitboxes: Dict[int, pygame.Rect] = field(default_factory=dict)
    modal: ModalController = field(default_factory=ModalController)

    def __post_init__(self) -> None:
        """Applies startup world, lighting, atmosphere, and ocean presets."""
        wp = self.profiles.active_world
        self.world_seed = wp.world_seed
        self.world_base_profile_key = wp.base_noise_profile
        self.world_macro_profile_key = wp.macro_noise_profile
        self.world_crust_profile_key = wp.crust_noise_profile

        self.reset_lighting_tuning()
        self.apply_atmosphere_profile(self.profiles.active_atmosphere)
        self.apply_ocean_profile(self.profiles.active_ocean)

    @property
    def formula(self) -> FormulaPreset:
        """Returns the active 1D composite formula preset."""
        return FORMULA_CATALOG[self.composite_index]

    @property
    def preset_2d(self) -> Preset2D:
        """Returns the active 2D planar projection preset."""
        return PRESETS_2D[self.preset_index_2d]

    @property
    def active_palette(self) -> Tuple[str, NDArray[np.uint8]]:
        """Returns active palette name and contiguous (1024, 3) LUT array."""
        prof = self.profiles.active_strata
        if self.is_banded:
            lut = (
                prof.inverted_band_lut
                if self.is_inverted
                else prof.band_lut
            )
        else:
            lut = prof.inverted_lut if self.is_inverted else prof.color_lut

        tags = []
        if self.is_inverted:
            tags.append("INV")
        if self.is_banded:
            tags.append("BAND")

        prefix = f"[{'|'.join(tags)}] " if tags else ""
        return f"{prefix}{prof.profile_name}", lut

    @property
    def is_chamfer_active(self) -> bool:
        """Returns True when tile corner chamfering is active."""
        return (
            self.tile_stepping_enabled
            and self.chamfer_enabled
            and self.is_banded
            and not self.net_enabled
        )

    @property
    def active_band_id_lut(self) -> NDArray[np.uint8]:
        """Returns active 1,024-slot canonical band ID lookup table."""
        prof = self.profiles.active_strata
        return (
            prof.inverted_band_id_lut
            if self.is_inverted
            else prof.band_id_lut
        )

    @property
    def active_light_world_label(self) -> str:
        """Returns display label for the active Mode 5-7 world source."""
        if self.light_world_source_index == 0:
            if self.modal.active_save_name:
                return self.modal.active_save_name
            return "LIVE"
        idx = (self.light_world_source_index - 1) % len(
            self.profiles.world_keys
        )
        return self.profiles.world_keys[idx]

    def set_crust_budget(self, new_crust: float) -> None:
        """Updates crust and relief budget within safe clamping bounds."""
        clamped = max(
            _CRUST_BUDGET_MIN, min(_CRUST_BUDGET_MAX, new_crust)
        )
        self.crust_budget = round(clamped, 4)
        self.relief_budget = round(1.0 - self.crust_budget, 4)
        self.mark_scrubbing()

    def get_layer_profile_key(self, col: int) -> Optional[str]:
        """Returns the noise profile key bound to given layer column."""
        if col == 0:
            return self.world_base_profile_key
        if col == 1:
            return self.world_macro_profile_key
        if col == 2:
            return self.world_crust_profile_key
        return None

    def get_layer_profile(self, col: int) -> Optional[NoiseProfile]:
        """Returns the mutable working NoiseProfile for a layer column."""
        key = self.get_layer_profile_key(col)
        if key is not None and key in self.profiles.working_noise:
            return self.profiles.working_noise[key]
        return None

    def start_seed_editing(self, row: int, col: int) -> None:
        """Enters text typing mode for the specified seed cell."""
        self.is_editing_seed = True
        norm_col = 0 if row == ROW_WORLD_SEED else col
        self.editing_seed_coord = (row, norm_col)

        if row == ROW_WORLD_SEED:
            self.seed_input_buffer = str(self.world_seed)
            return

        prof = (
            self.get_layer_profile(norm_col)
            if self.active_mode == 4
            else self.profiles.active_noise
        )
        self.seed_input_buffer = str(prof.seed) if prof else "0"

    def commit_seed_editing(self) -> None:
        """Validates typed buffer, commits seed, and exits edit mode."""
        if not self.is_editing_seed:
            return

        try:
            val = int(self.seed_input_buffer) & 0xFFFFFFFF
        except ValueError:
            self.cancel_seed_editing()
            return

        row, col = self.editing_seed_coord
        if row == ROW_WORLD_SEED:
            self.world_seed = val
        else:
            prof = (
                self.get_layer_profile(col)
                if self.active_mode == 4
                else self.profiles.active_noise
            )
            if prof is not None:
                prof.seed = val

        self.cancel_seed_editing()
        self.mark_discrete_change()

    def cancel_seed_editing(self) -> None:
        """Aborts seed typing mode without modifying parameters."""
        self.is_editing_seed = False
        self.seed_input_buffer = ""
        self.editing_seed_coord = (-1, -1)

    def mark_scrubbing(self) -> None:
        """Engages coarse scrubbing mode and resets the settle timer."""
        self.is_scrubbing = True
        self.scrub_timer = config.SCRUB_SETTLE_DELAY
        self.needs_rebuild_1d = True
        self.needs_rebuild_2d = True

    def mark_discrete_change(self) -> None:
        """Cancels active scrubbing and marks viewports for crisp rebuild."""
        self.is_scrubbing = False
        self.scrub_timer = 0.0
        self.needs_rebuild_1d = True
        self.needs_rebuild_2d = True
        if self.active_mode == 6:
            self.save_atmosphere_to_working()
        elif self.active_mode == 7:
            self.save_ocean_to_working()

    def settle_scrubbing(self) -> None:
        """Immediately settles active scrubbing into full-detail rebuild."""
        if not self.is_scrubbing:
            return
        self.is_scrubbing = False
        self.scrub_timer = 0.0
        self.needs_rebuild_1d = True
        self.needs_rebuild_2d = True
        self.needs_refine_chunks = True
        if self.active_mode == 6:
            self.save_atmosphere_to_working()
        elif self.active_mode == 7:
            self.save_ocean_to_working()

    def tick_timers(self, dt: float) -> None:
        """Advances settle debounce and modal status toast timers."""
        self.modal.tick(dt)
        if not self.is_scrubbing:
            return
        self.scrub_timer -= dt
        if self.scrub_timer <= 0.0:
            self.settle_scrubbing()

    def reset_wave_channels(self, reset_all: bool) -> None:
        """Restores focused or all wave cycles and spatial offsets."""
        all_channels = reset_all or (self.selected_panel_index == 3)
        if all_channels or self.selected_panel_index == 0:
            self.base_cycles = config.DEFAULT_BASE_CYCLES
            self.base_offset_x = 0.0
            self.base_offset_y = 0.0
        if all_channels or self.selected_panel_index == 1:
            self.relief_cycles = config.DEFAULT_RELIEF_CYCLES
            self.relief_offset_x = 0.0
            self.relief_offset_y = 0.0
        if all_channels or self.selected_panel_index == 2:
            self.crust_cycles = config.DEFAULT_CRUST_CYCLES
            self.crust_offset_x = 0.0
            self.crust_offset_y = 0.0
        if all_channels:
            self.crust_budget = config.CRUST_BUDGET
            self.relief_budget = config.RELIEF_BUDGET
        self.mark_discrete_change()

    def cycle_formula_1d(self, direction: int) -> None:
        """Cycles 1D composite formula catalog and aligns 2D preset."""
        self.composite_index = (
            self.composite_index + direction
        ) % len(FORMULA_CATALOG)

        for idx, p in enumerate(PRESETS_2D):
            if p.composite_index == self.composite_index:
                self.preset_index_2d = idx
                break
        self.mark_discrete_change()

    def cycle_formula_2d(self, direction: int) -> None:
        """Cycles 2D planar presets and syncs 1D pointer when non-solo."""
        self.preset_index_2d = (
            self.preset_index_2d + direction
        ) % len(PRESETS_2D)

        target_comp = self.preset_2d.composite_index
        if target_comp >= 0:
            self.composite_index = target_comp
        self.mark_discrete_change()

    def cycle_noise_profile(self, direction: int) -> None:
        """Cycles active noise profile in Mode 3."""
        self.profiles.cycle_noise(direction)
        self.mark_discrete_change()

    def cycle_world_profile(self, direction: int) -> None:
        """Cycles active world noise build and updates layer keys."""
        self.profiles.cycle_world(direction)
        wp = self.profiles.active_world
        self.world_seed = wp.world_seed
        self.world_base_profile_key = wp.base_noise_profile
        self.world_macro_profile_key = wp.macro_noise_profile
        self.world_crust_profile_key = wp.crust_noise_profile
        self.mark_discrete_change()

    def cycle_lighting_profile(self, direction: int) -> None:
        """Cycles active solar lighting preset forward or backward."""
        self.profiles.cycle_lighting(direction)
        self.reset_lighting_tuning()

    def cycle_atmosphere_profile(self, direction: int) -> None:
        """Cycles active atmosphere preset, preserving tuned changes."""
        self.save_atmosphere_to_working()
        self.profiles.cycle_atmosphere(direction)
        self.apply_atmosphere_profile(self.profiles.active_atmosphere)
        self.mark_discrete_change()

    def cycle_ocean_profile(self, direction: int) -> None:
        """Cycles active ocean preset, preserving tuned changes."""
        self.save_ocean_to_working()
        self.profiles.cycle_ocean(direction)
        self.apply_ocean_profile(self.profiles.active_ocean)
        self.mark_discrete_change()

    def cycle_light_world_source(self, direction: int) -> None:
        """Cycles Mode 5-7 world source between Mode 4 and YAML builds."""
        total = 1 + len(self.profiles.world_keys)
        self.light_world_source_index = (
            self.light_world_source_index + direction
        ) % total
        self.mark_discrete_change()

    def reset_lighting_tuning(self) -> None:
        """Restores Mode 5 solar parameters from active lighting preset."""
        lp = self.profiles.active_lighting
        self.light_azimuth_deg = lp.start_azimuth_deg
        self.light_altitude_deg = lp.start_altitude_deg
        self.light_contrast = lp.terrain_steepness
        self.light_shadow_intensity = float(lp.shadow_intensity)
        self.light_highlight_intensity = float(lp.highlight_intensity)
        self.light_ambient_ratio = lp.ambient_ratio
        self.light_day_cycle = lp.day_cycle_duration
        self.light_orbit_scale = 0.0 if lp.day_cycle_duration <= 0.0 else 1.0
        self.light_time_ratio = lp.start_time_ratio
        self.light_exposure = lp.neutral_exposure
        self.light_sub_sample = lp.lightmap_sub_sample
        self.light_preset_transforms.clear()
        self.light_time_dirty = True

    def reset_atmosphere_tuning(self, reset_all: bool = False) -> None:
        """Restores active or all atmosphere presets from YAML baseline."""
        self.profiles.reset_atmosphere_profile(reset_all=reset_all)
        self.apply_atmosphere_profile(self.profiles.active_atmosphere)

    def reset_ocean_tuning(self, reset_all: bool = False) -> None:
        """Restores active or all ocean presets from YAML baseline."""
        self.profiles.reset_ocean_profile(reset_all=reset_all)
        self.apply_ocean_profile(self.profiles.active_ocean)

    def save_atmosphere_to_working(self) -> None:
        """Saves active runtime atmosphere state into working profile."""
        prof = self.profiles.active_atmosphere
        prof.clouds_enabled = self.atmo_clouds_enabled
        prof.cloud_shadows_enabled = self.atmo_shadows_enabled
        prof.cloud_sub_sample = self.atmo_sub_sample
        prof.cloud_scale = self.atmo_cloud_scale
        prof.cloud_octaves = self.atmo_cloud_octaves
        prof.cloud_coverage = self.atmo_coverage
        prof.cloud_sharpness = self.atmo_sharpness
        prof.cloud_opacity = self.atmo_opacity
        prof.cloud_self_shade = self.atmo_self_shade
        prof.wind_speed = self.atmo_wind_speed
        prof.wind_angle_deg = self.atmo_wind_angle_deg
        prof.wind_veer_rate = self.atmo_wind_veer_rate
        prof.wind_change_rate = self.atmo_wind_change_rate
        prof.cloud_altitude = self.atmo_altitude
        prof.cloud_shadow_strength = self.atmo_shadow_strength
        prof.moisture_weight = self.atmo_moisture_weight
        prof.uplift_weight = self.atmo_uplift_weight

    def apply_atmosphere_profile(self, ap: AtmosphereProfile) -> None:
        """Loads runtime atmosphere state from an AtmosphereProfile."""
        self.atmo_clouds_enabled = ap.clouds_enabled
        self.atmo_shadows_enabled = ap.cloud_shadows_enabled
        self.atmo_sub_sample = ap.cloud_sub_sample
        self.atmo_cloud_scale = ap.cloud_scale
        self.atmo_cloud_octaves = ap.cloud_octaves
        self.atmo_coverage = ap.cloud_coverage
        self.atmo_sharpness = ap.cloud_sharpness
        self.atmo_opacity = ap.cloud_opacity
        self.atmo_self_shade = ap.cloud_self_shade
        self.atmo_wind_speed = ap.wind_speed
        self.atmo_wind_angle_deg = ap.wind_angle_deg
        self.atmo_wind_veer_rate = ap.wind_veer_rate
        self.atmo_wind_change_rate = ap.wind_change_rate
        self.atmo_altitude = ap.cloud_altitude
        self.atmo_shadow_strength = ap.cloud_shadow_strength
        self.atmo_moisture_weight = ap.moisture_weight
        self.atmo_uplift_weight = ap.uplift_weight

    def save_ocean_to_working(self) -> None:
        """Saves active runtime ocean state into working profile."""
        prof = self.profiles.active_ocean
        prof.water_enabled = self.ocean_water_enabled
        prof.water_sub_sample = self.ocean_water_sub_sample
        prof.water_level = self.ocean_water_level
        prof.wave_speed = self.ocean_wave_speed
        prof.shore_foam_strength = self.ocean_foam_strength
        prof.shore_foam_width = self.ocean_foam_width
        prof.shore_wave_freq = self.ocean_surf_freq
        prof.shore_swash_width = self.ocean_swash_width
        prof.shore_swash_strength = self.ocean_swash_strength
        prof.cloud_surf_boost = self.ocean_cloud_surf

    def apply_ocean_profile(self, op: OceanProfile) -> None:
        """Loads runtime ocean state from an OceanProfile."""
        self.ocean_water_enabled = op.water_enabled
        self.ocean_water_sub_sample = op.water_sub_sample
        self.ocean_water_level = op.water_level
        self.ocean_wave_speed = op.wave_speed
        self.ocean_foam_strength = op.shore_foam_strength
        self.ocean_foam_width = op.shore_foam_width
        self.ocean_surf_freq = op.shore_wave_freq
        self.ocean_swash_width = op.shore_swash_width
        self.ocean_swash_strength = op.shore_swash_strength
        self.ocean_cloud_surf = op.cloud_surf_boost

    def get_light_preset_transform(
        self,
        preset_key: str,
    ) -> Tuple[float, float, float]:
        """Returns (zoom_ratio, offset_x, offset_y) for a Mode 5-7 preset."""
        return self.light_preset_transforms.get(preset_key, (1.0, 0.0, 0.0))

    def scale_light_preset(
        self,
        preset_key: str,
        factor: float,
    ) -> None:
        """Scales a Mode 5-7 world preset proportionally around camera."""
        wp = self.profiles.world.get(preset_key)
        if wp is None:
            return

        keys = [wp.base_noise_profile]
        if self.formula.uses_relief:
            keys.append(wp.macro_noise_profile)
        if self.formula.uses_crust:
            keys.append(wp.crust_noise_profile)

        old_ratio, off_x, off_y = self.get_light_preset_transform(
            preset_key
        )
        eff_scales = []
        for key in keys:
            prof = self.profiles.default_noise.get(key)
            if prof is not None and prof.scale > 0.0:
                eff_scales.append(prof.scale * old_ratio)

        if not eff_scales:
            return

        min_f = max(NOISE_MIN_SCALE / s for s in eff_scales)
        max_f = min(NOISE_MAX_SCALE / s for s in eff_scales)
        clamped_factor = (
            max(min_f, min(max_f, factor)) if min_f <= max_f else factor
        )
        new_ratio = old_ratio * clamped_factor
        if abs(new_ratio - old_ratio) <= 1e-7:
            return

        new_ox = self.cam_x - ((self.cam_x - off_x) * clamped_factor)
        new_oy = self.cam_y - ((self.cam_y - off_y) * clamped_factor)
        self.light_preset_transforms[preset_key] = (
            new_ratio,
            new_ox,
            new_oy,
        )

    def cycle_palette(self, direction: int) -> None:
        """Cycles active color palette forward or backward."""
        self.profiles.cycle_palette(direction)
        self.mark_discrete_change()

    def toggle_inversion(self) -> None:
        """Toggles color ramp inversion on and off."""
        self.is_inverted = not self.is_inverted
        self.mark_discrete_change()

    def toggle_banded_mode(self) -> None:
        """Toggles stepped strata color banding on and off."""
        self.is_banded = not self.is_banded
        self.mark_discrete_change()

    def toggle_chamfer_mode(self) -> None:
        """Toggles tile corner chamfering when tile stepping is active."""
        if not self.tile_stepping_enabled:
            return
        self.chamfer_enabled = not self.chamfer_enabled
        self.mark_discrete_change()

    def adjust_chamfer_ratio(self, delta: float) -> None:
        """Adjusts tile corner chamfer ratio within [0.01, 0.5] and scrubs."""
        clamped = max(0.01, min(0.5, self.chamfer_ratio + delta))
        if abs(clamped - self.chamfer_ratio) <= 1e-6:
            return
        self.chamfer_ratio = round(clamped, 5)
        if self.is_chamfer_active:
            self.mark_scrubbing()

    def toggle_perspective(self) -> None:
        """Toggles spatial perspective between standard/radial and warped."""
        self.is_warped = not self.is_warped
        self.mark_discrete_change()

    def toggle_net_mode(self) -> None:
        """Toggles isoline relief net display mode."""
        self.net_enabled = not self.net_enabled
        self.mark_discrete_change()

    def step_tile_size(self, direction: int) -> None:
        """Cycles tile stepping power-of-two sizes and toggles off at ends."""
        if direction > 0:
            if not self.tile_stepping_enabled:
                self.tile_stepping_enabled = True
                self.tile_size = config.MIN_TILE_SIZE
            else:
                next_sz = self.tile_size * 2
                if next_sz > config.MAX_TILE_SIZE:
                    self.tile_stepping_enabled = False
                else:
                    self.tile_size = next_sz
        else:
            if not self.tile_stepping_enabled:
                self.tile_stepping_enabled = True
                self.tile_size = config.MAX_TILE_SIZE
            else:
                next_sz = self.tile_size // 2
                if next_sz < config.MIN_TILE_SIZE:
                    self.tile_stepping_enabled = False
                else:
                    self.tile_size = next_sz
        self.mark_discrete_change()

    def sync_to_mode(self, mode: int) -> None:
        """Aligns active formulas and clears hitboxes on mode switch."""
        self.active_mode = mode
        self.channel_hitboxes.clear()
        self.matrix_hitboxes.clear()
        self.light_hitboxes.clear()
        self.atmo_hitboxes.clear()
        self.ocean_hitboxes.clear()
        self.cancel_seed_editing()

        if mode in (3, 4):
            self.selected_matrix_row = 1
            self.selected_matrix_col = 0
        elif mode == 5:
            self.selected_light_row = 2
        elif mode == 6:
            self.selected_atmo_row = 2
        elif mode == 7:
            self.selected_ocean_row = 2

        if mode in (5, 6, 7):
            self.light_time_dirty = True

        if mode == 1 and self.preset_2d.composite_index < 0:
            self.composite_index = 0
            for idx, p in enumerate(PRESETS_2D):
                if p.composite_index == 0:
                    self.preset_index_2d = idx
                    break
        self.mark_discrete_change()

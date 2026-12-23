"""Vectorized top-down coastal surf and shoreline foam engine."""

from typing import Optional, Tuple
import numpy as np
from numpy.typing import NDArray
import pygame

from world.ocean.ocean_profile import OceanProfile


class WaterEngine:
    """Synthesizes shoreline surf overlays from elevation depth."""

    def __init__(self, profile: OceanProfile) -> None:
        """Initializes ocean profile, animation timer, and RGBA buffer."""
        self.profile: OceanProfile = profile
        self._time: float = 0.0
        self._buf_shape: Tuple[int, int] = (0, 0)
        self._rgb_buf: Optional[NDArray[np.uint8]] = None
        self._alpha_buf: Optional[NDArray[np.uint8]] = None
        self._water_surf: Optional[pygame.Surface] = None

    def set_profile(self, profile: OceanProfile) -> None:
        """Updates active ocean preset parameters."""
        self.profile = profile

    def update(
        self,
        dt: float,
        wave_speed: Optional[float] = None,
    ) -> None:
        """Advances coastal surf animation clock."""
        if dt <= 0.0:
            return
        spd = wave_speed if wave_speed is not None else self.profile.wave_speed
        self._time += dt * spd

    def evaluate(
        self,
        elevation_grid: Optional[NDArray[np.float32]],
        water_level: float,
        origin_x: float = 0.0,
        origin_y: float = 0.0,
        step: float = 1.0,
        foam_width: Optional[float] = None,
        foam_strength: Optional[float] = None,
        wave_freq: Optional[float] = None,
        swash_width: Optional[float] = None,
        swash_strength: Optional[float] = None,
        cloud_surf_boost: Optional[float] = None,
        cloud_noise: Optional[NDArray[np.float32]] = None,
        use_tight_bbox: bool = False,
        is_inverted: bool = False,
    ) -> Optional[Tuple[pygame.Surface, int, int]]:
        """Evaluates shoreline surf foam into a tight RGBA surface."""
        if elevation_grid is None or water_level <= 0.001:
            return None

        grid_h, grid_w = elevation_grid.shape
        if grid_w < 2 or grid_h < 2:
            return None

        eff_w = max(
            0.001,
            foam_width
            if foam_width is not None
            else self.profile.shore_foam_width,
        )
        eff_boost = (
            cloud_surf_boost
            if cloud_surf_boost is not None
            else self.profile.cloud_surf_boost
        )
        has_cloud = cloud_noise is not None and eff_boost > 0.001
        max_w = eff_w * (1.0 + (eff_boost * 0.75)) if has_cloud else eff_w

        if is_inverted:
            depth = elevation_grid - (1.0 - water_level)
        else:
            depth = water_level - elevation_grid

        in_foam = (depth > 0.0) & (depth < max_w)
        if not np.any(in_foam):
            return None

        ys, xs = np.nonzero(in_foam)
        d_coast = depth[ys, xs]

        if has_cloud and cloud_noise is not None:
            c_val = self._sample_indexed_field(
                cloud_noise, ys, xs, grid_h, grid_w
            )
            storm_delta = (c_val - np.float32(0.5)) * np.float32(2.0)
            w_scale = np.clip(
                np.float32(1.0)
                + (storm_delta * np.float32(eff_boost * 0.75)),
                np.float32(0.20),
                np.float32(2.00),
            )
            w_local = np.float32(eff_w) * w_scale
            keep = d_coast < w_local
            if not np.any(keep):
                return None
            ys = ys[keep]
            xs = xs[keep]
            d_coast = d_coast[keep]
            w_local = w_local[keep]
            s_boost = np.clip(
                np.float32(1.0)
                + (storm_delta[keep] * np.float32(eff_boost * 0.65)),
                np.float32(0.25),
                np.float32(1.85),
            )
        else:
            w_local = np.float32(eff_w)
            s_boost = np.float32(1.0)

        self._ensure_buffers(grid_h, grid_w)
        assert self._rgb_buf is not None
        assert self._alpha_buf is not None
        assert self._water_surf is not None

        eff_foam = (
            foam_strength
            if foam_strength is not None
            else self.profile.shore_foam_strength
        )
        eff_freq = (
            wave_freq
            if wave_freq is not None
            else self.profile.shore_wave_freq
        )
        eff_swash_w = max(
            0.05,
            swash_width
            if swash_width is not None
            else self.profile.shore_swash_width,
        )
        eff_swash_s = (
            swash_strength
            if swash_strength is not None
            else self.profile.shore_swash_strength
        )

        wx = np.float32(origin_x) + (
            xs.astype(np.float32) * np.float32(step)
        )
        wy = np.float32(origin_y) + (
            ys.astype(np.float32) * np.float32(step)
        )
        wave_a = np.sin(
            (wx * np.float32(0.021))
            + (wy * np.float32(0.013))
            + np.float32(self._time * 0.35)
        )
        wave_b = np.cos(
            (wx * np.float32(-0.011))
            + (wy * np.float32(0.027))
            - np.float32(self._time * 0.22)
        )
        phase_off = (wave_a + wave_b) * np.float32(1.4)
        break_mod = np.clip(
            np.float32(0.68) + (np.float32(0.38) * (wave_a * wave_b)),
            np.float32(0.25),
            np.float32(1.0),
        )

        foam_band = np.clip(1.0 - (d_coast / w_local), 0.0, 1.0)
        surf_osc = np.sin(
            (d_coast * eff_freq) + (self._time * 2.4) + phase_off
        )
        crest_raw = (surf_osc * np.float32(0.5)) + np.float32(0.5)
        crest = (crest_raw * crest_raw) * break_mod

        swash_band = np.clip(
            1.0 - (d_coast / (w_local * np.float32(eff_swash_w))), 0.0, 1.0
        )
        swash_osc = np.sin(
            -(d_coast * eff_freq * np.float32(0.7))
            + (self._time * 2.4)
            + phase_off
            - np.float32(1.2)
        )
        swash_pulse = np.clip(
            (swash_osc * np.float32(0.5)) + np.float32(0.5), 0.0, 1.0
        )
        rollback = (
            (swash_band * swash_band)
            * (swash_pulse * swash_pulse)
            * break_mod
            * np.float32(eff_swash_s)
        )
        shore_fade = np.clip(
            d_coast / (w_local * np.float32(0.12)), 0.0, 1.0
        )

        foam = np.clip(
            np.maximum(crest * foam_band, rollback)
            * shore_fade
            * eff_foam
            * s_boost,
            0.0,
            1.0,
        )

        if use_tight_bbox:
            y0 = int(np.min(ys))
            y1 = int(np.max(ys)) + 1
            x0 = int(np.min(xs))
            x1 = int(np.max(xs)) + 1
        else:
            y0, y1, x0, x1 = 0, grid_h, 0, grid_w

        self._alpha_buf[y0:y1, x0:x1].fill(0)
        self._alpha_buf[ys, xs] = np.clip(
            foam * 220.0, 0.0, 255.0
        ).astype(np.uint8)
        self._rgb_buf[ys, xs, 0] = np.clip(
            215.0 + (foam * 40.0), 0.0, 255.0
        ).astype(np.uint8)
        self._rgb_buf[ys, xs, 1] = np.clip(
            235.0 + (foam * 20.0), 0.0, 255.0
        ).astype(np.uint8)
        self._rgb_buf[ys, xs, 2] = 255

        target_surf = (
            self._water_surf.subsurface((x0, y0, x1 - x0, y1 - y0))
            if use_tight_bbox
            else self._water_surf
        )
        rgb_view = pygame.surfarray.pixels3d(target_surf)
        alpha_view = pygame.surfarray.pixels_alpha(target_surf)
        try:
            rgb_view[:] = np.transpose(
                self._rgb_buf[y0:y1, x0:x1], (1, 0, 2)
            )
            alpha_view[:] = self._alpha_buf[y0:y1, x0:x1].T
        finally:
            del rgb_view
            del alpha_view

        return target_surf, x0, y0

    @staticmethod
    def _sample_indexed_field(
        field: NDArray[np.float32],
        ys: NDArray[np.intp],
        xs: NDArray[np.intp],
        grid_h: int,
        grid_w: int,
    ) -> NDArray[np.float32]:
        """Samples a coarse 2D field strictly at masked coastal indices."""
        fh, fw = field.shape
        scale_y = float(fh - 1) / float(max(1, grid_h - 1))
        scale_x = float(fw - 1) / float(max(1, grid_w - 1))
        iy = np.clip(
            np.rint(ys.astype(np.float32) * np.float32(scale_y)).astype(
                np.int32
            ),
            0,
            fh - 1,
        )
        ix = np.clip(
            np.rint(xs.astype(np.float32) * np.float32(scale_x)).astype(
                np.int32
            ),
            0,
            fw - 1,
        )
        return field[iy, ix]

    def _ensure_buffers(self, grid_h: int, grid_w: int) -> None:
        """Allocates persistent RGB, alpha, and native SRCALPHA surface."""
        if (grid_h, grid_w) == self._buf_shape:
            return
        self._buf_shape = (grid_h, grid_w)
        self._rgb_buf = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        self._alpha_buf = np.zeros((grid_h, grid_w), dtype=np.uint8)
        self._water_surf = pygame.Surface(
            (grid_w, grid_h), pygame.SRCALPHA
        )

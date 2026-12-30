"""Vectorized animated cloud, shadow, and self-shading engine."""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np
from numpy.typing import NDArray
import pygame

from utils.noise.value import ValueNoise
from utils.resampler import bilinear_resample_2d
from world.atmosphere.atmosphere_profile import AtmosphereProfile

_MAX_SHADOW_OFFSET: float = 180.0
_ZERO: np.float32 = np.float32(0.0)
_HALF: np.float32 = np.float32(0.5)
_ONE: np.float32 = np.float32(1.0)
_TWO: np.float32 = np.float32(2.0)
_THREE: np.float32 = np.float32(3.0)
_BYTE_MAX: np.float32 = np.float32(255.0)


@dataclass(frozen=True, slots=True)
class CloudFrame:
    """Container holding baked cloud surface, shadow mask, and noise."""

    surface: Optional[pygame.Surface]
    shadow_mask: Optional[NDArray[np.float32]]
    raw_noise: Optional[NDArray[np.float32]] = None


class CloudEngine:
    """Synthesizes animated clouds and sun-projected shadows in NumPy."""

    def __init__(self, profile: AtmosphereProfile) -> None:
        """Initializes noise generators, wind state, and buffers."""
        self.profile: AtmosphereProfile = profile
        self._cloud_noise: ValueNoise = ValueNoise(seed=4201)
        self._moisture_noise: ValueNoise = ValueNoise(
            seed=profile.moisture_seed
        )
        self._wind_offset_x: float = 0.0
        self._wind_offset_y: float = 0.0
        self._turb_offset: float = 0.0
        self._elapsed: float = 0.0

        self._buf_shape: Tuple[int, int] = (0, 0)
        self._rgb_buf: Optional[NDArray[np.uint8]] = None
        self._alpha_buf: Optional[NDArray[np.uint8]] = None
        self._shadow_buf: Optional[NDArray[np.float32]] = None
        self._cloud_surf: Optional[pygame.Surface] = None

    def set_profile(self, profile: AtmosphereProfile) -> None:
        """Updates active atmosphere preset and rebuilds moisture seed."""
        old_seed = self.profile.moisture_seed
        self.profile = profile
        if profile.moisture_seed != old_seed:
            self._moisture_noise = ValueNoise(seed=profile.moisture_seed)

    def update(
        self,
        dt: float,
        wind_speed: float,
        wind_angle_deg: float,
        wind_change_rate: Optional[float] = None,
    ) -> None:
        """Integrates multi-harmonic continuous wind veering and drift."""
        if dt <= 0.0:
            return
        self._elapsed += dt
        eff_chng = (
            wind_change_rate
            if wind_change_rate is not None
            else self.profile.wind_change_rate
        )

        if eff_chng > 0.001:
            t = self._elapsed * (eff_chng / 0.08)
            h1 = math.sin(t * 0.070)
            h2 = math.sin(t * 0.113)
            h3 = math.cos(t * 0.027)
            wander = (h1 * 24.0) + (h2 * 14.0) + (h3 * 32.0)
        else:
            wander = 0.0

        eff_rad = math.radians((wind_angle_deg + wander) % 360.0)
        self._wind_offset_x += math.cos(eff_rad) * wind_speed * dt
        self._wind_offset_y += math.sin(eff_rad) * wind_speed * dt
        self._turb_offset += self.profile.turbulence_speed * dt

    def evaluate(
        self,
        origin_x: float,
        origin_y: float,
        grid_w: int,
        grid_h: int,
        step: float,
        elevation_grid: Optional[NDArray[np.float32]],
        clouds_enabled: bool,
        shadows_enabled: bool,
        coverage: float,
        cloud_altitude: float,
        shadow_strength: float,
        azimuth_deg: float,
        altitude_deg: float,
        ambient_rgb: Tuple[int, int, int],
        cloud_scale: Optional[float] = None,
        cloud_octaves: Optional[int] = None,
        sharpness: Optional[float] = None,
        opacity: Optional[float] = None,
        self_shade: Optional[float] = None,
        moisture_weight: Optional[float] = None,
        uplift_weight: Optional[float] = None,
        need_raw_noise: bool = False,
    ) -> CloudFrame:
        """Evaluates padded clouds, slices shadows, and bakes RGBA."""
        if grid_w < 2 or grid_h < 2:
            return CloudFrame(surface=None, shadow_mask=None, raw_noise=None)

        if not clouds_enabled and not shadows_enabled:
            if not need_raw_noise:
                return CloudFrame(
                    surface=None, shadow_mask=None, raw_noise=None
                )
            eff_scale = (
                cloud_scale
                if cloud_scale is not None
                else self.profile.cloud_scale
            )
            eff_oct = (
                cloud_octaves
                if cloud_octaves is not None
                else self.profile.cloud_octaves
            )
            raw_only = self._sample_padded_cloud_noise(
                origin_x, origin_y, grid_w, grid_h, step, eff_scale, eff_oct
            )
            return CloudFrame(
                surface=None, shadow_mask=None, raw_noise=raw_only
            )

        self._ensure_buffers(grid_h, grid_w)
        assert self._shadow_buf is not None

        eff_scale = (
            cloud_scale
            if cloud_scale is not None
            else self.profile.cloud_scale
        )
        eff_oct = (
            cloud_octaves
            if cloud_octaves is not None
            else self.profile.cloud_octaves
        )
        eff_sharp = (
            sharpness
            if sharpness is not None
            else self.profile.cloud_sharpness
        )
        eff_opac = (
            opacity if opacity is not None else self.profile.cloud_opacity
        )
        eff_shade = (
            self_shade
            if self_shade is not None
            else self.profile.cloud_self_shade
        )
        eff_m_wt = (
            moisture_weight
            if moisture_weight is not None
            else self.profile.moisture_weight
        )
        eff_u_wt = (
            uplift_weight
            if uplift_weight is not None
            else self.profile.uplift_weight
        )

        f_dx, f_dy = self._compute_shadow_cell_shift(
            cloud_altitude, azimuth_deg, altitude_deg, step, shadows_enabled
        )
        if shadows_enabled:
            pad_l = max(0, int(math.ceil(f_dx)))
            pad_r = max(0, int(math.ceil(-f_dx))) + 1
            pad_t = max(0, int(math.ceil(f_dy)))
            pad_b = max(0, int(math.ceil(-f_dy))) + 1
        else:
            pad_l, pad_r, pad_t, pad_b = 0, 0, 0, 0

        padded_noise = self._sample_padded_cloud_noise(
            origin_x - (float(pad_l) * step),
            origin_y - (float(pad_t) * step),
            grid_w + pad_l + pad_r,
            grid_h + pad_t + pad_b,
            step,
            eff_scale,
            eff_oct,
        )

        bias = self._compute_climate_bias(
            origin_x,
            origin_y,
            grid_w,
            grid_h,
            step,
            elevation_grid,
            eff_m_wt,
            eff_u_wt,
        )
        thresh = 0.86 - (coverage * 0.54)

        raw_cloud = padded_noise[
            pad_t : pad_t + grid_h, pad_l : pad_l + grid_w
        ]
        density = self._apply_threshold(raw_cloud, bias, thresh, eff_sharp)

        shadow_mask: Optional[NDArray[np.float32]] = None
        if shadows_enabled and shadow_strength > 0.001:
            raw_shd = self._sample_subcell_shadow(
                padded_noise,
                float(pad_l) - f_dx,
                float(pad_t) - f_dy,
                grid_w,
                grid_h,
            )
            shd_density = self._apply_threshold(
                raw_shd, bias, thresh, eff_sharp
            )
            np.multiply(
                shd_density,
                np.float32(shadow_strength),
                out=self._shadow_buf,
            )
            shadow_mask = self._shadow_buf

        cloud_surf: Optional[pygame.Surface] = None
        if clouds_enabled and eff_opac > 0.001:
            thickness = self._compute_core_thickness(raw_cloud, bias, thresh)
            cloud_surf = self._bake_cloud_surface(
                density,
                thickness,
                azimuth_deg,
                altitude_deg,
                ambient_rgb,
                eff_opac,
                eff_shade,
            )

        return CloudFrame(
            surface=cloud_surf,
            shadow_mask=shadow_mask,
            raw_noise=raw_cloud,
        )

    def _ensure_buffers(self, grid_h: int, grid_w: int) -> None:
        """Allocates persistent RGB, alpha, shadow, and surface buffers."""
        if (grid_h, grid_w) == self._buf_shape:
            return
        self._buf_shape = (grid_h, grid_w)
        self._rgb_buf = np.zeros((grid_h, grid_w, 3), dtype=np.uint8)
        self._alpha_buf = np.zeros((grid_h, grid_w), dtype=np.uint8)
        self._shadow_buf = np.zeros((grid_h, grid_w), dtype=np.float32)
        self._cloud_surf = pygame.Surface(
            (grid_w, grid_h), pygame.SRCALPHA
        )

    @staticmethod
    def _compute_shadow_cell_shift(
        cloud_altitude: float,
        azimuth_deg: float,
        altitude_deg: float,
        step: float,
        shadows_enabled: bool,
    ) -> Tuple[float, float]:
        """Computes continuous sun-projected shadow shift in grid cells."""
        if not shadows_enabled or cloud_altitude <= 0.0:
            return 0.0, 0.0

        az_rad = math.radians(azimuth_deg)
        alt_rad = math.radians(max(5.0, min(89.5, altitude_deg)))
        cot_alt = math.cos(alt_rad) / max(0.08, math.sin(alt_rad))
        shift_px = min(_MAX_SHADOW_OFFSET, cloud_altitude * cot_alt)

        dx_px = -math.cos(az_rad) * shift_px
        dy_px = -math.sin(az_rad) * shift_px
        safe_step = max(1.0, step)
        return dx_px / safe_step, dy_px / safe_step

    @staticmethod
    def _sample_subcell_shadow(
        padded_noise: NDArray[np.float32],
        s_fx: float,
        s_fy: float,
        grid_w: int,
        grid_h: int,
    ) -> NDArray[np.float32]:
        """Bilinearly slices shadow noise at fractional cell offsets."""
        x_lo = int(math.floor(s_fx))
        y_lo = int(math.floor(s_fy))
        x_hi = x_lo + 1
        y_hi = y_lo + 1
        wx = np.float32(s_fx - float(x_lo))
        wy = np.float32(s_fy - float(y_lo))

        n00 = padded_noise[y_lo : y_lo + grid_h, x_lo : x_lo + grid_w]
        n10 = padded_noise[y_lo : y_lo + grid_h, x_hi : x_hi + grid_w]
        n01 = padded_noise[y_hi : y_hi + grid_h, x_lo : x_lo + grid_w]
        n11 = padded_noise[y_hi : y_hi + grid_h, x_hi : x_hi + grid_w]

        top = n00 + ((n10 - n00) * wx)
        bot = n01 + ((n11 - n01) * wx)
        return top + ((bot - top) * wy)

    def _sample_padded_cloud_noise(
        self,
        ox: float,
        oy: float,
        w: int,
        h: int,
        step: float,
        cloud_scale: float,
        cloud_octaves: int,
    ) -> NDArray[np.float32]:
        """Samples 1-3 octave ValueNoise with secondary morphing drift."""
        step_f = np.float32(step)
        wx = np.float32(ox) + (np.arange(w, dtype=np.float32) * step_f)
        wy = np.float32(oy) + (np.arange(h, dtype=np.float32) * step_f)
        xm, ym = np.meshgrid(wx, wy)

        inv_scale = np.float32(1.0 / max(10.0, cloud_scale))
        sx = (xm - np.float32(self._wind_offset_x)) * inv_scale
        sy = (ym - np.float32(self._wind_offset_y)) * inv_scale

        field = self._cloud_noise.evaluate(sx, sy)
        total_amp = np.float32(1.0)

        if cloud_octaves >= 2:
            t_shift = np.float32(self._turb_offset * 0.5) * inv_scale
            oct2_freq = np.float32(2.1)
            f2 = self._cloud_noise.evaluate(
                (sx * oct2_freq) + t_shift, (sy * oct2_freq) - t_shift
            )
            field = field + (f2 * _HALF)
            total_amp = np.float32(float(total_amp) + 0.5)

        if cloud_octaves >= 3:
            oct3_freq = np.float32(4.3)
            f3 = self._cloud_noise.evaluate(sx * oct3_freq, sy * oct3_freq)
            field = field + (f3 * np.float32(0.25))
            total_amp = np.float32(float(total_amp) + 0.25)

        norm = ((field / total_amp) + _ONE) * _HALF
        return np.clip(norm, _ZERO, _ONE)

    def _compute_climate_bias(
        self,
        origin_x: float,
        origin_y: float,
        grid_w: int,
        grid_h: int,
        step: float,
        elevation_grid: Optional[NDArray[np.float32]],
        moisture_weight: float,
        uplift_weight: float,
    ) -> NDArray[np.float32]:
        """Combines static regional moisture with smoothed terrain uplift."""
        step_f = np.float32(step)
        wx = np.float32(origin_x) + (
            np.arange(grid_w, dtype=np.float32) * step_f
        )
        wy = np.float32(origin_y) + (
            np.arange(grid_h, dtype=np.float32) * step_f
        )
        xm, ym = np.meshgrid(wx, wy)

        inv_m = np.float32(1.0 / max(100.0, self.profile.moisture_scale))
        m_raw = self._moisture_noise.evaluate(xm * inv_m, ym * inv_m)
        m_norm = (m_raw + _ONE) * _HALF
        bias = (m_norm - _HALF) * np.float32(moisture_weight)

        if elevation_grid is not None and uplift_weight > 0.0:
            smoothed = self._smooth_elevation_halo(elevation_grid)
            uplift = np.clip(
                (smoothed - np.float32(0.48)) * np.float32(1.8), _ZERO, _ONE
            )
            bias = bias + (uplift * np.float32(uplift_weight))

        return bias

    @staticmethod
    def _smooth_elevation_halo(
        elevation_grid: NDArray[np.float32],
    ) -> NDArray[np.float32]:
        """Block-averages and blurs elevation into a broad uplift halo."""
        grid_h, grid_w = elevation_grid.shape
        stride = max(2, min(8, grid_w // 4, grid_h // 4))
        bh = grid_h // stride
        bw = grid_w // stride
        if bh < 3 or bw < 3:
            return elevation_grid

        trimmed = elevation_grid[: bh * stride, : bw * stride]
        coarse = trimmed.reshape(bh, stride, bw, stride).mean(axis=(1, 3))
        coarse_f = coarse.astype(np.float32)
        inv_nine = np.float32(1.0 / 9.0)

        for _ in range(2):
            p = np.pad(coarse_f, 1, mode="edge")
            coarse_f = (
                p[:-2, :-2]
                + p[:-2, 1:-1]
                + p[:-2, 2:]
                + p[1:-1, :-2]
                + p[1:-1, 1:-1]
                + p[1:-1, 2:]
                + p[2:, :-2]
                + p[2:, 1:-1]
                + p[2:, 2:]
            ) * inv_nine

        return bilinear_resample_2d(coarse_f, grid_h, grid_w)

    @staticmethod
    def _apply_threshold(
        noise: NDArray[np.float32],
        bias: NDArray[np.float32],
        thresh: float,
        sharpness: float,
    ) -> NDArray[np.float32]:
        """Applies smoothstep condensation threshold to cloud density."""
        thresh_f = np.float32(thresh)
        sharp_f = np.float32(sharpness)
        t = np.clip((noise + bias - thresh_f) * sharp_f, _ZERO, _ONE)
        return t * t * (_THREE - (_TWO * t))

    @staticmethod
    def _compute_core_thickness(
        noise: NDArray[np.float32],
        bias: NDArray[np.float32],
        thresh: float,
    ) -> NDArray[np.float32]:
        """Computes smooth optical thickness for cloud core darkening."""
        thresh_f = np.float32(thresh)
        t = np.clip(
            (noise + bias - thresh_f) * np.float32(2.2), _ZERO, _ONE
        )
        return t * t * (_THREE - (_TWO * t))

    def _bake_cloud_surface(
        self,
        density: NDArray[np.float32],
        thickness: NDArray[np.float32],
        azimuth_deg: float,
        altitude_deg: float,
        ambient_rgb: Tuple[int, int, int],
        opacity: float,
        shade_str: float,
    ) -> pygame.Surface:
        """Computes 3D edge self-shading, core depth, and writes RGBA."""
        assert self._rgb_buf is not None
        assert self._alpha_buf is not None
        assert self._cloud_surf is not None

        gy_c, gx_c = np.gradient(density)
        az_rad = math.radians(azimuth_deg)
        alt_rad = math.radians(max(0.0, min(90.0, altitude_deg)))
        cos_alt = math.cos(alt_rad)
        lx = np.float32(math.cos(az_rad) * cos_alt)
        ly = np.float32(math.sin(az_rad) * cos_alt)

        slope_scale = np.float32(2.6 * shade_str)
        slope_lit = ((gx_c * lx) + (gy_c * ly)) * slope_scale
        core_atten = thickness * np.float32(0.42 * shade_str)
        illum = np.clip(
            np.float32(0.86) + slope_lit - core_atten,
            np.float32(0.24),
            _ONE,
        )

        amb_r, amb_g, amb_b = ambient_rgb
        tint_r = np.float32((255.0 * 0.45) + (float(amb_r) * 0.55))
        tint_g = np.float32((255.0 * 0.45) + (float(amb_g) * 0.55))
        tint_b = np.float32((255.0 * 0.45) + (float(amb_b) * 0.55))

        self._rgb_buf[:, :, 0] = np.clip(
            illum * tint_r, _ZERO, _BYTE_MAX
        ).astype(np.uint8)
        self._rgb_buf[:, :, 1] = np.clip(
            illum * tint_g, _ZERO, _BYTE_MAX
        ).astype(np.uint8)
        self._rgb_buf[:, :, 2] = np.clip(
            illum * tint_b, _ZERO, _BYTE_MAX
        ).astype(np.uint8)
        alpha = density * np.float32(255.0 * opacity)
        self._alpha_buf[:] = np.clip(alpha, _ZERO, _BYTE_MAX).astype(np.uint8)

        rgb_view = pygame.surfarray.pixels3d(self._cloud_surf)
        alpha_view = pygame.surfarray.pixels_alpha(self._cloud_surf)
        try:
            rgb_view[:] = np.transpose(self._rgb_buf, (1, 0, 2))
            alpha_view[:] = self._alpha_buf.T
        finally:
            del rgb_view
            del alpha_view

        return self._cloud_surf

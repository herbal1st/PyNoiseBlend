"""Computes a compact 3D solar hillshade and ambient RGB lightmap."""

import math
from typing import Optional, Tuple
import numpy as np
from numpy.typing import NDArray
import pygame

_ZERO: np.float32 = np.float32(0.0)
_ONE: np.float32 = np.float32(1.0)
_BYTE_MAX: np.float32 = np.float32(255.0)


class VectorizedHeightShadowEngine:
    """Generates a unified 2D RGB lightmap in persistent NumPy buffers."""

    _cached_dim: Tuple[int, int] = (0, 0)
    _lightmap_rgb: Optional[NDArray[np.uint8]] = None
    _illum_buffer: Optional[NDArray[np.float32]] = None
    _work_a: Optional[NDArray[np.float32]] = None
    _work_b: Optional[NDArray[np.float32]] = None
    _u8_work: Optional[NDArray[np.uint8]] = None
    _empty_surf: Optional[pygame.Surface] = None

    @classmethod
    def compute_unified_lightmap(
        cls,
        gx_matrix: NDArray[np.float32],
        gy_matrix: NDArray[np.float32],
        azimuth_deg: float,
        altitude_deg: float,
        steepness: float,
        ambient_ratio: float,
        shadow_intensity: int,
        highlight_intensity: int,
        ambient_rgb: Tuple[int, int, int],
        neutral_exposure: float = 0.85,
        cloud_shadow_mask: Optional[NDArray[np.float32]] = None,
    ) -> pygame.Surface:
        """Evaluates 3D solar dot-product shading and ambient tinting."""
        grid_h, grid_w = gx_matrix.shape
        if grid_h < 2 or grid_w < 2:
            if cls._empty_surf is None:
                cls._empty_surf = pygame.Surface((1, 1))
                cls._empty_surf.fill((255, 255, 255))
            return cls._empty_surf

        cls._ensure_buffers(grid_w, grid_h)
        assert cls._lightmap_rgb is not None
        assert cls._illum_buffer is not None
        assert cls._work_a is not None
        assert cls._work_b is not None
        assert cls._u8_work is not None

        work_a = cls._work_a
        work_b = cls._work_b
        illum_buf = cls._illum_buffer
        u8_work = cls._u8_work

        az_rad = math.radians(azimuth_deg)
        alt_rad = math.radians(max(0.0, min(90.0, altitude_deg)))
        cos_alt = math.cos(alt_rad)

        lx = np.float32(math.cos(az_rad) * cos_alt)
        ly = np.float32(math.sin(az_rad) * cos_alt)
        steep_f = np.float32(steepness)

        direct_weight = max(0.0, min(1.0, 1.0 - ambient_ratio))
        max_sh = np.float32((float(shadow_intensity) / 255.0) * direct_weight)
        max_hl = np.float32(
            (float(highlight_intensity) / 255.0) * direct_weight
        )

        np.multiply(gx_matrix, lx, out=work_a)
        np.multiply(gy_matrix, ly, out=work_b)
        np.add(work_a, work_b, out=work_a)
        np.multiply(work_a, steep_f, out=work_a)

        base_exp = max(0.50, min(1.00, float(neutral_exposure)))
        illum_buf.fill(base_exp)

        np.clip(work_a, _ZERO, _ONE, out=work_b)
        np.multiply(work_b, max_hl, out=work_b)
        np.add(illum_buf, work_b, out=illum_buf)

        np.negative(work_a, out=work_a)
        np.clip(work_a, _ZERO, _ONE, out=work_a)
        np.multiply(work_a, max_sh, out=work_a)
        np.subtract(illum_buf, work_a, out=illum_buf)

        if (
            cloud_shadow_mask is not None
            and cloud_shadow_mask.shape == (grid_h, grid_w)
        ):
            np.multiply(
                cloud_shadow_mask, np.float32(direct_weight), out=work_a
            )
            np.subtract(_ONE, work_a, out=work_a)
            np.multiply(illum_buf, work_a, out=illum_buf)

        np.clip(illum_buf, _ZERO, _ONE, out=illum_buf)

        amb_r, amb_g, amb_b = ambient_rgb
        if amb_r == 255 and amb_g == 255 and amb_b == 255:
            np.multiply(illum_buf, _BYTE_MAX, out=work_a)
            np.clip(work_a, _ZERO, _BYTE_MAX, out=work_a)
            np.copyto(u8_work, work_a, casting="unsafe")
            cls._lightmap_rgb[:] = u8_work[:, :, None]
        else:
            for ch, amb_val in ((0, amb_r), (1, amb_g), (2, amb_b)):
                np.multiply(illum_buf, np.float32(amb_val), out=work_a)
                np.clip(work_a, _ZERO, _BYTE_MAX, out=work_a)
                np.copyto(u8_work, work_a, casting="unsafe")
                cls._lightmap_rgb[:, :, ch] = u8_work

        return pygame.image.frombuffer(
            cls._lightmap_rgb, (grid_w, grid_h), "RGB"
        )

    @classmethod
    def _ensure_buffers(cls, grid_w: int, grid_h: int) -> None:
        """Allocates persistent RGB and float32 buffers on size change."""
        if (grid_w, grid_h) != cls._cached_dim:
            cls._cached_dim = (grid_w, grid_h)
            cls._lightmap_rgb = np.full(
                (grid_h, grid_w, 3), 255, dtype=np.uint8
            )
            cls._illum_buffer = np.ones(
                (grid_h, grid_w), dtype=np.float32
            )
            cls._work_a = np.empty((grid_h, grid_w), dtype=np.float32)
            cls._work_b = np.empty((grid_h, grid_w), dtype=np.float32)
            cls._u8_work = np.empty((grid_h, grid_w), dtype=np.uint8)

        if cls._empty_surf is None:
            cls._empty_surf = pygame.Surface((1, 1))
            cls._empty_surf.fill((255, 255, 255))

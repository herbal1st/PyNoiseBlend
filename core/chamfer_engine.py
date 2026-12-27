"""Vectorized tile corner chamfering engine using cached corner stamps."""

from typing import Dict, List, Tuple
import numpy as np
from numpy.typing import NDArray
import pygame

_CornerStamps = Tuple[pygame.Surface, pygame.Surface,
                      pygame.Surface, pygame.Surface]
_StampCacheKey = Tuple[int, int, int, int]
_STAMP_CACHE: Dict[_StampCacheKey, Tuple[_CornerStamps, ...]] = {}
_MAX_STAMP_CACHE: int = 32


def apply_tile_chamfers(
    surface: pygame.Surface,
    tile_heights: NDArray[np.float32],
    band_lut: NDArray[np.uint8],
    band_id_lut: NDArray[np.uint8],
    tile_size: int,
    chamfer_ratio: float,
    padded: bool = True,
) -> None:
    """Stamps triangular corner chamfers onto tiled surface in-place."""
    clamped_ratio = max(0.0, min(0.5, float(chamfer_ratio)))
    if tile_size < 2 or clamped_ratio <= 0.0:
        return

    raw_d = int(round(float(tile_size) * clamped_ratio))
    d = max(1, min(tile_size // 2, raw_d))

    indices = np.clip(tile_heights * 1023.0, 0, 1023).astype(np.int32)
    band_grid = band_id_lut[indices].astype(np.int32)
    if not padded:
        band_grid = np.pad(band_grid, 1, mode="edge")

    th = band_grid.shape[0] - 2
    tw = band_grid.shape[1] - 2
    if th <= 0 or tw <= 0:
        return

    center = band_grid[1 : th + 1, 1 : tw + 1]
    top = band_grid[0:th, 1 : tw + 1]
    bottom = band_grid[2 : th + 2, 1 : tw + 1]
    left = band_grid[1 : th + 1, 0:tw]
    right = band_grid[1 : th + 1, 2 : tw + 2]
    top_left = band_grid[0:th, 0:tw]
    top_right = band_grid[0:th, 2 : tw + 2]
    bottom_left = band_grid[2 : th + 2, 0:tw]
    bottom_right = band_grid[2 : th + 2, 2 : tw + 2]

    tl_mask = (
        (top == left)
        & (top != center)
        & ((center != top_left) | (top > center))
    )
    tr_mask = (
        (top == right)
        & (top != center)
        & ((center != top_right) | (top > center))
    )
    bl_mask = (
        (bottom == left)
        & (bottom != center)
        & ((center != bottom_left) | (bottom > center))
    )
    br_mask = (
        (bottom == right)
        & (bottom != center)
        & ((center != bottom_right) | (bottom > center))
    )

    stamps = _get_corner_stamps(band_lut, band_id_lut, tile_size, d)
    off_far = tile_size - d

    _draw_corner_patches(surface, tl_mask, top, stamps, tile_size, off_far, 0)
    _draw_corner_patches(surface, tr_mask, top, stamps, tile_size, off_far, 1)
    _draw_corner_patches(
        surface, bl_mask, bottom, stamps, tile_size, off_far, 2
    )
    _draw_corner_patches(
        surface, br_mask, bottom, stamps, tile_size, off_far, 3
    )


def _get_corner_stamps(
    band_lut: NDArray[np.uint8],
    band_id_lut: NDArray[np.uint8],
    tile_size: int,
    d: int,
) -> Tuple[_CornerStamps, ...]:
    """Pre-renders and caches 4 corner triangle stamps per band ID."""
    cache_key: _StampCacheKey = (id(band_id_lut), id(band_lut), tile_size, d)
    cached = _STAMP_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if len(_STAMP_CACHE) >= _MAX_STAMP_CACHE:
        _STAMP_CACHE.clear()

    max_id = int(np.max(band_id_lut))
    d_f = float(d)
    pts_tl = [(0.0, 0.0), (d_f, 0.0), (0.0, d_f)]
    pts_tr = [(d_f, 0.0), (0.0, 0.0), (d_f, d_f)]
    pts_bl = [(0.0, d_f), (d_f, d_f), (0.0, 0.0)]
    pts_br = [(d_f, d_f), (0.0, d_f), (d_f, 0.0)]

    stamps_list: List[_CornerStamps] = []
    for bid in range(max_id + 1):
        matches = band_id_lut == bid
        if np.any(matches):
            slot = int(np.argmax(matches))
            r, g, b = band_lut[slot]
            color_rgba = (int(r), int(g), int(b), 255)
        else:
            color_rgba = (0, 0, 0, 255)

        s_tl = pygame.Surface((d, d), pygame.SRCALPHA)
        s_tr = pygame.Surface((d, d), pygame.SRCALPHA)
        s_bl = pygame.Surface((d, d), pygame.SRCALPHA)
        s_br = pygame.Surface((d, d), pygame.SRCALPHA)

        if d == 1:
            s_tl.fill(color_rgba)
            s_tr.fill(color_rgba)
            s_bl.fill(color_rgba)
            s_br.fill(color_rgba)
        else:
            pygame.draw.polygon(s_tl, color_rgba, pts_tl)
            pygame.draw.polygon(s_tr, color_rgba, pts_tr)
            pygame.draw.polygon(s_bl, color_rgba, pts_bl)
            pygame.draw.polygon(s_br, color_rgba, pts_br)

        stamps_list.append((s_tl, s_tr, s_bl, s_br))

    result = tuple(stamps_list)
    _STAMP_CACHE[cache_key] = result
    return result


def _draw_corner_patches(
    surface: pygame.Surface,
    mask: NDArray[np.bool_],
    neighbor_grid: NDArray[np.int32],
    stamps: Tuple[_CornerStamps, ...],
    tile_size: int,
    off_far: int,
    corner_idx: int,
) -> None:
    """Blits cached corner stamps onto surface for active mask cells."""
    lys, lxs = np.nonzero(mask)
    if len(lys) == 0:
        return

    is_right = corner_idx in (1, 3)
    is_bottom = corner_idx in (2, 3)
    num_stamps = len(stamps)

    for ly, lx in zip(lys.tolist(), lxs.tolist()):
        n_id = int(neighbor_grid[ly, lx])
        if not (0 <= n_id < num_stamps):
            continue

        stamp = stamps[n_id][corner_idx]
        tx = lx * tile_size
        ty = ly * tile_size
        px = tx + off_far if is_right else tx
        py = ty + off_far if is_bottom else ty
        surface.blit(stamp, (px, py))

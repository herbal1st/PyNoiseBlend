"""Vectorized tile corner chamfering engine using surfarray block masking."""

from typing import Dict, Tuple
import numpy as np
from numpy.typing import NDArray
import pygame

_TriMasks = Tuple[
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
    NDArray[np.bool_],
]
_TRI_CACHE: Dict[int, _TriMasks] = {}
_COLOR_CACHE: Dict[Tuple[int, int], NDArray[np.uint8]] = {}
_MAX_CACHE_ENTRIES: int = 32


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

    tri_tl, tri_tr, tri_bl, tri_br = _get_triangle_masks(d)
    id_colors = _get_band_colors(band_lut, band_id_lut)
    off_far = tile_size - d
    end_x = tw * tile_size
    end_y = th * tile_size

    surf_view = pygame.surfarray.pixels3d(surface)
    try:
        blocks = surf_view[:end_x, :end_y].reshape(
            tw, tile_size, th, tile_size, 3
        )
        top_xy = top.T
        bot_xy = bottom.T

        _apply_corner_mask(
            blocks[:, :d, :, :d, :], tl_mask.T, tri_tl, top_xy, id_colors
        )
        _apply_corner_mask(
            blocks[:, off_far:, :, :d, :],
            tr_mask.T,
            tri_tr,
            top_xy,
            id_colors,
        )
        _apply_corner_mask(
            blocks[:, :d, :, off_far:, :],
            bl_mask.T,
            tri_bl,
            bot_xy,
            id_colors,
        )
        _apply_corner_mask(
            blocks[:, off_far:, :, off_far:, :],
            br_mask.T,
            tri_br,
            bot_xy,
            id_colors,
        )
    finally:
        del surf_view


def _get_triangle_masks(d: int) -> _TriMasks:
    """Builds and caches 4 (d, d) boolean corner triangle masks."""
    cached = _TRI_CACHE.get(d)
    if cached is not None:
        return cached

    if len(_TRI_CACHE) >= _MAX_CACHE_ENTRIES:
        _TRI_CACHE.clear()

    coords = np.arange(d, dtype=np.int32)
    xs, ys = np.meshgrid(coords, coords, indexing="ij")
    tri_tl = (xs + ys) < d
    tri_tr = ys <= xs
    tri_bl = xs <= ys
    tri_br = (xs + ys) >= (d - 1)

    masks: _TriMasks = (tri_tl, tri_tr, tri_bl, tri_br)
    _TRI_CACHE[d] = masks
    return masks


def _get_band_colors(
    band_lut: NDArray[np.uint8],
    band_id_lut: NDArray[np.uint8],
) -> NDArray[np.uint8]:
    """Extracts and caches compact (max_id + 1, 3) RGB color lookup."""
    cache_key = (id(band_id_lut), id(band_lut))
    cached = _COLOR_CACHE.get(cache_key)
    if cached is not None:
        return cached

    if len(_COLOR_CACHE) >= _MAX_CACHE_ENTRIES:
        _COLOR_CACHE.clear()

    max_id = int(np.max(band_id_lut))
    colors = np.zeros((max_id + 1, 3), dtype=np.uint8)
    for bid in range(max_id + 1):
        matches = band_id_lut == bid
        if np.any(matches):
            slot = int(np.argmax(matches))
            colors[bid] = band_lut[slot]

    _COLOR_CACHE[cache_key] = colors
    return colors


def _apply_corner_mask(
    corner_view: NDArray[np.uint8],
    mask_xy: NDArray[np.bool_],
    tri_mask: NDArray[np.bool_],
    neighbor_xy: NDArray[np.int32],
    id_colors: NDArray[np.uint8],
) -> None:
    """Writes chamfer corner colors directly into 5D surface block view."""
    if not np.any(mask_xy):
        return

    colors_xy = id_colors[neighbor_xy]
    full_mask = mask_xy[:, None, :, None] & tri_mask[None, :, None, :]
    colors_bcast = np.broadcast_to(
        colors_xy[:, None, :, None, :], corner_view.shape
    )
    np.copyto(corner_view, colors_bcast, where=full_mask[:, :, :, :, None])

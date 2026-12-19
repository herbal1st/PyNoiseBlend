"""Extracts strided 2D slope and elevation matrices from ChunkManager."""

from dataclasses import dataclass
import math
from typing import Optional, Tuple
import numpy as np
from numpy.typing import NDArray

from world.chunks.chunk_manager import ChunkManager


@dataclass(frozen=True, slots=True)
class FallbackGradientGrid:
    """World-anchored coarse gradient and elevation fallback."""

    gx: NDArray[np.float32]
    gy: NDArray[np.float32]
    origin_x: float
    origin_y: float
    step_scale: float
    elev: Optional[NDArray[np.float32]] = None


class ViewportHeightSampler:
    """Samples chunk slopes and elevation into persistent buffers."""

    def __init__(self) -> None:
        """Initializes persistent gradient and elevation buffers."""
        self._target_shape: Tuple[int, int] = (0, 0)
        self._gx_buffer: NDArray[np.float32] = np.empty(
            (0, 0), dtype=np.float32
        )
        self._gy_buffer: NDArray[np.float32] = np.empty(
            (0, 0), dtype=np.float32
        )
        self._elev_buffer: NDArray[np.float32] = np.empty(
            (0, 0), dtype=np.float32
        )
        self._water_elev_shape: Tuple[int, int] = (0, 0)
        self._water_elev_buffer: NDArray[np.float32] = np.empty(
            (0, 0), dtype=np.float32
        )

    def sample_viewport_gradients(
        self,
        focus_x: float,
        focus_y: float,
        view_w: int,
        view_h: int,
        chunk_manager: ChunkManager,
        target_w: int,
        target_h: int,
        fallback: Optional[FallbackGradientGrid] = None,
    ) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Extracts 2D gx, gy slope matrices strided to lightmap size."""
        gx, gy, _ = self.sample_viewport_state(
            focus_x=focus_x,
            focus_y=focus_y,
            view_w=view_w,
            view_h=view_h,
            chunk_manager=chunk_manager,
            target_w=target_w,
            target_h=target_h,
            fallback=fallback,
            include_elev=False,
        )
        return gx, gy

    def sample_tile_gradients(
        self,
        snapped_ox: float,
        snapped_oy: float,
        view_w: int,
        view_h: int,
        chunk_manager: ChunkManager,
        tile_size: int,
        fallback: Optional[FallbackGradientGrid] = None,
    ) -> Tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Samples one gradient per visible tile at exact tile centroids."""
        gx, gy, _ = self.sample_tile_state(
            snapped_ox=snapped_ox,
            snapped_oy=snapped_oy,
            view_w=view_w,
            view_h=view_h,
            chunk_manager=chunk_manager,
            tile_size=tile_size,
            fallback=fallback,
            include_elev=False,
        )
        return gx, gy

    def sample_viewport_state(
        self,
        focus_x: float,
        focus_y: float,
        view_w: int,
        view_h: int,
        chunk_manager: ChunkManager,
        target_w: int,
        target_h: int,
        fallback: Optional[FallbackGradientGrid] = None,
        include_elev: bool = True,
    ) -> Tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Extracts strided gx, gy, and optional elevation matrices."""
        origin_x = focus_x - (float(view_w) / 2.0)
        origin_y = focus_y - (float(view_h) / 2.0)

        sample_wx = np.floor(
            np.linspace(
                origin_x,
                origin_x + float(max(1, view_w - 1)),
                target_w,
            )
        ).astype(np.int32)
        sample_wy = np.floor(
            np.linspace(
                origin_y,
                origin_y + float(max(1, view_h - 1)),
                target_h,
            )
        ).astype(np.int32)

        return self._sample_at_world_coords(
            sample_wx, sample_wy, chunk_manager, fallback, include_elev
        )

    def sample_tile_state(
        self,
        snapped_ox: float,
        snapped_oy: float,
        view_w: int,
        view_h: int,
        chunk_manager: ChunkManager,
        tile_size: int,
        fallback: Optional[FallbackGradientGrid] = None,
        include_elev: bool = True,
    ) -> Tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Samples gradients and optional elevation at tile centroids."""
        cols = (view_w // tile_size) + 2
        rows = (view_h // tile_size) + 2
        t_f = float(tile_size)

        sample_wx = np.floor(
            snapped_ox + ((np.arange(cols, dtype=np.float32) + 0.5) * t_f)
        ).astype(np.int32)
        sample_wy = np.floor(
            snapped_oy + ((np.arange(rows, dtype=np.float32) + 0.5) * t_f)
        ).astype(np.int32)

        return self._sample_at_world_coords(
            sample_wx, sample_wy, chunk_manager, fallback, include_elev
        )

    def sample_viewport_elevation(
        self,
        focus_x: float,
        focus_y: float,
        view_w: int,
        view_h: int,
        chunk_manager: ChunkManager,
        target_w: int,
        target_h: int,
        fallback: Optional[FallbackGradientGrid] = None,
    ) -> NDArray[np.float32]:
        """Extracts elevation-only matrix into dedicated water buffer."""
        origin_x = focus_x - (float(view_w) / 2.0)
        origin_y = focus_y - (float(view_h) / 2.0)

        sample_wx = np.floor(
            np.linspace(
                origin_x,
                origin_x + float(max(1, view_w - 1)),
                target_w,
            )
        ).astype(np.int32)
        sample_wy = np.floor(
            np.linspace(
                origin_y,
                origin_y + float(max(1, view_h - 1)),
                target_h,
            )
        ).astype(np.int32)

        self._ensure_water_buffer(target_h, target_w)
        if target_w <= 0 or target_h <= 0:
            return self._water_elev_buffer

        c_sz = chunk_manager.chunk_size
        min_cx = math.floor(float(sample_wx[0]) / float(c_sz))
        max_cx = math.floor(float(sample_wx[-1]) / float(c_sz))
        min_cy = math.floor(float(sample_wy[0]) / float(c_sz))
        max_cy = math.floor(float(sample_wy[-1]) / float(c_sz))

        for cy in range(min_cy, max_cy + 1):
            chk_wy = cy * c_sz
            y0 = int(np.searchsorted(sample_wy, chk_wy, side="left"))
            y1 = int(np.searchsorted(sample_wy, chk_wy + c_sz, side="left"))
            if y0 >= y1:
                continue

            sub_wy = sample_wy[y0:y1]
            ly = (sub_wy - chk_wy)[:, None]

            for cx in range(min_cx, max_cx + 1):
                chk_wx = cx * c_sz
                x0 = int(np.searchsorted(sample_wx, chk_wx, side="left"))
                x1 = int(
                    np.searchsorted(sample_wx, chk_wx + c_sz, side="left")
                )
                if x0 >= x1:
                    continue

                chunk = chunk_manager.chunks.get((cx, cy))
                if chunk is None:
                    self._fill_missing_water_slice(
                        x0, x1, y0, y1, sample_wx[x0:x1], sub_wy, fallback
                    )
                    continue

                lx = sample_wx[x0:x1] - chk_wx
                self._water_elev_buffer[y0:y1, x0:x1] = chunk.elevation[
                    ly, lx
                ]

        return self._water_elev_buffer

    def _sample_at_world_coords(
        self,
        sample_wx: NDArray[np.int32],
        sample_wy: NDArray[np.int32],
        chunk_manager: ChunkManager,
        fallback: Optional[FallbackGradientGrid] = None,
        include_elev: bool = False,
    ) -> Tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32]]:
        """Populates persistent buffers from chunks or fallback grid."""
        target_w = int(sample_wx.size)
        target_h = int(sample_wy.size)
        self._ensure_buffers(target_h, target_w)
        if target_w <= 0 or target_h <= 0:
            return self._gx_buffer, self._gy_buffer, self._elev_buffer

        c_sz = chunk_manager.chunk_size
        min_cx = math.floor(float(sample_wx[0]) / float(c_sz))
        max_cx = math.floor(float(sample_wx[-1]) / float(c_sz))
        min_cy = math.floor(float(sample_wy[0]) / float(c_sz))
        max_cy = math.floor(float(sample_wy[-1]) / float(c_sz))

        for cy in range(min_cy, max_cy + 1):
            chk_wy = cy * c_sz
            y0 = int(np.searchsorted(sample_wy, chk_wy, side="left"))
            y1 = int(np.searchsorted(sample_wy, chk_wy + c_sz, side="left"))
            if y0 >= y1:
                continue

            sub_wy = sample_wy[y0:y1]
            ly = (sub_wy - chk_wy)[:, None]

            for cx in range(min_cx, max_cx + 1):
                chk_wx = cx * c_sz
                x0 = int(np.searchsorted(sample_wx, chk_wx, side="left"))
                x1 = int(
                    np.searchsorted(sample_wx, chk_wx + c_sz, side="left")
                )
                if x0 >= x1:
                    continue

                chunk = chunk_manager.chunks.get((cx, cy))
                if chunk is None:
                    self._fill_missing_slice(
                        x0,
                        x1,
                        y0,
                        y1,
                        sample_wx[x0:x1],
                        sub_wy,
                        fallback,
                        include_elev,
                    )
                    continue

                lx = sample_wx[x0:x1] - chk_wx
                self._gx_buffer[y0:y1, x0:x1] = chunk.gx[ly, lx]
                self._gy_buffer[y0:y1, x0:x1] = chunk.gy[ly, lx]
                if include_elev:
                    self._elev_buffer[y0:y1, x0:x1] = chunk.elevation[ly, lx]

        return self._gx_buffer, self._gy_buffer, self._elev_buffer

    def _ensure_buffers(self, target_h: int, target_w: int) -> None:
        """Allocates persistent matrices when output size changes."""
        if (target_h, target_w) == self._target_shape:
            return
        self._target_shape = (target_h, target_w)
        self._gx_buffer = np.zeros((target_h, target_w), dtype=np.float32)
        self._gy_buffer = np.zeros((target_h, target_w), dtype=np.float32)
        self._elev_buffer = np.zeros((target_h, target_w), dtype=np.float32)

    def _fill_missing_slice(
        self,
        x0: int,
        x1: int,
        y0: int,
        y1: int,
        sub_wx: NDArray[np.int32],
        sub_wy: NDArray[np.int32],
        fallback: Optional[FallbackGradientGrid],
        include_elev: bool,
    ) -> None:
        """Fills an unloaded chunk region from fallback grid or zeros."""
        if fallback is None:
            self._gx_buffer[y0:y1, x0:x1] = 0.0
            self._gy_buffer[y0:y1, x0:x1] = 0.0
            if include_elev:
                self._elev_buffer[y0:y1, x0:x1] = 0.0
            return

        fb_h, fb_w = fallback.gx.shape
        if fb_h <= 0 or fb_w <= 0:
            self._gx_buffer[y0:y1, x0:x1] = 0.0
            self._gy_buffer[y0:y1, x0:x1] = 0.0
            if include_elev:
                self._elev_buffer[y0:y1, x0:x1] = 0.0
            return

        inv_step = np.float32(1.0 / max(1e-4, fallback.step_scale))
        ox = np.float32(fallback.origin_x)
        oy = np.float32(fallback.origin_y)
        fx = np.rint(
            (sub_wx.astype(np.float32) - ox) * inv_step
        ).astype(np.int32)
        fy = np.rint(
            (sub_wy.astype(np.float32) - oy) * inv_step
        ).astype(np.int32)

        vx = (fx >= 0) & (fx < fb_w)
        vy = (fy >= 0) & (fy < fb_h)
        if not (np.any(vx) and np.any(vy)):
            self._gx_buffer[y0:y1, x0:x1] = 0.0
            self._gy_buffer[y0:y1, x0:x1] = 0.0
            if include_elev:
                self._elev_buffer[y0:y1, x0:x1] = 0.0
            return

        if np.all(vx) and np.all(vy):
            self._gx_buffer[y0:y1, x0:x1] = fallback.gx[
                fy[:, None], fx[None, :]
            ]
            self._gy_buffer[y0:y1, x0:x1] = fallback.gy[
                fy[:, None], fx[None, :]
            ]
            if include_elev and fallback.elev is not None:
                self._elev_buffer[y0:y1, x0:x1] = fallback.elev[
                    fy[:, None], fx[None, :]
                ]
            elif include_elev:
                self._elev_buffer[y0:y1, x0:x1] = 0.0
            return

        self._gx_buffer[y0:y1, x0:x1] = 0.0
        self._gy_buffer[y0:y1, x0:x1] = 0.0
        if include_elev:
            self._elev_buffer[y0:y1, x0:x1] = 0.0

        x_idx = np.nonzero(vx)[0]
        y_idx = np.nonzero(vy)[0]
        xs = int(x_idx[0])
        xe = int(x_idx[-1]) + 1
        ys = int(y_idx[0])
        ye = int(y_idx[-1]) + 1

        ix = fx[xs:xe]
        iy = fy[ys:ye]
        dst_y = slice(y0 + ys, y0 + ye)
        dst_x = slice(x0 + xs, x0 + xe)
        self._gx_buffer[dst_y, dst_x] = fallback.gx[iy[:, None], ix[None, :]]
        self._gy_buffer[dst_y, dst_x] = fallback.gy[iy[:, None], ix[None, :]]
        if include_elev and fallback.elev is not None:
            self._elev_buffer[dst_y, dst_x] = fallback.elev[
                iy[:, None], ix[None, :]
            ]

    def _ensure_water_buffer(self, target_h: int, target_w: int) -> None:
        """Allocates dedicated elevation buffer for water sampling."""
        if (target_h, target_w) == self._water_elev_shape:
            return
        self._water_elev_shape = (target_h, target_w)
        self._water_elev_buffer = np.zeros(
            (target_h, target_w), dtype=np.float32
        )

    def _fill_missing_water_slice(
        self,
        x0: int,
        x1: int,
        y0: int,
        y1: int,
        sub_wx: NDArray[np.int32],
        sub_wy: NDArray[np.int32],
        fallback: Optional[FallbackGradientGrid],
    ) -> None:
        """Fills unloaded chunk elevation from fallback grid or zeros."""
        if fallback is None or fallback.elev is None:
            self._water_elev_buffer[y0:y1, x0:x1] = 0.0
            return

        fb_h, fb_w = fallback.elev.shape
        if fb_h <= 0 or fb_w <= 0:
            self._water_elev_buffer[y0:y1, x0:x1] = 0.0
            return

        inv_step = np.float32(1.0 / max(1e-4, fallback.step_scale))
        ox = np.float32(fallback.origin_x)
        oy = np.float32(fallback.origin_y)
        fx = np.rint(
            (sub_wx.astype(np.float32) - ox) * inv_step
        ).astype(np.int32)
        fy = np.rint(
            (sub_wy.astype(np.float32) - oy) * inv_step
        ).astype(np.int32)

        vx = (fx >= 0) & (fx < fb_w)
        vy = (fy >= 0) & (fy < fb_h)
        if not (np.any(vx) and np.any(vy)):
            self._water_elev_buffer[y0:y1, x0:x1] = 0.0
            return

        if np.all(vx) and np.all(vy):
            self._water_elev_buffer[y0:y1, x0:x1] = fallback.elev[
                fy[:, None], fx[None, :]
            ]
            return

        self._water_elev_buffer[y0:y1, x0:x1] = 0.0
        x_idx = np.nonzero(vx)[0]
        y_idx = np.nonzero(vy)[0]
        xs = int(x_idx[0])
        xe = int(x_idx[-1]) + 1
        ys = int(y_idx[0])
        ye = int(y_idx[-1]) + 1

        ix = fx[xs:xe]
        iy = fy[ys:ye]
        self._water_elev_buffer[y0 + ys : y0 + ye, x0 + xs : x0 + xe] = (
            fallback.elev[iy[:, None], ix[None, :]]
        )

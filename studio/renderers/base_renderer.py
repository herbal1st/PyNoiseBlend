"""Base rendering helpers and shared HUD card components."""

from typing import Dict, List, Optional, Tuple
import pygame
from studio import theme


class BaseRenderer:
    """Provides shared typography and padded HUD background blitting."""

    def __init__(self, screen: pygame.Surface) -> None:
        """Initializes typography resources and card surface cache."""
        self.screen: pygame.Surface = screen
        self.width: int = screen.get_width()
        self.height: int = screen.get_height()
        self.font: pygame.font.Font = pygame.font.SysFont(
            "monospace", 13, bold=True
        )
        self._card_bg_cache: Dict[
            Tuple[int, int, Tuple[int, int, int, int]], pygame.Surface
        ] = {}

    def get_translucent_card_surface(
        self,
        width: int,
        height: int,
        bg_rgba: Tuple[int, int, int, int],
    ) -> pygame.Surface:
        """Returns cached translucent surface for given size and RGBA."""
        key = (width, height, bg_rgba)
        cached = self._card_bg_cache.get(key)
        if cached is not None:
            return cached

        if len(self._card_bg_cache) >= 32:
            self._card_bg_cache.clear()

        bg_surf = pygame.Surface((width, height), pygame.SRCALPHA)
        bg_surf.fill(bg_rgba)
        self._card_bg_cache[key] = bg_surf
        return bg_surf

    def draw_card(
        self,
        x: int,
        y: int,
        lines: List[Tuple[str, Tuple[int, int, int]]],
        bg_rgba: Tuple[int, int, int, int],
        pad: int = 8,
        border_color: Optional[Tuple[int, int, int]] = None,
        border_width: int = 2,
    ) -> int:
        """Renders dynamic auto-sizing card and returns its total height."""
        rendered = [
            self.font.render(text, True, color) for text, color in lines
        ]
        line_h = self.font.get_linesize()
        max_w = max(surf.get_width() for surf in rendered)

        box_w = max_w + (pad * 2)
        box_h = (len(rendered) * line_h) + (pad * 2)

        bg_surf = self.get_translucent_card_surface(box_w, box_h, bg_rgba)
        self.screen.blit(bg_surf, (x, y))

        if border_color is not None:
            pygame.draw.rect(
                self.screen,
                border_color,
                (x, y, box_w, box_h),
                border_width,
            )

        for idx, surf in enumerate(rendered):
            self.screen.blit(surf, (x + pad, y + pad + (idx * line_h)))

        return box_h

    def draw_studio_footer(
        self,
        active_mode: int = 1,
        extra_ctrl: str = "",
        mode_hitboxes: Optional[Dict[int, pygame.Rect]] = None,
    ) -> None:
        """Renders adaptive 2-line or 3-line studio controls dock."""
        pad = 6
        line_gap = 4
        line_h = self.font.get_linesize()

        segments = self._build_footer_segments(active_mode)
        nav_w = sum(surf.get_width() for surf, _, _ in segments)

        line2_str, line3_str = self._resolve_mode_control_lines(
            active_mode, extra_ctrl
        )
        surf_line2 = self.font.render(
            line2_str, True, theme.COLOR_HUD_TEXT_NORMAL
        )
        surf_line3 = (
            self.font.render(line3_str, True, theme.COLOR_HUD_TEXT_NORMAL)
            if line3_str
            else None
        )

        content_w = max(
            nav_w,
            surf_line2.get_width(),
            surf_line3.get_width() if surf_line3 else 0,
        )
        box_w = content_w + (pad * 2)

        num_lines = 3 if surf_line3 else 2
        box_h = (num_lines * line_h) + ((num_lines - 1) * line_gap) + (pad * 2)
        rx = 10
        ry = self.height - box_h - 10

        bg_surf = self.get_translucent_card_surface(
            box_w, box_h, theme.COLOR_HUD_CARD_2D
        )
        self.screen.blit(bg_surf, (rx, ry))

        self._draw_footer_nav_line(
            segments, rx + pad, ry + pad, line_h, mode_hitboxes
        )

        y2 = ry + pad + line_h + line_gap
        self.screen.blit(surf_line2, (rx + pad, y2))

        if surf_line3 is not None:
            y3 = y2 + line_h + line_gap
            self.screen.blit(surf_line3, (rx + pad, y3))

    def _build_footer_segments(
        self,
        active_mode: int,
    ) -> List[Tuple[pygame.Surface, int, bool]]:
        """Renders footer mode tags with mode IDs and active flag."""
        mode_tags = (
            ("[1] Wave Math", 1),
            ("[2] 2D Strata", 2),
            ("[3] Raw Noise", 3),
            ("[4] World Map", 4),
            ("[5] Lighting", 5),
            ("[6] Atmosphere", 6),
            ("[7] Ocean", 7),
        )
        prefix_surf = self.font.render(
            "STUDIO: ", True, theme.COLOR_HUD_TEXT_ACTIVE
        )
        pipe_surf = self.font.render(
            " | ", True, theme.COLOR_HUD_TEXT_MUTED
        )

        segments: List[Tuple[pygame.Surface, int, bool]] = [
            (prefix_surf, 0, False)
        ]
        for idx, (lbl, mid) in enumerate(mode_tags):
            if idx > 0:
                segments.append((pipe_surf, 0, False))
            is_active = mid == active_mode
            color = (
                theme.COLOR_HUD_TEXT_ACTIVE
                if is_active
                else theme.COLOR_HUD_TEXT_NORMAL
            )
            surf = self.font.render(lbl, True, color)
            segments.append((surf, mid, is_active))

        return segments

    def _resolve_mode_control_lines(
        self,
        active_mode: int,
        extra_ctrl: str,
    ) -> Tuple[str, str]:
        """Returns (line2_text, line3_text) cleanly formatted per mode."""
        if active_mode == 1:
            line2 = (
                "[1-7]: View | [F]: Formula | [SPACE]: Step | "
                "[C/I/G]: Palette | [N]: Net | [R]: Reset | "
                "[Ctrl+S/L]: Save/Load"
            )
            return line2, ""

        if active_mode == 2:
            line2 = (
                "[1-7]: View | [F]: Formula | [SPACE/T]: Tile/Chamfer | "
                "[C/I/G]: Palette | [P]: Persp | [N]: Net | [R]: Reset | "
                "[Ctrl+S/L]: Save/Load"
            )
            return line2, ""

        if active_mode == 3:
            line2 = (
                "[1-7]: View | [B]: Profile | [SPACE/T]: Tile/Chamfer | "
                "[C/I/G]: Palette | [N]: Net"
            )
            line3 = (
                "[WASD]: Pan | [BKSP/HOME]: Origin | "
                "[LMB/RMB/Wheel]: Nav/Zoom | [R]: Reset | "
                "[Click/Enter]: Seed | [Ctrl+S/L]: Save/Load"
            )
            return line2, line3

        if active_mode == 4:
            line2 = (
                "[1-7]: View | [TAB]: World | [F]: Formula | "
                "[SPACE/T]: Tile/Chamfer | [C/I/G]: Palette | [N]: Net"
            )
            line3 = (
                "[WASD]: Pan | [BKSP/HOME]: Origin | "
                "[LMB/RMB/Wheel]: Nav/Zoom (+SHIFT: Layer) | "
                "[R]: Reset | [Ctrl+S/L]: Save/Load"
            )
            return line2, line3

        if active_mode == 5:
            line2 = (
                "[1-7]: View | [TAB]: World | [B]: Light Preset | "
                "[SPACE/T]: Tile/Chamfer | [C/I/G]: Palette | [N]: Net"
            )
            line3 = (
                "[WASD]: Pan | [BKSP/HOME]: Origin | "
                "[LMB/RMB/Wheel]: Nav/Zoom | [R]: Reset | "
                "[Ctrl+S/L]: Save/Load"
            )
            return line2, line3

        if active_mode == 6:
            line2 = (
                "[1-7]: View | [TAB]: World | [B]: Atmo Preset | "
                "[SPACE/T]: Tile/Chamfer | [C/I/G]: Palette | [N]: Net"
            )
            line3 = (
                "[WASD]: Pan | [BKSP/HOME]: Origin | "
                "[LMB/RMB/Wheel]: Nav/Zoom | [R]: Reset | "
                "[Ctrl+S/L]: Save/Load"
            )
            return line2, line3

        if active_mode == 7:
            line2 = (
                "[1-7]: View | [TAB]: World | [B]: Ocean Preset | "
                "[SPACE/T]: Tile/Chamfer | [C/I/G]: Palette | [N]: Net"
            )
            line3 = (
                "[WASD]: Pan | [BKSP/HOME]: Origin | "
                "[LMB/RMB/Wheel]: Nav/Zoom | [R]: Reset | "
                "[Ctrl+S/L]: Save/Load"
            )
            return line2, line3

        return "[1-7]: View | [R]: Reset | [Ctrl+S/L]: Save/Load", ""

    def _draw_footer_nav_line(
        self,
        segments: List[Tuple[pygame.Surface, int, bool]],
        start_x: int,
        start_y: int,
        line_h: int,
        mode_hitboxes: Optional[Dict[int, pygame.Rect]] = None,
    ) -> None:
        """Blits mode segments, records hitboxes, and frames active tab."""
        if mode_hitboxes is not None:
            mode_hitboxes.clear()

        curr_x = start_x
        for surf, mid, is_active in segments:
            self.screen.blit(surf, (curr_x, start_y))
            rect = pygame.Rect(
                curr_x - 3,
                start_y - 1,
                surf.get_width() + 6,
                line_h + 2,
            )
            if mid > 0 and mode_hitboxes is not None:
                mode_hitboxes[mid] = rect
            if is_active:
                pygame.draw.rect(
                    self.screen,
                    theme.COLOR_SELECTION,
                    rect,
                    2,
                )
            curr_x += surf.get_width()

"""Centered Save/Load world modal, quick dock, and status toast."""

import time
from typing import Tuple
import pygame
from studio import theme
from studio.modal_controller import ModalController, VISIBLE_MODAL_ROWS
from studio.renderers.base_renderer import (
    get_translucent_surface,
    render_text_cached,
)

_MODAL_WIDTH: int = 560
_BTN_WIDTH: int = 128
_BTN_HEIGHT: int = 28
_DIMMER_RGBA: Tuple[int, int, int, int] = (0, 0, 0, 130)


def draw_save_load_dock(
    screen: pygame.Surface,
    font: pygame.font.Font,
    modal: ModalController,
    active_mode: int,
) -> None:
    """Renders compact top-right [ SAVE ] [ LOAD ] quick-access dock."""
    sw = screen.get_width()
    margin_x, margin_y = (20, 4) if active_mode == 1 else (10, 10)
    pad = 4
    gap = 6

    save_surf = render_text_cached(
        font, " SAVE ", theme.COLOR_HUD_TEXT_NORMAL
    )
    load_surf = render_text_cached(
        font, " LOAD ", theme.COLOR_HUD_TEXT_NORMAL
    )

    btn_h = font.get_linesize() + 6
    save_w = save_surf.get_width() + 10
    load_w = load_surf.get_width() + 10
    box_w = pad + save_w + gap + load_w + pad
    box_h = btn_h + (pad * 2)

    dx = sw - box_w - margin_x
    dy = margin_y

    card = get_translucent_surface(box_w, box_h, theme.COLOR_HUD_CARD_2D)
    screen.blit(card, (dx, dy))

    s_rect = pygame.Rect(dx + pad, dy + pad, save_w, btn_h)
    l_rect = pygame.Rect(dx + pad + save_w + gap, dy + pad, load_w, btn_h)
    modal.save_btn_rect = s_rect
    modal.load_btn_rect = l_rect

    pygame.draw.rect(screen, theme.COLOR_SELECTION, s_rect, 1)
    pygame.draw.rect(screen, theme.COLOR_SELECTION, l_rect, 1)

    screen.blit(save_surf, (s_rect.x + 5, s_rect.y + 3))
    screen.blit(load_surf, (l_rect.x + 5, l_rect.y + 3))


def draw_save_load_modal(
    screen: pygame.Surface,
    font: pygame.font.Font,
    modal: ModalController,
) -> None:
    """Renders centered Save/Load world modal and registers hitboxes."""
    sw, sh = screen.get_size()
    dimmer = get_translucent_surface(sw, sh, _DIMMER_RGBA)
    screen.blit(dimmer, (0, 0))

    pad = 16
    line_h = font.get_linesize() + 4
    in_h = line_h + 6
    list_h = VISIBLE_MODAL_ROWS * line_h
    has_input = modal.mode == "SAVE"

    box_w = _MODAL_WIDTH
    box_h = (
        pad
        + line_h
        + 8
        + list_h
        + (in_h + 14 if has_input else 0)
        + _BTN_HEIGHT
        + 16
        + (line_h * 2)
        + pad
    )
    mx = (sw - box_w) // 2
    my = (sh - box_h) // 2

    card = get_translucent_surface(box_w, box_h, theme.COLOR_HUD_CARD_2D)
    screen.blit(card, (mx, my))
    pygame.draw.rect(
        screen, theme.COLOR_SELECTION, (mx, my, box_w, box_h), 2
    )

    title = (
        "SAVE WORLD (saves/*.json)"
        if modal.mode == "SAVE"
        else "LOAD WORLD (saves/*.json)"
    )
    title_surf = render_text_cached(
        font, title, theme.COLOR_HUD_TEXT_ACTIVE
    )
    screen.blit(title_surf, (mx + pad, my + pad))

    list_x = mx + pad
    list_y = my + pad + line_h + 6
    list_w = box_w - (pad * 2)
    pygame.draw.rect(
        screen, (40, 45, 58), (list_x, list_y, list_w, list_h), 1
    )

    modal.row_hitboxes.clear()
    if not modal.files:
        empty_surf = render_text_cached(
            font,
            "  (No saved worlds in saves/)",
            theme.COLOR_HUD_TEXT_MUTED,
        )
        screen.blit(empty_surf, (list_x + 6, list_y + 8))
    else:
        end_idx = min(
            len(modal.files), modal.scroll_offset + VISIBLE_MODAL_ROWS
        )
        for row_i, file_idx in enumerate(
            range(modal.scroll_offset, end_idx)
        ):
            ry = list_y + (row_i * line_h)
            row_rect = pygame.Rect(list_x + 2, ry + 1, list_w - 4, line_h - 2)
            modal.row_hitboxes[file_idx] = row_rect

            is_sel = file_idx == modal.selected_idx
            if is_sel:
                pygame.draw.rect(
                    screen, theme.COLOR_SELECTION, row_rect, 2
                )

            name_col = (
                theme.COLOR_INPUT_ACTIVE
                if is_sel
                else theme.COLOR_HUD_TEXT_NORMAL
            )
            txt = f"  {modal.files[file_idx]}.json"
            txt_surf = render_text_cached(font, txt, name_col)
            screen.blit(txt_surf, (list_x + 6, ry + 2))

    curr_y = list_y + list_h + 10
    if has_input:
        lbl_surf = render_text_cached(
            font, "NAME:", theme.COLOR_HUD_TEXT_NORMAL
        )
        lbl_y = curr_y + ((in_h - lbl_surf.get_height()) // 2)
        screen.blit(lbl_surf, (mx + pad, lbl_y))

        in_x = mx + pad + lbl_surf.get_width() + 8
        in_w = box_w - (pad * 2) - lbl_surf.get_width() - 8
        in_rect = pygame.Rect(in_x, curr_y, in_w, in_h)
        pygame.draw.rect(screen, theme.COLOR_SELECTION, in_rect, 2)

        cursor = "_" if int(time.time() * 2) % 2 == 0 else " "
        buf_txt = f" {modal.input_buffer}{cursor}"
        buf_surf = render_text_cached(
            font, buf_txt, theme.COLOR_INPUT_ACTIVE
        )
        buf_y = curr_y + ((in_h - buf_surf.get_height()) // 2)
        screen.blit(buf_surf, (in_x + 4, buf_y))
        curr_y += in_h + 12

    action_lbl = "[ SAVE ]" if modal.mode == "SAVE" else "[ LOAD ]"
    btn_y = curr_y
    act_x = mx + pad
    can_x = mx + box_w - pad - _BTN_WIDTH

    modal.action_btn_rect = pygame.Rect(
        act_x, btn_y, _BTN_WIDTH, _BTN_HEIGHT
    )
    modal.cancel_btn_rect = pygame.Rect(
        can_x, btn_y, _BTN_WIDTH, _BTN_HEIGHT
    )

    _draw_modal_button(
        screen, font, modal.action_btn_rect, action_lbl, theme.COLOR_SELECTION
    )
    _draw_modal_button(
        screen, font, modal.cancel_btn_rect, "[ CANCEL ]", (110, 115, 130)
    )

    hint1_y = btn_y + _BTN_HEIGHT + 12
    hint2_y = hint1_y + line_h
    hint1 = "[UP/DOWN/Wheel]: Select | [Double-Click]: Confirm"
    hint2 = "[ENTER]: Confirm | [ESC]: Cancel"
    surf1 = render_text_cached(font, hint1, theme.COLOR_HUD_TEXT_MUTED)
    surf2 = render_text_cached(font, hint2, theme.COLOR_HUD_TEXT_MUTED)
    screen.blit(surf1, (mx + pad, hint1_y))
    screen.blit(surf2, (mx + pad, hint2_y))


def draw_status_toast(
    screen: pygame.Surface,
    font: pygame.font.Font,
    modal: ModalController,
) -> None:
    """Renders transient save/load confirmation banner at screen center."""
    if not modal.status_message:
        return

    txt_surf = render_text_cached(
        font, modal.status_message, theme.COLOR_HUD_TEXT_ACTIVE
    )
    pad_x = 18
    pad_y = 10
    box_w = txt_surf.get_width() + (pad_x * 2)
    box_h = txt_surf.get_height() + (pad_y * 2)
    bx = (screen.get_width() - box_w) // 2
    by = (screen.get_height() - box_h) // 2

    card = get_translucent_surface(box_w, box_h, theme.COLOR_HUD_CARD_2D)
    screen.blit(card, (bx, by))
    pygame.draw.rect(
        screen, theme.COLOR_SELECTION, (bx, by, box_w, box_h), 2
    )
    screen.blit(txt_surf, (bx + pad_x, by + pad_y))


def _draw_modal_button(
    screen: pygame.Surface,
    font: pygame.font.Font,
    rect: pygame.Rect,
    label: str,
    border_col: Tuple[int, int, int],
) -> None:
    """Draws a centered labeled action button inside the modal."""
    pygame.draw.rect(screen, border_col, rect, 2)
    lbl_surf = render_text_cached(
        font, label, theme.COLOR_HUD_TEXT_NORMAL
    )
    tx = rect.x + ((rect.width - lbl_surf.get_width()) // 2)
    ty = rect.y + ((rect.height - lbl_surf.get_height()) // 2)
    screen.blit(lbl_surf, (tx, ty))

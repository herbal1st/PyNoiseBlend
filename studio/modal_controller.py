"""Self-contained Save/Load modal state and event controller."""

from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING, Dict, List, Optional
import pygame
from world.world_serializer import (
    list_saves,
    load_world,
    sanitize_save_name,
    save_world,
)

if TYPE_CHECKING:
    from studio.state import StudioState

VISIBLE_MODAL_ROWS: int = 10
_DOUBLE_CLICK_WINDOW: float = 0.40
_MAX_SAVE_NAME_LEN: int = 24


@dataclass(slots=True)
class ModalController:
    """Manages Save/Load modal popup state, selection, and events."""

    mode: Optional[str] = None
    files: List[str] = field(default_factory=list)
    selected_idx: int = -1
    scroll_offset: int = 0
    input_buffer: str = ""
    row_hitboxes: Dict[int, pygame.Rect] = field(default_factory=dict)
    action_btn_rect: Optional[pygame.Rect] = None
    cancel_btn_rect: Optional[pygame.Rect] = None
    save_btn_rect: Optional[pygame.Rect] = None
    load_btn_rect: Optional[pygame.Rect] = None
    active_save_name: str = ""
    _last_click_idx: int = -1
    _last_click_time: float = 0.0
    status_message: str = ""
    status_timer: float = 0.0

    @property
    def is_open(self) -> bool:
        """Returns True when Save or Load modal overlay is active."""
        return self.mode is not None

    def open_save(self, state: "StudioState") -> None:
        """Opens Save World modal and refreshes available save files."""
        self.mode = "SAVE"
        self.files = list_saves()
        self.selected_idx = -1
        self.scroll_offset = 0
        default_stem = f"world_{state.world_seed}"
        self.input_buffer = default_stem[:_MAX_SAVE_NAME_LEN]
        self._reset_click_tracking()

    def open_load(self) -> None:
        """Opens Load World modal and selects newest save if present."""
        self.mode = "LOAD"
        self.files = list_saves()
        self.selected_idx = 0 if self.files else -1
        self.scroll_offset = 0
        self.input_buffer = ""
        self._reset_click_tracking()

    def close(self) -> None:
        """Closes active modal and clears hitboxes."""
        self.mode = None
        self.row_hitboxes.clear()
        self.action_btn_rect = None
        self.cancel_btn_rect = None
        self._reset_click_tracking()

    def set_status(self, message: str, duration: float = 2.5) -> None:
        """Sets transient confirmation toast message and timer."""
        self.status_message = message
        self.status_timer = duration

    def tick(self, dt: float) -> None:
        """Advances transient status toast countdown."""
        if self.status_timer <= 0.0:
            return
        self.status_timer = max(0.0, self.status_timer - dt)
        if self.status_timer <= 0.0:
            self.status_message = ""

    def handle_event(
        self,
        event: pygame.event.Event,
        state: "StudioState",
    ) -> bool:
        """Processes modal keyboard, mouse, and wheel events."""
        if event.type == pygame.KEYDOWN:
            return self._handle_key_down(event, state)
        if event.type == pygame.MOUSEWHEEL and event.y != 0:
            self._scroll_by(-event.y)
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self._handle_left_click(event.pos, state)
            return True
        return True

    def _handle_key_down(
        self,
        event: pygame.event.Event,
        state: "StudioState",
    ) -> bool:
        """Handles modal navigation, text entry, confirm, and cancel."""
        if event.key == pygame.K_ESCAPE:
            self.close()
            return True

        if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self._confirm_action(state)
            return True

        if event.key == pygame.K_UP:
            self._move_selection(-1)
            return True

        if event.key == pygame.K_DOWN:
            self._move_selection(1)
            return True

        if self.mode == "SAVE":
            if event.key == pygame.K_BACKSPACE:
                self.input_buffer = self.input_buffer[:-1]
            elif event.unicode and len(self.input_buffer) < _MAX_SAVE_NAME_LEN:
                ch = event.unicode
                if ch.isalnum() or ch in ("_", "-", " "):
                    self.input_buffer += ch

        return True

    def _handle_left_click(
        self,
        pos: tuple[int, int],
        state: "StudioState",
    ) -> None:
        """Handles row selection, double-click confirm, and buttons."""
        if (
            self.action_btn_rect is not None
            and self.action_btn_rect.collidepoint(pos)
        ):
            self._confirm_action(state)
            return

        if (
            self.cancel_btn_rect is not None
            and self.cancel_btn_rect.collidepoint(pos)
        ):
            self.close()
            return

        for idx, rect in self.row_hitboxes.items():
            if not rect.collidepoint(pos):
                continue

            now = time.monotonic()
            is_double = (
                idx == self._last_click_idx
                and (now - self._last_click_time) <= _DOUBLE_CLICK_WINDOW
            )
            self.selected_idx = idx
            if self.mode == "SAVE":
                self.input_buffer = self.files[idx]

            self._last_click_idx = idx
            self._last_click_time = now

            if is_double:
                self._confirm_action(state)
            return

    def _move_selection(self, delta: int) -> None:
        """Moves list selection up or down and adjusts scroll window."""
        if not self.files:
            return
        if self.selected_idx < 0:
            self.selected_idx = 0
        else:
            self.selected_idx = (self.selected_idx + delta) % len(self.files)

        if self.mode == "SAVE":
            self.input_buffer = self.files[self.selected_idx]

        self._ensure_selection_visible()

    def _scroll_by(self, delta: int) -> None:
        """Scrolls visible file window within valid bounds."""
        max_scroll = max(0, len(self.files) - VISIBLE_MODAL_ROWS)
        self.scroll_offset = max(
            0, min(max_scroll, self.scroll_offset + delta)
        )

    def _ensure_selection_visible(self) -> None:
        """Adjusts scroll_offset so selected_idx remains inside window."""
        if self.selected_idx < self.scroll_offset:
            self.scroll_offset = self.selected_idx
        elif self.selected_idx >= self.scroll_offset + VISIBLE_MODAL_ROWS:
            self.scroll_offset = (
                self.selected_idx - VISIBLE_MODAL_ROWS + 1
            )

    def _confirm_action(self, state: "StudioState") -> None:
        """Executes Save or Load based on active modal mode."""
        if self.mode == "SAVE":
            clean = sanitize_save_name(self.input_buffer)
            if not clean:
                self.set_status("Save failed: enter a valid name.")
                return
            filename = save_world(clean, state)
            self.active_save_name = clean
            self.close()
            self.set_status(f"Saved: {filename}")
            return

        if self.mode == "LOAD":
            if not (0 <= self.selected_idx < len(self.files)):
                return
            target = self.files[self.selected_idx]
            filename = load_world(target, state)
            self.active_save_name = target
            self.close()
            self.set_status(f"Loaded: {filename}")

    def _reset_click_tracking(self) -> None:
        """Resets double-click state."""
        self._last_click_idx = -1
        self._last_click_time = 0.0

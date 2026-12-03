"""Collapsible right-side AI Lattice Assistant drawer for Graphite Implicit Studio."""

from __future__ import annotations

from html import escape
from typing import Any, Callable

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)
import trimesh

from graphite.ui.implicit_state import ImplicitStudioState
from graphite.ui.studio_assistant import (
    AssistantTurnResult,
    StudioAssistantController,
    summarize_state_for_prompt,
)


class _AssistantTurnWorker(QObject):
    """Background worker executing one conversational/BM25 turn off the UI thread."""

    finished = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        controller: StudioAssistantController,
        user_text: str,
        state_copy: ImplicitStudioState,
        cad_mesh: trimesh.Trimesh | None,
    ) -> None:
        super().__init__()
        self._controller = controller
        self._user_text = user_text
        self._state_copy = state_copy
        self._cad_mesh = cad_mesh

    @Slot()
    def run(self) -> None:
        try:
            turn = self._controller.handle_user_message(
                self._user_text,
                self._state_copy,
                self._cad_mesh,
            )
            self.finished.emit(turn)
        except Exception as exc:
            self.failed.emit(str(exc))


class StudioAssistantDrawer(QWidget):
    """Right-side conversational Lattice Assistant & BM25 Help drawer."""

    state_patch_requested = Signal(dict)
    generate_requested = Signal()
    busy_changed = Signal(bool, str)
    log_message = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        controller: StudioAssistantController | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller or StudioAssistantController()
        self._state_provider: Callable[[], tuple[ImplicitStudioState, trimesh.Trimesh | None]] | None = None
        self._thread: QThread | None = None
        self._worker: _AssistantTurnWorker | None = None
        self._messages_html: list[str] = []
        self._thinking_step = 0
        self._thinking_timer = QTimer(self)
        self._thinking_timer.setInterval(350)
        self._thinking_timer.timeout.connect(self._advance_thinking_dots)

        self._build_ui()
        self._refresh_status_pill()
        self._append_system_note(
            "Describe the part & lattice you want (e.g. shape, size, TPMS type, wall thickness), "
            "or ask any Studio question."
        )

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        # Header bar: status pill + Clear + Unload AI
        hdr = QHBoxLayout()
        hdr.setSpacing(4)
        self._lbl_status = QLabel("")
        self._lbl_status.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #334155; border-radius: 10px; "
            "padding: 3px 8px; font-size: 11px; font-weight: 600; color: #38bdf8;"
        )
        hdr.addWidget(self._lbl_status, 1)

        self._btn_clear = QPushButton("Clear")
        self._btn_clear.setToolTip("Clear chat history")
        self._btn_clear.clicked.connect(self.clear_chat)
        hdr.addWidget(self._btn_clear)

        self._btn_unload = QPushButton("Unload AI")
        self._btn_unload.setToolTip("Stop local llama-server.exe to free RAM/CPU")
        self._btn_unload.clicked.connect(lambda: self.pause_for_heavy_task("Manual unload"))
        hdr.addWidget(self._btn_unload)
        layout.addLayout(hdr)

        # Quick-start prompt chips
        chips_v = QVBoxLayout()
        chips_v.setSpacing(4)
        for prompt_text in (
            "15 mm Gyroid cylinder, 0.5 mm walls",
            "Graded osteochondral cube",
            "How does 4-way sizing work?",
        ):
            chip = QPushButton(prompt_text)
            chip.setStyleSheet(
                "QPushButton { text-align: left; background-color: #0f172a; border: 1px solid #1e293b; "
                "color: #cbd5e1; padding: 4px 8px; font-size: 11px; }"
                "QPushButton:hover { border-color: #00f5d4; color: #f8fafc; }"
            )
            chip.clicked.connect(lambda _c=False, txt=prompt_text: self.send_message(txt))
            chips_v.addWidget(chip)
        layout.addLayout(chips_v)

        # Scrollable chat transcript
        self._chat_view = QTextBrowser()
        self._chat_view.setOpenExternalLinks(False)
        self._chat_view.setStyleSheet(
            "QTextBrowser { background-color: #05070b; border: 1px solid #1e293b; "
            "border-radius: 6px; padding: 6px; color: #e2e8f0; font-size: 12px; }"
        )
        layout.addWidget(self._chat_view, 1)

        # Confirm-first Generation Card (hidden until ready_to_generate=True)
        self._confirm_card = QFrame()
        self._confirm_card.setStyleSheet(
            "QFrame { background-color: #0f172a; border: 1px solid #00c4a7; border-radius: 6px; padding: 6px; }"
        )
        card_v = QVBoxLayout(self._confirm_card)
        card_v.setContentsMargins(6, 6, 6, 6)
        card_v.setSpacing(5)

        card_hdr = QLabel("Ready to Generate Production Lattice")
        card_hdr.setStyleSheet("color: #00f5d4; font-weight: 700; font-size: 11px; border: none;")
        card_v.addWidget(card_hdr)

        self._lbl_confirm_summary = QLabel("")
        self._lbl_confirm_summary.setWordWrap(True)
        self._lbl_confirm_summary.setStyleSheet(
            "color: #cbd5e1; font-family: Consolas, monospace; font-size: 10px; border: none;"
        )
        card_v.addWidget(self._lbl_confirm_summary)

        self._btn_confirm_generate = QPushButton("Generate Production Lattice Now")
        self._btn_confirm_generate.setObjectName("primaryBtn")
        self._btn_confirm_generate.clicked.connect(self._on_confirm_generate_clicked)
        card_v.addWidget(self._btn_confirm_generate)

        self._confirm_card.setVisible(False)
        layout.addWidget(self._confirm_card)

        # Input row
        in_row = QHBoxLayout()
        in_row.setSpacing(6)
        self._input_edit = QLineEdit()
        self._input_edit.setPlaceholderText("Ask or describe your lattice...")
        self._input_edit.returnPressed.connect(self._on_send_clicked)
        in_row.addWidget(self._input_edit, 1)

        self._btn_send = QPushButton("Send")
        self._btn_send.setObjectName("accentBtn")
        self._btn_send.clicked.connect(self._on_send_clicked)
        in_row.addWidget(self._btn_send)
        layout.addLayout(in_row)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_state_provider(
        self,
        provider: Callable[[], tuple[ImplicitStudioState, trimesh.Trimesh | None]],
    ) -> None:
        self._state_provider = provider

    def clear_chat(self) -> None:
        self._controller.clear()
        self._messages_html.clear()
        self._chat_view.clear()
        self._confirm_card.setVisible(False)
        self._append_system_note("Conversation cleared.")
        self._refresh_status_pill()

    def pause_for_heavy_task(self, reason: str) -> None:
        self._stop_thinking_animation()
        was_running = self._controller.server.is_running()
        self._controller.server.stop()
        if was_running:
            self._lbl_status.setText("Paused for Simulation")
            self._lbl_status.setStyleSheet(
                "background-color: #0f172a; border: 1px solid #fbbf24; border-radius: 10px; "
                "padding: 3px 8px; font-size: 11px; font-weight: 600; color: #fbbf24;"
            )
            self._append_system_note(f"Paused local AI server ({reason}) to free CPU/RAM.")
            self.log_message.emit(f"AI Assistant unloaded ({reason}).")
        else:
            self._refresh_status_pill()

    def shutdown(self) -> None:
        self._stop_thinking_animation()
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1500)
        self._controller.server.stop()

    def send_message(self, text: str) -> None:
        msg = str(text or "").strip()
        if not msg:
            return
        if self._thread is not None and self._thread.isRunning():
            return
        if self._state_provider is None:
            return

        state, cad_mesh = self._state_provider()
        state_copy = ImplicitStudioState.from_recipe_dict(state.to_recipe_dict())

        self._append_user_message(msg)
        self._input_edit.clear()
        self._btn_send.setEnabled(False)
        self.busy_changed.emit(True, "AI Assistant thinking...")
        self._start_thinking_animation()

        self._thread = QThread(self)
        self._worker = _AssistantTurnWorker(self._controller, msg, state_copy, cad_mesh)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_turn_finished)
        self._worker.failed.connect(self._on_turn_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    def append_applied_summary(self, applied: dict[str, Any], warnings: list[str]) -> None:
        """Render applied parameter badges & warnings right beneath the assistant reply."""
        if applied:
            chips = ", ".join(f"{k}={v}" for k, v in applied.items())
            self._append_html(
                f"<div style='margin:2px 0 6px 0; padding:4px 6px; background:#0f172a; "
                f"border-left:3px solid #00f5d4; font-size:11px; color:#94a3b8;'>"
                f"<b style='color:#00f5d4;'>Applied:</b> {escape(chips)}</div>"
            )
        for w in warnings:
            self._append_html(
                f"<div style='margin:2px 0 6px 0; padding:4px 6px; background:#1c1917; "
                f"border-left:3px solid #fbbf24; font-size:11px; color:#fde68a;'>"
                f"<b>Warning:</b> {escape(w)}</div>"
            )
        self._refresh_confirm_summary()

    def inject_demo_turn(self, user_text: str, turn: AssistantTurnResult) -> None:
        """Synchronously render a user + assistant turn (used by visual tests)."""
        self._append_user_message(user_text)
        self._handle_turn_result(turn)

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------
    def _start_thinking_animation(self) -> None:
        self._thinking_step = 0
        self._lbl_status.setStyleSheet(
            "background-color: #0f172a; border: 1px solid #00f5d4; border-radius: 10px; "
            "padding: 3px 8px; font-size: 11px; font-weight: 600; color: #00f5d4;"
        )
        self._advance_thinking_dots()
        self._thinking_timer.start()

    def _stop_thinking_animation(self) -> None:
        if self._thinking_timer.isActive():
            self._thinking_timer.stop()

    def _advance_thinking_dots(self) -> None:
        dots = "." * ((self._thinking_step % 3) + 1)
        self._lbl_status.setText(f"Thinking{dots}")
        self._thinking_step += 1

    def _refresh_status_pill(self) -> None:
        if self._controller.server.is_available():
            label = f"Ready ({self._controller.server.active_model_label})"
            color = "#34d399"
        else:
            label = "Help Search Mode (Model Not Installed)"
            color = "#38bdf8"
        self._lbl_status.setText(label)
        self._lbl_status.setStyleSheet(
            f"background-color: #0f172a; border: 1px solid #334155; border-radius: 10px; "
            f"padding: 3px 8px; font-size: 11px; font-weight: 600; color: {color};"
        )

    def _refresh_confirm_summary(self) -> None:
        if self._state_provider is None or not self._confirm_card.isVisible():
            return
        state, cad_mesh = self._state_provider()
        self._lbl_confirm_summary.setText(summarize_state_for_prompt(state, cad_mesh))

    def _on_send_clicked(self) -> None:
        self.send_message(self._input_edit.text())

    def _on_confirm_generate_clicked(self) -> None:
        self._confirm_card.setVisible(False)
        self.generate_requested.emit()

    def _on_turn_finished(self, turn: AssistantTurnResult) -> None:
        self._stop_thinking_animation()
        self._btn_send.setEnabled(True)
        self.busy_changed.emit(False, "Ready")
        self._refresh_status_pill()
        self._handle_turn_result(turn)

    def _handle_turn_result(self, turn: AssistantTurnResult) -> None:
        if turn.error:
            self.log_message.emit(f"AI Assistant fallback ({turn.error})")
        self._append_assistant_message(turn.reply)

        if turn.state_updates:
            self.state_patch_requested.emit(dict(turn.state_updates))

        if turn.ready_to_generate:
            self._confirm_card.setVisible(True)
            self._refresh_confirm_summary()
        else:
            self._confirm_card.setVisible(False)

        if turn.trigger_generate:
            self._confirm_card.setVisible(False)
            self.generate_requested.emit()

    def _on_turn_failed(self, err: str) -> None:
        self._stop_thinking_animation()
        self._btn_send.setEnabled(True)
        self.busy_changed.emit(False, "Ready")
        self._refresh_status_pill()
        self._append_system_note(f"Assistant error: {err}")

    def _append_user_message(self, text: str) -> None:
        self._append_html(
            f"<div style='margin:6px 0 4px 18px; padding:6px 8px; background:#1e293b; "
            f"border-radius:6px; color:#f8fafc;'>"
            f"<div style='font-size:10px; color:#38bdf8; font-weight:700;'>You</div>"
            f"{escape(text).replace(chr(10), '<br>')}</div>"
        )

    def _append_assistant_message(self, text: str) -> None:
        self._append_html(
            f"<div style='margin:4px 12px 4px 0; padding:6px 8px; background:#0f172a; "
            f"border:1px solid #1e293b; border-radius:6px; color:#e2e8f0;'>"
            f"<div style='font-size:10px; color:#00f5d4; font-weight:700;'>Lattice Assistant</div>"
            f"{escape(text).replace(chr(10), '<br>')}</div>"
        )

    def _append_system_note(self, text: str) -> None:
        self._append_html(
            f"<div style='margin:4px 0; color:#94a3b8; font-size:11px; font-style:italic;'>"
            f"{escape(text)}</div>"
        )

    def _append_html(self, fragment: str) -> None:
        self._messages_html.append(fragment)
        self._chat_view.setHtml("<html><body>" + "".join(self._messages_html) + "</body></html>")
        sb = self._chat_view.verticalScrollBar()
        sb.setValue(sb.maximum())

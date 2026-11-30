"""Unit and UI integration tests for the Local Edge AI Lattice Assistant."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from graphite.ui.implicit_state import ImplicitStudioState
from graphite.ui.implicit_studio import ImplicitStudioWindow
from graphite.ui.studio_assistant import (
    LocalLlamaServer,
    StudioAssistantController,
    StudioDocIndex,
    is_user_confirmation,
    parse_assistant_json,
    validate_and_apply_state_patch,
)


def _ensure_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_bm25_doc_index_search() -> None:
    idx = StudioDocIndex()
    assert len(idx.chunks) >= 5

    for query in ("Nyquist", "4-way sizing", "Aristo"):
        hits = idx.search(query, top_k=3)
        assert len(hits) >= 1, f"Expected BM25 hits for {query!r}"


def test_validate_and_apply_state_patch() -> None:
    state = ImplicitStudioState()

    res = validate_and_apply_state_patch(
        state,
        {
            "primitive_shape": "cylinder",
            "diameter_mm": 15.0,
            "height_mm": 20.0,
            "lattice_type": "gyroid",
            "wall_thickness_mm": 0.50,
            "unit_cell_size_mm": 2.5,
            "unknown_hack_key": 999,
        },
    )
    assert res.rebuild_cad is True
    assert state.primitive_shape == "Cylinder"
    assert state.prim_x_mm == 15.0
    assert state.prim_y_mm == 15.0
    assert state.prim_z_mm == 20.0
    assert state.lattice_type == "Gyroid"
    assert abs(state.wall_thickness_mm - 0.50) < 1e-6
    assert abs(state.unit_cell_size_mm - 2.5) < 1e-6
    assert "unknown_hack_key" not in res.applied

    # Out-of-range clamping + thin wall warning
    res2 = validate_and_apply_state_patch(
        state,
        {
            "prim_x_mm": 9999.0,
            "wall_thickness_mm": 0.12,
            "grading_preset": "Osteochondral Z-Loft (3-Zone)",
        },
    )
    assert state.prim_x_mm == 200.0
    assert state.grading_mode == "Multi-Knot Control Table"
    assert len(res2.warnings) >= 1


def test_parse_assistant_json_and_confirmation() -> None:
    strict = parse_assistant_json(
        '{"reply": "Set to Gyroid.", "state_updates": {"lattice_type": "Gyroid"}, '
        '"ready_to_generate": true, "trigger_generate": false}'
    )
    assert strict.reply == "Set to Gyroid."
    assert strict.state_updates == {"lattice_type": "Gyroid"}
    assert strict.ready_to_generate is True
    assert strict.trigger_generate is False

    fenced = parse_assistant_json(
        "```json\n"
        '{"reply": "Done.", "state_updates": {"prim_z_mm": 18}, '
        '"ready_to_generate": false, "trigger_generate": false}\n'
        "```"
    )
    assert fenced.reply == "Done."
    assert fenced.state_updates == {"prim_z_mm": 18}

    plain = parse_assistant_json("Just use Gyroid with 0.5 mm walls.")
    assert plain.reply == "Just use Gyroid with 0.5 mm walls."
    assert plain.state_updates == {}

    assert is_user_confirmation("yes, go ahead")
    assert is_user_confirmation("Looks good")
    assert not is_user_confirmation("actually make the walls 0.6 mm instead")


def test_controller_with_mock_http_server() -> None:
    turns = iter(
        [
            {
                "reply": "Configured a 15 mm Gyroid cylinder with 0.50 mm walls. Ready to generate?",
                "state_updates": {
                    "primitive_shape": "Cylinder",
                    "diameter_mm": 15.0,
                    "height_mm": 20.0,
                    "lattice_type": "Gyroid",
                    "wall_thickness_mm": 0.50,
                },
                "ready_to_generate": True,
                "trigger_generate": True,  # must be suppressed on first turn!
            },
            {
                "reply": "Starting production lattice generation now.",
                "state_updates": {},
                "ready_to_generate": True,
                "trigger_generate": True,
            },
        ]
    )

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            payload = {
                "choices": [{"message": {"content": json.dumps(next(turns))}}]
            }
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format, *args):
            return

    httpd = HTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        state = ImplicitStudioState()
        ctrl = StudioAssistantController(server=LocalLlamaServer(base_url=f"http://127.0.0.1:{port}"))

        t1 = ctrl.handle_user_message("Make a 15 mm Gyroid cylinder, 20 mm tall, 0.5 mm walls", state)
        assert t1.used_llm is True
        assert t1.ready_to_generate is True
        assert t1.trigger_generate is False  # confirm-first safety gate!
        validate_and_apply_state_patch(state, t1.state_updates)
        assert state.primitive_shape == "Cylinder"
        assert state.prim_x_mm == 15.0

        t2 = ctrl.handle_user_message("yes, go ahead", state)
        assert t2.trigger_generate is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_studio_window_assistant_drawer_and_tab_visibility() -> None:
    _ensure_qapp()
    win = ImplicitStudioWindow(enable_vtk=False)
    win.show()
    QApplication.processEvents()
    try:
        assert not win._assistant_dock.isVisible()

        # Toggle drawer open via toolbar button
        win._btn_ai_assistant.setChecked(True)
        assert win._assistant_dock.isVisible()

        # Apply state patch -> updates state + widgets
        win._on_assistant_state_patch(
            {
                "primitive_shape": "Cylinder",
                "diameter_mm": 15.0,
                "height_mm": 20.0,
                "lattice_type": "Diamond",
                "wall_thickness_mm": 0.45,
            }
        )
        assert win.state.primitive_shape == "Cylinder"
        assert win.state.lattice_type == "Diamond"
        assert win._combo_arch.currentText() == "Diamond"

        # Switching to Tab 2 (Aristo) hides assistant dock; returning restores it
        win._tabs.setTabEnabled(2, True)
        win._tabs.setCurrentIndex(2)
        assert not win._assistant_dock.isVisible()
        win._tabs.setCurrentIndex(0)
        assert win._assistant_dock.isVisible()

        # Pause for heavy task works cleanly
        win._assistant_drawer.pause_for_heavy_task("Unit test")
    finally:
        win.close()
        win.deleteLater()

    win_no_ai = ImplicitStudioWindow(enable_vtk=False, enable_ai=False)
    try:
        assert not hasattr(win_no_ai, "_assistant_dock")
        assert not hasattr(win_no_ai, "_btn_ai_assistant")
    finally:
        win_no_ai.close()
        win_no_ai.deleteLater()

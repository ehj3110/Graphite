"""Pure-VTK Bambu-style Surface Picker dialog for Aristo Stress & Vocal Flow tabs.

Uses VTK directly (``QVTKRenderWindowInteractor`` + ``vtkCellPicker``) over the
clustered 3D Convex Hull (with 30-deg curved slices) or Direct CAD mesh so users
can click coarse facets instead of individual STL triangles.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PySide6.QtCore import QBuffer, QIODevice, QPoint, Qt
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)
import trimesh
import vtk
from vtk.util import numpy_support
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from graphite.geometry.surface_picking import (
    FacetSegmentationResult,
    SurfaceBCSelection,
    segment_cad_facets,
)

PICKER_STYLESHEET = """
QDialog, QWidget {
    background-color: #0b111e;
    color: #e2e8f0;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}
QFrame#panelCard {
    background-color: #0f172a;
    border: 1px solid #1e293b;
    border-radius: 6px;
}
QListWidget {
    background-color: #090e1a;
    border: 1px solid #1e293b;
    border-radius: 4px;
    padding: 4px;
}
QListWidget::item {
    padding: 4px 6px;
    border-radius: 3px;
}
QListWidget::item:selected {
    background-color: #1e293b;
}
QPushButton {
    background-color: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 6px 12px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #293548;
    border-color: #38bdf8;
}
QPushButton#applyBtn {
    background-color: #00c4a7;
    color: #041016;
    border: 1px solid #00f5d4;
    font-weight: 700;
}
QPushButton#applyBtn:hover {
    background-color: #00f5d4;
}
QComboBox, QDoubleSpinBox {
    background-color: #090e1a;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 4px;
    padding: 4px 6px;
}
"""

# Role RGB colors (uint8)
_COL_UNASSIGNED = np.array([71, 85, 105], dtype=np.uint8)     # slate
_COL_CURVED_ALT = np.array([58, 72, 92], dtype=np.uint8)      # subtle curved contrast
_COL_FIXED = np.array([56, 189, 248], dtype=np.uint8)         # sky blue (#38bdf8)
_COL_LOAD = np.array([251, 113, 133], dtype=np.uint8)         # coral (#fb7185)
_COL_INLET = np.array([0, 245, 212], dtype=np.uint8)          # emerald (#00f5d4)
_COL_OUTLET = np.array([56, 189, 248], dtype=np.uint8)        # sky blue (#38bdf8)


def selection_from_dict(data: dict[str, Any] | SurfaceBCSelection | None) -> SurfaceBCSelection:
    """Convert serialized BC dict (from ``ImplicitStudioState``) to ``SurfaceBCSelection``."""
    if isinstance(data, SurfaceBCSelection):
        return SurfaceBCSelection(
            fixed_facet_ids=list(data.fixed_facet_ids),
            load_facet_ids=list(data.load_facet_ids),
            mode=data.mode,
            load_mode=data.load_mode,
            load_vector=tuple(float(v) for v in data.load_vector),
            vocal_inlet_z=data.vocal_inlet_z,
            hull_angle_deg=float(data.hull_angle_deg),
            min_area_fraction=float(data.min_area_fraction),
            curved_slice_deg=data.curved_slice_deg,
        )
    raw = data or {}
    vec = raw.get("load_vector", [0.0, 0.0, -1.0])
    if not isinstance(vec, (list, tuple)) or len(vec) != 3:
        vec = [0.0, 0.0, -1.0]
    mode = raw.get("mode", "convex_hull")
    if mode not in ("convex_hull", "direct"):
        mode = "convex_hull"
    load_mode = raw.get("load_mode", "compression")
    if load_mode not in ("compression", "tension", "vector"):
        load_mode = "compression"
    inlet_z = raw.get("vocal_inlet_z", raw.get("inlet_z", "+z"))
    if inlet_z not in ("+z", "-z"):
        inlet_z = "+z"
    cs_raw = raw.get("curved_slice_deg", 30.0)
    return SurfaceBCSelection(
        fixed_facet_ids=[int(x) for x in raw.get("fixed_facet_ids", [])],
        load_facet_ids=[int(x) for x in raw.get("load_facet_ids", [])],
        mode=mode,
        load_mode=load_mode,
        load_vector=(float(vec[0]), float(vec[1]), float(vec[2])),
        vocal_inlet_z=inlet_z,
        hull_angle_deg=float(raw.get("hull_angle_deg", 2.0)),
        min_area_fraction=float(raw.get("min_area_fraction", 0.015)),
        curved_slice_deg=None if cs_raw is None else float(cs_raw),
    )


def selection_to_dict(sel: SurfaceBCSelection, *, seg: FacetSegmentationResult | None = None) -> dict[str, Any]:
    """Serialize ``SurfaceBCSelection`` cleanly for ``ImplicitStudioState`` JSON storage."""
    out: dict[str, Any] = {
        "mode": sel.mode,
        "fixed_facet_ids": [int(i) for i in sel.fixed_facet_ids],
        "load_facet_ids": [int(i) for i in sel.load_facet_ids],
        "load_mode": sel.load_mode,
        "load_vector": [float(sel.load_vector[0]), float(sel.load_vector[1]), float(sel.load_vector[2])],
        "vocal_inlet_z": sel.vocal_inlet_z,
        "inlet_z": sel.vocal_inlet_z,
        "hull_angle_deg": float(sel.hull_angle_deg),
        "curved_slice_deg": None if sel.curved_slice_deg is None else float(sel.curved_slice_deg),
        "min_area_fraction": float(sel.min_area_fraction),
    }
    if seg is not None:
        id_map = {c.facet_id: c for c in seg.clusters}
        out["fixed_area_mm2"] = round(sum(id_map[i].area_mm2 for i in sel.fixed_facet_ids if i in id_map), 3)
        out["load_area_mm2"] = round(sum(id_map[i].area_mm2 for i in sel.load_facet_ids if i in id_map), 3)
        out["fixed_labels"] = [id_map[i].label for i in sel.fixed_facet_ids if i in id_map]
        out["load_labels"] = [id_map[i].label for i in sel.load_facet_ids if i in id_map]
    return out


class SurfacePickerDialog(QDialog):
    """Interactive Bambu-style pure-VTK CAD facet picker for Aristo and Vocal BCs."""

    def __init__(
        self,
        cad_mesh: trimesh.Trimesh,
        *,
        sim_mode: Literal["aristo", "vocal"] = "aristo",
        primitive_shape: str | None = None,
        initial_selection: SurfaceBCSelection | dict[str, Any] | None = None,
        enable_vtk: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._sim_mode: Literal["aristo", "vocal"] = sim_mode
        self._cad_mesh = cad_mesh
        self._primitive_shape = primitive_shape
        self._selection = selection_from_dict(initial_selection)
        self._enable_vtk = bool(enable_vtk)

        self._active_role: Literal["fixed", "load", "clear"] = "fixed"
        self._hovered_facet: int | None = None
        self._press_pos: tuple[int, int] | None = None
        self._syncing = False

        self._seg: FacetSegmentationResult | None = None
        self._vtk_widget: QVTKRenderWindowInteractor | None = None
        self._renderer: vtk.vtkRenderer | None = None
        self._pick_actor: vtk.vtkActor | None = None
        self._seam_actor: vtk.vtkActor | None = None
        self._poly_data: vtk.vtkPolyData | None = None
        self._color_arr: vtk.vtkUnsignedCharArray | None = None
        self._picker: vtk.vtkCellPicker | None = None
        self._vtk_initialized = False

        mode_title = "Aristo Stress BCs" if sim_mode == "aristo" else "Vocal Z-Flow BCs"
        self.setWindowTitle(f"CAD Surface Picker — {mode_title}")
        self.resize(1120, 720)
        self.setStyleSheet(PICKER_STYLESHEET)

        self._build_ui()
        self._resegment_and_refresh(reset_camera=True)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(10)

        # Left 3D VTK Viewport
        vtk_frame = QFrame()
        vtk_frame.setObjectName("panelCard")
        vtk_v = QVBoxLayout(vtk_frame)
        vtk_v.setContentsMargins(4, 4, 4, 4)

        if self._enable_vtk:
            self._vtk_widget = QVTKRenderWindowInteractor(vtk_frame)
            self._renderer = vtk.vtkRenderer()
            self._renderer.SetBackground(0.03, 0.05, 0.08)
            self._vtk_widget.GetRenderWindow().AddRenderer(self._renderer)
            self._picker = vtk.vtkCellPicker()
            self._picker.SetTolerance(0.004)
            vtk_v.addWidget(self._vtk_widget, 1)
        else:
            lbl = QLabel("Pure-VTK Picker (headless test mode)")
            lbl.setAlignment(Qt.AlignCenter)
            vtk_v.addWidget(lbl, 1)

        self._lbl_hover = QLabel("Click a coarse facet in 3D or in the facet list on the right.")
        self._lbl_hover.setStyleSheet("color: #94a3b8; font-family: Consolas, monospace; padding: 4px 6px;")
        vtk_v.addWidget(self._lbl_hover)
        root.addWidget(vtk_frame, 3)

        # Right Control Panel
        ctrl_frame = QFrame()
        ctrl_frame.setObjectName("panelCard")
        ctrl_frame.setMinimumWidth(360)
        ctrl_v = QVBoxLayout(ctrl_frame)
        ctrl_v.setContentsMargins(12, 12, 12, 12)
        ctrl_v.setSpacing(8)

        # Clustering Mode
        hdr_mode = QLabel("1. Facet Segmentation Mode")
        hdr_mode.setStyleSheet("color: #38bdf8; font-weight: 700;")
        ctrl_v.addWidget(hdr_mode)

        self._combo_seg_mode = QComboBox()
        self._combo_seg_mode.addItem("Convex Hull (Lay on Face — Default)", "convex_hull")
        self._combo_seg_mode.addItem("Direct CAD Mesh (Concave / Inner Bores)", "direct")
        self._combo_seg_mode.setCurrentIndex(0 if self._selection.mode == "convex_hull" else 1)
        self._combo_seg_mode.currentIndexChanged.connect(self._on_seg_params_changed)
        ctrl_v.addWidget(self._combo_seg_mode)

        opt_row = QHBoxLayout()
        self._chk_curved_slices = QCheckBox("30 deg Curved Slices")
        self._chk_curved_slices.setChecked(self._selection.curved_slice_deg is not None)
        self._chk_curved_slices.toggled.connect(self._on_seg_params_changed)
        opt_row.addWidget(self._chk_curved_slices)

        self._lbl_angle = QLabel("Angle:")
        opt_row.addWidget(self._lbl_angle)
        self._slider_angle = QSlider(Qt.Horizontal)
        self._slider_angle.setRange(1, 35)
        init_ang = (
            int(round(self._selection.hull_angle_deg))
            if self._selection.mode == "convex_hull"
            else int(round(self._selection.min_area_fraction * 0 + 3))
        )
        self._slider_angle.setValue(max(1, min(35, init_ang)))
        self._slider_angle.valueChanged.connect(self._on_angle_slider_changed)
        opt_row.addWidget(self._slider_angle, 1)
        self._lbl_angle_val = QLabel(f"{self._slider_angle.value()} deg")
        self._lbl_angle_val.setMinimumWidth(46)
        opt_row.addWidget(self._lbl_angle_val)
        ctrl_v.addLayout(opt_row)

        # Simulation-Specific Role Controls
        hdr_role = QLabel(
            "2. Assign Aristo Boundary Conditions"
            if self._sim_mode == "aristo"
            else "2. Z-Axis Fluid Flow Direction"
        )
        hdr_role.setStyleSheet("color: #00f5d4; font-weight: 700; margin-top: 4px;")
        ctrl_v.addWidget(hdr_role)

        if self._sim_mode == "aristo":
            self._build_aristo_controls(ctrl_v)
        else:
            self._build_vocal_controls(ctrl_v)

        # Facet List (Synced with 3D View)
        hdr_list = QLabel("3. Segmented Facets (Click to Assign)")
        hdr_list.setStyleSheet("color: #38bdf8; font-weight: 700; margin-top: 4px;")
        ctrl_v.addWidget(hdr_list)

        self._facet_list = QListWidget()
        self._facet_list.itemClicked.connect(self._on_list_item_clicked)
        ctrl_v.addWidget(self._facet_list, 1)

        self._lbl_summary = QLabel("")
        self._lbl_summary.setWordWrap(True)
        self._lbl_summary.setStyleSheet("color: #cbd5e1; font-family: Consolas, monospace; font-size: 11px;")
        ctrl_v.addWidget(self._lbl_summary)

        btn_row = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_cancel.clicked.connect(self.reject)
        btn_apply = QPushButton("Apply Surfaces")
        btn_apply.setObjectName("applyBtn")
        btn_apply.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_apply, 1)
        ctrl_v.addLayout(btn_row)

        root.addWidget(ctrl_frame, 2)

    def _build_aristo_controls(self, layout: QVBoxLayout) -> None:
        role_row = QHBoxLayout()
        self._role_group = QButtonGroup(self)
        self._rb_fixed = QRadioButton("Fixed [Blue]")
        self._rb_fixed.setStyleSheet("color: #38bdf8; font-weight: 600;")
        self._rb_fixed.setChecked(True)
        self._rb_load = QRadioButton("Load [Coral]")
        self._rb_load.setStyleSheet("color: #fb7185; font-weight: 600;")
        self._rb_clear = QRadioButton("Clear")
        for rb in (self._rb_fixed, self._rb_load, self._rb_clear):
            self._role_group.addButton(rb)
            role_row.addWidget(rb)
        self._rb_fixed.toggled.connect(lambda ch: ch and self._set_active_role("fixed"))
        self._rb_load.toggled.connect(lambda ch: ch and self._set_active_role("load"))
        self._rb_clear.toggled.connect(lambda ch: ch and self._set_active_role("clear"))
        layout.addLayout(role_row)

        self._combo_load_mode = QComboBox()
        self._combo_load_mode.addItem("Inward Normal (Compression)", "compression")
        self._combo_load_mode.addItem("Outward Normal (Tension)", "tension")
        self._combo_load_mode.addItem("Custom Vector (X, Y, Z)", "vector")
        idx = self._combo_load_mode.findData(self._selection.load_mode)
        self._combo_load_mode.setCurrentIndex(max(0, idx))
        self._combo_load_mode.currentIndexChanged.connect(self._on_load_mode_changed)
        layout.addWidget(self._combo_load_mode)

        vec_row = QHBoxLayout()
        self._vec_spins: list[QDoubleSpinBox] = []
        for axis_lbl, val in zip(("X:", "Y:", "Z:"), self._selection.load_vector):
            vec_row.addWidget(QLabel(axis_lbl))
            sp = QDoubleSpinBox()
            sp.setRange(-10.0, 10.0)
            sp.setDecimals(2)
            sp.setSingleStep(0.25)
            sp.setValue(float(val))
            sp.valueChanged.connect(self._on_custom_vector_changed)
            self._vec_spins.append(sp)
            vec_row.addWidget(sp, 1)
        layout.addLayout(vec_row)
        self._update_vector_spin_enabled()

    def _build_vocal_controls(self, layout: QVBoxLayout) -> None:
        self._combo_vocal_dir = QComboBox()
        self._combo_vocal_dir.addItem("Top (+Z) Inlet -> Bottom (-Z) Outlet (Downflow)", "+z")
        self._combo_vocal_dir.addItem("Bottom (-Z) Inlet -> Top (+Z) Outlet (Upflow)", "-z")
        idx = self._combo_vocal_dir.findData(self._selection.vocal_inlet_z)
        self._combo_vocal_dir.setCurrentIndex(max(0, idx))
        self._combo_vocal_dir.currentIndexChanged.connect(self._on_vocal_dir_changed)
        layout.addWidget(self._combo_vocal_dir)

        hint = QLabel("Emerald = Inlet | Sky Blue = Outlet | Slate = Lateral No-Slip Walls")
        hint.setStyleSheet("color: #94a3b8; font-size: 11px;")
        layout.addWidget(hint)

    # ------------------------------------------------------------------
    # Segmentation & Role State Management
    # ------------------------------------------------------------------
    def _set_active_role(self, role: Literal["fixed", "load", "clear"]) -> None:
        self._active_role = role

    def _on_angle_slider_changed(self, val: int) -> None:
        self._lbl_angle_val.setText(f"{val} deg")
        self._on_seg_params_changed()

    def _on_seg_params_changed(self) -> None:
        if self._syncing:
            return
        seg_mode = str(self._combo_seg_mode.currentData())
        self._selection.mode = "convex_hull" if seg_mode == "convex_hull" else "direct"
        ang = float(self._slider_angle.value())
        if self._selection.mode == "convex_hull":
            self._selection.hull_angle_deg = ang
            self._selection.curved_slice_deg = 30.0 if self._chk_curved_slices.isChecked() else None
        else:
            self._chk_curved_slices.setEnabled(False)
        self._chk_curved_slices.setEnabled(self._selection.mode == "convex_hull")
        self._resegment_and_refresh(reset_camera=False)

    def _on_load_mode_changed(self) -> None:
        if self._sim_mode != "aristo":
            return
        self._selection.load_mode = str(self._combo_load_mode.currentData())
        self._update_vector_spin_enabled()
        self._update_summary()

    def _on_custom_vector_changed(self) -> None:
        if self._sim_mode != "aristo":
            return
        self._selection.load_vector = tuple(float(sp.value()) for sp in self._vec_spins)  # type: ignore[assignment]
        self._update_summary()

    def _update_vector_spin_enabled(self) -> None:
        enabled = self._selection.load_mode == "vector"
        for sp in self._vec_spins:
            sp.setEnabled(enabled)

    def _on_vocal_dir_changed(self) -> None:
        if self._sim_mode != "vocal":
            return
        self._selection.vocal_inlet_z = "+z" if self._combo_vocal_dir.currentData() == "+z" else "-z"
        self._auto_assign_vocal_facets()
        self._refresh_colors_and_list()

    def _auto_assign_default_roles(self) -> None:
        """Pre-populate sensible default Z-opposing facets if selection is empty or stale."""
        if self._seg is None or not self._seg.clusters:
            return
        valid_ids = {c.facet_id for c in self._seg.clusters}
        self._selection.fixed_facet_ids = [i for i in self._selection.fixed_facet_ids if i in valid_ids]
        self._selection.load_facet_ids = [i for i in self._selection.load_facet_ids if i in valid_ids]

        if self._sim_mode == "vocal":
            self._auto_assign_vocal_facets()
            return

        if not self._selection.fixed_facet_ids:
            bot = min(self._seg.clusters, key=lambda c: c.normal[2])
            self._selection.fixed_facet_ids = [bot.facet_id]
        if not self._selection.load_facet_ids:
            top = max(self._seg.clusters, key=lambda c: c.normal[2])
            if top.facet_id not in self._selection.fixed_facet_ids:
                self._selection.load_facet_ids = [top.facet_id]

    def _auto_assign_vocal_facets(self) -> None:
        if self._seg is None or not self._seg.clusters:
            return
        top_clusters = [c for c in self._seg.clusters if c.normal[2] >= 0.70]
        bot_clusters = [c for c in self._seg.clusters if c.normal[2] <= -0.70]
        if not top_clusters:
            top_clusters = [max(self._seg.clusters, key=lambda c: c.normal[2])]
        if not bot_clusters:
            bot_clusters = [min(self._seg.clusters, key=lambda c: c.normal[2])]

        top_ids = [c.facet_id for c in top_clusters]
        bot_ids = [c.facet_id for c in bot_clusters if c.facet_id not in top_ids]
        if self._selection.vocal_inlet_z == "+z":
            self._selection.load_facet_ids = top_ids
            self._selection.fixed_facet_ids = bot_ids
        else:
            self._selection.load_facet_ids = bot_ids
            self._selection.fixed_facet_ids = top_ids

    def _resegment_and_refresh(self, *, reset_camera: bool) -> None:
        ang = float(self._slider_angle.value())
        mode = self._selection.mode
        self._chk_curved_slices.setEnabled(mode == "convex_hull")
        self._seg = segment_cad_facets(
            self._cad_mesh,
            mode=mode,
            primitive_shape=self._primitive_shape if mode == "direct" else None,
            hull_angle_deg=ang if mode == "convex_hull" else 2.0,
            seed_angle_deg=ang if mode == "direct" else 3.0,
            min_area_fraction=self._selection.min_area_fraction,
            curved_slice_deg=self._selection.curved_slice_deg if mode == "convex_hull" else None,
        )
        self._auto_assign_default_roles()
        self._rebuild_vtk_actors(reset_camera=reset_camera)
        self._refresh_colors_and_list()

    def apply_role_to_facet(self, facet_id: int) -> None:
        """Assign or clear active role on ``facet_id`` (public for both VTK click & tests)."""
        if self._seg is None or facet_id < 0 or facet_id >= len(self._seg.clusters):
            return
        if self._sim_mode == "vocal":
            # In Vocal mode, Z-flow stays axial; clicking flips Downflow <-> Upflow if opposite end clicked
            if facet_id in self._selection.fixed_facet_ids:
                idx = 1 if self._selection.vocal_inlet_z == "+z" else 0
                self._combo_vocal_dir.setCurrentIndex(idx)
            return

        fixed = set(self._selection.fixed_facet_ids)
        load = set(self._selection.load_facet_ids)
        if self._active_role == "fixed":
            load.discard(facet_id)
            if facet_id in fixed:
                fixed.remove(facet_id)
            else:
                fixed.add(facet_id)
        elif self._active_role == "load":
            fixed.discard(facet_id)
            if facet_id in load:
                load.remove(facet_id)
            else:
                load.add(facet_id)
        else:
            fixed.discard(facet_id)
            load.discard(facet_id)

        self._selection.fixed_facet_ids = sorted(fixed)
        self._selection.load_facet_ids = sorted(load)
        self._refresh_colors_and_list()

    def _on_list_item_clicked(self, item: QListWidgetItem) -> None:
        fid = int(item.data(Qt.UserRole))
        self.apply_role_to_facet(fid)

    def _compute_cell_colors(self) -> np.ndarray:
        if self._seg is None or len(self._seg.pick_mesh.faces) == 0:
            return np.empty((0, 3), dtype=np.uint8)
        f2f = self._seg.face_to_facet
        colors = np.tile(_COL_UNASSIGNED, (len(f2f), 1))
        for c in self._seg.clusters:
            if not c.is_planar and c.facet_id % 2 == 1:
                colors[f2f == c.facet_id] = _COL_CURVED_ALT

        fixed_set = set(self._selection.fixed_facet_ids)
        load_set = set(self._selection.load_facet_ids)
        col_f = _COL_OUTLET if self._sim_mode == "vocal" else _COL_FIXED
        col_l = _COL_INLET if self._sim_mode == "vocal" else _COL_LOAD

        for fid in fixed_set:
            colors[f2f == fid] = col_f
        for fid in load_set:
            colors[f2f == fid] = col_l

        if self._hovered_facet is not None:
            hov_mask = f2f == self._hovered_facet
            if np.any(hov_mask):
                blended = np.clip(colors[hov_mask].astype(np.int16) + 55, 0, 255).astype(np.uint8)
                colors[hov_mask] = blended
        return colors

    def _refresh_colors_and_list(self) -> None:
        if self._seg is None:
            return
        if self._color_arr is not None and self._poly_data is not None:
            rgb = np.ascontiguousarray(self._compute_cell_colors(), dtype=np.uint8)
            self._color_arr.SetNumberOfComponents(3)
            self._color_arr.SetNumberOfTuples(len(rgb))
            vtk_tmp = numpy_support.numpy_to_vtk(rgb, deep=True)
            self._color_arr.DeepCopy(vtk_tmp)
            self._poly_data.GetCellData().Modified()
            if self._vtk_widget is not None and self._vtk_initialized:
                self._vtk_widget.GetRenderWindow().Render()

        self._facet_list.blockSignals(True)
        self._facet_list.clear()
        fixed_set = set(self._selection.fixed_facet_ids)
        load_set = set(self._selection.load_facet_ids)
        for c in self._seg.clusters:
            if self._sim_mode == "vocal":
                tag = "[INLET] " if c.facet_id in load_set else ("[OUTLET] " if c.facet_id in fixed_set else "")
            else:
                tag = "[FIXED] " if c.facet_id in fixed_set else ("[LOAD] " if c.facet_id in load_set else "")
            kind = "Flat" if c.is_planar else "30deg Slice"
            item = QListWidgetItem(f"{tag}{c.label}  ({c.area_mm2:.1f} mm^2, {kind})")
            item.setData(Qt.UserRole, int(c.facet_id))
            self._facet_list.addItem(item)
        self._facet_list.blockSignals(False)
        self._update_summary()

    def _update_summary(self) -> None:
        if self._seg is None:
            return
        id_map = {c.facet_id: c for c in self._seg.clusters}
        f_area = sum(id_map[i].area_mm2 for i in self._selection.fixed_facet_ids if i in id_map)
        l_area = sum(id_map[i].area_mm2 for i in self._selection.load_facet_ids if i in id_map)
        if self._sim_mode == "vocal":
            flow_txt = "+Z -> -Z (Downflow)" if self._selection.vocal_inlet_z == "+z" else "-Z -> +Z (Upflow)"
            self._lbl_summary.setText(
                f"Mode: {self._seg.mode} ({len(self._seg.clusters)} facets)\n"
                f"Z-Flow: {flow_txt} | Inlet={l_area:.1f} mm^2, Outlet={f_area:.1f} mm^2"
            )
        else:
            self._lbl_summary.setText(
                f"Mode: {self._seg.mode} ({len(self._seg.clusters)} facets)\n"
                f"Fixed: {len(self._selection.fixed_facet_ids)} ({f_area:.1f} mm^2) | "
                f"Load: {len(self._selection.load_facet_ids)} ({l_area:.1f} mm^2, {self._selection.load_mode})"
            )

    # ------------------------------------------------------------------
    # Pure-VTK Overlay Construction & Interaction
    # ------------------------------------------------------------------
    def _rebuild_vtk_actors(self, *, reset_camera: bool) -> None:
        if not self._enable_vtk or self._renderer is None or self._seg is None:
            return
        if self._pick_actor is not None:
            self._renderer.RemoveActor(self._pick_actor)
            self._pick_actor = None
        if self._seam_actor is not None:
            self._renderer.RemoveActor(self._seam_actor)
            self._seam_actor = None

        mesh = self._seg.pick_mesh
        if len(mesh.faces) == 0:
            return

        vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()
        poly = vtk.vtkPolyData()
        pts = vtk.vtkPoints()
        pts.SetData(numpy_support.numpy_to_vtk(np.ascontiguousarray(mesh.vertices, dtype=np.float64), deep=True))
        poly.SetPoints(pts)

        n_faces = len(mesh.faces)
        cells_np = np.empty((n_faces, 4), dtype=np.int64)
        cells_np[:, 0] = 3
        cells_np[:, 1:4] = mesh.faces
        vtk_cells = vtk.vtkCellArray()
        vtk_cells.SetCells(n_faces, numpy_support.numpy_to_vtkIdTypeArray(cells_np.ravel(), deep=True))
        poly.SetPolys(vtk_cells)

        rgb = np.ascontiguousarray(self._compute_cell_colors(), dtype=np.uint8)
        self._color_arr = vtk.vtkUnsignedCharArray()
        self._color_arr.DeepCopy(numpy_support.numpy_to_vtk(rgb, deep=True))
        self._color_arr.SetName("FacetColors")
        poly.GetCellData().SetScalars(self._color_arr)
        self._poly_data = poly

        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.SetScalarModeToUseCellData()
        mapper.SetColorModeToDirectScalars()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        actor.GetProperty().SetAmbient(0.22)
        actor.GetProperty().SetDiffuse(0.80)
        actor.GetProperty().SetSpecular(0.10)
        self._pick_actor = actor
        self._renderer.AddActor(actor)

        # Seam boundary lines between distinct facets
        adj = np.asarray(mesh.face_adjacency, dtype=np.int64)
        f2f = self._seg.face_to_facet
        if len(adj) > 0:
            seam_mask = f2f[adj[:, 0]] != f2f[adj[:, 1]]
            seam_edges = np.asarray(mesh.face_adjacency_edges[seam_mask], dtype=np.int64)
            if len(seam_edges) > 0:
                lines = vtk.vtkCellArray()
                larr = np.empty((len(seam_edges), 3), dtype=np.int64)
                larr[:, 0] = 2
                larr[:, 1:3] = seam_edges
                lines.SetCells(len(seam_edges), numpy_support.numpy_to_vtkIdTypeArray(larr.ravel(), deep=True))
                spoly = vtk.vtkPolyData()
                spoly.SetPoints(pts)
                spoly.SetLines(lines)
                smap = vtk.vtkPolyDataMapper()
                smap.SetInputData(spoly)
                smap.SetRelativeCoincidentTopologyPolygonOffsetParameters(-3.0, -3.0)
                sact = vtk.vtkActor()
                sact.SetMapper(smap)
                sact.PickableOff()
                sact.GetProperty().SetColor(0.04, 0.07, 0.12)
                sact.GetProperty().SetLineWidth(1.8)
                self._seam_actor = sact
                self._renderer.AddActor(sact)

        if reset_camera:
            b0, b1 = mesh.bounds
            cx, cy, cz = 0.5 * (b0 + b1)
            diag = max(float(np.linalg.norm(b1 - b0)), 1.0)
            cam = self._renderer.GetActiveCamera()
            cam.SetFocalPoint(cx, cy, cz)
            cam.SetPosition(cx + 1.55 * diag, cy - 1.55 * diag, cz + 1.25 * diag)
            cam.SetViewUp(0.0, 0.0, 1.0)
            self._renderer.ResetCamera()

    def _on_vtk_left_press(self, caller, _ev) -> None:
        self._press_pos = caller.GetEventPosition()

    def _on_vtk_left_release(self, caller, _ev) -> None:
        if self._press_pos is None or self._picker is None or self._renderer is None or self._seg is None:
            return
        x, y = caller.GetEventPosition()
        dist = math.hypot(x - self._press_pos[0], y - self._press_pos[1])
        self._press_pos = None
        if dist > 6.0:
            return
        if self._picker.Pick(x, y, 0.0, self._renderer) and self._picker.GetActor() == self._pick_actor:
            cid = int(self._picker.GetCellId())
            if 0 <= cid < len(self._seg.face_to_facet):
                fid = int(self._seg.face_to_facet[cid])
                self.apply_role_to_facet(fid)

    def _on_vtk_mouse_move(self, caller, _ev) -> None:
        if self._press_pos is not None or self._picker is None or self._renderer is None or self._seg is None:
            return
        x, y = caller.GetEventPosition()
        new_hov: int | None = None
        if self._picker.Pick(x, y, 0.0, self._renderer) and self._picker.GetActor() == self._pick_actor:
            cid = int(self._picker.GetCellId())
            if 0 <= cid < len(self._seg.face_to_facet):
                new_hov = int(self._seg.face_to_facet[cid])
        if new_hov != self._hovered_facet:
            self._hovered_facet = new_hov
            if new_hov is not None and new_hov < len(self._seg.clusters):
                c = self._seg.clusters[new_hov]
                self._lbl_hover.setText(f"Hover: {c.label} | Area: {c.area_mm2:.2f} mm^2 | Normal: ({c.normal[0]:.2f}, {c.normal[1]:.2f}, {c.normal[2]:.2f})")
            else:
                self._lbl_hover.setText("Click a coarse facet in 3D or in the facet list on the right.")
            self._refresh_colors_and_list()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._vtk_widget is not None and not self._vtk_initialized:
            self._vtk_initialized = True
            self._vtk_widget.Initialize()
            style = vtk.vtkInteractorStyleTrackballCamera()
            self._vtk_widget.SetInteractorStyle(style)
            iren = self._vtk_widget.GetRenderWindow().GetInteractor()
            iren.AddObserver("LeftButtonPressEvent", self._on_vtk_left_press)
            iren.AddObserver("LeftButtonReleaseEvent", self._on_vtk_left_release)
            iren.AddObserver("MouseMoveEvent", self._on_vtk_mouse_move)
            self._vtk_widget.GetRenderWindow().Render()

    def closeEvent(self, event) -> None:
        if self._vtk_widget is not None:
            try:
                self._vtk_widget.Finalize()
            except Exception:
                pass
        super().closeEvent(event)

    # ------------------------------------------------------------------
    # Public Accessors & Screenshot Capture
    # ------------------------------------------------------------------
    @property
    def segmentation(self) -> FacetSegmentationResult | None:
        return self._seg

    def get_selection(self) -> SurfaceBCSelection:
        return selection_from_dict(selection_to_dict(self._selection, seg=self._seg))

    def get_selection_dict(self) -> dict[str, Any]:
        return selection_to_dict(self._selection, seg=self._seg)

    def capture_dialog_png(self, output_path: str | Path) -> Path:
        """Capture full picker dialog compositing live VTK OpenGL framebuffer."""
        import io
        from PIL import Image

        QApplication.processEvents()
        if self._vtk_widget is not None:
            self._vtk_widget.GetRenderWindow().Render()
            QApplication.processEvents()

        pixmap = self.grab()
        qbuf = QBuffer()
        qbuf.open(QIODevice.WriteOnly)
        pixmap.save(qbuf, "PNG")
        win_img = Image.open(io.BytesIO(bytes(qbuf.data()))).convert("RGBA")

        if self._vtk_widget is not None:
            rw = self._vtk_widget.GetRenderWindow()
            w2i = vtk.vtkWindowToImageFilter()
            w2i.SetInput(rw)
            w2i.SetInputBufferTypeToRGB()
            w2i.ReadFrontBufferOff()
            w2i.Update()

            writer = vtk.vtkPNGWriter()
            writer.WriteToMemoryOn()
            writer.SetInputConnection(w2i.GetOutputPort())
            writer.Write()
            vtk_img = Image.open(io.BytesIO(bytes(memoryview(writer.GetResult())))).convert("RGBA")

            top_left = self._vtk_widget.mapTo(self, QPoint(0, 0))
            dpr = float(self.devicePixelRatioF())
            tw = int(round(self._vtk_widget.width() * dpr))
            th = int(round(self._vtk_widget.height() * dpr))
            if tw > 0 and th > 0:
                if vtk_img.size != (tw, th):
                    vtk_img = vtk_img.resize((tw, th), Image.Resampling.LANCZOS)
                win_img.paste(vtk_img, (int(round(top_left.x() * dpr)), int(round(top_left.y() * dpr))))

        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        win_img.convert("RGB").save(out)
        return out

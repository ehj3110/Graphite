"""Aristo Stress (FEA) Studio Tab — Mirrored 3-Column 3D Stress Heatmap Workspace.

Mirrors the main Graphite Implicit Studio layout:
  Top Toolbar : Camera presets (Iso/Top/Front/Side/Reset), Live Stress Cutaway
                (X/Y/Z + % slider with solid 2D stress cap), Snapshot, Help (?)
  Left Panel  : Boundary Conditions (Surface Picker) & Solver Fidelity / Material
  Center View : Pure-VTK 3D P99-Normalized Stress Heatmap + Scalar Colorbar
  Right Panel : Run Controls, Progress/Log & Stress Concentration (K_t) Badge
"""

from __future__ import annotations

from pathlib import Path
import time
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
import trimesh
import vtk
from vtk.util import numpy_support
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

from graphite.aristo.aristo_config import MATERIAL_PRESETS, AristoConfig
from graphite.aristo.aristo_solver import AristoResult, run_aristo
from graphite.aristo.cross_section_viz import (
    _VOID_RGB,
    AristoSliceIndex,
    _get_colormap_lut,
    render_aristo_slice_rgb_fast,
)
from graphite.aristo.stress_postprocess import nodal_to_element_mean
from graphite.geometry.surface_picking import segment_cad_facets
from graphite.ui.implicit_vtk_scene import trimesh_to_vtk_polydata
from graphite.ui.surface_picker_dialog import selection_from_dict

ARISTO_FIDELITY_PRESETS: dict[str, tuple[int, float]] = {
    "Fast (1x — ~60k faces)": (60_000, 0.65),
    "Robust (4x — ~240k faces, slow)": (240_000, 0.25),
}


class _AristoWorker(QObject):
    """Background FEA worker executing ``run_aristo`` off the GUI thread."""

    finished = Signal(object, float)  # (AristoResult, elapsed_sec)
    failed = Signal(str)

    def __init__(
        self,
        *,
        stl_path: Path | None,
        fallback_mesh: trimesh.Trimesh | None,
        cad_mesh: trimesh.Trimesh,
        primitive_shape: str | None,
        bc_dict: dict[str, Any],
        fidelity_label: str,
        material_name: str,
    ) -> None:
        super().__init__()
        self._stl_path = stl_path
        self._fallback_mesh = fallback_mesh
        self._cad_mesh = cad_mesh
        self._primitive_shape = primitive_shape
        self._bc_dict = dict(bc_dict)
        self._fidelity_label = fidelity_label
        self._material_name = material_name
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            t0 = time.perf_counter()
            if self._stl_path is not None and self._stl_path.is_file():
                mesh = trimesh.load(str(self._stl_path), force="mesh")
            elif self._fallback_mesh is not None:
                mesh = self._fallback_mesh
            else:
                raise RuntimeError("No exported lattice STL is available for FEA.")

            if self._cancelled:
                return

            sel = selection_from_dict(self._bc_dict)
            seg = segment_cad_facets(
                self._cad_mesh,
                mode=sel.mode,
                primitive_shape=self._primitive_shape if sel.mode == "direct" else None,
                hull_angle_deg=sel.hull_angle_deg,
                min_area_fraction=sel.min_area_fraction,
                curved_slice_deg=sel.curved_slice_deg if sel.mode == "convex_hull" else None,
            )

            fixed_ids = list(sel.fixed_facet_ids)
            load_ids = list(sel.load_facet_ids)
            if not fixed_ids and seg.clusters:
                fixed_ids = [min(seg.clusters, key=lambda c: c.normal[2]).facet_id]
            if not load_ids and seg.clusters:
                cand = max(seg.clusters, key=lambda c: c.normal[2])
                if cand.facet_id not in fixed_ids:
                    load_ids = [cand.facet_id]

            if sel.load_mode == "compression":
                aristo_load_mode = "normal_compression"
                load_dir = (0.0, 0.0, -1.0)
            elif sel.load_mode == "tension":
                aristo_load_mode = "normal_tension"
                load_dir = (0.0, 0.0, 1.0)
            else:
                aristo_load_mode = "full"
                vec = np.asarray(sel.load_vector, dtype=np.float64)
                nrm = float(np.linalg.norm(vec))
                load_dir = tuple((vec / nrm).tolist()) if nrm > 1e-12 else (0.0, 0.0, -1.0)

            max_faces, h_mm = ARISTO_FIDELITY_PRESETS.get(
                self._fidelity_label, (60_000, 0.65)
            )
            e_mpa, nu = MATERIAL_PRESETS.get(self._material_name, (2800.0, 0.38))
            cfg = AristoConfig(
                youngs_modulus=float(e_mpa),
                poisson_ratio=float(nu),
                fea_mesh_resolution=float(h_mm),
                fea_surface_clean_py312_worker=False,
                fea_max_surface_faces=int(max_faces),
                fea_linear_solver="auto",
                load_magnitude=1.0,
                load_direction=load_dir,  # type: ignore[arg-type]
                load_mode=aristo_load_mode,
            )

            if self._cancelled:
                return

            result = run_aristo(
                mesh,
                cfg,
                pass_label="studio_aristo",
                cad_bc_selection=(seg.pick_mesh, seg.face_to_facet, fixed_ids, load_ids),
            )
            if self._cancelled:
                return
            self.finished.emit(result, time.perf_counter() - t0)
        except Exception as exc:
            self.failed.emit(str(exc))


class AristoStudioTab(QWidget):
    """Mirrored 3-column full-part stress concentration workspace."""

    pick_requested = Signal()
    help_requested = Signal()
    snapshot_requested = Signal()
    analysis_started = Signal()
    analysis_finished = Signal()
    log_message = Signal(str)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        enable_vtk: bool = True,
    ) -> None:
        super().__init__(parent)
        self._enable_vtk = bool(enable_vtk)
        self._stl_path: Path | None = None
        self._fallback_mesh: trimesh.Trimesh | None = None
        self._cad_mesh: trimesh.Trimesh | None = None
        self._primitive_shape: str | None = None
        self._bc_dict: dict[str, Any] = {}

        self._result: AristoResult | None = None
        self._slice_index: AristoSliceIndex | None = None
        self._slice_field_elem: np.ndarray | None = None
        self._elapsed_s: float = 0.0
        self._dragging = False
        self._has_stress_mesh = False
        self._bounds = (-1.0, 1.0, -1.0, 1.0, -1.0, 1.0)

        self._thread: QThread | None = None
        self._worker: _AristoWorker | None = None

        # VTK scene members
        self._vtk_widget: QVTKRenderWindowInteractor | None = None
        self._renderer: vtk.vtkRenderer | None = None
        self._vtk_initialized = False
        self._raw_stress_poly: vtk.vtkPolyData | None = None
        self._stress_mapper: vtk.vtkPolyDataMapper | None = None
        self._stress_actor: vtk.vtkActor | None = None
        self._ghost_mapper: vtk.vtkPolyDataMapper | None = None
        self._ghost_actor: vtk.vtkActor | None = None
        self._scalar_bar: vtk.vtkScalarBarActor | None = None
        self._clip_plane = vtk.vtkPlane()
        self._cut_cap_plane = vtk.vtkPlaneSource()
        self._cut_cap_mapper: vtk.vtkPolyDataMapper | None = None
        self._cut_cap_tex: vtk.vtkTexture | None = None
        self._cut_cap_actor: vtk.vtkActor | None = None
        self._cut_frame_mapper: vtk.vtkPolyDataMapper | None = None
        self._cut_frame_actor: vtk.vtkActor | None = None
        self._axes_widget: vtk.vtkOrientationMarkerWidget | None = None

        self._build_ui()

    # ------------------------------------------------------------------
    # Mirrored 3-Column + Toolbar Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # Top Viewport Toolbar (mirrors main tab toolbar)
        tb = QToolBar("Aristo Viewport Controls", self)
        tb.setMovable(False)
        for label, preset in (
            ("Iso", "iso"),
            ("Top", "top"),
            ("Front", "front"),
            ("Side", "side"),
            ("Reset", "reset"),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _c=False, p=preset: self.set_camera(p))
            tb.addWidget(btn)

        tb.addSeparator()
        self.chk_cutaway = QCheckBox("Live Cutaway")
        self.chk_cutaway.toggled.connect(self._on_cutaway_changed)
        tb.addWidget(self.chk_cutaway)

        self.combo_cut_axis = QComboBox()
        self.combo_cut_axis.addItems(["Y", "Z", "X"])
        self.combo_cut_axis.currentIndexChanged.connect(self._on_cutaway_changed)
        tb.addWidget(self.combo_cut_axis)

        self.slider_cut = QSlider(Qt.Horizontal)
        self.slider_cut.setRange(2, 98)
        self.slider_cut.setValue(50)
        self.slider_cut.setFixedWidth(130)
        self.slider_cut.sliderPressed.connect(self._on_slider_pressed)
        self.slider_cut.sliderReleased.connect(self._on_slider_released)
        self.slider_cut.valueChanged.connect(self._on_slider_changed)
        tb.addWidget(self.slider_cut)

        self.lbl_cut_pct = QLabel("50%")
        self.lbl_cut_pct.setMinimumWidth(34)
        tb.addWidget(self.lbl_cut_pct)

        spacer = QWidget()
        spacer.setFixedWidth(12)
        tb.addWidget(spacer)

        btn_snap = QPushButton("Snapshot")
        btn_snap.clicked.connect(self._on_snapshot_clicked)
        tb.addWidget(btn_snap)

        btn_help = QPushButton("How to Use (?)")
        btn_help.setObjectName("accentBtn")
        btn_help.clicked.connect(self.help_requested.emit)
        tb.addWidget(btn_help)
        outer.addWidget(tb)

        # Amber stale warning banner (spans cleanly under toolbar when active)
        self.stale_banner = QLabel(
            "WARNING: Lattice or CAD parameters changed since the last export. "
            "Re-run 'Generate Production Lattice' so Aristo simulates your updated geometry."
        )
        self.stale_banner.setWordWrap(True)
        self.stale_banner.setStyleSheet(
            "background-color: #451a03; color: #fcd34d; border: 1px solid #f59e0b; "
            "padding: 6px 12px; font-weight: 600;"
        )
        self.stale_banner.setVisible(False)
        outer.addWidget(self.stale_banner)

        # Main 3-Column Body: Left Setup | Center 3D Heatmap Viewport | Right Run & K_t
        cols = QHBoxLayout()
        cols.setContentsMargins(6, 6, 6, 6)
        cols.setSpacing(6)

        # ---- Left Column: Simulation Setup ----
        left_scroll = QScrollArea()
        left_scroll.setWidgetResizable(True)
        left_scroll.setFrameShape(QFrame.NoFrame)
        left_scroll.setFixedWidth(300)
        left_body = QWidget()
        lv = QVBoxLayout(left_body)
        lv.setContentsMargins(2, 2, 4, 2)
        lv.setSpacing(8)

        grp_bc = QGroupBox("1. Boundary Conditions")
        bcv = QVBoxLayout(grp_bc)
        self.btn_pick = QPushButton("Pick Fixed && Load Surfaces...")
        self.btn_pick.setObjectName("accentBtn")
        self.btn_pick.clicked.connect(self.pick_requested.emit)
        bcv.addWidget(self.btn_pick)

        self.lbl_stl = QLabel("Exported Mesh: (locked until export)")
        self.lbl_stl.setWordWrap(True)
        self.lbl_stl.setStyleSheet("color: #cbd5e1; font-family: Consolas, monospace; font-size: 11px;")
        bcv.addWidget(self.lbl_stl)

        self.lbl_bc_summary = QLabel("")
        self.lbl_bc_summary.setWordWrap(True)
        self.lbl_bc_summary.setStyleSheet("color: #00f5d4; font-family: Consolas, monospace; font-size: 11px;")
        bcv.addWidget(self.lbl_bc_summary)
        lv.addWidget(grp_bc)

        grp_sim = QGroupBox("2. Solver && Material")
        sv = QVBoxLayout(grp_sim)
        sv.addWidget(QLabel("Mesh Fidelity:"))
        self.combo_fidelity = QComboBox()
        self.combo_fidelity.addItems(list(ARISTO_FIDELITY_PRESETS.keys()))
        self.combo_fidelity.setToolTip(
            "Fast (1x): ~60k faces for quick stress-riser checks.\n"
            "Robust (4x): ~240k faces for finer thin-wall detail (much slower)."
        )
        sv.addWidget(self.combo_fidelity)

        sv.addWidget(QLabel("Material Preset (nu / E):"))
        self.combo_material = QComboBox()
        self.combo_material.addItems(list(MATERIAL_PRESETS.keys()))
        self.combo_material.setCurrentText("Resin (SLA)")
        sv.addWidget(self.combo_material)
        lv.addWidget(grp_sim)

        lv.addStretch(1)
        left_scroll.setWidget(left_body)
        cols.addWidget(left_scroll)

        # ---- Center Column: 3D VTK Stress Heatmap Viewport ----
        vtk_card = QFrame()
        vtk_card.setStyleSheet("background-color: #05070b; border: 1px solid #1e293b; border-radius: 6px;")
        vv = QVBoxLayout(vtk_card)
        vv.setContentsMargins(2, 2, 2, 2)
        if self._enable_vtk:
            self._vtk_widget = QVTKRenderWindowInteractor(vtk_card)
            self._renderer = vtk.vtkRenderer()
            self._vtk_widget.GetRenderWindow().AddRenderer(self._renderer)
            self._init_vtk_scene()
            vv.addWidget(self._vtk_widget, 1)
        else:
            lbl = QLabel("3D Aristo Stress Viewport (headless test mode)")
            lbl.setAlignment(Qt.AlignCenter)
            vv.addWidget(lbl, 1)
        cols.addWidget(vtk_card, 1)

        # ---- Right Column: Run Simulation & Concentration Badge ----
        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setFrameShape(QFrame.NoFrame)
        right_scroll.setFixedWidth(300)
        right_body = QWidget()
        rv = QVBoxLayout(right_body)
        rv.setContentsMargins(4, 2, 2, 2)
        rv.setSpacing(8)

        grp_run = QGroupBox("1. Run Analysis")
        run_v = QVBoxLayout(grp_run)
        self.btn_run = QPushButton("Run Stress Hotspot Analysis")
        self.btn_run.setObjectName("primaryBtn")
        self.btn_run.clicked.connect(self.run_analysis)
        run_v.addWidget(self.btn_run)

        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._on_cancel_clicked)
        run_v.addWidget(self.btn_cancel)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        run_v.addWidget(self.progress)

        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumHeight(130)
        self.log_box.setPlaceholderText("Aristo solver status...")
        run_v.addWidget(self.log_box)
        rv.addWidget(grp_run)

        grp_kt = QGroupBox("2. Stress Concentration")
        kt_v = QVBoxLayout(grp_kt)
        self.lbl_kt_badge = QLabel("K_t = —")
        self.lbl_kt_badge.setAlignment(Qt.AlignCenter)
        self.lbl_kt_badge.setStyleSheet(
            "background-color: #090e1a; color: #00f5d4; border: 1px solid #00c4a7; "
            "border-radius: 6px; padding: 14px; font-size: 22px; font-weight: 700; font-family: Consolas, monospace;"
        )
        kt_v.addWidget(self.lbl_kt_badge)

        disclaimer = QLabel(
            "3D mesh colored by P99-normalized [0, 1] Von Mises stress. "
            "Enable Live Cutaway on the toolbar to slice open and inspect internal core stresses.\n\n"
            "Linear-elastic scope: highlights stress risers rather than plasticity or fracture."
        )
        disclaimer.setWordWrap(True)
        disclaimer.setStyleSheet("color: #94a3b8; font-size: 11px; padding-top: 4px;")
        kt_v.addWidget(disclaimer)
        rv.addWidget(grp_kt)

        rv.addStretch(1)
        right_scroll.setWidget(right_body)
        cols.addWidget(right_scroll)

        outer.addLayout(cols, 1)

    # ------------------------------------------------------------------
    # Pure-VTK 3D Stress Heatmap Scene & Solid Live Cutaway
    # ------------------------------------------------------------------
    def _init_vtk_scene(self) -> None:
        assert self._renderer is not None
        ren = self._renderer
        ren.SetBackground(0.03, 0.05, 0.08)
        ren.SetBackground2(0.08, 0.11, 0.18)
        ren.GradientBackgroundOn()
        vtk.vtkMapper.SetResolveCoincidentTopologyToPolygonOffset()

        # Lighting (Midnight Slate 3-point rig)
        ren.RemoveAllLights()
        for pos, col, intensity in (
            ((120.0, -90.0, 140.0), (1.0, 1.0, 1.0), 0.85),
            ((-110.0, 80.0, 70.0), (0.78, 0.88, 1.0), 0.45),
            ((0.0, 130.0, -100.0), (0.85, 0.92, 1.0), 0.30),
        ):
            lt = vtk.vtkLight()
            lt.SetPosition(*pos)
            lt.SetColor(*col)
            lt.SetIntensity(intensity)
            lt.SetPositional(False)
            ren.AddLight(lt)

        # Translucent ghost pre-solve preview actor
        self._ghost_mapper = vtk.vtkPolyDataMapper()
        self._ghost_mapper.ScalarVisibilityOff()
        self._ghost_actor = vtk.vtkActor()
        self._ghost_actor.SetMapper(self._ghost_mapper)
        self._ghost_actor.GetProperty().SetColor(0.36, 0.44, 0.56)
        self._ghost_actor.GetProperty().SetOpacity(0.28)
        self._ghost_actor.VisibilityOff()
        ren.AddActor(self._ghost_actor)

        # Primary 3D Stress Heatmap actor
        self._stress_mapper = vtk.vtkPolyDataMapper()
        self._stress_mapper.SetScalarModeToUsePointData()
        self._stress_mapper.SetColorModeToDirectScalars()
        self._stress_actor = vtk.vtkActor()
        self._stress_actor.SetMapper(self._stress_mapper)
        self._stress_actor.GetProperty().SetAmbient(0.24)
        self._stress_actor.GetProperty().SetDiffuse(0.78)
        self._stress_actor.GetProperty().SetSpecular(0.10)
        self._stress_actor.VisibilityOff()
        ren.AddActor(self._stress_actor)

        # Solid internal cutaway cap (textured by fast 2D Aristo slice)
        self._cut_cap_mapper = vtk.vtkPolyDataMapper()
        self._cut_cap_mapper.ScalarVisibilityOff()
        self._cut_cap_mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(-1.5, -1.5)
        self._cut_cap_tex = vtk.vtkTexture()
        self._cut_cap_tex.InterpolateOff()
        self._cut_cap_tex.EdgeClampOn()
        self._cut_cap_actor = vtk.vtkActor()
        self._cut_cap_actor.SetMapper(self._cut_cap_mapper)
        self._cut_cap_actor.SetTexture(self._cut_cap_tex)
        self._cut_cap_actor.GetProperty().LightingOff()
        self._cut_cap_actor.PickableOff()
        self._cut_cap_actor.VisibilityOff()
        ren.AddActor(self._cut_cap_actor)

        self._cut_frame_mapper = vtk.vtkPolyDataMapper()
        self._cut_frame_actor = vtk.vtkActor()
        self._cut_frame_actor.SetMapper(self._cut_frame_mapper)
        self._cut_frame_actor.GetProperty().SetColor(0.22, 0.74, 0.97)
        self._cut_frame_actor.GetProperty().SetLineWidth(1.6)
        self._cut_frame_actor.PickableOff()
        self._cut_frame_actor.VisibilityOff()
        ren.AddActor(self._cut_frame_actor)

        # VTK Scalar Color Bar inside the viewport (0.0 -> 1.0 Turbo LUT)
        lut = vtk.vtkLookupTable()
        lut.SetNumberOfTableValues(256)
        lut.SetTableRange(0.0, 1.0)
        turbo = _get_colormap_lut("turbo")
        for i in range(256):
            r, g, b = turbo[i]
            lut.SetTableValue(i, r / 255.0, g / 255.0, b / 255.0, 1.0)
        lut.Build()

        bar = vtk.vtkScalarBarActor()
        bar.SetLookupTable(lut)
        bar.SetTitle("P99 Norm\n")
        bar.SetNumberOfLabels(5)
        bar.SetLabelFormat("%.2f")
        bar.SetVerticalTitleSeparation(14)
        bar.SetTextPad(6)
        bar.SetBarRatio(0.28)
        bar.SetWidth(0.095)
        bar.SetHeight(0.64)
        bar.SetPosition(0.89, 0.16)
        bar.UnconstrainedFontSizeOn()
        tp_title = bar.GetTitleTextProperty()
        tp_title.SetColor(0.89, 0.93, 0.97)
        tp_title.SetFontSize(13)
        tp_title.BoldOn()
        tp_title.ShadowOff()
        tp_lbl = bar.GetLabelTextProperty()
        tp_lbl.SetColor(0.80, 0.85, 0.92)
        tp_lbl.SetFontSize(12)
        tp_lbl.ShadowOff()
        bar.VisibilityOn()
        self._scalar_bar = bar
        ren.AddViewProp(bar)

    def _render_vtk(self) -> None:
        if self._vtk_widget is not None and self._vtk_initialized:
            self._vtk_widget.GetRenderWindow().Render()

    def set_camera(self, preset: str) -> None:
        if self._renderer is None:
            return
        xmin, xmax, ymin, ymax, zmin, zmax = self._bounds
        cx, cy, cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
        diag = max(float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin])), 1.0)
        cam = self._renderer.GetActiveCamera()
        cam.SetFocalPoint(cx, cy, cz)
        if preset == "top":
            cam.SetPosition(cx, cy, cz + 1.9 * diag)
            cam.SetViewUp(0.0, 1.0, 0.0)
        elif preset == "front":
            cam.SetPosition(cx, cy - 1.9 * diag, cz)
            cam.SetViewUp(0.0, 0.0, 1.0)
        elif preset == "side":
            cam.SetPosition(cx + 1.9 * diag, cy, cz)
            cam.SetViewUp(0.0, 0.0, 1.0)
        else:
            cam.SetPosition(cx + 1.55 * diag, cy - 1.55 * diag, cz + 1.25 * diag)
            cam.SetViewUp(0.0, 0.0, 1.0)
        self._renderer.ResetCamera()
        self._render_vtk()

    def _update_ghost_cad(self, mesh: trimesh.Trimesh | None) -> None:
        if not self._enable_vtk or self._ghost_mapper is None or self._ghost_actor is None:
            return
        if mesh is None or len(mesh.faces) == 0:
            self._ghost_actor.VisibilityOff()
            return
        poly = trimesh_to_vtk_polydata(mesh)
        norms = vtk.vtkPolyDataNormals()
        norms.SetInputData(poly)
        norms.ComputePointNormalsOn()
        norms.Update()
        self._ghost_mapper.SetInputData(norms.GetOutput())
        self._ghost_actor.SetVisibility(0 if self._has_stress_mesh else 1)
        b0, b1 = mesh.bounds
        self._bounds = (float(b0[0]), float(b1[0]), float(b0[1]), float(b1[1]), float(b0[2]), float(b1[2]))
        if not self._has_stress_mesh:
            self.set_camera("iso")

    def _upload_3d_stress_mesh(self, result: AristoResult) -> None:
        if not self._enable_vtk or self._stress_mapper is None or self._stress_actor is None:
            return
        if len(result.fea_surface_faces) == 0:
            return
        tm = trimesh.Trimesh(vertices=result.fea_nodes, faces=result.fea_surface_faces, process=False)
        poly = trimesh_to_vtk_polydata(tm)

        nodal = (
            result.von_mises_nodal_p99_norm
            if result.von_mises_nodal_p99_norm is not None
            else result.von_mises_nodal_norm
        )
        lut = _get_colormap_lut("turbo")
        idx = np.clip(np.round(np.asarray(nodal, dtype=np.float64) * 255.0), 0, 255).astype(np.int64)
        rgb = np.ascontiguousarray(lut[idx], dtype=np.uint8)
        vtk_cols = numpy_support.numpy_to_vtk(rgb, deep=True)
        vtk_cols.SetName("StressRGB")
        poly.GetPointData().SetScalars(vtk_cols)

        norms = vtk.vtkPolyDataNormals()
        norms.SetInputData(poly)
        norms.ComputePointNormalsOn()
        norms.SplittingOff()
        norms.Update()

        self._raw_stress_poly = norms.GetOutput()
        self._stress_mapper.SetInputData(self._raw_stress_poly)
        self._stress_actor.VisibilityOn()
        self._has_stress_mesh = True
        if self._ghost_actor is not None:
            self._ghost_actor.VisibilityOff()

        b0 = result.fea_nodes.min(axis=0)
        b1 = result.fea_nodes.max(axis=0)
        self._bounds = (float(b0[0]), float(b1[0]), float(b0[1]), float(b1[1]), float(b0[2]), float(b1[2]))
        self._apply_3d_cutaway(interactive=False)
        self.set_camera("iso")

    def _on_cutaway_changed(self) -> None:
        self._apply_3d_cutaway(interactive=self._dragging)

    def _on_slider_pressed(self) -> None:
        self._dragging = True

    def _on_slider_released(self) -> None:
        self._dragging = False
        self._apply_3d_cutaway(interactive=False)

    def _on_slider_changed(self, val: int) -> None:
        self.lbl_cut_pct.setText(f"{val}%")
        self._apply_3d_cutaway(interactive=self._dragging)

    def _apply_3d_cutaway(self, *, interactive: bool) -> None:
        if not self._enable_vtk or self._stress_mapper is None:
            return
        self._stress_mapper.RemoveAllClippingPlanes()
        if not self.chk_cutaway.isChecked() or self._raw_stress_poly is None:
            if self._raw_stress_poly is not None:
                self._stress_mapper.SetInputData(self._raw_stress_poly)
            if self._cut_cap_actor is not None:
                self._cut_cap_actor.VisibilityOff()
            if self._cut_frame_actor is not None:
                self._cut_frame_actor.VisibilityOff()
            self._render_vtk()
            return

        ax = self.combo_cut_axis.currentText().strip().upper()
        frac = float(np.clip(self.slider_cut.value(), 2, 98)) / 100.0
        xmin, xmax, ymin, ymax, zmin, zmax = self._bounds
        if ax == "X":
            val = xmin + frac * (xmax - xmin)
            origin = (val, 0.5 * (ymin + ymax), 0.5 * (zmin + zmax))
            normal = (-1.0, 0.0, 0.0)
            corners = [(val, ymin, zmin), (val, ymax, zmin), (val, ymax, zmax), (val, ymin, zmax)]
        elif ax == "Y":
            val = ymin + frac * (ymax - ymin)
            origin = (0.5 * (xmin + xmax), val, 0.5 * (zmin + zmax))
            normal = (0.0, -1.0, 0.0)
            corners = [(xmin, val, zmin), (xmax, val, zmin), (xmax, val, zmax), (xmin, val, zmax)]
        else:
            val = zmin + frac * (zmax - zmin)
            origin = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax), val)
            normal = (0.0, 0.0, -1.0)
            corners = [(xmin, ymin, val), (xmax, ymin, val), (xmax, ymax, val), (xmin, ymax, val)]

        self._clip_plane.SetOrigin(*origin)
        self._clip_plane.SetNormal(*normal)
        self._stress_mapper.SetInputData(self._raw_stress_poly)
        self._stress_mapper.AddClippingPlane(self._clip_plane)

        # Cutaway perimeter frame
        if self._cut_frame_mapper is not None and self._cut_frame_actor is not None:
            pts = vtk.vtkPoints()
            lines = vtk.vtkCellArray()
            for c in corners:
                pts.InsertNextPoint(*c)
            for i in range(4):
                ln = vtk.vtkLine()
                ln.GetPointIds().SetId(0, i)
                ln.GetPointIds().SetId(1, (i + 1) % 4)
                lines.InsertNextCell(ln)
            fpoly = vtk.vtkPolyData()
            fpoly.SetPoints(pts)
            fpoly.SetLines(lines)
            self._cut_frame_mapper.SetInputData(fpoly)
            self._cut_frame_actor.VisibilityOn()

        # Solid stress cap stamped cleanly onto the cut plane
        if (
            self._result is not None
            and self._slice_index is not None
            and self._slice_field_elem is not None
            and self._cut_cap_tex is not None
            and self._cut_cap_mapper is not None
            and self._cut_cap_actor is not None
        ):
            sl = render_aristo_slice_rgb_fast(
                self._result.fea_nodes,
                self._result.fea_elements,
                self._slice_field_elem,
                axis=ax,
                slice_pos_pct=float(self.slider_cut.value()),
                max_pixels=360 if interactive else 540,
                blur_radius_mm=0.025 if interactive else 0.035,
                slice_index=self._slice_index,
            )
            h, w, _ = sl.rgb.shape
            solid_px = ~np.all(sl.rgb == _VOID_RGB, axis=2)
            rgba = np.empty((h, w, 4), dtype=np.uint8)
            rgba[:, :, :3] = sl.rgb
            rgba[:, :, 3] = np.where(solid_px, 255, 0).astype(np.uint8)
            rgba_vtk = np.ascontiguousarray(rgba[::-1, :, :])

            img = vtk.vtkImageData()
            img.SetDimensions(w, h, 1)
            img.GetPointData().SetScalars(numpy_support.numpy_to_vtk(rgba_vtk.reshape(-1, 4), deep=True))
            self._cut_cap_tex.SetInputData(img)

            s_coord = float(sl.slice_coord_mm)
            if ax == "X":
                self._cut_cap_plane.SetOrigin(s_coord, sl.u_min_mm, sl.v_min_mm)
                self._cut_cap_plane.SetPoint1(s_coord, sl.u_max_mm, sl.v_min_mm)
                self._cut_cap_plane.SetPoint2(s_coord, sl.u_min_mm, sl.v_max_mm)
            elif ax == "Y":
                self._cut_cap_plane.SetOrigin(sl.u_min_mm, s_coord, sl.v_min_mm)
                self._cut_cap_plane.SetPoint1(sl.u_max_mm, s_coord, sl.v_min_mm)
                self._cut_cap_plane.SetPoint2(sl.u_min_mm, s_coord, sl.v_max_mm)
            else:
                self._cut_cap_plane.SetOrigin(sl.u_min_mm, sl.v_min_mm, s_coord)
                self._cut_cap_plane.SetPoint1(sl.u_max_mm, sl.v_min_mm, s_coord)
                self._cut_cap_plane.SetPoint2(sl.u_min_mm, sl.v_max_mm, s_coord)
            self._cut_cap_plane.Update()
            self._cut_cap_mapper.SetInputData(self._cut_cap_plane.GetOutput())
            self._cut_cap_actor.VisibilityOn()

        self._render_vtk()

    def _on_snapshot_clicked(self) -> None:
        self.snapshot_requested.emit()

    # ------------------------------------------------------------------
    # Context Wiring & Run Control
    # ------------------------------------------------------------------
    def set_context(
        self,
        *,
        stl_path: Path | None,
        fallback_mesh: trimesh.Trimesh | None,
        cad_mesh: trimesh.Trimesh | None,
        primitive_shape: str | None,
        bc_dict: dict[str, Any],
    ) -> None:
        self._stl_path = stl_path
        self._fallback_mesh = fallback_mesh
        self._cad_mesh = cad_mesh
        self._primitive_shape = primitive_shape
        self._bc_dict = dict(bc_dict)
        if not self._has_stress_mesh:
            self._update_ghost_cad(cad_mesh)

    def _log(self, msg: str) -> None:
        self.log_box.appendPlainText(msg)
        self.log_message.emit(msg)

    def run_analysis(self) -> None:
        if self._cad_mesh is None:
            QMessageBox.information(self, "CAD Missing", "Build or load a CAD geometry first.")
            return
        if self._stl_path is None and self._fallback_mesh is None:
            QMessageBox.information(self, "STL Missing", "Run 'Generate Production Lattice' first.")
            return

        self.analysis_started.emit()
        self.btn_run.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.progress.setRange(0, 0)  # indeterminate pulse during FEA
        self._log(f"Running Aristo FEA ({self.combo_fidelity.currentText()}, {self.combo_material.currentText()})...")

        self._thread = QThread(self)
        self._worker = _AristoWorker(
            stl_path=self._stl_path,
            fallback_mesh=self._fallback_mesh,
            cad_mesh=self._cad_mesh,
            primitive_shape=self._primitive_shape,
            bc_dict=self._bc_dict,
            fidelity_label=self.combo_fidelity.currentText(),
            material_name=self.combo_material.currentText(),
        )
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.finished.connect(self._on_solve_finished)
        self._worker.failed.connect(self._on_solve_failed)
        self._worker.finished.connect(self._thread.quit)
        self._worker.failed.connect(self._thread.quit)
        self._thread.start()

    def _on_cancel_clicked(self) -> None:
        if self._worker is not None:
            self._worker.cancel()
        self.btn_cancel.setEnabled(False)
        self.btn_run.setEnabled(True)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._log("Aristo FEA cancellation requested.")
        self.analysis_finished.emit()

    def _on_solve_finished(self, result: AristoResult, elapsed_s: float) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(100)
        self.apply_result(result, elapsed_s=elapsed_s)
        self.analysis_finished.emit()

    def _on_solve_failed(self, err: str) -> None:
        self.btn_run.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self._log(f"ERROR (Aristo FEA): {err}")
        self.analysis_finished.emit()
        if self.isVisible():
            QMessageBox.critical(self, "Aristo FEA Failed", err)

    def apply_result(self, result: AristoResult, *, elapsed_s: float) -> None:
        """Apply a completed ``AristoResult`` to the 3D heatmap viewport and K_t badge."""
        self._result = result
        self._elapsed_s = float(elapsed_s)
        p99_elem = np.asarray(
            result.von_mises_p99_norm
            if result.von_mises_p99_norm is not None
            else result.von_mises,
            dtype=np.float64,
        ).copy()
        if result.quality_mask is not None and not np.all(result.quality_mask):
            nodal_p99 = (
                result.von_mises_nodal_p99_norm
                if result.von_mises_nodal_p99_norm is not None
                else result.von_mises_nodal_norm
            )
            elem_fill = nodal_to_element_mean(nodal_p99, result.fea_elements)
            bad = ~np.asarray(result.quality_mask, dtype=bool)
            p99_elem[bad] = elem_fill[bad]

        self._slice_field_elem = p99_elem
        self._slice_index = AristoSliceIndex(
            result.fea_nodes,
            result.fea_elements,
            p99_elem,
            quality_mask=None,
        )
        backend = result.mesh_quality_report.get("linear_solver", "auto")
        self.lbl_kt_badge.setText(f"K_t = {result.stress_concentration_kt:.2f}")
        self._upload_3d_stress_mesh(result)
        self._log(
            f"Solved in {self._elapsed_s:.2f}s | K_t={result.stress_concentration_kt:.2f} | "
            f"{len(result.fea_elements):,} tets ({backend})"
        )

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if self._vtk_widget is not None and not self._vtk_initialized:
            self._vtk_initialized = True
            self._vtk_widget.Initialize()
            self._vtk_widget.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
            if self._axes_widget is None and self._renderer is not None:
                axes = vtk.vtkAxesActor()
                axes.SetTotalLength(1.0, 1.0, 1.0)
                axes.AxisLabelsOn()
                widget = vtk.vtkOrientationMarkerWidget()
                widget.SetOrientationMarker(axes)
                widget.SetInteractor(self._vtk_widget.GetRenderWindow().GetInteractor())
                widget.SetViewport(0.0, 0.0, 0.14, 0.18)
                widget.SetEnabled(1)
                widget.InteractiveOff()
                self._axes_widget = widget
            self.set_camera("iso")

    def shutdown(self) -> None:
        """Cancel and join any active background FEA thread before window close."""
        if self._worker is not None:
            self._worker.cancel()
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(3000)
        if self._vtk_widget is not None and self._vtk_initialized:
            try:
                self._vtk_widget.Finalize()
            except Exception:
                pass

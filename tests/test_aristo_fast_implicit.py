"""Phase 2A tests: Fast full-part implicit Aristo FEA speedups, CG solver, P99/K_t, and BCs."""

from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pytest
import trimesh

from graphite.aristo.aristo_config import AristoConfig
from graphite.aristo.aristo_solver import run_aristo, simplify_stl_for_fea
from graphite.aristo.linear_solver import pypardiso_available, resolve_linear_solver_key
from graphite.geometry.primitives import generate_primitive
from graphite.geometry.surface_picking import segment_cad_facets
from graphite.implicit.conformal import generate_conformal_lattice


def test_simplify_stl_for_fea_watertight_and_bounds() -> None:
    dense_sphere = trimesh.creation.icosphere(subdivisions=5, radius=6.0)
    assert len(dense_sphere.faces) == 20480
    simplified = simplify_stl_for_fea(dense_sphere, target_max_faces=4000, max_tol_mm=0.05)
    assert simplified.is_watertight
    assert len(simplified.faces) < len(dense_sphere.faces)
    assert np.allclose(simplified.bounds, dense_sphere.bounds, atol=0.15)


def test_cg_vs_direct_solver_correlation_and_force_invariance(tmp_path: Path) -> None:
    cube = generate_primitive("Cube", 6.0)
    stl_in = tmp_path / "cube6.stl"
    cube.export(stl_in)

    lat = generate_conformal_lattice(
        stl_in,
        lattice_type="Gyroid",
        resolution=0.25,
        unit_cell_size=3.0,
        solid_fraction=0.35,
        exact_cad_trim=True,
    )
    seg = segment_cad_facets(cube, mode="convex_hull")
    bot_id = next(c.facet_id for c in seg.clusters if c.label == "-Z (Bottom)")
    top_id = next(c.facet_id for c in seg.clusters if c.label == "+Z (Top)")
    cad_bc = (seg.pick_mesh, seg.face_to_facet, [bot_id], [top_id])

    direct_backend = "pardiso" if pypardiso_available() else "scipy"
    assert resolve_linear_solver_key(AristoConfig(fea_linear_solver="auto"), n_dof=150_000) in (
        "pardiso",
        "cg",
    )

    cfg_direct = AristoConfig(
        fea_mesh_resolution=0.6,
        fea_linear_solver=direct_backend,
        fea_surface_clean_py312_worker=False,
        fea_max_surface_faces=25_000,
        load_magnitude=1.0,
        load_direction=(0.0, 0.0, -1.0),
        load_mode="normal_compression",
    )
    res_direct = run_aristo(lat, cfg_direct, cad_bc_selection=cad_bc)

    cfg_cg = AristoConfig(
        fea_mesh_resolution=0.6,
        fea_linear_solver="cg",
        fea_cg_rtol=1e-4,
        fea_surface_clean_py312_worker=False,
        fea_max_surface_faces=25_000,
        load_magnitude=10.0,
        load_direction=(0.0, 0.0, -1.0),
        load_mode="normal_compression",
    )
    res_cg = run_aristo(lat, cfg_cg, cad_bc_selection=cad_bc)

    assert res_direct.von_mises_p99_norm is not None
    assert res_cg.von_mises_p99_norm is not None
    assert 0.0 <= float(res_direct.von_mises_p99_norm.min()) <= float(res_direct.von_mises_p99_norm.max()) <= 1.0
    assert res_direct.stress_concentration_kt >= 1.0

    # Force-invariance of K_t and correlation between CG (F=10) and direct (F=1)
    assert res_cg.stress_concentration_kt == pytest.approx(res_direct.stress_concentration_kt, rel=2e-2)
    corr = float(np.corrcoef(res_direct.von_mises_p99_norm, res_cg.von_mises_p99_norm)[0, 1])
    assert corr > 0.995


def _watertight_box(extents: list[float], _max_edge: float) -> trimesh.Trimesh:
    m = trimesh.creation.box(extents).subdivide().subdivide()
    m.fix_normals()
    assert m.is_watertight
    return m


def test_tension_bar_and_cantilever_bending_rod_bcs() -> None:
    # 1. Uniaxial tension bar along Z
    bar = _watertight_box([4.0, 4.0, 12.0], 1.2)
    seg_bar = segment_cad_facets(bar, mode="convex_hull")
    bot_id = next(c.facet_id for c in seg_bar.clusters if c.label == "-Z (Bottom)")
    top_id = next(c.facet_id for c in seg_bar.clusters if c.label == "+Z (Top)")

    cfg_ten = AristoConfig(
        fea_mesh_resolution=1.2,
        fea_surface_clean_py312_worker=False,
        load_magnitude=5.0,
        load_direction=(0.0, 0.0, 1.0),
        load_mode="normal_tension",
    )
    res_ten = run_aristo(
        bar,
        cfg_ten,
        cad_bc_selection=(seg_bar.pick_mesh, seg_bar.face_to_facet, [bot_id], [top_id]),
    )
    assert float(res_ten.displacement[:, 2].max()) > 0.0
    assert res_ten.stress_concentration_kt > 0.8

    # 2. Cantilever bending rod along X: -X fixed, +X loaded downward (-Z)
    rod = _watertight_box([16.0, 4.0, 4.0], 1.0)
    seg_rod = segment_cad_facets(rod, mode="convex_hull")
    fix_x = next(c.facet_id for c in seg_rod.clusters if c.label == "-X")
    load_x = next(c.facet_id for c in seg_rod.clusters if c.label == "+X")

    cfg_bend = AristoConfig(
        fea_mesh_resolution=1.2,
        fea_surface_clean_py312_worker=False,
        load_magnitude=2.0,
        load_direction=(0.0, 0.0, -1.0),
        load_mode="full",
    )
    res_bend = run_aristo(
        rod,
        cfg_bend,
        cad_bc_selection=(seg_rod.pick_mesh, seg_rod.face_to_facet, [fix_x], [load_x]),
    )
    tip_nodes = res_bend.fea_nodes[:, 0] > 7.5
    root_elems = res_bend.fea_nodes[res_bend.fea_elements].mean(axis=1)[:, 0] < -4.0
    tip_elems = res_bend.fea_nodes[res_bend.fea_elements].mean(axis=1)[:, 0] > 4.0
    assert float(res_bend.displacement[tip_nodes, 2].mean()) < 0.0
    assert float(res_bend.von_mises[root_elems].mean()) > float(res_bend.von_mises[tip_elems].mean())


def test_fast_element_slice_soft_benchmark_and_visual_png(tmp_path: Path) -> None:
    from PIL import Image

    from graphite.aristo.cross_section_viz import (
        AristoSliceImage,
        AristoSliceIndex,
        render_aristo_slice_rgb_fast,
    )

    cube = generate_primitive("Cube", 8.0)
    stl_in = tmp_path / "cube8.stl"
    cube.export(stl_in)
    lat = generate_conformal_lattice(
        stl_in,
        lattice_type="Gyroid",
        resolution=0.25,
        unit_cell_size=4.0,
        solid_fraction=0.33,
        exact_cad_trim=True,
    )
    seg = segment_cad_facets(cube, mode="convex_hull")
    bot_id = next(c.facet_id for c in seg.clusters if c.label == "-Z (Bottom)")
    top_id = next(c.facet_id for c in seg.clusters if c.label == "+Z (Top)")

    cfg = AristoConfig(
        fea_mesh_resolution=0.65,
        fea_surface_clean_py312_worker=False,
        fea_max_surface_faces=25_000,
        load_mode="normal_compression",
    )
    res = run_aristo(
        lat,
        cfg,
        cad_bc_selection=(seg.pick_mesh, seg.face_to_facet, [bot_id], [top_id]),
    )
    assert res.von_mises_p99_norm is not None

    # Pre-index once, then benchmark interactive slider scrubbing across Y & Z
    sidx = AristoSliceIndex(
        res.fea_nodes, res.fea_elements, res.von_mises_p99_norm, res.quality_mask
    )
    # Warm-up LUT + JIT/cache
    _ = render_aristo_slice_rgb_fast(
        res.fea_nodes,
        res.fea_elements,
        res.von_mises_p99_norm,
        axis="Y",
        slice_pos_pct=50.0,
        max_pixels=360,
        slice_index=sidx,
    )

    timings_ms: list[float] = []
    out_img: AristoSliceImage | None = None
    for pct in (25.0, 40.0, 50.0, 60.0, 75.0):
        sl = render_aristo_slice_rgb_fast(
            res.fea_nodes,
            res.fea_elements,
            res.von_mises_p99_norm,
            axis="Y",
            slice_pos_pct=pct,
            max_pixels=360,
            slice_index=sidx,
        )
        timings_ms.append(sl.elapsed_ms)
        if pct == 50.0:
            out_img = sl

    assert out_img is not None
    assert out_img.cut_tet_count > 100
    assert 0.15 <= out_img.solid_fraction_2d <= 0.85
    assert out_img.rgb.ndim == 3 and out_img.rgb.shape[2] == 3
    assert min(timings_ms) < 40.0

    # Save remote-review PNG under outputs/implicit_studio/phase2b_slices/
    out_dir = Path("outputs/implicit_studio/phase2b_slices")
    out_dir.mkdir(parents=True, exist_ok=True)
    sl_z = render_aristo_slice_rgb_fast(
        res.fea_nodes,
        res.fea_elements,
        res.von_mises_p99_norm,
        axis="Z",
        slice_pos_pct=50.0,
        max_pixels=480,
        slice_index=sidx,
    )
    Image.fromarray(out_img.rgb).save(out_dir / "01_gyroid_y50_element_slice_soft.png")
    Image.fromarray(sl_z.rgb).save(out_dir / "02_gyroid_z50_element_slice_soft.png")


def test_phase2c_aristo_studio_tab_and_end_to_end_ui(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from graphite.ui.aristo_studio_tab import ARISTO_FIDELITY_PRESETS
    from graphite.ui.implicit_state import GenerationResult
    from graphite.ui.implicit_studio import ImplicitStudioWindow

    app = QApplication.instance() or QApplication([])
    assert app is not None

    assert "Fast (1x — ~60k faces)" in ARISTO_FIDELITY_PRESETS
    assert "Robust (4x — ~240k faces, slow)" in ARISTO_FIDELITY_PRESETS
    assert ARISTO_FIDELITY_PRESETS["Robust (4x — ~240k faces, slow)"][0] == 4 * ARISTO_FIDELITY_PRESETS["Fast (1x — ~60k faces)"][0]

    cube = generate_primitive("Cube", 8.0)
    stl_in = tmp_path / "cube8.stl"
    cube.export(stl_in)
    lat = generate_conformal_lattice(
        stl_in,
        lattice_type="Gyroid",
        resolution=0.25,
        unit_cell_size=4.0,
        solid_fraction=0.33,
        exact_cad_trim=True,
    )
    lat_stl = tmp_path / "gyroid8.stl"
    lat.export(lat_stl)

    win = ImplicitStudioWindow(enable_vtk=False)
    try:
        win.state.prim_x_mm = 8.0
        win.state.prim_y_mm = 8.0
        win.state.prim_z_mm = 8.0
        win._sync_widgets_from_state()
        win._rebuild_cad_and_refresh()

        win._on_gen_finished(
            GenerationResult(
                mesh=lat,
                health={"is_watertight": True, "face_count": len(lat.faces), "non_manifold_edges": 0},
                output_dir=tmp_path,
                output_paths=[lat_stl],
                recipe_path=None,
                manifest_path=None,
                mis_pore_mm=None,
                mis_confidence="",
                elapsed_seconds=1.0,
            )
        )
        assert win._tabs.isTabEnabled(2) is True

        # Run Fast (1x) Aristo solve directly via background QThread
        win._aristo_tab.combo_fidelity.setCurrentIndex(0)
        win._aristo_tab.run_analysis()
        deadline = time.perf_counter() + 45.0
        while not win._aristo_tab.btn_run.isEnabled() and time.perf_counter() < deadline:
            app.processEvents()
            time.sleep(0.05)

        assert win._aristo_tab.btn_run.isEnabled() is True
        assert win._aristo_tab._result is not None
        assert "K_t =" in win._aristo_tab.lbl_kt_badge.text()
        assert win._aristo_tab._slice_index is not None
        win._aristo_tab.chk_cutaway.setChecked(True)
        win._aristo_tab.slider_cut.setValue(45)

        # Switching to simulation tab hides design docks/toolbar; switching back restores them
        win._tabs.setCurrentIndex(2)
        assert win._left_dock.isHidden() is True
        assert win._right_dock.isHidden() is True
        assert win._viewport_toolbar.isHidden() is True
        win._tabs.setCurrentIndex(0)
        assert win._left_dock.isHidden() is False
        assert win._right_dock.isHidden() is False
        assert win._viewport_toolbar.isHidden() is False

        # Verify help popup entry for aristo_tab exists & opens cleanly
        dlg = win._show_help_popup("aristo_tab", exec_dialog=False)
        dlg.close()
    finally:
        win.close()

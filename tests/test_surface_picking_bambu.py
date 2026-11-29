"""Unit tests for Bambu-style Convex Hull & Direct CAD facet clustering and lattice BC transfer."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import trimesh

from graphite.geometry.primitives import generate_primitive
from graphite.geometry.surface_picking import (
    FacetCluster,
    FacetSegmentationResult,
    SurfaceBCSelection,
    compute_lay_on_bed_transform,
    map_cad_facets_to_lattice_faces,
    segment_cad_facets,
)
from graphite.implicit.conformal import generate_conformal_lattice


def test_headless_imports_do_not_require_pyvista() -> None:
    code = (
        "import sys; sys.modules['pyvista'] = None; "
        "import graphite.geometry.surface_picking as sp; "
        "import graphite.aristo.cross_section_viz as csviz; "
        "assert callable(sp.segment_cad_facets); "
        "assert callable(csviz.element_slice_field)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_convex_hull_coarse_facets_rounded_cube_and_sphere() -> None:
    stl_path = Path(__file__).resolve().parents[1] / "test_parts" / "rounded-cube.stl"
    if not stl_path.is_file():
        pytest.skip("rounded-cube.stl fixture missing")

    mesh = trimesh.load(str(stl_path), force="mesh")
    # Default 30-degree curved slicing turns rounded edges & corners into symmetric slices
    seg = segment_cad_facets(
        mesh,
        mode="convex_hull",
        hull_angle_deg=2.0,
        min_area_fraction=0.015,
        curved_slice_deg=30.0,
    )
    assert isinstance(seg, FacetSegmentationResult)
    assert seg.mode == "convex_hull"
    planar_clusters = [c for c in seg.clusters if c.is_planar]
    curved_clusters = [c for c in seg.clusters if not c.is_planar]
    assert len(planar_clusters) == 6
    assert len(curved_clusters) == 32  # 24 edge 30-deg strips + 8 octant corner caps
    assert len(seg.clusters) == 38
    assert len(seg.face_to_facet) == len(seg.pick_mesh.faces)
    assert np.all(seg.face_to_facet >= 0)

    # Frame-aligned slicing stays rotation-invariant under arbitrary orientation
    rot_mesh = mesh.copy()
    rot_mesh.apply_transform(trimesh.transformations.rotation_matrix(np.radians(37.0), [1.0, 0.7, 0.3]))
    seg_rot = segment_cad_facets(rot_mesh, mode="convex_hull", curved_slice_deg=30.0)
    assert len([c for c in seg_rot.clusters if c.is_planar]) == 6
    assert len([c for c in seg_rot.clusters if not c.is_planar]) == 32

    # Flat-only mode drops fillets cleanly to the 6 flat faces
    seg_flat_only = segment_cad_facets(
        mesh,
        mode="convex_hull",
        hull_angle_deg=2.0,
        min_area_fraction=0.015,
        curved_slice_deg=None,
    )
    assert len(seg_flat_only.clusters) == 6
    assert seg_flat_only.dropped_sliver_count > 50

    # Cylinder gets 2 planar caps + 12 angular 30-degree barrel slices
    cyl = generate_primitive("Cylinder", 10.0)
    seg_cyl = segment_cad_facets(cyl, mode="convex_hull", curved_slice_deg=30.0)
    assert len([c for c in seg_cyl.clusters if c.is_planar]) == 2
    assert len([c for c in seg_cyl.clusters if not c.is_planar]) == 12

    # Purely curved sphere produces 38 geodesic patches by default, or top-K in flat-only mode
    sphere = generate_primitive("Sphere", 10.0)
    seg_sph_30 = segment_cad_facets(sphere, mode="convex_hull", curved_slice_deg=30.0)
    assert len(seg_sph_30.clusters) == 38
    seg_sph_flat = segment_cad_facets(
        sphere, mode="convex_hull", min_area_fraction=0.05, top_k_fallback=6, curved_slice_deg=None
    )
    assert len(seg_sph_flat.clusters) == 6


def test_direct_mode_analytic_primitives_and_concave_fallback() -> None:
    cube = generate_primitive("Cube", 10.0)
    seg_cube = segment_cad_facets(cube, mode="direct", primitive_shape="Cube")
    assert len(seg_cube.clusters) == 6
    assert all(isinstance(c, FacetCluster) and c.is_planar for c in seg_cube.clusters)
    assert sum(c.area_mm2 for c in seg_cube.clusters) == pytest.approx(600.0, rel=1e-4)

    tube = generate_primitive("Tube", 10.0)
    seg_tube = segment_cad_facets(tube, mode="direct", primitive_shape="Tube")
    assert {c.label for c in seg_tube.clusters} == {
        "+Z (Top Ring)",
        "-Z (Bottom Ring)",
        "Outer Wall",
        "Inner Bore",
    }

    # Degenerate planar sheet falls back cleanly from convex_hull to direct mode
    flat_quad = trimesh.Trimesh(
        vertices=[[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]],
        faces=[[0, 1, 2], [0, 2, 3]],
    )
    seg_flat = segment_cad_facets(flat_quad, mode="convex_hull")
    assert seg_flat.mode == "direct"
    assert len(seg_flat.clusters) == 1


def test_map_convex_hull_facets_to_trimmed_lattice_excludes_internal_pores(tmp_path: Path) -> None:
    cube = generate_primitive("Cube", 8.0)
    stl_in = tmp_path / "cube8.stl"
    cube.export(stl_in)

    lattice = generate_conformal_lattice(
        stl_in,
        lattice_type="Gyroid",
        resolution=0.25,
        unit_cell_size=4.0,
        solid_fraction=0.33,
        exact_cad_trim=True,
    )
    assert len(lattice.faces) > 100

    seg = segment_cad_facets(cube, mode="convex_hull")
    assert len(seg.clusters) == 6
    top_facet = next(c for c in seg.clusters if c.label == "+Z (Top)")
    bot_facet = next(c for c in seg.clusters if c.label == "-Z (Bottom)")

    top_mask, top_area = map_cad_facets_to_lattice_faces(
        seg.pick_mesh,
        seg.face_to_facet,
        [top_facet.facet_id],
        np.asarray(lattice.vertices),
        np.asarray(lattice.faces),
        distance_tol_mm=0.08,
        normal_cos_min=0.92,
    )
    bot_mask, bot_area = map_cad_facets_to_lattice_faces(
        seg.pick_mesh,
        seg.face_to_facet,
        [bot_facet.facet_id],
        np.asarray(lattice.vertices),
        np.asarray(lattice.faces),
        distance_tol_mm=0.08,
        normal_cos_min=0.92,
    )

    assert top_area == pytest.approx(64.0, rel=1e-4)
    assert bot_area == pytest.approx(64.0, rel=1e-4)
    assert np.any(top_mask)
    assert np.any(bot_mask)
    assert not np.any(top_mask & bot_mask)

    top_verts = lattice.vertices[lattice.faces[top_mask]]
    assert np.allclose(top_verts[:, :, 2], 4.0, atol=0.08)
    assert np.all(lattice.face_normals[top_mask, 2] > 0.90)

    # Test Lay-on-Bed transform aligns +Z top face to Z=0 pointing -Z
    xform = compute_lay_on_bed_transform(top_facet.normal, cube.vertices)
    transformed = trimesh.transform_points(cube.vertices, xform)
    assert float(transformed[:, 2].min()) == pytest.approx(0.0, abs=1e-6)
    assert float(transformed[:, 2].max()) == pytest.approx(8.0, abs=1e-6)

    sel = SurfaceBCSelection(fixed_facet_ids=[bot_facet.facet_id], load_facet_ids=[top_facet.facet_id])
    assert sel.mode == "convex_hull"


def test_phase1b_picker_dialog_state_roundtrip_and_studio_tab_gating(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QApplication

    from graphite.ui.implicit_state import GenerationResult, ImplicitStudioState
    from graphite.ui.implicit_studio import ImplicitStudioWindow
    from graphite.ui.surface_picker_dialog import SurfacePickerDialog

    app = QApplication.instance() or QApplication([])
    assert app is not None

    # 1. State BC dict roundtrip & backward compatibility
    state = ImplicitStudioState()
    state.aristo_bc["load_mode"] = "tension"
    state.aristo_bc["fixed_facet_ids"] = [0]
    recipe = state.to_recipe_dict()
    restored = ImplicitStudioState.from_recipe_dict(recipe)
    assert restored.aristo_bc["load_mode"] == "tension"
    assert restored.aristo_bc["fixed_facet_ids"] == [0]

    legacy_recipe = dict(recipe)
    legacy_recipe.pop("aristo_bc", None)
    legacy_restored = ImplicitStudioState.from_recipe_dict(legacy_recipe)
    assert legacy_restored.aristo_bc["mode"] == "convex_hull"

    # 2. SurfacePickerDialog interactive assignment (Aristo)
    cube = generate_primitive("Cube", 10.0)
    dlg_a = SurfacePickerDialog(cube, sim_mode="aristo", enable_vtk=False)
    try:
        assert dlg_a.segmentation is not None and len(dlg_a.segmentation.clusters) == 6
        dlg_a._rb_load.setChecked(True)
        side_cluster = next(c for c in dlg_a.segmentation.clusters if abs(c.normal[0]) > 0.9)
        dlg_a.apply_role_to_facet(side_cluster.facet_id)
        dlg_a._combo_load_mode.setCurrentIndex(2)  # Custom vector
        dlg_a._vec_spins[0].setValue(1.0)
        dlg_a._vec_spins[2].setValue(-0.5)
        sel_a = dlg_a.get_selection()
        assert side_cluster.facet_id in sel_a.load_facet_ids
        assert sel_a.load_mode == "vector"
        assert sel_a.load_vector[0] == pytest.approx(1.0)
    finally:
        dlg_a.close()

    # 3. ImplicitStudioWindow tab gating + stale banner behavior
    win = ImplicitStudioWindow(enable_vtk=False)
    try:
        assert win._tabs.count() == 3
        assert win._tabs.isTabEnabled(2) is False
        assert win._aristo_stale_banner.isHidden() is True

        fake_stl = tmp_path / "dummy_lattice.stl"
        cube.export(fake_stl)
        res = GenerationResult(
            mesh=cube,
            health={"is_watertight": True, "face_count": len(cube.faces), "non_manifold_edges": 0},
            output_dir=tmp_path,
            output_paths=[fake_stl],
            recipe_path=None,
            manifest_path=None,
            mis_pore_mm=None,
            mis_confidence="",
            elapsed_seconds=0.5,
        )
        win._on_gen_finished(res)
        assert win._tabs.isTabEnabled(2) is True
        assert win._sim_mesh_stale is False
        assert win._aristo_stale_banner.isHidden() is True
        assert "dummy_lattice.stl" in win._lbl_aristo_stl.text()

        # Modify a parameter -> marks simulation mesh stale and shows amber banner
        win._spin_shell_t.setValue(win._spin_shell_t.value() + 0.2)
        assert win._sim_mesh_stale is True
        assert win._aristo_stale_banner.isHidden() is False

        # Opening surface picker from window without blocking succeeds cleanly
        picker_dlg = win._open_surface_picker("aristo", exec_dialog=False)
        assert picker_dlg is not None
        picker_dlg.close()
    finally:
        win.close()

"""Surface visualization, Bambu-style Convex-Hull CAD facet clustering, and lattice BC transfer."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as sparse_connected_components
import trimesh
from trimesh.graph import connected_components


@dataclass(frozen=True)
class FacetCluster:
    """Logical selectable CAD surface region (coarse hull plane or direct CAD patch)."""

    facet_id: int
    label: str
    face_indices: np.ndarray
    normal: tuple[float, float, float]
    centroid: tuple[float, float, float]
    area_mm2: float
    is_planar: bool


@dataclass
class FacetSegmentationResult:
    """Output of ``segment_cad_facets`` for both Convex Hull and Direct CAD modes."""

    mode: Literal["convex_hull", "direct"]
    pick_mesh: trimesh.Trimesh
    face_to_facet: np.ndarray
    clusters: list[FacetCluster]
    dropped_sliver_count: int = 0


@dataclass
class SurfaceBCSelection:
    """Serializable boundary condition selection over segmented CAD facets."""

    fixed_facet_ids: list[int] = field(default_factory=list)
    load_facet_ids: list[int] = field(default_factory=list)
    mode: Literal["convex_hull", "direct"] = "convex_hull"
    load_mode: Literal["compression", "tension", "vector"] = "compression"
    load_vector: tuple[float, float, float] = (0.0, 0.0, -1.0)
    vocal_inlet_z: Literal["+z", "-z"] = "+z"
    hull_angle_deg: float = 2.0
    min_area_fraction: float = 0.015
    curved_slice_deg: float | None = 30.0


def compute_face_surface_ids(mesh: trimesh.Trimesh, feature_angle: float) -> np.ndarray:
    """
    Assign each triangle a logical Surface ID by grouping adjacent faces whose
    dihedral angle is *smaller* than ``feature_angle`` (degrees).

    Adjacent faces with angle >= threshold form a crease / separate surfaces.
    Isolated triangles (not merged into any pair+) get unique IDs after the groups.
    """
    angle_rad = np.radians(float(feature_angle))
    n_faces = len(mesh.faces)
    surface_ids = np.full(n_faces, -1, dtype=np.int64)

    if n_faces == 0:
        return surface_ids.astype(int)

    if len(mesh.face_adjacency) == 0:
        surface_ids[:] = np.arange(n_faces, dtype=np.int64)
        return surface_ids.astype(int)

    angle_ok = mesh.face_adjacency_angles < angle_rad
    adjacency = mesh.face_adjacency[angle_ok]
    facets = connected_components(
        adjacency, nodes=np.arange(n_faces, dtype=np.int64), min_len=2
    )

    for i, facet in enumerate(facets):
        surface_ids[np.asarray(facet, dtype=np.int64)] = i

    unassigned = surface_ids < 0
    num_unassigned = int(np.sum(unassigned))
    if num_unassigned > 0:
        surface_ids[unassigned] = np.arange(
            len(facets), len(facets) + num_unassigned, dtype=np.int64
        )

    return surface_ids.astype(int)


def _cardinal_label(normal: np.ndarray, *, cos_tol: float = 0.965) -> str | None:
    axes = (
        (np.array([1.0, 0.0, 0.0]), "+X"),
        (np.array([-1.0, 0.0, 0.0]), "-X"),
        (np.array([0.0, 1.0, 0.0]), "+Y"),
        (np.array([0.0, -1.0, 0.0]), "-Y"),
        (np.array([0.0, 0.0, 1.0]), "+Z (Top)"),
        (np.array([0.0, 0.0, -1.0]), "-Z (Bottom)"),
    )
    for vec, name in axes:
        if float(np.dot(normal, vec)) >= cos_tol:
            return name
    return None


def _build_clusters_from_groups(
    mesh: trimesh.Trimesh,
    groups: list[tuple[np.ndarray, bool, str | None]],
) -> tuple[np.ndarray, list[FacetCluster]]:
    n_faces = len(mesh.faces)
    normals = np.asarray(mesh.face_normals, dtype=np.float64)
    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    centroids = np.asarray(mesh.triangles_center, dtype=np.float64)

    enriched: list[tuple[float, np.ndarray, bool, str | None]] = []
    for f_idx, is_planar, preset_label in groups:
        idx_arr = np.asarray(f_idx, dtype=np.int64)
        if idx_arr.size == 0:
            continue
        area = float(areas[idx_arr].sum())
        enriched.append((area, idx_arr, bool(is_planar), preset_label))

    enriched.sort(key=lambda item: item[0], reverse=True)

    face_to_facet = np.full(n_faces, -1, dtype=np.int64)
    clusters: list[FacetCluster] = []
    label_counts: dict[str, int] = {}

    for fid, (area, idx_arr, is_planar, preset_label) in enumerate(enriched):
        face_to_facet[idx_arr] = fid
        w = np.maximum(areas[idx_arr], 1e-12)
        n_avg = (normals[idx_arr] * w[:, None]).sum(axis=0)
        n_norm = float(np.linalg.norm(n_avg))
        if n_norm > 1e-12:
            n_avg = n_avg / n_norm
        else:
            n_avg = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        c_avg = (centroids[idx_arr] * w[:, None]).sum(axis=0) / float(w.sum())

        if preset_label is not None:
            label = preset_label
        else:
            base = _cardinal_label(n_avg) if is_planar else None
            if base is None:
                base = "Hull Plane" if is_planar else "Curved Slice"
            cnt = label_counts.get(base, 0) + 1
            label_counts[base] = cnt
            label = base if (cnt == 1 and base.startswith(("+", "-"))) else f"{base} #{cnt}"

        clusters.append(
            FacetCluster(
                facet_id=fid,
                label=label,
                face_indices=idx_arr,
                normal=(float(n_avg[0]), float(n_avg[1]), float(n_avg[2])),
                centroid=(float(c_avg[0]), float(c_avg[1]), float(c_avg[2])),
                area_mm2=area,
                is_planar=is_planar,
            )
        )

    return face_to_facet, clusters


def _segment_analytic_primitive(
    cad_mesh: trimesh.Trimesh,
    primitive_shape: str,
) -> tuple[np.ndarray, list[FacetCluster]] | None:
    shape_key = primitive_shape.strip().lower()
    normals = np.asarray(cad_mesh.face_normals, dtype=np.float64)
    centroids = np.asarray(cad_mesh.triangles_center, dtype=np.float64)
    n_faces = len(cad_mesh.faces)
    if n_faces == 0:
        return np.empty(0, dtype=np.int64), []

    groups: list[tuple[np.ndarray, bool, str | None]] = []
    if shape_key in ("cube", "box"):
        axis_idx = np.argmax(np.abs(normals), axis=1)
        signs = np.sign(normals[np.arange(n_faces), axis_idx])
        specs = (
            (2, 1.0, "+Z (Top)"),
            (2, -1.0, "-Z (Bottom)"),
            (0, 1.0, "+X"),
            (0, -1.0, "-X"),
            (1, 1.0, "+Y"),
            (1, -1.0, "-Y"),
        )
        for ax, sgn, lbl in specs:
            idx = np.flatnonzero((axis_idx == ax) & (signs == sgn))
            if idx.size:
                groups.append((idx, True, lbl))
        return _build_clusters_from_groups(cad_mesh, groups)

    if shape_key == "cylinder":
        top = np.flatnonzero(normals[:, 2] > 0.9)
        bot = np.flatnonzero(normals[:, 2] < -0.9)
        wall = np.flatnonzero(np.abs(normals[:, 2]) <= 0.9)
        for idx, is_p, lbl in (
            (top, True, "+Z (Top Cap)"),
            (bot, True, "-Z (Bottom Cap)"),
            (wall, False, "Cylindrical Wall"),
        ):
            if idx.size:
                groups.append((idx, is_p, lbl))
        return _build_clusters_from_groups(cad_mesh, groups)

    if shape_key in ("tube", "sleeve"):
        top = np.flatnonzero(normals[:, 2] > 0.9)
        bot = np.flatnonzero(normals[:, 2] < -0.9)
        side = np.flatnonzero(np.abs(normals[:, 2]) <= 0.9)
        if side.size:
            center_xy = 0.5 * (cad_mesh.bounds[0][:2] + cad_mesh.bounds[1][:2])
            radial = centroids[side, :2] - center_xy[None, :]
            r_dot = np.sum(radial * normals[side, :2], axis=1)
            outer = side[r_dot >= 0.0]
            inner = side[r_dot < 0.0]
        else:
            outer = np.empty(0, dtype=np.int64)
            inner = np.empty(0, dtype=np.int64)
        for idx, is_p, lbl in (
            (top, True, "+Z (Top Ring)"),
            (bot, True, "-Z (Bottom Ring)"),
            (outer, False, "Outer Wall"),
            (inner, False, "Inner Bore"),
        ):
            if idx.size:
                groups.append((idx, is_p, lbl))
        return _build_clusters_from_groups(cad_mesh, groups)

    if shape_key in ("sphere", "torus", "toros"):
        lbl = "Sphere Surface" if shape_key == "sphere" else "Torus Surface"
        return _build_clusters_from_groups(
            cad_mesh, [(np.arange(n_faces, dtype=np.int64), False, lbl)]
        )

    return None


def _octahedral_30_directions() -> np.ndarray:
    """38 symmetric directions (~30 deg angular spacing: 6 cardinal, 24 edge at 30/60 deg, 8 octants)."""
    dirs: list[list[float]] = []
    for ax in range(3):
        for s in (-1.0, 1.0):
            v = [0.0, 0.0, 0.0]
            v[ax] = s
            dirs.append(v)
    c30, s30 = float(np.cos(np.radians(30.0))), float(np.sin(np.radians(30.0)))
    for i, j in ((0, 1), (0, 2), (1, 2)):
        for si in (-1.0, 1.0):
            for sj in (-1.0, 1.0):
                for a, b in ((c30, s30), (s30, c30)):
                    v = [0.0, 0.0, 0.0]
                    v[i] = si * a
                    v[j] = sj * b
                    dirs.append(v)
    k = float(1.0 / np.sqrt(3.0))
    for sx in (-k, k):
        for sy in (-k, k):
            for sz in (-k, k):
                dirs.append([sx, sy, sz])
    return np.asarray(dirs, dtype=np.float64)


def _rhombicuboctahedral_directions() -> np.ndarray:
    """26 symmetric directions (~45 deg spacing: 6 cardinal, 12 edges, 8 octant corners)."""
    dirs = [
        [float(x), float(y), float(z)]
        for x in (-1, 0, 1)
        for y in (-1, 0, 1)
        for z in (-1, 0, 1)
        if not (x == 0 and y == 0 and z == 0)
    ]
    arr = np.asarray(dirs, dtype=np.float64)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def _slice_direction_bank(curved_slice_deg: float) -> np.ndarray:
    """Return unit spherical bin directions tailored to the requested curved slice angle."""
    deg = float(curved_slice_deg)
    if deg <= 22.5:
        ico = trimesh.creation.icosphere(subdivisions=2)
        verts = np.asarray(ico.vertices, dtype=np.float64)
        return verts / np.linalg.norm(verts, axis=1, keepdims=True)
    if deg <= 37.5:
        return _octahedral_30_directions()
    return _rhombicuboctahedral_directions()


def _orthonormal_flat_frame(
    flat_normals: list[np.ndarray],
    flat_areas: list[float],
) -> np.ndarray:
    """Align slice directions to dominant Stage-A flat face normals for rotation invariance."""
    if not flat_normals:
        return np.eye(3, dtype=np.float64)
    order = np.argsort(-np.asarray(flat_areas, dtype=np.float64))
    z_ax = flat_normals[int(order[0])]
    x_ax: np.ndarray | None = None
    for idx in order[1:]:
        cand = flat_normals[int(idx)] - float(np.dot(flat_normals[int(idx)], z_ax)) * z_ax
        nrm = float(np.linalg.norm(cand))
        if nrm > 0.5:
            x_ax = cand / nrm
            break
    if x_ax is None:
        ref = np.array([1.0, 0.0, 0.0]) if abs(float(z_ax[0])) < 0.8 else np.array([0.0, 1.0, 0.0])
        x_ax = np.cross(ref, z_ax)
        x_ax = x_ax / max(float(np.linalg.norm(x_ax)), 1e-12)
    y_ax = np.cross(z_ax, x_ax)
    return np.column_stack([x_ax, y_ax, z_ax])


def _absorb_small_curved_fragments(
    gid: np.ndarray,
    *,
    first_curved_id: int,
    adj: np.ndarray,
    normals: np.ndarray,
    areas: np.ndarray,
    min_fragment_area: float,
) -> int:
    """Merge tiny sub-threshold curved Voronoi fragments into their best-aligned neighbor."""
    absorbed = 0
    while True:
        uids = np.unique(gid)
        curved_u = [int(u) for u in uids if int(u) >= first_curved_id]
        if not curved_u:
            break
        grp_areas = {int(u): float(areas[gid == u].sum()) for u in uids}
        small = [u for u in curved_u if grp_areas[u] < min_fragment_area]
        if not small:
            break
        u = min(small, key=lambda k: grp_areas[k])
        mask_edge = ((gid[adj[:, 0]] == u) & (gid[adj[:, 1]] != u)) | (
            (gid[adj[:, 1]] == u) & (gid[adj[:, 0]] != u)
        )
        nbs = {
            int(gid[b if int(gid[a]) == u else a])
            for a, b in adj[mask_edge]
        }
        nbs.discard(u)
        if not nbs:
            break
        n_u = (normals[gid == u] * areas[gid == u, None]).sum(axis=0)
        n_u /= max(float(np.linalg.norm(n_u)), 1e-12)

        def _nb_dot(ng: int) -> float:
            n_g = (normals[gid == ng] * areas[gid == ng, None]).sum(axis=0)
            n_g /= max(float(np.linalg.norm(n_g)), 1e-12)
            return float(np.dot(n_u, n_g))

        best_nb = max(nbs, key=_nb_dot)
        gid[gid == u] = best_nb
        absorbed += 1
    return absorbed


def _segment_convex_hull(
    cad_mesh: trimesh.Trimesh,
    *,
    hull_angle_deg: float = 2.0,
    min_area_fraction: float = 0.015,
    min_area_mm2: float = 0.05,
    top_k_fallback: int = 8,
    curved_slice_deg: float | None = 30.0,
) -> FacetSegmentationResult | None:
    """
    Bambu/Prusa 'Lay on Face' coarse 3D convex-hull facet clustering.

    Stage A locks true flat planes (`hull_angle_deg`). When ``curved_slice_deg`` is
    positive (default 30 deg), Stage B partitions remaining rounded edges, corners,
    cylinders, or spheres into uniform angular slices instead of dropping them.
    """
    verts = np.asarray(cad_mesh.vertices, dtype=np.float64)
    if len(verts) < 4:
        return None
    centered = verts - verts.mean(axis=0, keepdims=True)
    singular_vals = np.linalg.svd(centered, compute_uv=False)
    if singular_vals.size < 3 or singular_vals[0] <= 1e-12 or singular_vals[2] <= 1e-6 * singular_vals[0]:
        return None

    try:
        hull = cad_mesh.convex_hull
    except Exception:
        return None
    if (
        hull is None
        or len(hull.faces) < 4
        or not np.isfinite(hull.volume)
        or abs(float(hull.volume)) <= 1e-8
    ):
        return None

    n_hull = len(hull.faces)
    areas = np.asarray(hull.area_faces, dtype=np.float64)
    normals = np.asarray(hull.face_normals, dtype=np.float64)
    total_area = max(float(areas.sum()), 1e-12)
    min_area = max(float(min_area_mm2), float(min_area_fraction) * total_area)

    adj = np.asarray(hull.face_adjacency, dtype=np.int64)
    dots = np.sum(normals[adj[:, 0]] * normals[adj[:, 1]], axis=1) if len(adj) > 0 else np.empty(0, dtype=np.float64)
    if len(adj) > 0:
        keep = dots >= float(np.cos(np.radians(float(hull_angle_deg))))
        edges = adj[keep]
        if len(edges) > 0:
            g = csr_matrix(
                (np.ones(len(edges), dtype=np.int8), (edges[:, 0], edges[:, 1])),
                shape=(n_hull, n_hull),
            )
            g = g + g.T
        else:
            g = csr_matrix((n_hull, n_hull), dtype=np.int8)
    else:
        g = csr_matrix((n_hull, n_hull), dtype=np.int8)

    n_comp, labels = sparse_connected_components(g, directed=False)
    comp_items: list[tuple[float, np.ndarray]] = []
    for cid in range(n_comp):
        tri_idx = np.flatnonzero(labels == cid)
        if tri_idx.size == 0:
            continue
        comp_items.append((float(areas[tri_idx].sum()), tri_idx))
    comp_items.sort(key=lambda it: it[0], reverse=True)

    if curved_slice_deg is None or float(curved_slice_deg) <= 0.0:
        surviving = [tri_idx for area, tri_idx in comp_items if area >= min_area]
        dropped = len(comp_items) - len(surviving)
        if not surviving:
            k = max(1, min(int(top_k_fallback), len(comp_items)))
            surviving = [tri_idx for _area, tri_idx in comp_items[:k]]
            dropped = max(0, len(comp_items) - len(surviving))

        kept_idx = np.concatenate(surviving)
        pick_mesh = trimesh.Trimesh(
            vertices=np.asarray(hull.vertices, dtype=np.float64),
            faces=np.asarray(hull.faces[kept_idx], dtype=np.int64),
            process=False,
        )
        groups: list[tuple[np.ndarray, bool, str | None]] = []
        cursor = 0
        for tri_idx in surviving:
            cnt = int(tri_idx.size)
            groups.append((np.arange(cursor, cursor + cnt, dtype=np.int64), True, None))
            cursor += cnt
        face_to_facet, clusters = _build_clusters_from_groups(pick_mesh, groups)
        return FacetSegmentationResult(
            mode="convex_hull",
            pick_mesh=pick_mesh,
            face_to_facet=face_to_facet,
            clusters=clusters,
            dropped_sliver_count=dropped,
        )

    # Stage A: Lock true flat planar anchors (>= max(2.5%, min_area_fraction) or sharp-creased >= 0.5%)
    flat_threshold = max(float(min_area_mm2), max(0.025, float(min_area_fraction)) * total_area)
    sharp_threshold = max(float(min_area_mm2), 0.005 * total_area)
    sharp_cos = float(np.cos(np.radians(18.0)))

    flat_ids = np.full(n_hull, -1, dtype=np.int64)
    flat_normals: list[np.ndarray] = []
    flat_areas: list[float] = []
    fid = 0
    for area, tri_idx in comp_items:
        is_flat = area >= flat_threshold
        if not is_flat and area >= sharp_threshold and len(adj) > 0:
            in_c = np.zeros(n_hull, dtype=bool)
            in_c[tri_idx] = True
            b_mask = in_c[adj[:, 0]] != in_c[adj[:, 1]]
            if np.any(b_mask):
                b_edges = hull.face_adjacency_edges[b_mask]
                edge_lens = np.linalg.norm(
                    hull.vertices[b_edges[:, 0]] - hull.vertices[b_edges[:, 1]], axis=1
                )
                sharp_mask = dots[b_mask] < sharp_cos
                sharp_ratio = float(edge_lens[sharp_mask].sum()) / max(float(edge_lens.sum()), 1e-12)
                is_flat = sharp_ratio >= 0.85
            else:
                is_flat = True
        if is_flat:
            flat_ids[tri_idx] = fid
            n_avg = (normals[tri_idx] * areas[tri_idx, None]).sum(axis=0)
            n_avg /= max(float(np.linalg.norm(n_avg)), 1e-12)
            flat_normals.append(n_avg)
            flat_areas.append(area)
            fid += 1

    # Stage B: Frame-aligned angular slices for remaining curved hull faces
    rem = np.flatnonzero(flat_ids < 0)
    gid = flat_ids.copy()
    absorbed = 0
    if rem.size > 0:
        frame = _orthonormal_flat_frame(flat_normals, flat_areas)
        cand_dirs = (frame @ _slice_direction_bank(float(curved_slice_deg)).T).T
        if flat_normals:
            fn_arr = np.asarray(flat_normals, dtype=np.float64)
            max_dot = (cand_dirs @ fn_arr.T).max(axis=1)
            filtered = cand_dirs[max_dot < float(np.cos(np.radians(12.0)))]
            if len(filtered) > 0:
                cand_dirs = filtered

        bins = np.argmax(normals[rem] @ cand_dirs.T, axis=1)
        bin_of = np.full(n_hull, -1, dtype=np.int64)
        bin_of[rem] = bins
        if len(adj) > 0:
            same = (bin_of[adj[:, 0]] >= 0) & (bin_of[adj[:, 0]] == bin_of[adj[:, 1]])
            b_edges = adj[same]
            if len(b_edges) > 0:
                g2 = csr_matrix(
                    (np.ones(len(b_edges), dtype=np.int8), (b_edges[:, 0], b_edges[:, 1])),
                    shape=(n_hull, n_hull),
                )
                g2 = g2 + g2.T
            else:
                g2 = csr_matrix((n_hull, n_hull), dtype=np.int8)
        else:
            g2 = csr_matrix((n_hull, n_hull), dtype=np.int8)

        nc2, lb2 = sparse_connected_components(g2, directed=False)
        next_id = fid
        for c2 in range(nc2):
            idx2 = np.flatnonzero((lb2 == c2) & (flat_ids < 0))
            if idx2.size > 0:
                gid[idx2] = next_id
                next_id += 1

        absorbed = _absorb_small_curved_fragments(
            gid,
            first_curved_id=fid,
            adj=adj,
            normals=normals,
            areas=areas,
            min_fragment_area=max(float(min_area_mm2), 0.0008 * total_area),
        )

    groups_all: list[tuple[np.ndarray, bool, str | None]] = []
    for uid in np.unique(gid):
        idx_u = np.flatnonzero(gid == int(uid))
        if idx_u.size == 0:
            continue
        groups_all.append((idx_u, int(uid) < fid, None))

    pick_mesh = trimesh.Trimesh(
        vertices=np.asarray(hull.vertices, dtype=np.float64),
        faces=np.asarray(hull.faces, dtype=np.int64),
        process=False,
    )
    face_to_facet, clusters = _build_clusters_from_groups(pick_mesh, groups_all)
    return FacetSegmentationResult(
        mode="convex_hull",
        pick_mesh=pick_mesh,
        face_to_facet=face_to_facet,
        clusters=clusters,
        dropped_sliver_count=absorbed,
    )


def _segment_direct_cad(
    cad_mesh: trimesh.Trimesh,
    *,
    primitive_shape: str | None = None,
    seed_angle_deg: float = 3.0,
    smooth_angle_deg: float = 28.0,
    min_area_fraction: float = 0.015,
) -> FacetSegmentationResult:
    """Direct CAD mesh clustering for concave interiors, inner bores, or curved surfaces."""
    if primitive_shape:
        analytic = _segment_analytic_primitive(cad_mesh, primitive_shape)
        if analytic is not None:
            f_map, clusters = analytic
            return FacetSegmentationResult(
                mode="direct",
                pick_mesh=cad_mesh,
                face_to_facet=f_map,
                clusters=clusters,
                dropped_sliver_count=0,
            )

    n_faces = len(cad_mesh.faces)
    normals = np.asarray(cad_mesh.face_normals, dtype=np.float64)
    areas = np.asarray(cad_mesh.area_faces, dtype=np.float64)
    total_area = max(float(areas.sum()), 1e-12)
    min_area = float(np.clip(min_area_fraction, 0.0, 0.25)) * total_area

    neighbors: list[list[int]] = [[] for _ in range(n_faces)]
    if len(cad_mesh.face_adjacency) > 0:
        for a, b in cad_mesh.face_adjacency:
            ia, ib = int(a), int(b)
            neighbors[ia].append(ib)
            neighbors[ib].append(ia)

    cos_seed = float(np.cos(np.radians(float(seed_angle_deg))))
    cos_smooth = float(np.cos(np.radians(float(smooth_angle_deg))))
    assigned = np.zeros(n_faces, dtype=bool)
    raw_groups: list[tuple[list[int], bool]] = []

    order = np.argsort(-areas)
    for seed in order:
        s_idx = int(seed)
        if assigned[s_idx]:
            continue
        seed_n = normals[s_idx]
        comp: list[int] = [s_idx]
        visited = {s_idx}
        q = deque([s_idx])
        while q:
            cur = q.popleft()
            for nb in neighbors[cur]:
                if nb in visited or assigned[nb]:
                    continue
                if float(np.dot(normals[nb], seed_n)) >= cos_seed:
                    visited.add(nb)
                    comp.append(nb)
                    q.append(nb)
        if float(areas[comp].sum()) >= min_area:
            assigned[comp] = True
            raw_groups.append((comp, True))

    for seed in order:
        s_idx = int(seed)
        if assigned[s_idx]:
            continue
        assigned[s_idx] = True
        comp = [s_idx]
        q = deque([s_idx])
        while q:
            cur = q.popleft()
            cur_n = normals[cur]
            for nb in neighbors[cur]:
                if assigned[nb]:
                    continue
                if float(np.dot(normals[nb], cur_n)) >= cos_smooth:
                    assigned[nb] = True
                    comp.append(nb)
                    q.append(nb)
        raw_groups.append((comp, False))

    dropped = 0
    if len(raw_groups) > 1 and min_area > 0.0:
        face_gid = np.full(n_faces, -1, dtype=np.int64)
        for gid, (comp, _p) in enumerate(raw_groups):
            face_gid[comp] = gid
        group_areas = [float(areas[comp].sum()) for comp, _p in raw_groups]
        group_normals = []
        for comp, _p in raw_groups:
            w = np.maximum(areas[comp], 1e-12)
            gn = (normals[comp] * w[:, None]).sum(axis=0)
            gn_norm = float(np.linalg.norm(gn))
            group_normals.append(gn / gn_norm if gn_norm > 1e-12 else normals[comp[0]])

        alive = [True] * len(raw_groups)
        for gid in sorted(range(len(raw_groups)), key=lambda g: group_areas[g]):
            if not alive[gid] or group_areas[gid] >= min_area:
                continue
            adj_gids: set[int] = set()
            for f_i in raw_groups[gid][0]:
                for nb in neighbors[f_i]:
                    nb_g = int(face_gid[nb])
                    if nb_g != gid and alive[nb_g]:
                        adj_gids.add(nb_g)
            if not adj_gids:
                continue
            target_g = max(
                adj_gids,
                key=lambda g: (
                    float(np.dot(group_normals[gid], group_normals[g])),
                    group_areas[g],
                ),
            )
            moved = raw_groups[gid][0]
            raw_groups[target_g][0].extend(moved)
            face_gid[moved] = target_g
            group_areas[target_g] += group_areas[gid]
            alive[gid] = False
            dropped += 1
        raw_groups = [g for gid, g in enumerate(raw_groups) if alive[gid]]

    groups = [(np.asarray(comp, dtype=np.int64), is_p, None) for comp, is_p in raw_groups]
    f_map, clusters = _build_clusters_from_groups(cad_mesh, groups)
    return FacetSegmentationResult(
        mode="direct",
        pick_mesh=cad_mesh,
        face_to_facet=f_map,
        clusters=clusters,
        dropped_sliver_count=dropped,
    )


def segment_cad_facets(
    cad_mesh: trimesh.Trimesh,
    *,
    mode: Literal["convex_hull", "direct"] = "convex_hull",
    primitive_shape: str | None = None,
    hull_angle_deg: float = 2.0,
    seed_angle_deg: float = 3.0,
    smooth_angle_deg: float = 28.0,
    min_area_fraction: float = 0.015,
    min_area_mm2: float = 0.05,
    top_k_fallback: int = 8,
    curved_slice_deg: float | None = 30.0,
) -> FacetSegmentationResult:
    """
    Segment a CAD boundary mesh into coarse Bambu-style selectable facets.

    - ``mode='convex_hull'`` (default): builds the 3D convex hull, merges coplanar
      hull triangles within ``hull_angle_deg``, and partitions remaining rounded
      fillets, corners, cylinders, or spheres into ``curved_slice_deg`` (default
      30 deg) angular slices (set ``curved_slice_deg=None`` for flat-only filtering).
      Falls back cleanly to ``direct`` mode if the input is degenerate/planar.
    - ``mode='direct'``: uses exact analytical patches for known primitives or coarse
      direct CAD region growing (for recessed concave pockets or inner bores).
    """
    if len(cad_mesh.faces) == 0:
        return FacetSegmentationResult(
            mode=mode,
            pick_mesh=cad_mesh,
            face_to_facet=np.empty(0, dtype=np.int64),
            clusters=[],
            dropped_sliver_count=0,
        )

    if mode == "convex_hull":
        hull_res = _segment_convex_hull(
            cad_mesh,
            hull_angle_deg=hull_angle_deg,
            min_area_fraction=min_area_fraction,
            min_area_mm2=min_area_mm2,
            top_k_fallback=top_k_fallback,
            curved_slice_deg=curved_slice_deg,
        )
        if hull_res is not None:
            return hull_res

    return _segment_direct_cad(
        cad_mesh,
        primitive_shape=primitive_shape,
        seed_angle_deg=seed_angle_deg,
        smooth_angle_deg=smooth_angle_deg,
        min_area_fraction=min_area_fraction,
    )


def map_cad_facets_to_lattice_faces(
    pick_mesh: trimesh.Trimesh,
    face_to_facet: np.ndarray,
    selected_facet_ids: Sequence[int],
    fea_nodes: np.ndarray,
    fea_surface_faces: np.ndarray,
    *,
    distance_tol_mm: float = 0.15,
    normal_cos_min: float = 0.88,
) -> tuple[np.ndarray, float]:
    """
    Map picked hull or direct CAD facets onto flush exterior faces of the trimmed lattice mesh.

    Every vertex of an FEA surface triangle must lie within ``distance_tol_mm`` of the
    selected patch surface AND its outward normal must align (>= ``normal_cos_min``)
    with the nearest patch triangle normal.
    """
    n_surf = int(fea_surface_faces.shape[0])
    if n_surf == 0 or not selected_facet_ids or len(pick_mesh.faces) == 0:
        return np.zeros(n_surf, dtype=bool), 0.0

    sel_set = {int(fid) for fid in selected_facet_ids}
    sel_mask = np.isin(face_to_facet, list(sel_set))
    if not np.any(sel_mask):
        return np.zeros(n_surf, dtype=bool), 0.0

    selected_area_mm2 = float(pick_mesh.area_faces[sel_mask].sum())
    sub_patch = trimesh.Trimesh(
        vertices=pick_mesh.vertices,
        faces=pick_mesh.faces[sel_mask],
        process=False,
    )
    sub_normals = np.asarray(sub_patch.face_normals, dtype=np.float64)

    tol = float(distance_tol_mm)
    bmin = sub_patch.bounds[0] - tol
    bmax = sub_patch.bounds[1] + tol
    verts = fea_nodes[fea_surface_faces]
    in_box = np.all((verts >= bmin[None, None, :]) & (verts <= bmax[None, None, :]), axis=(1, 2))
    cand_idx = np.flatnonzero(in_box)
    if cand_idx.size == 0:
        return np.zeros(n_surf, dtype=bool), selected_area_mm2

    cand_verts = verts[cand_idx]
    _, vert_dists, _ = sub_patch.nearest.on_surface(cand_verts.reshape(-1, 3))
    all_verts_close = np.all(vert_dists.reshape(-1, 3) <= tol, axis=1)
    if not np.any(all_verts_close):
        return np.zeros(n_surf, dtype=bool), selected_area_mm2

    close_idx = cand_idx[all_verts_close]
    close_verts = verts[close_idx]
    centroids = close_verts.mean(axis=1)
    _, _, nearest_tri_ids = sub_patch.nearest.on_surface(centroids)

    v0, v1, v2 = close_verts[:, 0, :], close_verts[:, 1, :], close_verts[:, 2, :]
    fea_normals = np.cross(v1 - v0, v2 - v0)
    fea_mags = np.linalg.norm(fea_normals, axis=1, keepdims=True)
    fea_unit = fea_normals / np.maximum(fea_mags, 1e-15)

    patch_unit = sub_normals[nearest_tri_ids]
    aligned = np.sum(fea_unit * patch_unit, axis=1) >= float(normal_cos_min)

    out_mask = np.zeros(n_surf, dtype=bool)
    out_mask[close_idx[aligned]] = True
    return out_mask, selected_area_mm2


def compute_lay_on_bed_transform(
    facet_normal: Sequence[float] | np.ndarray,
    mesh_vertices: np.ndarray,
) -> np.ndarray:
    """
    Compute the 4x4 rigid transform aligning ``facet_normal`` downward to ``[0, 0, -1]``
    and shifting Z so the lowest transformed vertex sits flush at ``Z = 0``.
    """
    n = np.asarray(facet_normal, dtype=np.float64)
    n_norm = float(np.linalg.norm(n))
    if n_norm < 1e-12:
        raise ValueError("facet_normal must be non-zero")
    n = n / n_norm
    target = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    dot = float(np.clip(np.dot(n, target), -1.0, 1.0))
    if dot >= 1.0 - 1e-9:
        rot = np.eye(3, dtype=np.float64)
    elif dot <= -1.0 + 1e-9:
        # 180-degree flip around the X-axis
        rot = np.diag([1.0, -1.0, -1.0])
    else:
        v = np.cross(n, target)
        s = float(np.linalg.norm(v))
        vx = np.array(
            [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
            dtype=np.float64,
        )
        rot = np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))

    pts = np.asarray(mesh_vertices, dtype=np.float64)
    rotated_z = (pts @ rot.T)[:, 2]
    shift_z = -float(rotated_z.min()) if rotated_z.size else 0.0

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[2, 3] = shift_z
    return mat


def visualize_surfaces(stl_path, feature_angle=45.0):
    """
    Load an STL file and launch an interactive 3D viewer to pick surface IDs.

    Parameters
    ----------
    stl_path : str or pathlib.Path
        Path to the STL mesh file to visualize.
    feature_angle : float, optional
        Dihedral angle threshold (in degrees) for separating surfaces, by default 45.0.
    """
    import pyvista as pv

    stl_path = Path(stl_path)
    mesh = trimesh.load(stl_path)
    if not isinstance(mesh, trimesh.Trimesh):
        mesh = mesh.dump(concatenate=True)

    surface_ids = compute_face_surface_ids(mesh, feature_angle)
    n_surfaces = int(np.max(surface_ids)) + 1 if surface_ids.size else 0
    print(f"Feature angle {feature_angle}°: {n_surfaces} logical surface(s), {len(mesh.faces)} triangles.")

    pv_mesh = pv.wrap(mesh)
    pv_mesh.cell_data["Surface ID"] = surface_ids

    p = pv.Plotter(title="Graphite Surface Picker")
    p.add_mesh(
        pv_mesh,
        scalars="Surface ID",
        cmap="tab20",
        show_edges=True,
        edge_color="black",
    )

    def pick_callback(_picked_point, picker):
        if picker is None:
            return
        cell_id = int(picker.GetCellId())
        if cell_id < 0 or cell_id >= pv_mesh.n_cells:
            return
        surf_id = int(pv_mesh.cell_data["Surface ID"][cell_id])
        print(f"Selected Cell ID: {cell_id} | Surface ID: {surf_id}")
        p.remove_actor("selection_label", render=False)
        p.add_text(
            f"Selected Surface ID: {surf_id}",
            name="selection_label",
            position="bottom_left",
            color="black",
            font_size=16,
        )

    p.enable_surface_point_picking(
        callback=pick_callback,
        picker="cell",
        use_picker=True,
        left_clicking=True,
        show_point=False,
        show_message="Click a surface to see its ID. Press 'q' to close.",
    )
    print("\nClose the 3D window to continue...")
    p.show()


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    visualize_surfaces(root / "test_parts" / "20mm_cube.stl")

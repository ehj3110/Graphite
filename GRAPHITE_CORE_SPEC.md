# Graphite Core Architecture Specification

> **Source of Truth for External Knowledge Base Integration**  
> *Target System:* Graphite Conformal Lattice R&D Engine  
> *Scope:* Dataclass schemas, array contracts, abstract protocols, functional signatures, coordinate systems, and mathematical conventions.  
> *Exclusions:* Internal logging configs, test fixtures, and non-interface implementation details.

---

## 1. Fundamental Array Shapes & Lattice Representations

Graphite maintains a strict mathematical boundary between explicit strut scaffolds, conformal hexahedral/tetrahedral elements, and implicit scalar fields.

### 1.1 Explicit Strut & Conformal Scaffolds

| Representation | Symbol / Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Node Coordinates** | `nodes` | `(N, 3)` | `float64` | Cartesian nodal coordinates \((x, y, z)\) in millimeters. |
| **Strut Topology** | `struts` / `edges` | `(M, 2)` or `(E, 2)` | `int64` | 0-indexed undirected node vertex pairs \((u, v)\) with \(u < v\). |
| **Hexahedral Elements** | `hex_elements` | `(E_hex, 8, 3)` | `float64` | 8 corner coordinates per hexahedron in standard hex8 ordering. |
| **Tetrahedral Elements** | `tet_elements` | `(E_tet, 4, 3)` | `float64` | 4 corner coordinates per tetrahedron in standard tet4 ordering. |
| **Strut Radii** | `strut_radius` | `(M,)` or `float` | `float64` | Cross-sectional strut cylinder radii in millimeters. |
| **Surface Mask** | `surface_mask` | `(N,)` | `bool` | Boolean indicator tagging nodes lying on the conformal skin / boundary. |
| **Native Surface Struts** | `native_surface_struts` | `(E_surf, 2)` | `int64` | Strut edges that lie strictly on exposed boundary faces (e.g., diamond perimeters). |
| **Node Degrees** | `valencies` | `(N,)` | `int64` | Incident strut count per node, used for valency-gated surface snapping. |

### 1.2 Implicit TPMS & Voxel Scalar Fields

| Representation | Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- | :--- |
| **3D Scalar Field** | `field` | `(N_x, N_y, N_z)` | `float32` or `float64` | Voxel grid containing signed distance or TPMS level-set evaluations. |
| **Grid Spacing** | `spacing` | `(3,)` tuple | `float64` | Physical voxel dimension \((dx, dy, dz)\) in millimeters. |
| **Grid Origin** | `origin` | `(3,)` tuple | `float64` | Minimum bounding box coordinate \((x_{\min}, y_{\min}, z_{\min})\) in mm. |
| **Isovalue Level** | `level` | scalar | `float64` | Isosurface zero-crossing contour threshold (default `0.0`). |

---

## 2. Dataclass Schemas

All dataclasses are strictly typed and located within the `graphite/` package tree.

### 2.1 Explicit Subsystem Schemas

#### `HexTopologyRule`
*Module:* [`graphite.explicit.hex_topology_module`](graphite/explicit/hex_topology_module.py)
```python
@dataclass(frozen=True)
class HexTopologyRule:
    """Definition of a specific hexahedral lattice topology rule."""
    name: str
    builder: HexBuilder  # Callable[[ndarray (8, 3)], tuple[ndarray (V, 3), ndarray (E, 2)]]
    cage_mode: str = "surface_dual"
    overlap_factor: float | Callable[[float], float] = 0.85
    conform_dofs: frozenset[str] = frozenset({"face_centroids"})
    skin_mode: str = "face_centroid_dual"
    valency_cutoff: int = 4
```

#### `SurfaceStampTags`
*Module:* [`graphite.explicit.hex_topology_module`](graphite/explicit/hex_topology_module.py)
```python
@dataclass
class SurfaceStampTags:
    """Global surface-dual tags after welding a multi-rule stamp."""
    surface_mask: np.ndarray  # shape: (V,), dtype: bool - explicitly tagged surface nodes
    native_surface_struts: np.ndarray  # shape: (E, 2), dtype: int64 - half diamond perimeters
    full_exposed_primaries: list[tuple[int, int, int]]  # (hex_i, face_i, gid)
    half_diamond_primaries: list[tuple[int, int, int]]  # (hex_i, face_i, gid)
```

#### `LeafSurfaceSpec`
*Module:* [`graphite.explicit.hex_rules`](graphite/explicit/hex_rules.py)
```python
@dataclass(frozen=True)
class LeafSurfaceSpec:
    """Explicit surface membership for one octahedral leaf rule."""
    surface_node_locals: tuple[int, ...]
    native_surface_strut_locals: tuple[tuple[int, int], ...]
    exposed_candidate_locals: tuple[int, ...] = ()
    local_to_face_index: tuple[int, ...] = ()
```

#### `TopologyRule` (Tetrahedral)
*Module:* [`graphite.explicit.rules.tet_topology_rules`](graphite/explicit/rules/tet_topology_rules.py)
```python
@dataclass(frozen=True)
class TopologyRule:
    """Definition of a specific lattice topology rule for conformal tetrahedral meshes."""
    name: str
    internal_builder: Callable[..., np.ndarray]  # returns struts (S, 2) int64
    cage_mode: str  # "surface_cage" | "surface_dual" | "edge_midpoints"
    overlap_factor: float | Callable[[float], float] = 0.85
```

#### `SharedEdgeFace` & `TrimSharedEdgeResult`
*Module:* [`graphite.explicit.sc_trim_shared_edge_engine`](graphite/explicit/sc_trim_shared_edge_engine.py)
```python
@dataclass
class SharedEdgeFace:
    face_id: int
    hex_i: int
    face_i: int
    is_midplane: bool
    corners_3d: np.ndarray  # shape: (4, 3), dtype: float64
    edges_3d: tuple[tuple[np.ndarray, np.ndarray], ...]
    node_gids: list[int]

@dataclass
class TrimSharedEdgeResult:
    rule_name: str
    origin_offset: np.ndarray  # shape: (3,), dtype: float64
    hex_elems: np.ndarray  # shape: (E_hex, 8, 3), dtype: float64
    volume_nodes: np.ndarray  # shape: (V_vol, 3), dtype: float64
    volume_struts: np.ndarray  # shape: (S_vol, 2), dtype: int64
    dual_nodes: np.ndarray  # shape: (V_dual, 3), dtype: float64
    dual_struts: np.ndarray  # shape: (S_dual, 2), dtype: int64
    surface_gids: set[int]
    faces: list[SharedEdgeFace]
    report: dict = field(default_factory=dict)
```

#### `NodalConformationResult`
*Module:* [`graphite.explicit.nodal_conformation`](graphite/explicit/nodal_conformation.py)
```python
@dataclass
class NodalConformationResult:
    rule_name: str
    origin_offset: np.ndarray  # shape: (3,), dtype: float64
    hex_elems: np.ndarray  # shape: (E_hex, 8, 3), dtype: float64
    volume_nodes: np.ndarray  # shape: (V_vol, 3), dtype: float64
    volume_struts: np.ndarray  # shape: (S_vol, 2), dtype: int64
    dual_nodes: np.ndarray  # shape: (V_dual, 3), dtype: float64
    dual_struts: np.ndarray  # shape: (S_dual, 2), dtype: int64
    dual_nodes_projected: np.ndarray  # shape: (V_dual, 3), dtype: float64
    surface_gids: set[int]
    report: dict = field(default_factory=dict)
    dual_solid: object = field(default=None)  # manifold3d.Manifold | None
```

#### `PlanarSweepConfig`
*Module:* [`graphite.explicit.planar_surface_sweep`](graphite/explicit/planar_surface_sweep.py)
```python
@dataclass
class PlanarSweepConfig:
    """Configuration specification for Planar Slicing Contour Sweep surface duals."""
    dual_width: float = 1.6  # lateral ribbon width in mm
    dual_thickness: float = 0.8  # target finished strut thickness in mm
    inward_depth_factor: float = 1.5  # multiplier on dual_thickness for initial inward sweep depth
    outer_margin: float = 0.4  # outward extension past CAD surface in mm
    n_sweep_pts: int = 8  # sample stations along contour arc
    extend_factor: float = 0.4  # endpoint elongation multiplier (x dual_width) along tangent
    valley_prune_sdf: float = 0.5  # midpoint SDF threshold (mm) for pruning empty valley chords
    boundary_promote_eps: float = 0.1  # distance threshold (mm) for promoting boundary volume struts
```

#### `DependencyStatus`
*Module:* [`graphite.explicit.health`](graphite/explicit/health.py)
```python
@dataclass(frozen=True)
class DependencyStatus:
    module: str
    present: bool
    version: str | None
```

#### `Ring`
*Module:* [`graphite.explicit.interlinked.patterns`](graphite/explicit/interlinked/patterns.py)
```python
@dataclass
class Ring:
    """Parametric closed ring representation for print-in-place chainmail and interlinked lattices."""
    center: np.ndarray  # shape: (3,), dtype: float64 - Cartesian coordinates of ring center in mm
    normal: np.ndarray  # shape: (3,), dtype: float64 - unit normal vector of the ring plane
    radius: float  # major radius (center to wire centerline) in mm
    wire_radius: float  # minor radius (strut wire cross-section radius) in mm
    nodes: np.ndarray  # shape: (V, 3), dtype: float64 - discretized polygonal nodes
    struts: np.ndarray  # shape: (S, 2), dtype: int64 - closed-loop edge connectivity
    tag: str = ""  # semantic tag ('flat', 'arch_x', 'arch_y', 'tilt_pos', 'tilt_neg')
    cell_index: tuple[int, ...] = field(default_factory=tuple)
```

#### `InterlinkedConfig`
*Module:* [`graphite.explicit.interlinked.generator`](graphite/explicit/interlinked/generator.py)
```python
@dataclass
class InterlinkedConfig:
    """Configuration specification for explicit interlinked lattice generation."""
    pattern: str = "european_4in1"          # Legacy pattern name (overridden by cell=)
    cell: InterlinkedCell | str | None = None  # Registered cell name or instance; preferred over pattern
    seeding_type: str = "cartesian"         # 'cartesian' | 'diamond' | 'bcc' | 'staggered' | 'hexagonal' | 'cylindrical' | 'spherical'
    # NOTE: When seeding_type='cartesian' (default) and cell.preferred_seeding_type differs,
    #       generator.py auto-selects cell.preferred_seeding_type with a UserWarning.
    pitch: float = 10.0                     # grid cell pitch L in mm
    radius_ratio: float = 0.65             # ratio of major radius to pitch (R / L) — legacy ring patterns
    wire_radius: float = 0.40              # strut wire radius r in mm
    tilt_angle_deg: float = 28.0           # weave tilt angle in degrees for European 4-in-1
    grid_size: tuple[int, int, int] = (5, 5, 1)  # (nx, ny, nz) grid dimensions
    num_ring_segments: int = 24            # discretization segments per ring
    min_clearance: float = 0.30            # required minimum surface-to-surface gap in mm
    auto_resolve_pitch: bool = False       # if True, solve pitch to satisfy min_clearance
    cull_margin: float = 0.50              # SDF inset culling buffer margin in mm
    add_spheres: bool = True               # fillet spheres at ring polygon nodes (legacy)
    flat_radius: float | None = None
    arch_radius: float | None = None
    arch_z_radius: float | None = None
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    cylinder_radius: float | None = None
    cylinder_height: float | None = None
    sphere_radius: float | None = None
    add_perimeter_frame: bool = False
    frame_wall_thickness: float = 1.0
    frame_margin: float = 0.50
    frame_shape: str = "box"
    export_format: str = "stl"
    support_recipe: str | None = None
    # Heteroepitaxial transition fields:
    transition_to_cell: InterlinkedCell | str | None = None  # second zone cell for epitaxial superlattice
    transition_config: Any | None = None
    transition_mode: str = "discrete"      # 'discrete' | 'morph'
    num_morph_layers: int = 2
    habit_plane: str = "100"               # '{100}' | '{110}' | '{111}' habit plane orientation
    auto_buffer: bool = True               # automatically route mismatched transitions via Dijkstra buffer path
    buffer_layers_per_zone: int = 2        # repeat layers per buffer cell zone
    enable_strut_taper: bool = True        # enable boundary strut tapering (gamma) and cage shrinkage (eta)
    strut_taper_gamma: float = 0.70        # boundary wire radius scale factor (0 < gamma <= 1.0)
    cage_shrink_eta: float = 0.90          # boundary cage scale factor (0 < eta <= 1.0)
    zones: Sequence[Any] | None = None     # multi-zone superlattice zone list
    # Gradient and dimensioning:
    thickness_gradient: Any | None = None
    gradient_axis: str | None = None
    gradient_radius_range: tuple[float, float] | None = None
    gradient_bounds: tuple[float, float] | None = None
    num_thickness_buckets: int = 16
    rotation_matrix: Any | None = None
    orientation: Any | None = None
    euler_angles_deg: Sequence[float] | None = None
    target_solid_fraction: float | None = None
    target_clearance: float | None = None
    warning_clearance: float = DEFAULT_WARNING_CLEARANCE
```

#### `InterlinkedLatticeResult`
*Module:* [`graphite.explicit.interlinked.generator`](graphite/explicit/interlinked/generator.py)
```python
@dataclass
class InterlinkedLatticeResult:
    """Output payload of the interlinked lattice generation pipeline."""
    mesh: trimesh.Trimesh
    rings: list[Ring]        # backward-compatible; empty for modular cells
    num_rings: int           # total surviving particles/rings
    num_nodes: int
    num_struts: int
    min_clearance: float
    clearance_valid: bool
    volume: float
    bounds: np.ndarray       # shape: (2, 3), dtype: float64
    metadata: dict = field(default_factory=dict)
    particles: list[InterlinkedParticle] = field(default_factory=list)
    frame_mesh: trimesh.Trimesh | None = None
    wire_radius: float = 0.40
```

#### `ImportedInterlinkedCell`
*Module:* [`graphite.explicit.interlinked.importer`](graphite/explicit/interlinked/importer.py)
```python
class ImportedInterlinkedCell:
    """Encapsulates an imported multi-body kinematic unit cell mesh (e.g. NASA space fabric)."""
    full_mesh: trimesh.Trimesh
    bounds: np.ndarray  # shape: (2, 3), dtype: float64
    extents: np.ndarray  # shape: (3,), dtype: float64
    body_manifolds: list[m3d.Manifold]
    plate_idx: int | None
    ring_idx: int | None
    arm_indices: list[int]
    symmetry_order: int  # 6 for hexagonal, 4 for cartesian
    lattice_type: str  # 'hexagonal' | 'cartesian'
    estimated_pitch: float

    def build_instance(
        self,
        scale_xy: float = 1.0,
        scale_z: float = 1.0,
        scale_arms: float = 1.0,
        scale_plate_t: float = 1.0,
    ) -> m3d.Manifold: ...
```

#### `NasaHexagonCell`
*Module:* [`graphite.explicit.interlinked.nasa_hexagon`](graphite/explicit/interlinked/nasa_hexagon.py)
```python
class NasaHexagonCell:
    """Parametric generator for a single 6-fold symmetric NASA Space Fabric tile."""
    pitch: float = 12.75  # center-to-center tile spacing d in mm
    wire_radius: float = 0.30  # nominal strut wire radius in mm
    plate_radius: float = 7.0  # circumscribed base plate radius in mm (flats at +-6.062 mm)
    plate_thickness: float = 0.45  # base plate thickness in mm
    ring_radius: float = 3.75  # major radius of top torus in mm
    ring_height: float = 5.898  # torus height above base in mm

    def build_manifold(self) -> m3d.Manifold: ...
```

#### `PAMParticle`
*Module:* [`graphite.explicit.interlinked.pams`](graphite/explicit/interlinked/pams.py)
```python
@dataclass
class PAMParticle:
    """Discrete polycatenated wireframe particle with a local node/strut index space."""
    particle_id: int
    nodes: np.ndarray  # shape: (V, 3), dtype: float64
    struts: np.ndarray  # shape: (S, 2), dtype: int64 — local indices only (no cross-particle merge)
    center: np.ndarray  # shape: (3,), dtype: float64
    geometry_type: str  # 'TET' | 'CO' | 'OCT' | 'ring' | ...
    metadata: dict = field(default_factory=dict)
```

#### `PAMLatticeResult`
*Module:* [`graphite.explicit.interlinked.pams`](graphite/explicit/interlinked/pams.py)
```python
@dataclass
class PAMLatticeResult:
    """Multi-body PAM assembly with DfAM clearance diagnostics."""
    particles: list[PAMParticle]
    tripartite_code: str  # e.g. 'D-4-TET', 'C-6-CO'
    clearance_valid: bool
    min_clearance_mm: float
    strut_radius: float = 0.8
    meshes: list[trimesh.Trimesh] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    def combined_mesh(self) -> trimesh.Trimesh: ...
```

#### `PAMDimensionResult`
*Module:* [`graphite.explicit.interlinked.dimensioning`](graphite/explicit/interlinked/dimensioning.py)
```python
@dataclass(frozen=True)
class PAMDimensionResult:
    """Exact closed-form 2-of-4 parameter dimensioning result for PAM architectures."""
    cell_name: str
    parent_network: str
    pitch: float                      # unit cell pitch a (mm)
    wire_diameter: float              # strut/wire diameter d (mm)
    wire_radius: float                # r = d / 2 (mm)
    clearance: float                  # inter-cage surface clearance Delta (mm)
    solid_fraction: float             # volume fraction Vf in [0, 1]
    solid_fraction_percent: float     # Vf * 100 (%)
    aspect_ratio: float               # xi = d / a
    kappa: float                      # clearance coefficient (Delta = kappa * a - d)
    c_geom: float                     # volumetric coefficient (Vf = c_geom * (d / a)^2)
    max_solid_fraction: float         # jamming limit Vf_max = c_geom * kappa^2
    max_solid_fraction_percent: float # jamming limit in %
    warning_clearance: float = 0.250  # DfAM warning threshold (mm)
    is_feasible: bool = True          # True if Delta > 0 and Vf < Vf_max
    warnings: list[str] = field(default_factory=list)
```

#### `EpitaxialAlignment`
*Module:* [`graphite.explicit.interlinked.epitaxy`](graphite/explicit/interlinked/epitaxy.py)
```python
@dataclass(frozen=True)
class EpitaxialAlignment:
    """Geometric and crystallographic alignment definition across an epitaxial habit plane."""
    habit_plane: str = "100"               # '{100}' | '{110}' | '{111}'
    supercell_ratio: tuple[int, int] = (1, 1)  # (m_A, n_B) supercell integer multipliers
    rotation_matrix: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))  # (3, 3) rotation into habit frame
    interface_offset: float = 7.20         # longitudinal spacing dx_int (mm) along interface normal
    strain: float = 0.0                    # in-plane lattice mismatch strain epsilon (|m*a_A - n*a_B| / (m*a_A))
    phase_shift: tuple[float, float, float] = (7.20, 0.0, 0.0)  # 3D relative shift (dx, dy, dz) in mm
    taper_gamma: float = 1.0               # wire radius thinning factor on boundary layer (0 < gamma <= 1.0)
    shrink_eta: float = 1.0                # isotropic cage shrinkage factor on boundary layer (0 < eta <= 1.0)
    metadata: dict[str, Any] = field(default_factory=dict)
```

#### `InterfacePhaseOptimizationResult`
*Module:* [`graphite.explicit.interlinked.epitaxy`](graphite/explicit/interlinked/epitaxy.py)
```python
@dataclass
class InterfacePhaseOptimizationResult:
    """Diagnostic result of 3D interface phase shift and geometric tapering optimization."""
    phase_shift: tuple[float, float, float]  # optimized (dx, dy, dz) shift in mm
    max_clearance_mm: float                  # maximum evaluated surface-to-surface clearance
    piercings_count: int                     # count of catenating ring-ring piercings across interface
    is_valid: bool                           # True if piercings >= 1 and clearance >= min_clearance
    taper_applied: bool = False              # True if Strategy 5 tapering/shrinkage was applied
    taper_gamma: float = 1.0                 # applied strut thinning factor
    shrink_eta: float = 1.0                  # applied cage shrinkage factor
    aperture_margin_mm: float = 0.0          # inscribed aperture radius margin (D_inscribed - D_profile)
```

#### `BufferPathResult`
*Module:* [`graphite.explicit.interlinked.superlattice`](graphite/explicit/interlinked/superlattice.py)
```python
@dataclass
class BufferPathResult:
    """Result of a Dijkstra pathfinding query through the PAM metamaterial transition graph."""
    source: str                              # source unit cell name
    target: str                              # target unit cell name
    path: list[str]                          # ordered cell sequence along optimal path
    total_cost: float                        # summed Dijkstra transition cost
    is_direct: bool                          # True if direct transition without intermediate buffer
    intermediate_cells: list[str]            # list of intermediate buffer cells
    edge_diagnostics: list[dict[str, Any]]   # per-hop edge metadata (clearance, strain, cost)
```

#### `InterlinkedTransitionConfig`
*Module:* [`graphite.explicit.interlinked.epitaxy`](graphite/explicit/interlinked/epitaxy.py)
```python
@dataclass
class InterlinkedTransitionConfig:
    """Declarative specification for a multi-zone interlinked transition metamaterial."""
    cell_a: InterlinkedCell | str
    cell_b: InterlinkedCell | str
    grid_size_a: tuple[int, int, int] = (2, 2, 2)
    grid_size_b: tuple[int, int, int] = (2, 2, 2)
    habit_plane: str = "100"
    pitch_a: float | None = None
    pitch_b: float | None = None
    wire_radius: float = 0.35
    min_clearance: float = 0.150
    alignment: EpitaxialAlignment | None = None
    max_supercell: int = 4
```

#### `TransitionCatalogEntry`
*Module:* [`graphite.explicit.interlinked.catalog`](graphite/explicit/interlinked/catalog.py)
```python
@dataclass(frozen=True)
class TransitionCatalogEntry:
    """Standardized, precomputed entry for a PAM transition or habit plane reorientation."""
    key: str
    transition_type: str  # "same_cell_plane" | "inter_cell"
    cell_a: str
    cell_b: str
    plane_a: str
    plane_b: str
    habit_plane: str
    classification: str  # "DIRECT" | "BUFFERED" | "FRUSTRATED"
    is_feasible: bool
    pitch_a_mm: float
    pitch_b_mm: float
    pitch_ratio: float
    gap_mm: float
    gap_ratio: float
    twist_deg: float
    phase_shift: tuple[float, float, float]
    min_clearance_um: float
    boundary_links: int
    failure_reason: str = ""
    recommended_routes: tuple[str, ...] = field(default_factory=tuple)
    symmetry_notes: str = ""
```


#### `LatticeGraph`
*Module:* [`graphite.generators.pentamode`](graphite/generators/pentamode.py)
```python
@dataclass
class LatticeGraph:
    """Represents an explicit nodal graph with per-strut cross sections."""
    nodes: np.ndarray  # shape: (V, 3), dtype: float64
    struts: np.ndarray  # shape: (E, 2), dtype: int64
    radii: np.ndarray | float  # shape: (E,) or scalar float64
    metadata: dict = field(default_factory=dict)

    def to_trimesh(self, add_spheres: bool = True) -> trimesh.Trimesh: ...
    def export_inp(self, filename: str | Path, element_type: str = "B31") -> Path: ...
```

#### `ImplicitField`
*Module:* [`graphite.generators.pentamode`](graphite/generators/pentamode.py)
```python
@dataclass
class ImplicitField:
    """Represents a 3D scalar distance field grid for isosurface extraction."""
    field: np.ndarray  # shape: (Nx, Ny, Nz), dtype: float32 or float64
    origin: tuple[float, float, float]  # (xmin, ymin, zmin)
    spacing: tuple[float, float, float]  # (dx, dy, dz)
    metadata: dict = field(default_factory=dict)

    def to_trimesh(self, level: float = 0.0) -> trimesh.Trimesh: ...
```

---

### 2.2 Implicit & Calibration Schemas

#### `IsosurfaceExtractionResult`
*Module:* [`graphite.implicit.meshing_backends`](graphite/implicit/meshing_backends.py)
```python
@dataclass(frozen=True)
class IsosurfaceExtractionResult:
    """Dataclass wrapping the result of an isosurface extraction."""
    mesh: trimesh.Trimesh
    backend_requested: str
    backend_used: str
    fallback_used: bool
    fallback_reason: str | None
    runtime_seconds: float
    notes: list[str]
```

#### `WoodpileLatticeSpec`
*Module:* [`graphite.implicit.woodpile_input`](graphite/implicit/woodpile_input.py)
```python
@dataclass
class WoodpileLatticeSpec:
    """Piecewise woodpile / cross-hatch lattice in a cylinder or axis-aligned box."""
    domain: Literal["cylinder", "box"] = "cylinder"
    diameter_mm: float = 2.0
    width_x_mm: float = 1.0
    depth_y_mm: float = 1.0
    height_mm: float = 1.0
    origin_x_mm: float = 0.0
    origin_y_mm: float = 0.0
    origin_z_mm: float = 0.0
    resolution_mm: float = 0.01
    true_woodpile: bool = False
    invert_solids: bool = False
    repair_mesh: bool = True
    z_breaks_mm: list[float] = field(default_factory=lambda: [0.0, 2.23, 2.31, 2.7])
    pore_mm: list[float] = field(default_factory=lambda: [0.8, 0.4, 0.2])
    anchor_mode: WoodpileAnchorMode = "center_void"  # "center_void" | "center_solid"
    alternate_band_orientation: bool = True
    combine_mode: str = "single-pass"
    generator: Literal["implicit", "extrude"] = "extrude"
    stem: str | None = None
```

#### `CalibrationConfig` & `CalibrationPointResult`
*Module:* [`graphite.implicit.calibration`](graphite/implicit/calibration.py)
```python
@dataclass(frozen=True)
class CalibrationConfig:
    pore_tolerance_mm: float = 0.03
    solid_fraction_tolerance: float = 0.02
    max_iterations: int = 20
    damping: float = 0.7
    fd_relative_step_L: float = 0.03
    fd_absolute_step_tau: float = 0.02
    min_L_mm: float = 0.05
    max_L_mm: float = 50.0
    min_tau: float = 0.01
    max_tau: float = 2.0
    sample_resolution_mm: float = 0.02
    sample_cells: float = 2.0
    boundary_guard_cells: float = 0.5
    min_voxels_per_period: int = 28

@dataclass(frozen=True)
class CalibrationPointResult:
    lattice_type: str
    target_pore_mm: float
    target_solid_fraction: float
    calibrated_L_mm: float
    calibrated_tau: float
    converged: bool
    iterations: int
    residual_pore_mm: float
    residual_solid_fraction: float
    measured_pore_mm: float
    measured_solid_fraction: float
    hit_bounds: bool
    history: list[CalibrationIteration] = field(default_factory=list)
    seed_source: str = "heuristic"
    notes: list[str] = field(default_factory=list)
```

#### `TpmsParameterLookup`
*Module:* [`graphite.implicit.tpms_parameter_lut`](graphite/implicit/tpms_parameter_lut.py)
```python
@dataclass(frozen=True)
class TpmsParameterLookup:
    lattice_type: str
    target_pore_mm: float
    target_solid_fraction: float
    L_mm: float
    tau: float
    measured_pore_mm: float
    measured_solid_fraction: float
    converged: bool
    residual_pore_mm: float
    residual_solid_fraction: float
    notes: list[str]
```

#### `TPMSNormalizedFieldConfig`
*Module:* [`graphite.implicit.normalization`](graphite/implicit/normalization.py)
```python
@dataclass(frozen=True)
class TPMSNormalizedFieldConfig:
    """Configuration specification for evaluating a metric-normalized TPMS Signed Distance Field."""
    lattice_type: str = "Gyroid"
    unit_cell_size: float = 4.0        # mm
    wall_thickness: float = 0.5        # mm
    is_sheet: bool = True
    epsilon: float = 1e-7              # Gradient regularization parameter
    clip_distance: float | None = None # Clamping bound in mm (defaults to L / 2.0)
```

#### `MeshHealthReport`, `MeshRepairConfig` & `ExportResult`
*Module:* [`graphite.io.mesh_export`](graphite/io/mesh_export.py)
```python
@dataclass
class MeshHealthReport:
    """Detailed topological and geometric health report for a mesh."""
    vertex_count: int = 0
    face_count: int = 0
    euler_characteristic: int = 0
    is_watertight: bool = False
    boundary_edges: int = 0
    boundary_loops: int = 0
    non_manifold_edges: int = 0
    non_manifold_vertices: int = 0
    self_intersections: int | None = None
    is_export_ready: bool = False
    notes: list[str] = field(default_factory=list)

@dataclass(frozen=True)
class MeshRepairConfig:
    """Options for automated mesh repair and validation prior to export."""
    auto_repair: bool = True
    repair_mode: Literal["gentle", "full", "explicit", "implicit", "none"] = "gentle"
    escalate_to_full: bool = False
    poisson_depth: int = 10
    max_non_manifold_edges: int = 0
    max_boundary_loops: int = 0
    check_intersections: bool = False
    log_health: bool = True

@dataclass
class ExportResult:
    """Paths and metadata from export_mesh."""
    paths_written: list[Path] = field(default_factory=list)
    face_count: int = 0
    vertex_count: int = 0
    watertight: bool = False
    step_notes: list[str] = field(default_factory=list)
    health_report: MeshHealthReport | None = None
```

#### `RVEGridConfig`, `EngineeringConstants` & `HomogenizationResult`
*Module:* [`graphite.aristo.homogenization`](graphite/aristo/homogenization.py)
```python
@dataclass(frozen=True)
class RVEGridConfig:
    resolution: int = 32
    cell_size: float = 1.0
    base_E: float = 2000.0
    base_nu: float = 0.35
    ersatz_ratio: float = 1e-6
    solver_backend: Literal["auto", "direct", "cg"] = "cg"
    solver_tol: float = 1e-6
    max_iter: int = 2000

@dataclass
class EngineeringConstants:
    E_x: float
    E_y: float
    E_z: float
    G_xy: float
    G_yz: float
    G_zx: float
    nu_xy: float
    nu_yx: float
    nu_xz: float
    nu_zx: float
    nu_yz: float
    nu_zy: float
    bulk_modulus: float
    zener_anisotropy: float

@dataclass
class HomogenizationResult:
    C_homogenized: np.ndarray  # shape: (6, 6), dtype: float64
    compliance: np.ndarray     # shape: (6, 6), dtype: float64
    solid_fraction: float
    engineering_constants: EngineeringConstants
    solve_time_s: float
    solver_used: str
    iterations: list[int]
```

#### `SurrogateCalibrationPoint` & `MaterialTensorSurrogate`
*Module:* [`graphite.aristo.surrogate`](graphite/aristo/surrogate.py)
```python
@dataclass
class SurrogateCalibrationPoint:
    param_value: float
    solid_fraction: float
    C_tensor: np.ndarray  # shape: (6, 6), dtype: float64
    constants: EngineeringConstants

@dataclass
class MaterialTensorSurrogate:
    param_name: str
    param_range: tuple[float, float]
    sample_points: list[SurrogateCalibrationPoint]
    symmetry_type: Literal["cubic", "orthotropic", "anisotropic"] = "cubic"
    fitting_method: Literal["pchip", "cubic", "power_law"] = "pchip"

    def evaluate_material_tensor(self, param: float | np.ndarray) -> np.ndarray: ...
    def evaluate_engineering_constants(self, param: float | np.ndarray) -> dict[str, np.ndarray | float]: ...
    def save(self, filepath: str | Path) -> None: ...
    @classmethod
    def load(cls, filepath: str | Path) -> MaterialTensorSurrogate: ...
```

#### `MacroMesh` & `TwoScaleFEAResult`
*Module:* [`graphite.aristo.aristo_bridge`](graphite/aristo/aristo_bridge.py)
```python
@dataclass
class MacroMesh:
    nodes: np.ndarray             # shape: (N, 3), dtype: float64 (mm)
    elements: np.ndarray          # shape: (M, 4) for tet4 or (M, 8) for hex8, dtype: int64
    elem_type: Literal["tet4", "hex8"] = "tet4"
    element_centroids: np.ndarray # shape: (M, 3), dtype: float64
    element_volumes: np.ndarray   # shape: (M,), dtype: float64 (mm³)

@dataclass
class TwoScaleFEAResult:
    mesh: MacroMesh
    displacements: np.ndarray     # shape: (N, 3), dtype: float64 (mm)
    element_strains: np.ndarray   # shape: (M, 6), dtype: float64 (Voigt [xx, yy, zz, xy, yz, xz])
    element_stresses: np.ndarray  # shape: (M, 6), dtype: float64 (MPa)
    element_von_mises: np.ndarray # shape: (M,), dtype: float64 (MPa)
    nodal_von_mises: np.ndarray   # shape: (N,), dtype: float64 (MPa)
    compliance_energy: float      # 0.5 * u^T F (mJ)
    max_displacement: float       # max ||u_i|| (mm)
    max_von_mises: float          # max element VM (MPa)
    assembly_time_s: float
    solve_time_s: float
    solver_used: str
    grading_values: np.ndarray    # shape: (M,), dtype: float64

#### `StressAdaptationConfig`, `OptimizationIterationRecord` & `TwoScaleOptimizationResult`
*Module:* [`graphite.aristo.stress_adaptation`](graphite/aristo/stress_adaptation.py)
```python
@dataclass
class StressAdaptationConfig:
    target_stress: float = 50.0
    target_volume_fraction: float | None = None
    relaxation_eta: float = 0.35
    move_limit: float = 0.10
    min_density: float = 0.10
    max_density: float = 0.60
    max_iterations: int = 30
    convergence_tol: float = 1e-3
    filter_radius: float = 0.0

@dataclass
class OptimizationIterationRecord:
    iteration: int
    compliance: float
    max_von_mises: float
    mean_von_mises: float
    volume_fraction: float
    max_delta_phi: float
    solve_time_s: float

@dataclass
class TwoScaleOptimizationResult:
    mesh: MacroMesh
    optimal_densities: np.ndarray        # shape: (M,), dtype: float64
    initial_densities: np.ndarray        # shape: (M,), dtype: float64
    final_fea_result: TwoScaleFEAResult
    history: list[OptimizationIterationRecord]
    total_time_s: float
    iterations_completed: int
    converged: bool
    config: StressAdaptationConfig
```


---

## 3. Abstract Base Protocols & Functional Signatures

### 3.1 Hex Unit Cell Builders

```python
HexBuilder = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
"""
Contract for single-cell hexahedral topology generators.

Parameters:
    coords: ndarray of shape (8, 3), dtype float64.
            Corner coordinates of the hex element in standard hex8 ordering.

Returns:
    nodes: ndarray of shape (V, 3), dtype float64.
           Generated node coordinates in physical space.
    struts: ndarray of shape (E, 2), dtype int64.
            Undirected strut connectivity edges indexing into `nodes`.
"""
```

Canonical Hex Builder Functions in [`graphite.explicit.hex_rules`](graphite/explicit/hex_rules.py):
- `apply_hex_grid(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 8 corner nodes, 12 cube edge struts.
- `apply_hex_octahedral(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 6 quad face center nodes, 12 adjacent face-pair struts (regular octahedron).
- `apply_hex_octahedral_half_neg_z(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]` (and `pos_z`, `neg_x`, `pos_x`, `neg_y`, `pos_y`)  
  *Returns:* 5 nodes (1 apex + 4 equatorial face centers), 8 struts (4 apex spokes + 4 diamond perimeter edges).
- `apply_hex_star(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 9 nodes (1 centroid + 8 corners), 8 centroid-to-corner struts.
- `apply_hex_octet_truss(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 14 nodes (8 corners + 6 face centers), 36 struts.
- `apply_hex_cross(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 14 nodes (8 corners + 6 face centers), 24 struts (24 face diagonal spokes, no C-C perimeter struts).
- `apply_hex_dual(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 1 node (centroid), 0 local struts (struts formed globally between adjacent centroids).
- `apply_hex_face_dual(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 6 face centers, 12 adjacent face struts.
- `apply_hex_kelvin14(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 24 nodes, 36 struts mapped into hex brick via trilinear interpolation.
- `apply_hex_tesseract(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 16 nodes, 32 struts mapped into hex brick via trilinear interpolation.
- `apply_hex_fluo(coords: np.ndarray) -> tuple[np.ndarray, np.ndarray]`  
  *Returns:* 16 nodes (8 outer corners + 8 inner cube corners at +/- L/4), 20 struts (12 inner cube struts + 8 radial struts).

### 3.2 Tetrahedral Topology Builders

```python
InternalBuilder = Callable[..., np.ndarray]
"""
Vectorized builder for internal struts of conformal tetrahedral elements.

Parameters:
    corners: ndarray of shape (N_tet, 4, 3)
    face_centers: ndarray of shape (N_faces, 3)
    edge_midpoints: ndarray of shape (N_edges, 3)
    centroids: ndarray of shape (N_tet, 3)

Returns:
    struts: ndarray of shape (S, 2), dtype int64.
"""
```

Canonical Tet Topology Rules in [`graphite.explicit.rules.tet_topology_rules`](graphite/explicit/rules/tet_topology_rules.py):
- `vertex_to_centroid` / `rhombic`
- `edge_midpoints`
- `centroid_to_faces`
- `face_to_edges`
- `centroid_to_edges`
- `kagome`

### 3.3 Chiral & Auxetic Metamaterial Generators

Canonical 2D / Cylindrical Chiral Generators in [`graphite.explicit.chiral_cell`](graphite/explicit/chiral_cell.py):
- `generate_tetrachiral_cell(L: float, r: float, t: float, n_circle_segments: int = 16, chiral: bool = True) -> tuple[np.ndarray, np.ndarray, dict]`  
  *Returns:* 2D nodes `(N, 2)`, struts `(S, 2)`, metadata `dict` with lattice pitch \(D = \sqrt{L^2 + 4r^2}\).
- `generate_trichiral_cell(L: float, r: float, t: float, n_circle_segments: int = 16, chiral: bool = True) -> tuple[np.ndarray, np.ndarray, dict]`  
  *Returns:* 2D nodes `(N, 2)`, struts `(S, 2)`, metadata `dict` with lattice pitch \(D = \sqrt{3}(L + \sqrt{3}r)\).

### 3.4 Implicit TPMS Math Evaluators

```python
TPMSEvaluator = Callable[[np.ndarray, np.ndarray, np.ndarray, float, float, bool], np.ndarray]
"""
Standard mathematical signature for TPMS level-set scalar fields.

Parameters:
    x, y, z: ndarray of float64 (broadcastable 3D coordinates).
    unit_cell_size: float (physical period length L in mm).
    iso_offset: float (level-set threshold tau, controlling wall thickness / solid fraction).
    is_sheet: bool (if True, evaluate as sheet network |f(x,y,z)| - tau; if False, solid f(x,y,z) - tau).

Returns:
    scalar_field: ndarray of float64 with shape matching broadcast(x, y, z).
"""
```

Canonical TPMS Functions in [`graphite.math.tpms`](graphite/math/tpms.py):
- `gyroid(x, y, z, unit_cell_size, iso_offset=0.0, is_sheet=True)`:
  $$f_{\text{gyroid}} = \sin(k x)\cos(k y) + \sin(k y)\cos(k z) + \sin(k z)\cos(k x)$$
- `schwarz_p(x, y, z, unit_cell_size, iso_offset=0.0, is_sheet=True)`:
  $$f_{\text{schwarz\_p}} = \cos(k x) + \cos(k y) + \cos(k z)$$
- `schwarz_d(x, y, z, unit_cell_size, iso_offset=0.0, is_sheet=True)`:
  $$f_{\text{schwarz\_d}} = \sin(k x)\sin(k y)\sin(k z) + \sin(k x)\cos(k y)\cos(k z) + \cos(k x)\sin(k y)\cos(k z) + \cos(k x)\cos(k y)\sin(k z)$$
- `lidinoid(x, y, z, unit_cell_size, iso_offset=0.0, is_sheet=True)`:
  $$f_{\text{lidinoid}} = \sin(2kx)\cos(ky)\sin(kz) + \sin(2ky)\cos(kz)\sin(kx) + \sin(2kz)\cos(kx)\sin(ky) - \cos(2kx)\cos(2ky) - \cos(2ky)\cos(2kz) - \cos(2kz)\cos(2kx) + 0.3$$
- `split_p(x, y, z, unit_cell_size, iso_offset=0.0, is_sheet=True)`:
  $$f_{\text{split\_p}} = 1.1\,t_1 - 0.2\,t_2 - 0.4\,t_3$$
  where \(t_1 = \sum_{\text{cyc}} \sin(2kx)\sin(kz)\cos(ky)\), \(t_2 = \sum_{\text{cyc}} \cos(2kx)\cos(2ky)\), \(t_3 = \sum_{\text{cyc}} \cos(2kx)\).
- `neovius(x, y, z, unit_cell_size, iso_offset=0.0, is_sheet=True)`:
  $$f_{\text{neovius}} = 3(\cos(kx) + \cos(ky) + \cos(kz)) + 4\cos(kx)\cos(ky)\cos(kz)$$

where \(k = \frac{2\pi}{L}\).

#### Gaussian Random Field (GRF) Spinodal Decomposition in [`graphite.math.spinodal`](graphite/math/spinodal.py):
Superposition of \(N\) standing cosine waves:
$$F(\mathbf{x}) = \sqrt{\frac{2}{N}} \sum_{i=1}^{N} \cos\left(\mathbf{k}_i \cdot \mathbf{x} + \phi_i\right)$$
where \(\phi_i \sim \mathcal{U}(0, 2\pi)\), \(\mathbf{k}_i = k_0 \frac{\mathbf{A}\hat{\mathbf{n}}_i}{\|\mathbf{A}\hat{\mathbf{n}}_i\|}\) (\(k_0 = \frac{2\pi}{\lambda}\)), and \(\hat{\mathbf{n}}_i \in S^2\) sampled via Marsaglia's (1972) method.

Analytic solid volume fraction thresholding (\(\text{solid} \iff \text{solid\_field} \le 0\)):
- **Skeletal / Network Topology (`is_sheet=False`):**
  $$t = \sqrt{2} \cdot \operatorname{erf}^{-1}(2\phi - 1), \quad \text{solid\_field}(\mathbf{x}) = F(\mathbf{x}) - t$$
- **Sheet / Lamellar Topology (`is_sheet=True`):**
  $$t_{\text{sheet}} = \sqrt{2} \cdot \operatorname{erf}^{-1}(\phi), \quad \text{solid\_field}(\mathbf{x}) = |F(\mathbf{x})| - t_{\text{sheet}}$$

Signatures:
```python
def generate_spinodal_wavevectors(
    num_waves: int,
    wavelength: float,
    anisotropy: tuple[float, float, float] = (1.0, 1.0, 1.0),
    seed: int | None = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate wavevectors (num_waves, 3) float64 and phases (num_waves,) float64."""

def evaluate_spinodal_field(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    wavelength: float,
    num_waves: int = 120,
    anisotropy: tuple[float, float, float] = (1.0, 1.0, 1.0),
    seed: int | None = 42,
) -> np.ndarray:
    """Evaluate F(x) ~ N(0, 1) in-place in float32 without 4D intermediate tensors."""

def threshold_spinodal_field(
    F: np.ndarray,
    solid_fraction: float,
    is_sheet: bool = False,
) -> np.ndarray:
    """Analytically threshold standard normal field to exact target solid fraction."""
```

#### `generate_spinodal_lattice`
*Module:* [`graphite.implicit.spinodal`](graphite/implicit/spinodal.py)
```python
def generate_spinodal_lattice(
    cad_mesh: trimesh.Trimesh | str | Path,
    resolution: float = 0.25,
    wavelength: float = 2.0,
    solid_fraction: float = 0.3,
    is_sheet: bool = False,
    anisotropy: tuple[float, float, float] = (1.0, 1.0, 1.0),
    num_waves: int = 120,
    seed: int | None = 42,
    pad_width: int = 4,
    output_path: str | Path | None = None,
    taubin_iterations: int = 15,
    taubin_lamb: float = 0.5,
    taubin_nu: float = -0.53,
    blend_radius: float = 0.0,
    blend_method: str = "polynomial",
) -> trimesh.Trimesh:
    """Generate conformal Gaussian Random Field (GRF) spinodal lattice inside CAD geometry."""
```

#### Smooth Boolean Operators (R-Functions) in [`graphite.math.boolean`](graphite/math/boolean.py):
Provides $C^1$ and $C^2$ continuous smooth blending operations for implicit level sets (where solid material is defined by $\{x \mid f(x) \le 0\}$).

Mathematical formulations:
- **Smooth Minimum (Union)**: $\operatorname{smin}(a, b, r)$
  - *Polynomial ($C^1$)*:
    $$h = \operatorname{clip}\left(0.5 + 0.5 \frac{b - a}{r}, 0, 1\right), \quad \operatorname{smin}_{\text{poly}} = a h + b(1 - h) - r h (1 - h)$$
  - *Circular ($C^1$ fillet)*:
    $$h = \operatorname{clip}\left(\frac{r - |a - b|}{r}, 0, 1\right), \quad \operatorname{smin}_{\text{circ}} = \min(a, b) - 0.5 r \left(1 - \sqrt{\max(1 - h^2, 0)}\right)$$
  - *Exponential ($C^\infty$ LogSumExp)*:
    $$\operatorname{smin}_{\text{exp}} = \min(a, b) - r \operatorname{log1p}\left(e^{-\frac{|a - b|}{r}}\right)$$
- **Smooth Maximum (Intersection)**: $\operatorname{smax}(a, b, r) = -\operatorname{smin}(-a, -b, r)$
- **Smooth Difference**: $\operatorname{smooth\_difference}(a, b, r) = \operatorname{smax}(a, -b, r)$

Signatures:
```python
def smooth_min(
    a: float | np.ndarray,
    b: float | np.ndarray,
    r: float,
    method: str = "polynomial",
) -> float | np.ndarray:
    """Smooth union operator for level-set fields (solid <= 0)."""

def smooth_max(
    a: float | np.ndarray,
    b: float | np.ndarray,
    r: float,
    method: str = "polynomial",
) -> float | np.ndarray:
    """Smooth intersection operator for level-set fields (solid <= 0)."""

def smooth_difference(
    a: float | np.ndarray,
    b: float | np.ndarray,
    r: float,
    method: str = "polynomial",
) -> float | np.ndarray:
    """Smooth difference operator (A \\ B) for level-set fields (solid <= 0)."""
```

#### `blend_lattice_with_skin`
*Module:* [`graphite.implicit.blending`](graphite/implicit/blending.py)
```python
def blend_lattice_with_skin(
    lattice_field: np.ndarray,
    cad_sdf: np.ndarray,
    skin_thickness: float,
    blend_radius: float = 0.0,
    method: str = "polynomial",
) -> np.ndarray:
    """Smoothly blend interior implicit lattice field with an exterior CAD skin."""

def compute_transition_weights(
    coord: np.ndarray,
    start_val: float,
    end_val: float,
    kernel: Literal["linear", "smoothstep", "smootherstep"] = "smoothstep",
) -> np.ndarray:
    """Compute smooth spatial transition weight field alpha in [0, 1] across an interval."""

def blend_normalized_sdfs(
    sdf_a: np.ndarray,
    sdf_b: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate two metric normalized signed distance fields: (1 - alpha) * a + alpha * b."""

def blend_tpms_lattices(
    config_a: TPMSNormalizedFieldConfig,
    config_b: TPMSNormalizedFieldConfig,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
    transition_axis: Literal["X", "Y", "Z"] = "Z",
    transition_range: tuple[float, float] = (4.0, 6.0),
    kernel: Literal["linear", "smoothstep", "smootherstep"] = "smoothstep",
) -> np.ndarray:
    """End-to-end evaluation and blending of two TPMS lattices across a transition zone."""

def blend_multi_knot_tpms_sdfs(
    lattice_type: str,
    axis_knots: Sequence[float],
    period_knots: Sequence[float],
    thickness_knots: Sequence[float],
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
    transition_axis: Literal["X", "Y", "Z"] = "Z",
    kernel: Literal["linear", "smoothstep", "smootherstep"] = "smoothstep",
    is_sheet: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate and blend multi-knot metric-normalized TPMS signed distance fields with piece-wise knot zones."""
```

#### Metric SDF Normalization & Analytical Gradients
*Module:* [`graphite.implicit.normalization`](graphite/implicit/normalization.py)
```python
def compute_tpms_gradient_analytical(
    lattice_type: str,
    k: float,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact closed-form spatial gradient (dF/dx, dF/dy, dF/dz) for Gyroid, Schwarz-P, Diamond."""

def compute_field_gradient_numerical(
    field: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spatial gradient using 2nd-order central differences via np.gradient."""

def normalize_tpms_sdf(
    field: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
    grad: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    clip_distance: float | None = None,
    epsilon: float = 1e-7,
) -> np.ndarray:
    """Normalize raw scalar field F(x) into metric SDF: phi = F / sqrt(||grad F||^2 + eps), clamped to clip_distance."""

def create_thickened_shell_sdf(
    normalized_mid_sdf: np.ndarray,
    wall_thickness_mm: float | np.ndarray,
) -> np.ndarray:
    """Construct solid sheet representation with metric wall thickness t: Phi_shell = |phi| - t / 2.0."""
```

### 3.5 Meshing & Geometry Synthesis Routines

#### `extract_isosurface`
*Module:* [`graphite.implicit.meshing_backends`](graphite/implicit/meshing_backends.py)
```python
def extract_isosurface(
    field: np.ndarray,
    spacing: tuple[float, float, float],
    origin: tuple[float, float, float],
    backend: str = "pyvista_flying_edges",  # "pyvista_flying_edges" | "auto" | "marching_cubes"
    level: float = 0.0,
    postprocess: bool = True,
    fill_holes: bool = True,
    enforce_watertight: bool = False,
) -> IsosurfaceExtractionResult:
    """Extract an isosurface mesh from a 3D scalar field."""
```

#### `extract_isosurface_flying_edges`
*Module:* [`graphite.mesh.extraction`](graphite/mesh/extraction.py)
```python
def extract_isosurface_flying_edges(
    field: np.ndarray,
    origin: tuple[float, float, float] | Sequence[float],
    spacing: tuple[float, float, float] | Sequence[float],
    level: float = 0.0,
) -> trimesh.Trimesh:
    """Extract high-resolution isosurface mesh using multi-threaded Flying Edges with Marching Cubes fallback."""
```

#### `smooth_mesh_taubin` & `compute_mean_curvature`
*Module:* [`graphite.mesh.smoothing`](graphite/mesh/smoothing.py)
```python
def smooth_mesh_taubin(
    mesh: trimesh.Trimesh,
    iterations: int = 15,
    lamb: float = 0.5,
    nu: float = -0.53,
    inplace: bool = False,
) -> trimesh.Trimesh:
    """Apply volume-preserving Taubin smoothing (alternating shrink/dilate) to relax curvature without shrinkage."""

def compute_mean_curvature(mesh: trimesh.Trimesh) -> np.ndarray:
    """Compute vertex mean curvature H via PyVista/VTK or discrete Laplace-Beltrami operator."""
```

### 3.6 Micro-Scale Voxel RVE Homogenization & Mechanics Routines
*Module:* [`graphite.aristo.homogenization`](graphite/aristo/homogenization.py)
```python
def build_voxel_c3d8_stiffness(
    hx: float, hy: float, hz: float, E: float, nu: float
) -> tuple[np.ndarray, np.ndarray]:
    """Compute analytical 24x24 element stiffness matrix K0 and centroid B matrix."""

def homogenize_voxel_rve(
    voxel_mask: np.ndarray,
    config: RVEGridConfig | None = None,
) -> HomogenizationResult:
    """Perform 3D linear-elastic asymptotic homogenization on a voxelized RVE with periodic boundary conditions."""

def homogenize_tpms_cell(
    lattice_type: str = "Gyroid",
    solid_fraction: float = 0.33,
    is_sheet: bool = True,
    config: RVEGridConfig | None = None,
) -> HomogenizationResult:
    """Homogenize a Triply Periodic Minimal Surface (TPMS) unit cell."""

def homogenize_strut_cell(
    nodes: np.ndarray,
    struts: np.ndarray,
    strut_radius: float,
    config: RVEGridConfig | None = None,
) -> HomogenizationResult:
    """Homogenize an explicit strut unit cell (nodes + struts) on [0, 1]^3."""
```

### 3.7 Parameter Sweep & Constitutive Tensor Surrogate Modeling
*Module:* [`graphite.aristo.surrogate`](graphite/aristo/surrogate.py)
```python
def build_tpms_homogenization_surrogate(
    lattice_type: str = "Gyroid",
    solid_fractions: tuple[float, ...] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60),
    is_sheet: bool = True,
    rve_config: RVEGridConfig | None = None,
    fitting_method: Literal["pchip", "cubic", "power_law"] = "pchip",
) -> MaterialTensorSurrogate:
    """Run an automated parameter sweep over TPMS solid fractions and construct a tensor surrogate."""

def build_strut_homogenization_surrogate(
    nodes: np.ndarray,
    struts: np.ndarray,
    radii: tuple[float, ...] = (0.05, 0.08, 0.12, 0.16, 0.20),
    symmetry_type: Literal["cubic", "orthotropic", "anisotropic"] = "cubic",
    rve_config: RVEGridConfig | None = None,
    fitting_method: Literal["pchip", "cubic", "power_law"] = "pchip",
) -> MaterialTensorSurrogate:
    """Run an automated parameter sweep over explicit strut radii and construct a tensor surrogate."""
```

### 3.8 Two-Scale Continuum Macro-FEA Bridge (Aristo Integration)
*Module:* [`graphite.aristo.aristo_bridge`](graphite/aristo/aristo_bridge.py)
```python
def create_box_continuum_mesh(
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.0, 0.0, 0.0),
        (10.0, 10.0, 10.0),
    ),
    subdivisions: tuple[int, int, int] = (10, 10, 10),
    elem_type: Literal["tet4", "hex8"] = "tet4",
) -> MacroMesh:
    """Create a structured box continuum volume mesh."""

def generate_macro_continuum_mesh(
    cad_mesh: Any,
    target_element_size: float = 2.0,
    mesh_algorithm: int = 1,
) -> MacroMesh:
    """Generate a 3D linear tetrahedral macro-mesh for an arbitrary closed CAD surface using Gmsh."""

def map_grading_field_to_centroids(
    mesh: MacroMesh,
    grading_source: Callable[[np.ndarray], np.ndarray] | float | np.ndarray,
) -> np.ndarray:
    """Evaluate a spatial grading function or parameter at macro-element centroids."""

def evaluate_surrogate_elasticity(
    mesh: MacroMesh,
    surrogate: MaterialTensorSurrogate,
    param_values: np.ndarray,
) -> np.ndarray:
    """Evaluate the homogenized elasticity tensor C^H for each macro-element via the surrogate."""

def assemble_anisotropic_global_K(
    mesh: MacroMesh,
    C_elements: np.ndarray,
    chunk_size: int = 10000,
) -> tuple[csr_matrix, np.ndarray]:
    """Assemble the global stiffness matrix K for a P1 tetrahedral mesh with element-wise anisotropic stiffness."""

def run_two_scale_macro_fea(
    mesh: MacroMesh,
    surrogate: MaterialTensorSurrogate,
    grading_source: Callable[[np.ndarray], np.ndarray] | float | np.ndarray,
    fixed_nodes: np.ndarray,
    forces: np.ndarray,
    fixed_components: tuple[int, ...] = (0, 1, 2),
    config: AristoConfig | None = None,
) -> TwoScaleFEAResult:
    """Execute two-scale macro FEA on a continuum mesh using a homogenized constitutive surrogate."""

def export_two_scale_result_vtk(
    result: TwoScaleFEAResult,
    filepath: str | Path,
) -> Path:
    """Export the two-scale macro FEA result to a VTK Unstructured Grid (.vtu)."""
```

### 3.9 Closed-Loop Stress-Adaptive Topology Optimization Engine (Path A)
*Module:* [`graphite.aristo.stress_adaptation`](graphite/aristo/stress_adaptation.py)
```python
def build_neighborhood_filter(
    mesh: MacroMesh,
    filter_radius: float,
) -> csr_matrix:
    """Construct a sparse distance-weighted neighborhood smoothing matrix W_norm."""

def apply_volume_bisection_scaling(
    densities: np.ndarray,
    element_volumes: np.ndarray,
    target_volume_fraction: float,
    min_density: float,
    max_density: float,
    max_bisection_iter: int = 25,
) -> np.ndarray:
    """Scale densities via 1D bisection to strictly satisfy target volume fraction."""

def optimize_lattice_density_fsd(
    mesh: MacroMesh,
    surrogate: MaterialTensorSurrogate,
    fixed_nodes: np.ndarray,
    forces: np.ndarray,
    config: StressAdaptationConfig | None = None,
    initial_densities: np.ndarray | float | None = None,
    fixed_components: tuple[int, ...] = (0, 1, 2),
    aristo_config: AristoConfig | None = None,
) -> TwoScaleOptimizationResult:
    """Execute closed-loop stress-adaptive Fully Stressed Design (FSD) optimization."""

def export_optimization_result_vtk(
    result: TwoScaleOptimizationResult,
    filepath: str | Path,
) -> None:
    """Export optimization results and fields to a ParaView/PyVista VTU file."""

def render_optimization_summary_png(
    result: TwoScaleOptimizationResult,
    out_path_3d: str | Path,
    out_path_convergence: str | Path | None = None,
    window_size: tuple[int, int] = (1600, 600),
) -> tuple[Path, Path | None]:
    """Render publication-quality PNG images of 3D fields and convergence history."""

def realize_optimized_tpms_lattice(
    result: TwoScaleOptimizationResult,
    lattice_type: str = "Gyroid",
    cell_size: float = 10.0,
    resolution: tuple[int, int, int] = (120, 30, 30),
    out_stl: str | Path | None = None,
    taubin_iterations: int = 15,
) -> trimesh.Trimesh:
    """Synthesize a physical, watertight, 3D printable TPMS mesh from converged optimal densities."""

def realize_optimized_strut_lattice(
    result: TwoScaleOptimizationResult,
    rule_name: str = "octet",
    cell_size: float = 2.0,
    out_stl: str | Path | None = None,
    clean_miter: bool = True,
    cad_mesh: Any | None = None,
    circular_segments: int = 12,
) -> trimesh.Trimesh:
    """Synthesize an explicit strut lattice mesh with clean mitered joints from converged densities."""

def run_aristo_adaptive(
    part: trimesh.Trimesh | MacroMesh | tuple[tuple[float, float, float], tuple[float, float, float]],
    config: AristoAdaptConfig | None = None,
    *,
    lattice_type: str = "octet",
    surrogate: MaterialTensorSurrogate | None = None,
    cell_size_mm: float = 2.0,
    base_E_MPa: float = 2000.0,
    base_nu: float = 0.35,
    elem_type: Literal["tet4", "hex8"] = "tet4",
    subdivisions: tuple[int, int, int] | None = None,
    macro_resolution_mm: float | None = None,
    fixed_face: Literal["-x", "+x", "-y", "+y", "-z", "+z"] | None = "-x",
    load_face: Literal["-x", "+x", "-y", "+y", "-z", "+z"] | None = "+x",
    fixed_nodes: np.ndarray | None = None,
    applied_forces: dict[int, np.ndarray] | None = None,
    total_force_N: float | None = 1000.0,
    load_direction: tuple[float, float, float] = (1.0, 0.0, 0.0),
    realize_lattice: bool = False,
    clean_miter: bool = True,
    output_stl: str | Path | None = None,
    output_vtu: str | Path | None = None,
    output_png: str | Path | None = None,
    logger: Callable[[str], None] | None = None,
) -> AristoAdaptResult:
    """Run closed-loop two-scale stress-adaptive lattice optimization in Aristo."""
```


#### `generate_geometry`
*Module:* [`graphite.explicit.geometry_module`](graphite/explicit/geometry_module.py)
```python
def generate_geometry(
    nodes: np.ndarray,  # (N, 3) float64
    struts: np.ndarray,  # (M, 2) int64
    strut_radius: float | np.ndarray,  # scalar or (M,) float64
    boundary_mesh: trimesh.Trimesh | None = None,
    add_spheres: bool = False,
    joint_sphere_scale: float = 1.15,
    trim_strut_ends: bool | None = None,
    clean_miter: bool = True,
    crop_to_boundary: bool = True,
    return_manifold: bool = False,
    circular_segments: int = 16,
) -> trimesh.Trimesh | tuple[trimesh.Trimesh, float] | tuple[manifold3d.Manifold, float]:
    """
    Generate explicit lattice solid geometry from topology nodes + struts
    using native manifold3d CSG cylinders, bisector clean miter trimming (clean_miter=True default),
    optional node spheres, and boolean trimming.
    ``circular_segments`` controls cylinder and joint-sphere tessellation (>=16 recommended for round caps).
    """

#### `build_clean_miter_truss`
*Module:* [`graphite.explicit.geometry_module`](graphite/explicit/geometry_module.py)
```python
def build_clean_miter_truss(
    nodes: np.ndarray,  # (N, 3) float64
    struts: np.ndarray,  # (M, 2) int64
    strut_radius: float | np.ndarray,  # scalar or (M,) float64
    circular_segments: int = 16,
) -> trimesh.Trimesh:
    """
    Build explicit wireframe truss solid with true clean mitered joints at all nodes.
    Both ends of each cylinder are extended past incident nodes and trimmed by mutual
    bisector planes of incident struts, eliminating flat cutoff caps and notch defects.
    """
```
```

#### `generate_conformal_lattice`
*Module:* [`graphite.explicit`](graphite/explicit/__init__.py)
```python
def generate_conformal_lattice(
    cad_filepath: str | Path | trimesh.Trimesh,
    cell_size: float | tuple[float, float, float] | np.ndarray,
    strut_radius: float = 0.5,
    lattice_type: str = "SC",
    rule_name: str = "octahedral",
    legacy: bool = False,
    **kwargs,
) -> dict[str, Any]:
    """Unified entrypoint for conformal lattice generation.
    lattice_type='A15' -> routes to A15 Kagome dual (a15_conformal.py)
    lattice_type='SC'  -> routes to canonical Nodal Conformation + Planar Slicing Surface Dual (default)
                          pass legacy=True to access archived conformal_generator hex morph
    """

def generate_sc_conformal_lattice(
    cad_filepath: str | Path | trimesh.Trimesh,
    cell_size: float | tuple[float, float, float] | np.ndarray,
    strut_radius: float = 0.5,
    lattice_type: str = "SC",
    export_dir: str | Path | None = None,
    skip_sweep: bool = False,
    dual_width: float | None = None,
    dual_thickness: float | None = None,
    surface_dual_mode: str = "planar_sweep",
    rule_name: str = "octahedral",
    **kwargs,
) -> dict[str, Any]:
    """Canonical SC Nodal Conformation + Planar Slicing Surface Dual generator."""
```

#### Lofted Scaffold & Multi-Lattice APIs
*Module:* [`graphite.explicit.lofted_scaffold`](graphite/explicit/lofted_scaffold.py)
```python
def compute_equal_phase_stations(
    s_min: float,
    s_max: float,
    control_points: list[tuple[float, float]] | np.ndarray,
    *,
    target_n_stations: int | None = None,
) -> tuple[np.ndarray, int]:
    """Analytical equal-phase station placement from 1D target cell height control points."""

def generate_lofted_hex_scaffold(
    mesh: trimesh.Trimesh,
    *,
    nx: int = 8,
    ny: int = 4,
    nz: int = 4,
    spine_axis: Literal["x", "y", "z", "X", "Y", "Z"] = "z",
    station_coords: np.ndarray | list[float] | None = None,
    station_control_points: list[tuple[float, float]] | np.ndarray | None = None,
    snap_surface_nodes: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Generate structured hex scaffold lofted along a spine axis with optional equal-phase grading."""

def synthesize_lofted_lattice(
    hex_elements: np.ndarray,
    *,
    rule_name: str | list[str] | dict[int, str] | Callable[[int], str] = "octahedral",
    rule_schedule: list[str] | dict[int, str] | Callable[[int], str] | None = None,
    spine_axis: Literal["x", "y", "z", "X", "Y", "Z"] = "z",
    grid_shape: tuple[int, int, int] | None = None,
    insert_interface_pyramids: bool = True,
    topology_round_decimals: int = 6,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Synthesize uniform or multi-lattice topologies onto deformed lofted hex bricks."""

def synthesize_lofted_multilattice(
    hex_elements: np.ndarray,
    rule_schedule: list[str] | dict[int, str] | Callable[[int], str],
    *,
    spine_axis: Literal["x", "y", "z", "X", "Y", "Z"] = "z",
    grid_shape: tuple[int, int, int] | None = None,
    insert_interface_pyramids: bool = True,
    topology_round_decimals: int = 6,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Synthesize multi-lattice topology across lofted hex layers with automatic transition pyramids."""
```

### 3.7 Pentamode & Interlocking Metamaterial Generators

#### Transversely Isotropic Hexagonal Pentamode
*Module:* [`graphite.generators.hexagonal_pentamode`](graphite/generators/hexagonal_pentamode.py)
```python
def ab_layer_shift(a: float, c: float = 0.0) -> np.ndarray:
    """AB translation (a*sqrt(3)/2, a/2, c); no honeycomb rotation."""

def generate_transverse_hexagonal_pentamode(
    nx: int = 3,
    ny: int = 3,
    nz: int = 1,
    a: float = 1.0,
    c: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ABAB stacked honeycombs; returns nodes (N,3), edges (M,2), roles (M,)."""

def hexagonal_pentamode_cell(
    a: float = 1.0,
    c: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Single AB unit (nx=ny=nz=1)."""

def generate_hexagonal_pentamode_graph(
    bounds=None,
    a: float = 1.0,
    c: float = 1.5,
    *,
    nx: int | None = None,
    ny: int | None = None,
    nz: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...

def generate_hexagonal_pentamode_lattice(
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    a: float = 5.0,
    c: float = 7.5,
    r_min: float = 0.25,
    r_max: float = 0.80,
    r_basal: float = 0.20,
    output_format: Literal["graph", "implicit_sdf", "mesh"] = "graph",
    grid_resolution: int = 64,
    crop_to_bounds: bool = False,
) -> LatticeGraph | ImplicitField | trimesh.Trimesh:
    """Hex pentamode: basal cylinders (r_basal) + vertical bicones r(t)=r_min+4(r_max-r_min)t(1-t).
    LatticeGraph.metadata['strut_roles'] stores per-strut role codes.
    """
```

#### Continuous Pentamode (Meta-Fluid) Networks
*Module:* [`graphite.generators.pentamode`](graphite/generators/pentamode.py)
```python
def generate_pentamode_lattice(
    bounds: tuple[tuple[float, float, float], tuple[float, float, float]],
    unit_cell_size: float = 10.0,
    r_min: float = 0.35,
    r_max: float = 0.90,
    hierarchical: bool = False,
    sub_element_type: Literal["tetrahedral", "c15"] = "tetrahedral",
    output_format: Literal["graph", "implicit_sdf", "mesh"] = "graph",
    grid_resolution: int = 64,
) -> LatticeGraph | ImplicitField | trimesh.Trimesh:
    """Generate diamond-cubic coordination (Z=4, bond angle ~109.47 deg) with biconical strut envelopes.
    
    Parameters:
        bounds: ((xmin, ymin, zmin), (xmax, ymax, zmax)) bounding volume box.
        unit_cell_size: Diamond cubic cubic cell dimension L in mm.
        r_min: Strut waist radius at mid-span in mm.
        r_max: Strut terminal radius at nodal connections in mm.
        hierarchical: When True, substitutes solid struts with secondary space-frame trusses.
        sub_element_type: 'tetrahedral' or 'c15' hierarchical infill topology.
        output_format: 'graph' (LatticeGraph), 'implicit_sdf' (ImplicitField), or 'mesh' (watertight trimesh.Trimesh).
        grid_resolution: Voxel resolution per axis for 'implicit_sdf' output.
    """
```

#### Interlocking Kinematic Contact Assemblies
*Module:* [`graphite.generators.interlocking`](graphite/generators/interlocking.py)
```python
def generate_interlocking_auxetic_sheet(
    dimensions: tuple[int, int] = (3, 3),
    cell_pitch: float = 10.0,
    clearance_gap: float = 0.40,
    cell_topology: Literal["reentrant_bowtie", "hook_array", "european_ring", "kusari_ring"] = "reentrant_bowtie",
) -> list[trimesh.Trimesh]:
    """Generate discrete, non-welded kinematic unit cell chains with guaranteed clearance gap > 0."""

def combine_interlocking_meshes(
    meshes: list[trimesh.Trimesh],
) -> trimesh.Trimesh:
    """Concatenate discrete unbonded meshes into a single multi-body Trimesh for visualization and STL export."""

def verify_interlocking_clearance(
    meshes: list[trimesh.Trimesh],
    max_neighbor_distance: float = 20.0,
) -> dict[str, Any]:
    """Verify physical clearance delta > 0 and zero boolean volume collision across all adjacent cell pairs."""
```

#### Polycatenated Architected Materials (PAMs)
*Module:* [`graphite.explicit.interlinked.pams`](graphite/explicit/interlinked/pams.py)
```python
def generate_tetrahedral_particle(
    edge_length: float,
    center: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
    *,
    particle_id: int = 0,
    tip_direction: np.ndarray | Sequence[float] | None = None,
    twist_rad: float = 0.0,
) -> PAMParticle:
    """4-vertex / 6-strut TET wireframe; optional 3-fold tip axis for diamond corner catenation."""

def generate_cuboctahedral_particle(
    size: float,
    center: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
    *,
    particle_id: int = 0,
) -> PAMParticle:
    """12-vertex / 24-strut cuboctahedron; vertices size*(±1,±1,0)/√2 permutations."""

def generate_truncated_tetrahedron_particle(
    size: float = 1.0,
    center: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
    *,
    particle_id: int = 0,
) -> PAMParticle:
    """12-vertex / 18-strut truncated tetrahedron wireframe; 4 hexagonal faces + 4 triangular face cutouts."""

def generate_octahedral_particle(
    size: float,
    center: np.ndarray | Sequence[float] = (0.0, 0.0, 0.0),
    *,
    particle_id: int = 0,
) -> PAMParticle:
    """6-vertex / 12-strut octahedron; vertices size*(±e_i)."""

def align_particle_axis(
    particle: PAMParticle,
    source_axis: np.ndarray | Sequence[float],
    target_axis: np.ndarray | Sequence[float],
) -> PAMParticle:
    """Rodrigues-align an internal symmetry axis to a network direction."""

def generate_d4tet_interlocked_pair(
    edge_length: float = 12.0,
    strut_radius: float = 0.55,
    min_clearance: float = 0.40,
    *,
    bond_length: float | None = None,
    twist_rad: float | None = None,
) -> PAMLatticeResult:
    """Two dual TET cages on one diamond bond (cylinder joints via generate_geometry)."""

def generate_d4tet_diamond_tiling(
    repeats: tuple[int, int, int],
    edge_length: float | None = None,
    strut_radius: float = 0.55,
    min_clearance: float = 0.40,
    *,
    bond_length: float | None = None,
    conventional_cell_size: float | None = None,
    build_meshes: bool = True,
) -> PAMLatticeResult:
    """Tile D-4-TET on diamond supercell; size by edge_length or conventional_cell_size a (d=a√3/4)."""

def calibrate_d4tet_edge_length(
    conventional_cell_size: float,
    strut_radius: float,
    min_clearance: float = 0.40,
    *,
    bond_length: float | None = None,
) -> float:
    """Find tet edge L for fixed diamond conventional cell a (default bond d=a√3/4)."""

def generate_c6co_cubic_tiling(
    repeats: tuple[int, int, int] = (2, 2, 2),
    size: float = 8.0,
    strut_radius: float = 0.35,
    min_clearance: float = 0.40,
    *,
    bond_length: float | None = None,
    build_meshes: bool = True,
) -> PAMLatticeResult:
    """C-6-CO coordination shell (1+6); Phase-2 cubic cell motif."""

def generate_c6tt_cubic_tiling(
    repeats: tuple[int, int, int] = (2, 2, 2),
    size: float = 10.0,
    strut_radius: float = 0.50,
    min_clearance: float = 0.30,
    *,
    unit_cell_size: float | None = None,
    build_meshes: bool = True,
) -> PAMLatticeResult:
    """3D bulk periodic polycatenated material with Truncated Tetrahedra (C-6-TT on pcu network)."""

def generate_j4oct_square_tiling(
    repeats: tuple[int, int, int] | tuple[int, int] = (2, 2),
    size: float = 6.0,
    strut_radius: float = 0.40,
    min_clearance: float = 0.40,
    *,
    bond_length: float | None = None,
    build_meshes: bool = True,
) -> PAMLatticeResult:
    """J-4-OCT planar cross (1+4 tip-to-tip neighbors)."""

def recalibrate_pam_lattice(
    lattice_type: str,
    target_d: float,
    r: float,
    repeats: tuple[int, int, int] = (2, 2, 2),
) -> float:
    """Automated calibration tool sweeping geometric parameters to maximize global clearance."""

def generate_pam_lattice(
    tripartite_code: str,
    unit_cell_size: float,
    repeats: tuple[int, int, int] = (1, 1, 1),
    strut_radius: float = 0.55,
    min_clearance: float = 0.40,
) -> PAMLatticeResult:
def generate_c6tt_lattice(
    repeats: tuple[int, int, int] = (2, 2, 2),
    size: float = 10.0,
    strut_radius: float = 0.50,
    min_clearance: float = 0.30,
    *,
    unit_cell_size: float | None = None,
    build_meshes: bool = True,
) -> PAMLatticeResult:
    """Canonical alias for generate_c6tt_cubic_tiling (C-6-TT bulk polycatenated lattice)."""

#### PAM Contact Manifold & Jamming Mechanics
*Module:* [`graphite.explicit.interlinked.clearance`](graphite/explicit/interlinked/clearance.py)
```python
def classify_particle_contact(
    distance: float,
    contact_threshold: float = 0.05,
) -> Literal["compressive", "tensile", "separated"]:
    """Classify mechanical contact state: 'compressive' (d < 0), 'tensile' (0 <= d <= eps), 'separated' (d > eps)."""

def analyze_interparticle_contact_manifold(
    particles: Sequence[PAMParticle],
    strut_radius: float,
    contact_threshold: float = 0.05,
) -> dict[str, Any]:
    """Pairwise surface-to-surface distance analysis with LS-DEM contact categorization and coordination stats."""

def compute_jammed_bending_modulus(
    e0: float,
    shear_strain: float,
    volume_fraction: float = 0.25,
    alpha: float = 2.0,
) -> float:
    """Jammed bending modulus power law Eb = E0 * gamma^alpha * phi (Zhou et al., Science 2025)."""

def compute_jamming_compressive_modulus(
    e0: float,
    shear_strain: float,
    volume_fraction: float = 0.25,
    beta: float = 1.5,
) -> float:
    """Jamming compressive modulus power law Ec = E0 * gamma^beta * phi (Wang et al., Nature 2021)."""
```

#### PAM Metamaterial Heteroepitaxy & Multi-Zone Superlattices
*Modules:* [`graphite.explicit.interlinked.epitaxy`](graphite/explicit/interlinked/epitaxy.py), [`graphite.explicit.interlinked.superlattice`](graphite/explicit/interlinked/superlattice.py)

##### Mathematical Formulations & 5 Robust Transition Strategies
1. **Inverted Void O-Lattice Alignment (\(\mathcal{O}_{\text{void}}\)):**
   Maps entering guest cage centroids directly to receiving void barycenters \(\mathbf{v}_k \in \mathcal{V}_A\) to eliminate solid-strut coincidence (\(\Delta \le 0\)):
   \[
   \mathbf{T}_{\text{void}} \left(\mathbf{x}^V - \mathbf{v}_k\right) = \mathbf{b}_{\text{aperture}} \quad \text{where} \quad \mathbf{T}_{\text{void}} = \mathbf{I} - \mathbf{A}_B \mathbf{A}_A^{-1}
   \]
2. **Rotated Habit Plane Selection (\(\{110\}\), \(\{111\}\)):**
   Transforms crystal coordinates to laboratory frame where habit normal aligns with Cartesian \(+X\):
   \[
   R_{111} = \begin{bmatrix} 1/\sqrt{3} & 1/\sqrt{3} & 1/\sqrt{3} \\ 1/\sqrt{2} & -1/\sqrt{2} & 0 \\ 1/\sqrt{6} & 1/\sqrt{6} & -2/\sqrt{6} \end{bmatrix}
   \]
3. **Clearance- & Strain-Weighted Dijkstra Buffer Pathfinding:**
   Evaluates intermediate compatibility paths across directed graph \(G = (V, E)\) with composite edge cost:
   \[
   \text{Cost}(e) = w_{\text{strain}} \cdot \epsilon_{uv} + w_{\text{clearance}} \cdot \left(\frac{\Delta_{\text{target}}}{\Delta_{uv}}\right) + w_{\text{hop}}
   \]
4. **Coaxial Baseline & 3D Phase Shift Optimization:**
   Coarse \(5 \times 5 \times 5\) sampling followed by fine bounded Powell polish over \(\mathbf{\delta} = (\delta_x, \delta_y, \delta_z)\) subject to \(\text{piercings}(\mathbf{\delta}) \ge 1\) and \(\Delta(\mathbf{\delta}) \ge \Delta_{\text{min}}\).
5. **Local Geometric Scaling & Strut Tapering:**
   Boundary wire radius thinning (\(r_{\text{wire}} \leftarrow \gamma \cdot r_{\text{wire}}\) with \(\gamma = 0.70\)) and optional isotropic cage shrinkage (\(\mathbf{x}_i \leftarrow \mathbf{c} + \eta (\mathbf{x}_i - \mathbf{c})\) with \(\eta = 0.90\)).

```python
def get_habit_plane_rotation_matrix(habit_plane: str) -> np.ndarray:
    """Return orthonormal (3, 3) rotation matrix mapping habit plane normal to +X."""

def extract_void_barycenters(
    cell: InterlinkedCell | str,
    pitch: float,
    habit_plane: str = "100",
) -> list[np.ndarray]:
    """Extract open void barycenters via analytical Wyckoff positions and Voronoi medial axis."""

def align_void_olattice(
    cell_a: InterlinkedCell | str,
    cell_b: InterlinkedCell | str,
    pitch_a: float,
    pitch_b: float,
    habit_plane: str = "100",
) -> np.ndarray:
    """Compute optimal transverse shift (dy, dz) aligning guest cages with host void barycenters."""

def optimize_interface_phase_and_taper(
    cell_a: InterlinkedCell | str,
    cell_b: InterlinkedCell | str,
    pitch_a: float,
    pitch_b: float,
    wire_radius: float = 0.35,
    min_clearance: float = 0.150,
    habit_plane: str = "100",
    enable_taper: bool = True,
    taper_gamma: float = 0.70,
    cage_shrink_eta: float = 0.90,
) -> InterfacePhaseOptimizationResult:
    """Optimize 3D phase shift (dx, dy, dz) and apply Strategy 5 tapering if required."""

def find_buffer_path(
    source_cell: InterlinkedCell | str,
    target_cell: InterlinkedCell | str,
    habit_plane: str = "100",
    min_clearance: float = 0.100,
    max_hops: int = 3,
) -> BufferPathResult:
    """Find minimum-cost path through PAM transition graph using clearance/strain-weighted Dijkstra."""

def build_auto_buffer_superlattice(
    source_cell: InterlinkedCell | str,
    target_cell: InterlinkedCell | str,
    path_result: BufferPathResult,
    buffer_layers_per_zone: int = 2,
    pitch: float | None = None,
    wire_radius: float = 0.35,
    habit_plane: str = "100",
) -> InterlinkedLatticeResult:
    """Synthesize multi-zone composite superlattice inserting intermediate buffer cells."""
```

### 3.8 Damage-Programmable Metamaterials
*Module:* [`graphite.explicit.damage.dp_cells`](graphite/explicit/damage/dp_cells.py)  
*Literature Reference:* Gao et al., *Nature* 628, 776–782 (2024): *"Additive fracture energy in hierarchical damage-programmable metamaterials"*

#### Hierarchy Architecture & Relative Toughness
- **T0 Base Cell:** Classical Body-Centered Cubic (BCC) base wireframe. Relative energy \(G_c = 1.0\,G_0\).
- **T1 Internal Hierarchy:** BCC core reinforced with orthogonal axis-aligned microfibers. Relative energy \(G_c = 2.5\,G_0\) (+150% fracture resistance).
- **T2 Internal Hierarchy:** BCC core reinforced with face-diagonal microfibers. Relative energy \(G_c = 1.8\,G_0\) (+80% fracture resistance).
- **T3 Internal Hierarchy:** BCC core reinforced with body-diagonal cross microfibers. Relative energy \(G_c = 1.4\,G_0\) (+40% fracture resistance).
- **Additive Energy Accumulation:** Multiscale hierarchy exhibits independent energy dissipation mechanisms yielding a total fracture energy boost of +1,235% (\(G_c^{\text{total}} = 13.35\,G_0\)):
  $$G_c^{\text{total}} = G_0 \left(1 + \sum_{i=1}^3 \Delta G_i\right) \cdot \eta_{\text{multiscale}}$$

```python
def generate_bcc_base_cell(
    cell_size: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate 9-node, 8-strut Body-Centered Cubic (BCC) unit cell."""

def generate_dp_cell(
    cell_type: Literal["T0", "T1", "T2", "T3"] = "T0",
    cell_size: float = 10.0,
    microfiber_radius_ratio: float = 0.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate hierarchical damage-programmable unit cell with per-strut hierarchy flags."""

def calculate_fracture_energy(
    hierarchy_level: Literal["T0", "T1", "T2", "T3", "all"] = "all",
    base_energy_j_m2: float = 1000.0,
) -> dict[str, float]:
    """Calculate theoretical fracture energy release rate demonstrating +1,235% additive enhancement."""

def generate_damage_programmable_lattice(
    dims: tuple[int, int, int] = (3, 3, 3),
    cell_size: float = 10.0,
    spatial_partition: dict[str, Sequence[tuple[int, int, int]]] | None = None,
    strut_radius: float = 0.5,
    microfiber_radius_ratio: float = 0.4,
    clean_miter: bool = True,
    build_mesh: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, trimesh.Trimesh | None, dict[str, Any]]:
    """Synthesize multi-cell damage-programmable lattice partitioned into crack-guidance (S_g),
    crack-arresting (S_c), and background (S_b) zones. Welds shared nodes and enforces clean miter joints.
    """
```

### 3.9 Multilayer & Hybrid Level-Set Metamaterials
*Module:* [`graphite.explicit.hybrid.levelset`](graphite/explicit/hybrid/levelset.py)  
*Literature Reference:* Liu et al., *Nature Communications* 15, 4172 (2024): *"Ultrastiff metamaterials generated through a multilayer strategy and topology optimization"*

#### Mathematical Formulations
1. **Regularized Heaviside Density Projection:**
   $$H_\epsilon(\phi) = \begin{cases} 0 & \phi < -\epsilon \\ \frac{1}{2} \left[1 + \frac{\phi}{\epsilon} + \frac{1}{\pi}\sin\left(\frac{\pi\phi}{\epsilon}\right)\right] & |\phi| \le \epsilon \\ 1 & \phi > \epsilon \end{cases}$$
2. **Regularized Dirac Delta Derivative:**
   $$h_\epsilon(\phi) = \frac{dH_\epsilon}{d\phi} = \begin{cases} \frac{1}{2\epsilon} \left[1 + \cos\left(\frac{\pi\phi}{\epsilon}\right)\right] & |\phi| \le \epsilon \\ 0 & \text{otherwise} \end{cases}$$
3. **Level-Set Regularization Step:**
   $$\phi^* = \alpha \cdot \phi \quad (\alpha \in (0, 1])$$
4. **Vectorized 3D Mean Curvature Field:**
   $$\mathbf{n} = \frac{\nabla \phi}{\|\nabla \phi\|_2}, \quad H = \frac{1}{2}\nabla \cdot \mathbf{n} = \frac{1}{2}\left(\frac{\partial n_x}{\partial x} + \frac{\partial n_y}{\partial y} + \frac{\partial n_z}{\partial z}\right)$$
   Minimal surface condition \(H = 0\) verifies zero parasitic interface bending.
5. **Continuous Multi-Morphology Hybrid Blending:**
   $$\Phi_{\text{hybrid}}(\mathbf{x}) = (1 - w(\mathbf{x}))\,\Phi_A(\mathbf{x}) + w(\mathbf{x})\,\Phi_B(\mathbf{x}), \quad w(\mathbf{x}) = H_\epsilon\left(\frac{\mathbf{x}_{\text{axis}} - x_c}{W / 2}\right)$$

```python
def regularized_heaviside(
    phi: float | np.ndarray,
    epsilon: float = 0.5,
) -> float | np.ndarray:
    """Evaluate C^1-continuous sinusoidal regularized Heaviside step function."""

def heaviside_derivative(
    phi: float | np.ndarray,
    epsilon: float = 0.5,
) -> float | np.ndarray:
    """Evaluate derivative h_eps(phi) = dH_eps/dphi (regularized Dirac delta)."""

def levelset_regularization_step(
    phi: np.ndarray,
    alpha: float = 0.95,
) -> np.ndarray:
    """Apply periodic level-set function regularization step phi* = alpha * phi."""

def mean_curvature_field(
    phi: np.ndarray,
    spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """Compute 3D mean curvature field H = 0.5 * div(grad(phi) / |grad(phi)|)."""

def blend_lattice_morphologies(
    field_a: np.ndarray,
    field_b: np.ndarray,
    transition_coord: np.ndarray,
    transition_center: float = 0.0,
    transition_width: float = 1.0,
    epsilon: float = 0.5,
    axis: int = 0,
) -> np.ndarray:
    """Blend two 3D scalar morphology fields across a C^1 continuous Heaviside interface."""

def generate_hybrid_levelset_lattice(
    dims: tuple[int, int, int] = (60, 60, 60),
    physical_size: tuple[float, float, float] = (30.0, 30.0, 30.0),
    morphology_a: str = "schwarz_p",
    morphology_b: str = "gyroid",
    unit_cell_size: float = 10.0,
    transition_width: float = 6.0,
    transition_axis: str = "x",
    iso_offset: float = 0.35,
    is_sheet: bool = True,
    epsilon: float = 0.5,
    build_mesh: bool = True,
    cap_boundaries: bool = True,
) -> tuple[np.ndarray, trimesh.Trimesh | None, dict[str, Any]]:
    """Synthesize multi-morphology hybrid lattice with smooth level-set interface and planar CAD boundary capping."""
```

### 3.10 Metric Normalized SDF TPMS Blending Engine
*Modules:* [`graphite.implicit.normalization`](graphite/implicit/normalization.py), [`graphite.implicit.blending`](graphite/implicit/blending.py)

#### Mathematical Formulations
1. **First-Order Eikonal Distance Normalization:**
   $$\tilde{\phi}(\mathbf{x}) = \text{clip}\left(\frac{F(\mathbf{x})}{\sqrt{\|\nabla F(\mathbf{x})\|^2 + \epsilon}}, -d_{\text{clip}}, d_{\text{clip}}\right), \quad d_{\text{clip}} = \frac{L}{2.0}$$
2. **Mid-Surface Linear Combination (Order of Operations):**
   $$\phi_{\text{mid}}(\mathbf{x}) = (1 - \alpha(\mathbf{x}))\,\tilde{\phi}_1(\mathbf{x}) + \alpha(\mathbf{x})\,\tilde{\phi}_2(\mathbf{x})$$
3. **Physical Thickness Interpolation & Solid Shell Realization:**
   $$t_{\text{blend}}(\mathbf{x}) = (1 - \alpha(\mathbf{x}))\,t_1 + \alpha(\mathbf{x})\,t_2, \quad \Phi_{\text{solid}}(\mathbf{x}) = |\phi_{\text{mid}}(\mathbf{x})| - \frac{t_{\text{blend}}(\mathbf{x})}{2.0}$$

```python
def compute_tpms_gradient_analytical(
    lattice_type: str,
    k: float,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact closed-form spatial gradient (dF/dx, dF/dy, dF/dz) for Gyroid, Schwarz-P, Diamond, and Split-P."""

def compute_field_gradient_numerical(
    field: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spatial gradient components using second-order central differences on 3D voxel grids."""

def normalize_tpms_sdf(
    field: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
    grad: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    clip_distance: float | None = None,
    epsilon: float = 1e-7,
) -> np.ndarray:
    """Normalize raw trigonometric field F into approximate metric SDF with gradient stabilization and clamping."""

def evaluate_normalized_tpms_mid_sdf(
    config: TPMSNormalizedFieldConfig,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
) -> np.ndarray:
    """Evaluate and normalize metric mid-surface Signed Distance Field phi_mid for a given TPMS configuration."""

def create_thickened_shell_sdf(
    normalized_mid_sdf: np.ndarray,
    wall_thickness_mm: float | np.ndarray,
) -> np.ndarray:
    """Construct a metric solid sheet representation: Phi_shell = |normalized_mid_sdf| - t / 2.0."""

def blend_lattice_with_skin(
    lattice_field: np.ndarray,
    cad_sdf: np.ndarray,
    skin_thickness: float,
    blend_radius: float = 0.0,
    method: str = "polynomial",
) -> np.ndarray:
    """Smoothly blend interior implicit lattice field with exterior CAD skin via R-function fillets."""

def compute_transition_weights(
    coord: np.ndarray,
    start_val: float,
    end_val: float,
    kernel: Literal["linear", "smoothstep", "smootherstep"] = "smoothstep",
) -> np.ndarray:
    """Compute smooth spatial transition weight field alpha in [0, 1] across an interval."""

def blend_normalized_sdfs(
    sdf_a: np.ndarray,
    sdf_b: np.ndarray,
    alpha: np.ndarray,
) -> np.ndarray:
    """Linearly interpolate two metric normalized signed distance fields: (1 - alpha)*sdf_a + alpha*sdf_b."""

def blend_tpms_lattices(
    config_a: TPMSNormalizedFieldConfig,
    config_b: TPMSNormalizedFieldConfig,
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
    transition_axis: Literal["X", "Y", "Z"] = "Z",
    transition_range: tuple[float, float] = (4.0, 6.0),
    kernel: Literal["linear", "smoothstep", "smootherstep"] = "smoothstep",
) -> np.ndarray:
    """End-to-end mid-surface blending of two TPMS lattices across a transition interval."""

def blend_multi_knot_tpms_sdfs(
    lattice_type: str,
    axis_knots: Sequence[float],
    period_knots: Sequence[float],
    thickness_knots: Sequence[float],
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    spacing: tuple[float, float, float] | Sequence[float] | float,
    transition_axis: Literal["X", "Y", "Z"] = "Z",
    kernel: Literal["linear", "smoothstep", "smootherstep"] = "smoothstep",
    is_sheet: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Multi-knot smoothstep metric SDF blending along a spatial axis for osteochondral and graded scaffolds."""
```

### 3.8 Explicit 2D & Surface-Conformal Lattice Engine (`graphite.explicit.surface_lattice`)

```python
def generate_surface_lattice(
    surface: str,
    pattern: str = "tetra_chiral",
    *,
    width: float | None = None,
    height: float | None = None,
    thickness: float | Callable[[float, float], float] | None = None,
    r_in: float | None = None,
    r_out: float | None = None,
    y_base: float = 0.0,
    cad_fixture: Union[str, Path, trimesh.Trimesh, None] = None,
    center_xy: float = 25.4,
    n_circumferential: int = 10,
    r_node: float = 2.0,
    strut_w: float | np.ndarray | Sequence[float] | Callable[[float, float], float] = 1.6,
    n_circle_segs: int = 16,
    tapered: bool = True,
    graded_cell_size: bool = False,
    cell_size_min: float = 4.0,
    cell_size_max: float = 12.0,
    gradient_axis: str = "xy",
    constant_sf: float | None = None,
    warp_power: float = 2.0,
    theta_field: float | Callable[[float], float] | Sequence[float] | None = None,
    theta_min_deg: float = 5.0,
    theta_max_deg: float = 45.0,
    sine_compensation: dict | None = None,
    profile_compensation: dict | None = None,
    curvature_compensation: dict | None = None,
    surface_mesh: trimesh.Trimesh | None = None,
    sphere_center: Sequence[float] | None = None,
    trim_radius: float | None = None,
    export_stl: bool = False,
    output_path: str | Path | None = None,
    **kwargs: Any,
) -> trimesh.Trimesh | Path:
    """Unified generator for 2D planar plates, cylindrical wraps, and surface-normal skin lattices."""

class SineCurvatureMapper:
    """Computes exact curvature and arc length for 1D developable sine waves with cubic spline inversion."""
    amplitude: float
    wavelength: float
    kappa_max: float
    S_period: float

    def curvature_at_s(self, s: float | np.ndarray) -> float | np.ndarray: ...
    def compensate_theta(self, s: float | np.ndarray, theta_nominal_deg: float = 20.0, sheet_thickness: float = 2.0, ...) -> float | np.ndarray: ...
    def compensate_strut_thickness(self, s: float | np.ndarray, t_base: float = 1.0, gamma: float = 0.15, ...) -> float | np.ndarray: ...

class ProfileCurvatureMapper:
    """Computes exact curvature, arc length, and cell size variation for general/semi-random 1D profiles."""
    length: float
    S_total: float
    kappa_max: float
    kappa_min: float

    def curvature_at_x(self, x: float | np.ndarray) -> float | np.ndarray: ...
    def curvature_at_s(self, s: float | np.ndarray) -> float | np.ndarray: ...
    def cell_size_at_s(self, s: float | np.ndarray, cell_size_min: float = 3.5, cell_size_max: float = 14.0, power: float = 0.5) -> float | np.ndarray: ...
    def compute_column_boundaries(self, cell_size_min: float = 3.5, cell_size_max: float = 14.0, power: float = 0.5, ...) -> np.ndarray: ...
    def compensate_theta(self, s: float | np.ndarray, ...) -> float | np.ndarray: ...
    def compensate_strut_thickness(self, s: float | np.ndarray, ...) -> float | np.ndarray: ...

def analyze_pore_maximal_inscribed_circles(
    domain_width: float,
    domain_height: float,
    n_circumferential: int,
    strut_w: float | np.ndarray | Sequence[float],
    periodic_x: bool = False,
    tolerance: float = 0.001,
) -> dict:
    """Calculate Maximal Inscribed Circle (MIC) diameter for interior void pores via polylabel."""

def solve_reentrant_dimensions_from_pore(
    target_mic_pore_mm: float,
    wall_thickness_mm: float,
    w_top_ratio: float = 0.65,
    w_waist_ratio: float = 0.30,
    aspect_ratio_b_over_a: float = 1.0,
) -> dict[str, float]:
    """Analytical solver calculating cell pitch a and height b required to hit a target MIC pore size."""
```

---

## 4. Coordinate Systems, Periodicity & Tiling Conventions

### 4.1 Canonical Hex8 Unit Cell & Indexing

Conformal hexahedral elements adhere to the standard finite element hex8 ordering in the unit cube \([0, 1]^3\):

```
       7 ------------- 6
      /|              /|
     / |             / |
    4 ------------- 5  |
    |  |            |  |
    |  3 -----------|-- 2
    | /             | /
    |/              |/
    0 ------------- 1
```

#### Corner Coordinates in Reference Space \([0, 1]^3\)
- `0`: \((0, 0, 0)\)
- `1`: \((1, 0, 0)\)
- `2`: \((1, 1, 0)\)
- `3`: \((0, 1, 0)\)
- `4`: \((0, 0, 1)\)
- `5`: \((1, 0, 1)\)
- `6`: \((1, 1, 1)\)
- `7`: \((0, 1, 1)\)

#### Quad Faces Definition & Outward Normals
Hex elements define 6 boundary faces indexed 0 through 5:

| Face Index | Corner Tuple | Plane Axis & Value | Outward Normal | Face Center Coordinate \((u, v, w)\) |
| :--- | :--- | :--- | :--- | :--- |
| **Face 0** | `(0, 1, 2, 3)` | \(w = 0.0\) | \([0, 0, -1]^T\) (\(-Z\)) | \((0.5, 0.5, 0.0)\) |
| **Face 1** | `(4, 5, 6, 7)` | \(w = 1.0\) | \([0, 0, +1]^T\) (\(+Z\)) | \((0.5, 0.5, 1.0)\) |
| **Face 2** | `(0, 1, 5, 4)` | \(v = 0.0\) | \([0, -1, 0]^T\) (\(-Y\)) | \((0.5, 0.0, 0.5)\) |
| **Face 3** | `(3, 2, 6, 7)` | \(v = 1.0\) | \([0, +1, 0]^T\) (\(+Y\)) | \((0.5, 1.0, 0.5)\) |
| **Face 4** | `(0, 3, 7, 4)` | \(u = 0.0\) | \([-1, 0, 0]^T\) (\(-X\)) | \((0.0, 0.5, 0.5)\) |
| **Face 5** | `(1, 2, 6, 5)` | \(u = 1.0\) | \([+1, 0, 0]^T\) (\(+X\)) | \((1.0, 0.5, 0.5)\) |

#### Adjacent Face Pairs (Octahedral Connectivity)
The 12 octahedral struts in an SC unit cell connect centroids of adjacent faces that share an edge:
```python
_ADJACENT_FACE_PAIRS = (
    (0, 2), (0, 3), (0, 4), (0, 5),  # -Z connected to -Y, +Y, -X, +X
    (1, 2), (1, 3), (1, 4), (1, 5),  # +Z connected to -Y, +Y, -X, +X
    (2, 4), (2, 5), (3, 4), (3, 5),  # equatorial face connections
)
```
Opposite parallel face pairs `(0, 1)`, `(2, 3)`, and `(4, 5)` are strictly **unconnected**.

---

### 4.2 Bounding Box Conventions: Origin-Centered vs. Positive Octant

| Topology / Unit Cell | Bounding Box Convention | Coordinate Range | Reference File |
| :--- | :--- | :--- | :--- |
| **Canonical Hex Conformal Brick** | Positive Octant | \([0, 1]^3\) | [`hex_rules.py`](graphite/explicit/hex_rules.py) |
| **Kelvin Cell (Truncated Octahedron)** | Origin-Centered | \([-L/2, L/2]^3\) | [`kelvin_cell.py`](graphite/explicit/kelvin_cell.py) |
| **Tesseract (Nested Cube)** | Origin-Centered | \([-L/2, L/2]^3\) | [`tesseract_cell.py`](graphite/explicit/tesseract_cell.py) |
| **A15 Frank-Kasper Basis** | Positive Octant | \([0, L]^3\) (Quarter slices \(\Delta = 0.25 L\)) | [`a15_kagome.py`](graphite/explicit/a15_kagome.py) |
| **Proven Topologies (SC, BCC, FCC)** | Positive Octant | \([0, L]^3\) tiled from fractional \([0, 1]^3\) | [`proven_topologies.py`](graphite/explicit/proven_topologies.py) |
| **TPMS Scalar Evaluations** | Arbitrary Domain | Evaluated on dense grid \([x_0, x_1] \times [y_0, y_1] \times [z_0, z_1]\) | [`math/tpms.py`](graphite/math/tpms.py) |
| **Woodpile / Cross-Hatch** | Positive Z Octant | Transverse \([x_0, x_1] \times [y_0, y_1]\), layers stacked along \(+Z\) | [`woodpile_extrude.py`](graphite/explicit/woodpile_extrude.py) |

#### A15 Frank-Kasper Crystallographic Basis in \([0, 1]^3\)
```python
A15_BASIS = np.array([
    [0.0,  0.0,  0.0 ],   # Corner
    [0.5,  0.5,  0.5 ],   # Center
    [0.25, 0.0,  0.5 ],   # X-face pair
    [0.75, 0.0,  0.5 ],
    [0.5,  0.25, 0.0 ],   # Y-face pair
    [0.5,  0.75, 0.0 ],
    [0.0,  0.5,  0.25],   # Z-face pair
    [0.0,  0.5,  0.75],
], dtype=np.float64)
```
Tiling increments strictly enforce quarter-cell bounds: \(k \times 0.25 \times \text{cell\_size}\).

---

### 4.3 Periodicity Basis Vectors & Gradient Integration

#### 1. Orthogonal Cartesian Periodicity
For uniform periodic lattices, the real-space basis vectors are:
$$\mathbf{a}_1 = \begin{bmatrix} L_x \\ 0 \\ 0 \end{bmatrix}, \quad \mathbf{a}_2 = \begin{bmatrix} 0 \\ L_y \\ 0 \end{bmatrix}, \quad \mathbf{a}_3 = \begin{bmatrix} 0 \\ 0 \\ L_z \end{bmatrix}$$
Angular spatial wavenumber:
$$k_x = \frac{2\pi}{L_x}, \quad k_y = \frac{2\pi}{L_y}, \quad k_z = \frac{2\pi}{L_z}$$

#### 2. Jacobian-Integrated Phase for Functional Grading (Spine along \(Z\))
To eliminate phase-shear distortion, frequency doubling, and local history rewriting across steep gradients, phase along the gradient axis \(Z\) is accumulated via path integration:
$$\omega(z) = \frac{2\pi}{L(z)}$$
$$W(z) = \int_0^z \omega(t)\,dt \quad \approx \quad \text{cumulative\_trapezoid}(\omega, z, \text{initial}=0)$$
Orthogonal coordinates are scaled by instantaneous local frequency:
$$U(x, z) = \omega(z) \cdot x, \quad V(y, z) = \omega(z) \cdot y$$
TPMS equations evaluate directly on phase coordinates \((U, V, W)\) with period \(2\pi\).

#### 3. Normalized Signed Distance Field (SDF) TPMS Blending
An alternative continuous functional grading methodology inspired by metric implicit modeling engines:
1. **Eikonal Normalization:** Converts raw trigonometric field $F(\mathbf{x})$ into metric distance $\tilde{\phi}(\mathbf{x}) \approx F(\mathbf{x}) / \sqrt{\|\nabla F\|^2 + \epsilon}$ clamped to $[-L/2, L/2]$.
2. **Mid-Surface Linear Combination:** Blends mid-surface zero-crossings $\phi_{\text{mid}} = (1-\alpha)\tilde{\phi}_1 + \alpha\tilde{\phi}_2$ using smoothstep weights $\alpha \in [0, 1]$.
3. **Metric Physical Thickness:** Interpolates wall thickness $t_{\text{blend}} = (1-\alpha)t_1 + \alpha t_2$ and forms physical solid $\Phi = |\phi_{\text{mid}}| - t_{\text{blend}}/2$.

**Trade-Off Profile:**
- **Control Surfaces (Jacobian Phase):** Monolithic single-body topology ($N_{\text{comp}} = 1-2$) and smooth minimal surface ($|H| = 12.09\text{ mm}^{-1}$), but exhibits conical coordinate shear and high Eikonal violation ($\|\nabla F\| \approx 6.82\text{ mm}^{-1}$).
- **Normalized SDF Blending:** Strictly axial channels (zero coordinate shear), true metric distance ($\|\nabla\Phi\| \approx 1.17\text{ mm}^{-1}$), millimeter-accurate physical wall thickness, and lowest solid fraction ripple ($14.9\%$ PTP), but produces sub-voxel boundary slivers ($N_{\text{comp}} = 8-12$) and saddle crease lines ($|H| \approx 17.62\text{ mm}^{-1}$).

---

### 4.4 Transformation Matrix Layouts

#### 1. Manifold3D Affine Strut Placement
Strut cylinders are generated as canonical Z-aligned primitives centered at the origin:
`manifold3d.Manifold.cylinder(length, radius_start, radius_end, circular_segments, center=True)`
and placed via a \(3 \times 4\) row-major affine transformation matrix \([R \mid \mathbf{t}]\):
$$\mathbf{p}' = R \mathbf{p} + \mathbf{t}$$

- **Direction unit vector:** \(\mathbf{t}_{\text{dir}} = \frac{\mathbf{p}_1 - \mathbf{p}_0}{\|\mathbf{p}_1 - \mathbf{p}_0\|}\)
- **Midpoint translation:** \(\mathbf{t} = \frac{\mathbf{p}_0 + \mathbf{p}_1}{2}\)
- **Right-handed rotation matrix \(R = [\mathbf{u} \mid \mathbf{v} \mid \mathbf{t}_{\text{dir}}]\):**
  $$\mathbf{u} = \frac{\mathbf{up} \times \mathbf{t}_{\text{dir}}}{\|\mathbf{up} \times \mathbf{t}_{\text{dir}}\|}, \quad \mathbf{v} = \mathbf{t}_{\text{dir}} \times \mathbf{u}$$
  where \(\mathbf{up} = [0, 0, 1]^T\) (or \([1, 0, 0]^T\) if aligned within 0.95 with Z).
- **Row-major layout:**
  $$\begin{bmatrix}
  R_{00} & R_{01} & R_{02} & t_0 \\
  R_{10} & R_{11} & R_{12} & t_1 \\
  R_{20} & R_{21} & R_{22} & t_2
  \end{bmatrix}$$

#### 2. Trilinear Hexahedral Conformal Mapping
Any reference point \((u, v, w) \in [0, 1]^3\) is mapped to physical coordinate \(\mathbf{x}\) via 8-node trilinear shape functions:
$$\mathbf{x}(u, v, w) = \sum_{i=0}^7 N_i(u, v, w) \,\mathbf{c}_i$$
$$N_0 = (1-u)(1-v)(1-w), \quad N_1 = u(1-v)(1-w), \quad N_2 = uv(1-w), \quad N_3 = (1-u)v(1-w)$$
$$N_4 = (1-u)(1-v)w, \quad N_5 = u(1-v)w, \quad N_6 = uvw, \quad N_7 = (1-u)vw$$
where \(\mathbf{c}_i\) are the physical coordinates of the 8 hex corners.

# Graphite Implicit Studio — Lab Workstation Guide

Graphite Implicit Studio is a standalone native PySide6 + VTK desktop workbench focused exclusively on implicit TPMS, graded/piecewise scaffolds, woodpile lattices, surface micro-features, calibration, and print-ready STL/3MF export.

## Quick Lab Machine Setup

Create an isolated workstation environment containing only Implicit Studio dependencies (no FEA, LBM, PyTorch, Trame, or PyVista bloat):

```powershell
python scripts\setup_implicit_studio_env.py --create-venv .venv_studio
```

Include optional `.3MF` support (`lxml`):

```powershell
python scripts\setup_implicit_studio_env.py --create-venv .venv_studio --with-3mf
```

Verify any lab machine before launching:

```powershell
.venv_studio\Scripts\python.exe scripts\setup_implicit_studio_env.py --check
```

## Launching

- **Windows one-click launcher:** double-click [launch_implicit_studio.bat](../launch_implicit_studio.bat) (or create a Desktop shortcut pointing to it)
- **Python CLI:**
  - GUI (with AI Assistant): `.venv_studio\Scripts\python.exe scripts\launch_implicit_gui.py` (or `python -m graphite.ui`)
  - GUI (Standard / no AI): `.venv_studio\Scripts\python.exe scripts\launch_implicit_gui.py --no-ai`
  - Single recipe (headless): `.venv_studio\Scripts\python.exe scripts\launch_implicit_gui.py --recipe outputs\my_recipe.json`
  - Batch recipe queue: `.venv_studio\Scripts\python.exe scripts\launch_implicit_gui.py --batch r1.json r2.json --output-dir outputs\batch`

## Offline / Air-Gapped USB Installer Kit

To deploy **both** Standard (`--no-ai`) and With-AI versions to an internet-disconnected Windows 10/11 x64 lab PC:
1. On a connected machine, run:
   `python scripts\build_offline_usb_kit.py`
   This builds `outputs/dist/Graphite_Offline_USB_Kit/` containing both app variants, `python-3.14.3-amd64.exe`, `vc_redist.x64.exe`, the offline wheelhouse (`wheels/`), and `edge_llm/` (`llama-server.exe` + `qwen2.5-3b-instruct-q4_k_m.gguf`).
2. Copy `Graphite_Offline_USB_Kit\` to a USB drive, plug it into the lab PC, and double-click `install_offline.bat`.
3. Launch either version using `launch_implicit_studio.bat` inside its installed folder.

## Deploying to Another Lab Computer

**Recommended workflow: Clone Graphite + isolated `.venv_studio` (instead of a manual stripped folder or separate repo):**
1. On the target lab workstation, clone the `Graphite` repository (so updates only require `git pull`, without maintaining a separate fork/mirror).
2. Run the minimal environment installer from the repo root once:
   `python scripts\setup_implicit_studio_env.py --create-venv .venv_studio`
   (This installs only Implicit Studio's lightweight runtime dependencies and excludes heavy FEA/LBM/PyTorch/Trame stacks.)
3. Create a Windows Desktop shortcut to `launch_implicit_studio.bat` — the batch script changes into the repository root (`%~dp0`) and launches `.venv_studio\Scripts\python.exe scripts\launch_implicit_gui.py`.

*(Why not a stripped subset folder or second GitHub repo? Implicit Studio imports core geometry, math, boolean blending, Flying Edges extraction, and I/O modules directly from `graphite/`. A separate repo would drift out of sync whenever upstream math or bug fixes land. Only consider a standalone release/PyInstaller bundle later if you need distribution to non-Python end users.)*

## Keyboard Shortcuts

- `1` — Isometric preset view
- `2` — Top (`+Z`) view
- `3` — Front (`-Y`) view
- `4` — Side (`+X`) view
- `R` — Reset padded camera around CAD bounds
- `Ctrl+P` — Save window PNG snapshot to `outputs/implicit_studio/snapshots/`

## Core Workflow

1. **CAD Geometry & Health (Collapsible Accordion):** Box 1 starts expanded while Boxes 2–5 start collapsed (`▸`) to keep the workspace uncluttered; click any section header to expand or collapse it. Scrolling the mouse wheel over dropdowns, spinboxes, or sliders scrolls the panel instead of accidentally changing values. Choose a parametric primitive or load any `.stl` fixture (with optional **Center CAD at Origin**), and repair non-watertight shells non-destructively in memory via **Repair**.
2. **Architecture & Shelling:** Pick any of the 7 TPMS equations or `Woodpile`. Check **Generate Skin** when an outer shell is needed (`combined` mode); checking it reveals `Shell / Blend` (`Skin`, `Fillet`) and `Blend Method`, applying smooth fillets strictly at the internal lattice-to-inner-skin junction so the outer CAD wall stays flush. **Exact CAD Trim** (`exact_cad_trim=True`) is always enabled by default in Graphite Implicit.
3. **4-Way Sizing & Calibration:** `Unit Cell L` (`1.50 mm`) and `Solid Fraction` (`0.33`) are selected as the default active drivers (`Pore Size` and `Wall Thickness` stay grayed out and autofill automatically). Switch either dropdown to any distinct pair via the 6-pair analytical solver alongside **Auto Nyquist** voxel pitch, or click **Calibrate Exact (LUT / Newton)** for exact pore convergence.
4. **Unified Functional Grading:** Switch cleanly between `Uniform`, `Linear / Radial Ramp`, `Multi-Knot Control Table` (`Normalized SDF Blend` or `Jacobian Phase Integration` across Cartesian, Cylindrical, or Spherical axes), and `Piecewise Discrete Bands` (phase-continuous).
5. **Surface Micro-Features:** Toggle analytical Surface Texture modulation or Explicit Micropillar Forest anchors (`#fbbf24` 3D preview glyphs) before running final volume synthesis.
6. **Interactive Viewport, Cutaway, Bug Finder & Export:** Use the top-left viewport camera bar (`Iso (1)`, `Top (2)`, `Front (3)`, `Side (4)`, `Reset (R)`) or drag with Trackball controls. Default **2D Surface (Ultra-Sharp)** renders crisp CAD-surface contours over opaque gray CAD, while optional **3D Flying Edges (Coarse)** (`~350k` voxel preview cap) previews 3D walls without slowing the UI. **Live Cutaway** uses GPU clipping during slider drag and seals closed solid caps on release; **2D Cross-Section Slice** samples a cached CAD SDF for sub-100 ms slicing alongside the live **1D Spatial Grading Profile** chart (`L`, `w`, `SF`). A bottom status bar animates whenever previews, calibration, generation, FEA, or AI turns are running, and **Bug Finder** lets users snip a region and save a comment + `report.json` under `outputs/bug_reports/`. Heavy full-resolution **Flying Edges** extraction is deferred to **Generate Production Lattice** (or **Run Batch Queue...**), exporting watertight `.stl` / `.3mf` + `_recipe.json` + `_parameters.txt`.
7. **Post-Generation Simulation Tab (`Aristo Stress (FEA)`):** Locked `✕ Aristo Stress (FEA)` stays recessed/disabled until a production `.stl` is generated, then unlocks as a mirrored 3-column workspace (auto-hiding design docks, and flagging an amber stale banner if parameters are later edited):
   - **Bambu-Style 3D Surface Picker:** Uses coarse 3D Convex Hull clustering with 30° curved slices (plus a Direct CAD Mesh fallback for inner bores/concave pockets) to assign **Fixed / Load** (Compression, Tension, or Custom Vector) boundary conditions.
   - **Aristo Stress (FEA):** Full-part Tet4 linear-elastic stress concentration analysis (`Fast 1x ~60k` or `Robust 4x ~240k` faces) displaying an interactive 3D $P_{99}$-normalized `[0, 1]` stress heatmap with colorbar, **Live Cutaway** solid internal cross-section caps, and dimensionless $K_t = P_{99} / \sigma_{\text{nom}}$.
8. **AI Lattice Assistant (`implicit-studio-with-ai` branch):** Click **AI Assistant** on the top toolbar to open the collapsible right-side conversational drawer. Install the offline `Qwen2.5-3B-Instruct` model once with `python scripts\setup_edge_llm.py --install` (or use built-in BM25 help search without weights). Parameter changes update the 3D live preview immediately, generation uses a confirm-first card, and the AI server automatically unloads when generation or Aristo FEA starts.

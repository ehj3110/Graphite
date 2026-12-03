"""Pure-Python Local Edge AI Assistant & BM25 Help Index for Graphite Implicit Studio.

Designed for 3-core / 16 GB RAM Windows lab workstations:
- Zero Qt or PyTorch/llama-cpp-python dependencies.
- Talks to a prebuilt ``llama-server.exe`` over localhost HTTP (``127.0.0.1``)
  using ``Qwen2.5-3B-Instruct`` Q4_K_M (2 threads, 2048 ctx, BELOW_NORMAL priority).
- Falls back cleanly to offline BM25 documentation search when no GGUF model is installed.
- Validates and clamps all LLM-proposed state updates through ``validate_and_apply_state_patch``
  and enforces confirm-first handoff before triggering heavy production generation.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from html import unescape
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request

import numpy as np
import trimesh

from graphite.ui.implicit_help import SECTION_HELP_DOCS
from graphite.ui.implicit_state import (
    ALL_ARCHITECTURES,
    EXPORT_MODES,
    GRADING_MODES,
    GRADING_PRESETS,
    PRIMITIVE_SHAPES,
    RAMP_AXES,
    RAMP_TARGETS,
    TEXTURE_TYPES,
    WORKSPACE_ROOT,
    ImplicitStudioState,
    estimate_voxel_budget,
    solve_four_way_pair,
)

EDGE_LLM_DIR = WORKSPACE_ROOT / ".edge_llm"
DEFAULT_MODEL_FILENAME = "qwen2.5-3b-instruct-q4_k_m.gguf"
DEFAULT_MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/"
    "qwen2.5-3b-instruct-q4_k_m.gguf"
)
LITE_MODEL_FILENAME = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
LITE_MODEL_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/"
    "qwen2.5-1.5b-instruct-q4_k_m.gguf"
)
DEFAULT_THREADS = 2
DEFAULT_CTX_SIZE = 2048
DEFAULT_PORT = 18089

_INSTALL_HINT = r"python scripts\setup_edge_llm.py --install"

_STYLE_RE = re.compile(r"<style[^>]*>.*?</style>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")
_WORD_RE = re.compile(r"[a-z0-9_]+")
_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)

_CONFIRM_PHRASES: tuple[str, ...] = (
    "yes",
    "y",
    "yeah",
    "yep",
    "sure",
    "ok",
    "okay",
    "go ahead",
    "generate",
    "run it",
    "start",
    "do it",
    "looks good",
    "sounds good",
    "proceed",
    "make it",
    "build it",
)


def _tokenize(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _strip_html(html_text: str) -> str:
    txt = _STYLE_RE.sub(" ", html_text)
    txt = _TAG_RE.sub(" ", txt)
    txt = unescape(txt)
    return re.sub(r"\s+", " ", txt).strip()


# ----------------------------------------------------------------------
# Offline BM25 Documentation Retriever
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class DocChunk:
    """Single indexed documentation section for BM25 retrieval."""

    doc_id: str
    title: str
    source: str
    text: str


class StudioDocIndex:
    """Lightweight pure-Python BM25 retriever over Studio help docs and guide."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        guide_path: Path | None = None,
    ) -> None:
        self._k1 = k1
        self._b = b
        self._chunks: list[DocChunk] = []
        self._doc_tokens: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 1.0

        self._load_default_docs(guide_path or (WORKSPACE_ROOT / "docs" / "IMPLICIT_STUDIO_GUIDE.md"))

    @property
    def chunks(self) -> list[DocChunk]:
        return list(self._chunks)

    def _load_default_docs(self, guide_path: Path) -> None:
        chunks: list[DocChunk] = []
        for key, (title, html_body) in SECTION_HELP_DOCS.items():
            clean = _strip_html(html_body)
            if clean:
                chunks.append(DocChunk(doc_id=f"help:{key}", title=title, source="Built-in Help", text=clean))

        if guide_path.is_file():
            try:
                md_text = guide_path.read_text(encoding="utf-8")
                sections = re.split(r"(?m)^##+\s+", md_text)
                for idx, sec in enumerate(sections):
                    lines = [ln.strip() for ln in sec.strip().splitlines() if ln.strip()]
                    if not lines:
                        continue
                    title = lines[0].lstrip("#").strip()
                    body = " ".join(lines[1:]) if len(lines) > 1 else lines[0]
                    if body:
                        chunks.append(
                            DocChunk(
                                doc_id=f"guide:{idx}",
                                title=title,
                                source="IMPLICIT_STUDIO_GUIDE.md",
                                text=body,
                            )
                        )
            except Exception:
                pass

        self._chunks = chunks
        self._doc_tokens = []
        self._doc_lens = []
        self._df = Counter()
        for ch in chunks:
            toks = _tokenize(f"{ch.title} {ch.text}")
            counts = Counter(toks)
            self._doc_tokens.append(counts)
            self._doc_lens.append(max(len(toks), 1))
            for tok in counts:
                self._df[tok] += 1
        self._avg_len = (sum(self._doc_lens) / len(self._doc_lens)) if self._doc_lens else 1.0

    def search(self, query: str, top_k: int = 3) -> list[DocChunk]:
        """Return top-k most relevant documentation chunks using BM25 scoring."""
        q_tokens = _tokenize(query)
        if not q_tokens or not self._chunks:
            return []

        n_docs = len(self._chunks)
        scored: list[tuple[float, int]] = []
        for idx, counts in enumerate(self._doc_tokens):
            dl = self._doc_lens[idx]
            score = 0.0
            for qt in q_tokens:
                tf = counts.get(qt, 0)
                if tf <= 0:
                    continue
                df = self._df.get(qt, 0)
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self._k1 * (1.0 - self._b + self._b * (dl / self._avg_len))
                score += idf * (tf * (self._k1 + 1.0)) / max(denom, 1e-9)
            if score > 0.0:
                scored.append((score, idx))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [self._chunks[idx] for _, idx in scored[: max(int(top_k), 1)]]


# ----------------------------------------------------------------------
# Deterministic State Validation & Clamping
# ----------------------------------------------------------------------
@dataclass
class PatchResult:
    """Validated state patch outcome."""

    applied: dict[str, Any] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    rebuild_cad: bool = False


def _match_enum(val: Any, options: tuple[str, ...], aliases: dict[str, str] | None = None) -> str | None:
    key = str(val or "").strip().lower()
    if not key:
        return None
    if aliases and key in aliases:
        return aliases[key]
    for opt in options:
        if opt.lower() == key:
            return opt
    for opt in options:
        if key in opt.lower():
            return opt
    return None


def _clamp_float(val: Any, lo: float, hi: float) -> float | None:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    return float(max(lo, min(hi, num)))


def validate_and_apply_state_patch(
    state: ImplicitStudioState,
    patch: dict[str, Any] | None,
    *,
    bounds: np.ndarray | None = None,
) -> PatchResult:
    """Validate, clamp, and apply LLM-proposed parameter updates onto ``state``."""
    res = PatchResult()
    if not isinstance(patch, dict) or not patch:
        return res

    # 1. Geometry
    if "geometry_source" in patch:
        gs = str(patch["geometry_source"]).strip().lower()
        if gs == "primitive":
            state.geometry_source = "Primitive"
            res.applied["geometry_source"] = "Primitive"
            res.rebuild_cad = True

    if "primitive_shape" in patch:
        shape = _match_enum(
            patch["primitive_shape"],
            PRIMITIVE_SHAPES,
            aliases={"box": "Cube", "rectangular": "Cube", "rect": "Cube", "cyl": "Cylinder", "pipe": "Tube"},
        )
        if shape is not None:
            state.geometry_source = "Primitive"
            state.primitive_shape = shape
            res.applied["primitive_shape"] = shape
            res.rebuild_cad = True

    if "diameter_mm" in patch:
        d = _clamp_float(patch["diameter_mm"], 2.0, 200.0)
        if d is not None:
            state.prim_x_mm = d
            state.prim_y_mm = d
            res.applied["prim_x_mm"] = d
            res.applied["prim_y_mm"] = d
            res.rebuild_cad = True

    if "height_mm" in patch:
        h = _clamp_float(patch["height_mm"], 2.0, 200.0)
        if h is not None:
            state.prim_z_mm = h
            res.applied["prim_z_mm"] = h
            res.rebuild_cad = True

    for dim_key in ("prim_x_mm", "prim_y_mm", "prim_z_mm"):
        if dim_key in patch:
            v = _clamp_float(patch[dim_key], 2.0, 200.0)
            if v is not None:
                setattr(state, dim_key, v)
                res.applied[dim_key] = v
                res.rebuild_cad = True

    # 2. Architecture & Shelling
    if "lattice_type" in patch:
        arch = _match_enum(
            patch["lattice_type"],
            ALL_ARCHITECTURES,
            aliases={"schwarzp": "Schwarz-P", "schwarz_p": "Schwarz-P", "splitp": "Split-P", "split_p": "Split-P"},
        )
        if arch is not None:
            state.lattice_type = arch
            res.applied["lattice_type"] = arch

    if "export_mode" in patch:
        em = _match_enum(
            patch["export_mode"],
            EXPORT_MODES,
            aliases={"shell": "combined", "with_skin": "combined", "skin_and_core": "combined", "lattice": "core"},
        )
        if em is not None:
            state.export_mode = em
            res.applied["export_mode"] = em

    if "shell_thickness_mm" in patch:
        st = _clamp_float(patch["shell_thickness_mm"], 0.2, 5.0)
        if st is not None:
            state.shell_thickness_mm = st
            res.applied["shell_thickness_mm"] = st

    if "blend_radius_mm" in patch:
        br = _clamp_float(patch["blend_radius_mm"], 0.0, 2.0)
        if br is not None:
            state.blend_radius_mm = br
            res.applied["blend_radius_mm"] = br

    # 3. 4-Way Sizing
    sizing_bounds = {
        "unit_cell_size_mm": (0.4, 25.0, "unit_cell"),
        "pore_size_mm": (0.1, 15.0, "pore_size"),
        "solid_fraction": (0.08, 0.85, "solid_fraction"),
        "wall_thickness_mm": (0.08, 6.0, "wall_thickness"),
    }
    provided_drivers: list[str] = []
    for key, (lo, hi, drv) in sizing_bounds.items():
        if key in patch:
            v = _clamp_float(patch[key], lo, hi)
            if v is not None:
                setattr(state, key, v)
                res.applied[key] = v
                provided_drivers.append(drv)

    valid_drivers = {"unit_cell", "pore_size", "solid_fraction", "wall_thickness"}
    req_d1 = str(patch.get("size_driver", "")).strip()
    req_d2 = str(patch.get("density_driver", "")).strip()

    if provided_drivers or (req_d1 in valid_drivers and req_d2 in valid_drivers and req_d1 != req_d2):
        if req_d1 in valid_drivers and req_d2 in valid_drivers and req_d1 != req_d2:
            d1, d2 = req_d1, req_d2
        elif len(provided_drivers) >= 2:
            d1, d2 = provided_drivers[0], provided_drivers[1]
        else:
            d1 = provided_drivers[0]
            if d1 in ("unit_cell", "pore_size"):
                cur_d2 = state.density_driver if state.density_driver in valid_drivers else "solid_fraction"
                d2 = cur_d2 if cur_d2 != d1 else "solid_fraction"
            else:
                cur_d1 = state.size_driver if state.size_driver in valid_drivers else "unit_cell"
                d2 = d1
                d1 = cur_d1 if cur_d1 != d2 else "unit_cell"

        state.size_driver = d1
        state.density_driver = d2
        metrics = solve_four_way_pair(
            state.lattice_type,
            d1,
            d2,
            unit_cell_size_mm=state.unit_cell_size_mm,
            pore_size_mm=state.pore_size_mm,
            solid_fraction=state.solid_fraction,
            wall_thickness_mm=state.wall_thickness_mm,
        )
        state.unit_cell_size_mm = metrics["unit_cell_size_mm"]
        state.pore_size_mm = metrics["pore_size_mm"]
        state.solid_fraction = metrics["solid_fraction"]
        state.wall_thickness_mm = metrics["wall_thickness_mm"]
        if state.auto_resolution:
            state.resolution_mm = metrics["recommended_resolution_mm"]
            res.applied["resolution_mm"] = state.resolution_mm
        res.applied["unit_cell_size_mm"] = state.unit_cell_size_mm
        res.applied["pore_size_mm"] = state.pore_size_mm
        res.applied["solid_fraction"] = state.solid_fraction
        res.applied["wall_thickness_mm"] = state.wall_thickness_mm

    # 4. Grading & Presets
    if "grading_preset" in patch:
        gp = _match_enum(patch["grading_preset"], GRADING_PRESETS)
        if gp is not None:
            state.apply_preset(gp, bounds=bounds)
            res.applied["grading_preset"] = gp
            res.applied["grading_mode"] = state.grading_mode

    if "grading_mode" in patch:
        gm = _match_enum(patch["grading_mode"], GRADING_MODES)
        if gm is not None:
            state.grading_mode = gm
            res.applied["grading_mode"] = gm

    if "ramp_target" in patch:
        rt = _match_enum(patch["ramp_target"], RAMP_TARGETS)
        if rt is not None:
            state.ramp_target = rt
            res.applied["ramp_target"] = rt

    if "ramp_axis" in patch:
        ra = _match_enum(patch["ramp_axis"], RAMP_AXES)
        if ra is not None:
            state.ramp_axis = ra
            res.applied["ramp_axis"] = ra

    for rk, lo, hi in (
        ("ramp_sf_min", 0.08, 0.85),
        ("ramp_sf_max", 0.08, 0.85),
        ("ramp_L_min_mm", 0.4, 25.0),
        ("ramp_L_max_mm", 0.4, 25.0),
    ):
        if rk in patch:
            v = _clamp_float(patch[rk], lo, hi)
            if v is not None:
                setattr(state, rk, v)
                res.applied[rk] = v

    # 5. Micro-features
    if "enable_surface_texture" in patch and isinstance(patch["enable_surface_texture"], bool):
        state.enable_surface_texture = patch["enable_surface_texture"]
        res.applied["enable_surface_texture"] = state.enable_surface_texture

    if "texture_type" in patch:
        tt = _match_enum(patch["texture_type"], TEXTURE_TYPES)
        if tt is not None:
            state.texture_type = tt
            res.applied["texture_type"] = tt

    if "enable_micropillars" in patch and isinstance(patch["enable_micropillars"], bool):
        state.enable_micropillars = patch["enable_micropillars"]
        res.applied["enable_micropillars"] = state.enable_micropillars

    if state.wall_thickness_mm < 0.25:
        res.warnings.append(
            f"Thin wall ({state.wall_thickness_mm:.2f} mm < 0.25 mm) may be fragile to print and needs fine voxels."
        )

    return res


def summarize_state_for_prompt(
    state: ImplicitStudioState,
    cad_mesh: trimesh.Trimesh | None = None,
) -> str:
    """Build a compact plain-text summary of current state and warnings for the LLM."""
    bud = estimate_voxel_budget(cad_mesh, state.resolution_mm)
    warnings: list[str] = []
    if state.wall_thickness_mm < 0.25:
        warnings.append(f"thin_wall={state.wall_thickness_mm:.2f}mm")
    if bud.get("warning"):
        warnings.append(str(bud["warning"]))

    if state.geometry_source == "Primitive":
        geom = f"{state.primitive_shape} ({state.prim_x_mm:.1f} x {state.prim_y_mm:.1f} x {state.prim_z_mm:.1f} mm)"
    else:
        geom = f"STL ({Path(state.cad_file_path).name or 'loaded'})"

    return (
        f"Geometry: {geom}\n"
        f"Lattice: {state.lattice_type} | Mode: {state.export_mode} (skin={state.shell_thickness_mm:.2f} mm)\n"
        f"Sizing: L={state.unit_cell_size_mm:.2f} mm, Pore={state.pore_size_mm:.2f} mm, "
        f"SF={state.solid_fraction:.2f}, Wall={state.wall_thickness_mm:.2f} mm, "
        f"Res={state.resolution_mm:.3f} mm (~{bud['voxels']:,} voxels)\n"
        f"Grading: {state.grading_mode}\n"
        f"Warnings: {', '.join(warnings) if warnings else 'none'}"
    )


# ----------------------------------------------------------------------
# Constrained JSON LLM Protocol
# ----------------------------------------------------------------------
ASSISTANT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "reply": {"type": "string"},
        "state_updates": {"type": "object"},
        "ready_to_generate": {"type": "boolean"},
        "trigger_generate": {"type": "boolean"},
    },
    "required": ["reply", "state_updates", "ready_to_generate", "trigger_generate"],
    "additionalProperties": False,
}


@dataclass
class AssistantTurnResult:
    """Structured result returned by ``StudioAssistantController.handle_user_message``."""

    reply: str
    state_updates: dict[str, Any] = field(default_factory=dict)
    ready_to_generate: bool = False
    trigger_generate: bool = False
    used_llm: bool = False
    doc_hits: list[DocChunk] = field(default_factory=list)
    error: str | None = None


def is_user_confirmation(text: str) -> bool:
    """Return True if the user gave an explicit short confirmation to generate."""
    norm = re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()
    if not norm or len(norm.split()) > 6:
        return False
    return any(norm == p or norm.startswith(p + " ") or norm.endswith(" " + p) for p in _CONFIRM_PHRASES)


def parse_assistant_json(raw_text: str) -> AssistantTurnResult:
    """Parse strict JSON, fenced JSON, or fall back cleanly to plain-text reply."""
    txt = str(raw_text or "").strip()
    if not txt:
        return AssistantTurnResult(reply="I didn't receive a response. Could you rephrase that?")

    candidate = txt
    m = _FENCE_RE.search(txt)
    if m:
        candidate = m.group(1).strip()

    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            reply = str(data.get("reply") or "").strip() or "Updated your lattice parameters."
            updates = data.get("state_updates")
            if not isinstance(updates, dict):
                updates = {}
            return AssistantTurnResult(
                reply=reply,
                state_updates=updates,
                ready_to_generate=bool(data.get("ready_to_generate", False)),
                trigger_generate=bool(data.get("trigger_generate", False)),
                used_llm=True,
            )
    except Exception:
        pass

    return AssistantTurnResult(reply=txt, state_updates={}, ready_to_generate=False, trigger_generate=False, used_llm=True)


def build_chat_messages(
    user_text: str,
    history: list[dict[str, str]],
    state_summary: str,
    doc_hits: list[DocChunk],
) -> list[dict[str, str]]:
    """Build compact prompt messages for the local 3B instruct model."""
    docs_block = "\n".join(f"- [{c.title}] {c.text[:320]}" for c in doc_hits) or "none"
    system_prompt = (
        "You are the Graphite Implicit Studio Lattice Assistant helping engineers configure 3D printable TPMS/woodpile lattices.\n"
        "Respond ONLY with JSON matching keys: reply (str), state_updates (dict), ready_to_generate (bool), trigger_generate (bool).\n"
        "Valid state_updates keys: primitive_shape (Cube|Sphere|Cylinder|Torus|Tube), diameter_mm, height_mm, "
        "prim_x_mm, prim_y_mm, prim_z_mm, lattice_type (Gyroid|Diamond|Schwarz-P|Schwarz-Diamond|Neovius|Lidinoid|Split-P|Woodpile), "
        "export_mode (core|skin|combined), shell_thickness_mm, unit_cell_size_mm, pore_size_mm, solid_fraction, wall_thickness_mm, "
        "grading_mode (Uniform|Linear / Radial Ramp|Multi-Knot Control Table|Piecewise Discrete Bands), grading_preset, "
        "ramp_target, ramp_axis, ramp_sf_min, ramp_sf_max, enable_surface_texture, texture_type, enable_micropillars.\n"
        "Rules:\n"
        "1. Apply any parameters the user specifies in state_updates.\n"
        "2. Ask concise clarifying questions for missing choices (shape/dimensions, lattice type, sizing/wall/SF).\n"
        "3. When enough parameters are set, summarize the recipe, set ready_to_generate=true, and ask for confirmation.\n"
        "4. Only set trigger_generate=true if you already summarized ready_to_generate and the user just confirmed.\n"
        f"\nCurrent Studio State:\n{state_summary}\n\nRelevant Docs:\n{docs_block}"
    )
    msgs: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
    msgs.extend(history[-8:])
    msgs.append({"role": "user", "content": user_text})
    return msgs


# ----------------------------------------------------------------------
# Local llama-server Process Manager & Controller
# ----------------------------------------------------------------------
class LocalLlamaServer:
    """Manages an out-of-process ``llama-server.exe`` (or test mock URL) over localhost."""

    def __init__(
        self,
        *,
        edge_dir: Path | None = None,
        port: int = DEFAULT_PORT,
        threads: int = DEFAULT_THREADS,
        ctx_size: int = DEFAULT_CTX_SIZE,
        base_url: str | None = None,
    ) -> None:
        self._edge_dir = edge_dir or EDGE_LLM_DIR
        self._port = int(port)
        self._threads = int(threads)
        self._ctx_size = int(ctx_size)
        self._base_url_override = base_url.rstrip("/") if base_url else None
        self._proc: subprocess.Popen[bytes] | None = None
        self._active_model: Path | None = None

    def find_binary(self) -> Path | None:
        local_bin = self._edge_dir / "bin" / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
        if local_bin.is_file():
            return local_bin
        found = shutil.which("llama-server")
        return Path(found) if found else None

    def find_model(self) -> Path | None:
        models_dir = self._edge_dir / "models"
        if not models_dir.is_dir():
            return None
        for preferred in (DEFAULT_MODEL_FILENAME, LITE_MODEL_FILENAME):
            p = models_dir / preferred
            if p.is_file():
                return p
        ggufs = sorted(models_dir.glob("*.gguf"))
        return ggufs[0] if ggufs else None

    def is_available(self) -> bool:
        if self._base_url_override is not None:
            return True
        return self.find_binary() is not None and self.find_model() is not None

    def is_running(self) -> bool:
        if self._base_url_override is not None:
            return True
        return self._proc is not None and self._proc.poll() is None

    @property
    def active_model_label(self) -> str:
        if self._base_url_override is not None:
            return "Local Test Endpoint"
        model = self._active_model or self.find_model()
        if model is None:
            return "Not Installed"
        name = model.name.lower()
        if "3b" in name:
            return "Qwen2.5-3B"
        if "1.5b" in name:
            return "Qwen2.5-1.5B"
        return model.stem

    @property
    def base_url(self) -> str:
        if self._base_url_override is not None:
            return self._base_url_override
        return f"http://127.0.0.1:{self._port}"

    def ensure_started(self, timeout_s: float = 30.0) -> None:
        if self._base_url_override is not None:
            return
        if self.is_running():
            return
        exe = self.find_binary()
        model = self.find_model()
        if exe is None or model is None:
            raise FileNotFoundError(
                f"Local Edge LLM not installed. Run: {_INSTALL_HINT}"
            )
        self._active_model = model
        cmd = [
            str(exe),
            "--model",
            str(model),
            "--host",
            "127.0.0.1",
            "--port",
            str(self._port),
            "--threads",
            str(self._threads),
            "--ctx-size",
            str(self._ctx_size),
            "--cache-reuse",
            "256",
            "--n-gpu-layers",
            "0",
        ]
        creationflags = 0
        if sys.platform == "win32":
            creationflags = (
                getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x4000)
                | getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            )
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creationflags,
        )

        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early (code {self._proc.returncode}).")
            try:
                with opener.open(f"{self.base_url}/health", timeout=1.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.25)
        self.stop()
        raise TimeoutError("Timed out waiting for local llama-server /health.")

    def chat_completion(self, messages: list[dict[str, str]], *, timeout_s: float = 90.0) -> str:
        self.ensure_started()
        payload = json.dumps(
            {
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 220,
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {"name": "studio_turn", "schema": ASSISTANT_JSON_SCHEMA},
                },
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout_s) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        choices = raw.get("choices") or []
        if not choices:
            return ""
        msg = choices[0].get("message") or {}
        return str(msg.get("content") or "")

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        finally:
            self._proc = None


class StudioAssistantController:
    """High-level conversational controller with LLM + offline BM25 fallback."""

    def __init__(
        self,
        *,
        server: LocalLlamaServer | None = None,
        doc_index: StudioDocIndex | None = None,
    ) -> None:
        self.server = server or LocalLlamaServer()
        self.doc_index = doc_index or StudioDocIndex()
        self.history: list[dict[str, str]] = []
        self.last_ready_to_generate: bool = False

    def clear(self) -> None:
        self.history.clear()
        self.last_ready_to_generate = False

    def handle_user_message(
        self,
        user_text: str,
        state: ImplicitStudioState,
        cad_mesh: trimesh.Trimesh | None = None,
    ) -> AssistantTurnResult:
        text = str(user_text or "").strip()
        if not text:
            return AssistantTurnResult(reply="Ask a question or describe the lattice you want to build.")

        doc_hits = self.doc_index.search(text, top_k=3)

        if not self.server.is_available():
            return self._offline_help_reply(text, doc_hits)

        state_summary = summarize_state_for_prompt(state, cad_mesh)
        messages = build_chat_messages(text, self.history, state_summary, doc_hits)
        try:
            raw = self.server.chat_completion(messages)
            turn = parse_assistant_json(raw)
        except Exception as exc:
            fallback = self._offline_help_reply(text, doc_hits)
            fallback.error = str(exc)
            return fallback

        turn.doc_hits = doc_hits
        # Safety gate: never auto-trigger generation unless the previous turn was ready and user confirmed
        if turn.trigger_generate and not (self.last_ready_to_generate and is_user_confirmation(text)):
            turn.trigger_generate = False

        self.history.append({"role": "user", "content": text})
        self.history.append({"role": "assistant", "content": turn.reply})
        if len(self.history) > 16:
            self.history = self.history[-16:]
        self.last_ready_to_generate = bool(turn.ready_to_generate)
        return turn

    def _offline_help_reply(self, query: str, doc_hits: list[DocChunk]) -> AssistantTurnResult:
        if doc_hits:
            excerpts = "\n".join(f"• {c.title}: {c.text[:220]}..." for c in doc_hits)
            reply = (
                f"Top matching documentation:\n{excerpts}\n\n"
                f"Tip: Install the offline Qwen2.5-3B model for conversational lattice setup:\n  {_INSTALL_HINT}"
            )
        else:
            reply = (
                "No local AI model is installed yet (running in Help Search mode).\n"
                f"Run once from the repository root to enable conversational design:\n  {_INSTALL_HINT}"
            )
        return AssistantTurnResult(reply=reply, used_llm=False, doc_hits=doc_hits)

"""
Sparse direct linear solvers for Aristo FEA (K u = F).

Supports SciPy SuperLU/UMFPACK (default fallback) and Intel MKL PARDISO via pypardiso.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING
import warnings

import numpy as np
from scipy.sparse import diags, spmatrix
from scipy.sparse.linalg import cg as scipy_cg, spsolve as scipy_spsolve

if TYPE_CHECKING:
    from graphite.aristo.aristo_config import AristoConfig

_PARDISO_AVAILABLE: bool | None = None


def pypardiso_available() -> bool:
    """Return True when ``pypardiso`` (MKL PARDISO) can be imported."""
    global _PARDISO_AVAILABLE
    if _PARDISO_AVAILABLE is None:
        try:
            import pypardiso  # noqa: F401

            _PARDISO_AVAILABLE = True
        except ImportError:
            _PARDISO_AVAILABLE = False
    return _PARDISO_AVAILABLE


def resolve_linear_solver_key(
    config: AristoConfig | None = None,
    *,
    n_dof: int | None = None,
) -> str:
    """
    Resolve solver backend: ``scipy``, ``pardiso``, or ``cg``.

    Config ``fea_linear_solver`` overrides env ``ARISTO_LINEAR_SOLVER``.
    ``auto`` (default) picks PARDISO when installed, else Jacobi-CG for large
    systems (``n_dof > 120_000``), else SciPy direct ``spsolve``.
    """
    if config is not None and getattr(config, "fea_linear_solver", None):
        key = str(config.fea_linear_solver).strip().lower()
    else:
        key = os.environ.get("ARISTO_LINEAR_SOLVER", "auto").strip().lower()

    if key in ("auto", "", "default"):
        if pypardiso_available():
            return "pardiso"
        if n_dof is not None and n_dof > 120_000:
            return "cg"
        return "scipy"
    if key in ("scipy", "superlu", "umfpack"):
        return "scipy"
    if key in ("pardiso", "pypardiso", "mkl"):
        return "pardiso"
    if key in ("cg", "pcg", "jacobi_cg"):
        return "cg"
    raise ValueError(
        f"fea_linear_solver / ARISTO_LINEAR_SOLVER must be auto, scipy, pardiso, or cg; got {key!r}."
    )


def sparse_cg_solve(
    K: spmatrix,
    F: np.ndarray,
    *,
    rtol: float = 1e-4,
    maxiter: int = 4000,
) -> np.ndarray:
    """Solve symmetric positive-definite ``K u = F`` via Jacobi-preconditioned CG."""
    K_csr = K.tocsr()
    diag = np.asarray(K_csr.diagonal(), dtype=np.float64)
    inv_diag = np.where(diag > 1e-12, 1.0 / diag, 1.0)
    M = diags(inv_diag, format="csr")

    F_arr = np.asarray(F, dtype=np.float64)
    if F_arr.ndim == 1:
        u, info = scipy_cg(K_csr, F_arr.ravel(), rtol=rtol, maxiter=maxiter, M=M)
        if info != 0:
            warnings.warn(
                f"[Aristo] Jacobi-CG returned info={info} (rtol={rtol}, maxiter={maxiter}).",
                stacklevel=2,
            )
        return np.asarray(u, dtype=np.float64).ravel()

    cols = [
        sparse_cg_solve(K_csr, F_arr[:, c], rtol=rtol, maxiter=maxiter)
        for c in range(F_arr.shape[1])
    ]
    return np.column_stack(cols)


def get_sparse_solve_fn(key: str) -> tuple[Callable[..., np.ndarray], str]:
    """Return ``(solve_fn, backend_label)`` for a resolved key."""
    if key == "pardiso":
        if not pypardiso_available():
            raise RuntimeError(
                "fea_linear_solver='pardiso' but pypardiso is not installed. "
                "Install with: pip install pypardiso"
            )
        import pypardiso

        return pypardiso.spsolve, "pypardiso"
    if key == "cg":
        return sparse_cg_solve, "cg"
    return scipy_spsolve, "scipy"


def sparse_direct_solve(
    K: spmatrix,
    F: np.ndarray,
    config: AristoConfig | None = None,
) -> tuple[np.ndarray, str]:
    """
    Solve ``K @ u = F`` with the configured sparse solver (PARDISO, SciPy, or CG).

    Returns ``(u, backend_label)`` where ``backend_label`` is ``pypardiso``,
    ``scipy``, or ``cg``.
    """
    key = resolve_linear_solver_key(config, n_dof=int(K.shape[0]))
    F_arr = np.asarray(F, dtype=np.float64)
    if key == "cg":
        rtol = float(getattr(config, "fea_cg_rtol", 1e-4)) if config is not None else 1e-4
        u = sparse_cg_solve(K, F_arr, rtol=rtol, maxiter=4000)
        return u, "cg"

    solve_fn, backend = get_sparse_solve_fn(key)
    if F_arr.ndim == 1:
        u = solve_fn(K.tocsc(), F_arr.ravel())
        return np.asarray(u, dtype=np.float64).ravel(), backend
    u = solve_fn(K.tocsc(), F_arr)
    return np.asarray(u, dtype=np.float64), backend

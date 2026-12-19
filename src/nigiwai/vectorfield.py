"""Sparse Gaussian RBF velocity vector field interpolation, curl, and divergence.

Consolidates and vectorizes the ``Nigiwai_vectorfields/Nigiwai_vectorfield`` notebooks and scripts:
- IQR velocity-norm outlier filtering
- Localized sparse Gaussian RBF design matrix ``phi(x, c) = exp(-const * ||x - c||^2)``
- Least-squares weight estimation via ``scipy.sparse.linalg.lsqr``
- Vectorized analytical evaluation of interpolated velocity ``(u, v)``, 2D ``curl``, and ``divergence``
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import lsqr

from .types import TrajectoryData


@dataclass(slots=True)
class VectorFieldResult:
    """Interpolated 2D velocity vector field and differential operators on a regular grid."""

    grid_x: np.ndarray
    grid_y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    curl: np.ndarray
    divergence: np.ndarray
    sample_xy: np.ndarray
    sample_uv: np.ndarray
    centers: np.ndarray
    weights_x: np.ndarray
    weights_y: np.ndarray
    kernel_const: float


def iqr_inlier_mask(values: np.ndarray, factor: float = 1.5) -> np.ndarray:
    """Return boolean mask of values within ``[Q25 - factor * IQR, Q75 + factor * IQR]``."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) < 4 or factor <= 0:
        return np.isfinite(arr)
    q25, q75 = np.nanpercentile(arr, [25.0, 75.0])
    iqr = q75 - q25
    lo = q25 - factor * iqr
    hi = q75 + factor * iqr
    return np.isfinite(arr) & (arr >= lo) & (arr <= hi)


def fit_rbf_vector_field(
    xy: np.ndarray,
    uv: np.ndarray,
    *,
    kernel_const: float = 1.0,
    n_centers: int = 30,
    k_neighbors: int = 10,
    cutoff_dist: float | None = None,
    iqr_factor: float = 1.5,
    grid_shape: tuple[int, int] = (40, 40),
    bounds: tuple[float, float, float, float] | None = None,
    padding_ratio: float = 0.08,
) -> VectorFieldResult:
    """Fit a sparse localized Gaussian RBF vector field and evaluate ``(u, v, curl, div)``.

    Analytical derivatives for ``phi_m(x, y) = exp(-c * ((x - cx_m)^2 + (y - cy_m)^2))``:
    - ``d(phi_m)/dx = -2 * c * (x - cx_m) * phi_m``
    - ``d(phi_m)/dy = -2 * c * (y - cy_m) * phi_m``
    - ``curl(u, v) = dv/dx - du/dy``
    - ``div(u, v)  = du/dx + dv/dy``
    """
    pts = np.asarray(xy, dtype=np.float64)
    vecs = np.asarray(uv, dtype=np.float64)
    valid = np.all(np.isfinite(pts), axis=1) & np.all(np.isfinite(vecs), axis=1)
    pts = pts[valid]
    vecs = vecs[valid]

    if len(pts) == 0:
        raise ValueError("No finite pedestrian velocity samples available to fit RBF field.")

    norms = np.hypot(vecs[:, 0], vecs[:, 1])
    if iqr_factor > 0 and len(pts) >= 4:
        keep = iqr_inlier_mask(norms, factor=iqr_factor)
        if np.any(keep):
            pts = pts[keep]
            vecs = vecs[keep]

    min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    min_y, max_y = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
    if max_x - min_x < 1e-6:
        max_x = min_x + 1.0
    if max_y - min_y < 1e-6:
        max_y = min_y + 1.0

    rbf_x, rbf_y = np.meshgrid(
        np.linspace(min_x, max_x, n_centers),
        np.linspace(min_y, max_y, n_centers),
    )
    centers = np.column_stack([rbf_x.ravel(), rbf_y.ravel()])
    n_obs = len(pts)
    n_c = len(centers)

    # Build sparse design matrix Phi of shape (n_obs, n_c)
    sq_dist_obs = (pts[:, 0:1] - centers[None, :, 0]) ** 2 + (pts[:, 1:2] - centers[None, :, 1]) ** 2
    phi_mat = np.zeros((n_obs, n_c), dtype=np.float64)
    if cutoff_dist is not None and cutoff_dist > 0 and k_neighbors <= 0:
        c2 = cutoff_dist**2
        mask = sq_dist_obs < c2
        phi_mat[mask] = np.exp(-kernel_const * sq_dist_obs[mask])
    elif k_neighbors > 0 and k_neighbors < n_c:
        knn_idx = np.argpartition(sq_dist_obs, kth=k_neighbors - 1, axis=1)[:, :k_neighbors]
        rows = np.arange(n_obs)[:, None]
        phi_mat[rows, knn_idx] = np.exp(-kernel_const * sq_dist_obs[rows, knn_idx])
    else:
        phi_mat = np.exp(-kernel_const * sq_dist_obs)

    phi_csc = csc_matrix(phi_mat)
    wx = lsqr(phi_csc, vecs[:, 0])[0]
    wy = lsqr(phi_csc, vecs[:, 1])[0]

    if bounds is None:
        pad_x = padding_ratio * (max_x - min_x)
        pad_y = padding_ratio * (max_y - min_y)
        g_xmin, g_xmax = min_x - pad_x, max_x + pad_x
        g_ymin, g_ymax = min_y - pad_y, max_y + pad_y
    else:
        g_xmin, g_xmax, g_ymin, g_ymax = map(float, bounds)

    nx, ny = int(grid_shape[0]), int(grid_shape[1])
    gx, gy = np.meshgrid(np.linspace(g_xmin, g_xmax, nx), np.linspace(g_ymin, g_ymax, ny))
    g_pts = np.column_stack([gx.ravel(), gy.ravel()])

    # Vectorized evaluation across all grid points (n_grid, n_c)
    dx = g_pts[:, 0:1] - centers[None, :, 0]
    dy = g_pts[:, 1:2] - centers[None, :, 1]
    phi_grid = np.exp(-kernel_const * (dx**2 + dy**2))

    u_grid = (phi_grid @ wx).reshape(ny, nx)
    v_grid = (phi_grid @ wy).reshape(ny, nx)

    # du/dx = sum_m -2c * dx * wx_m * phi_m, etc.
    du_dx = -2.0 * kernel_const * ((phi_grid * dx) @ wx)
    du_dy = -2.0 * kernel_const * ((phi_grid * dy) @ wx)
    dv_dx = -2.0 * kernel_const * ((phi_grid * dx) @ wy)
    dv_dy = -2.0 * kernel_const * ((phi_grid * dy) @ wy)

    curl_grid = (dv_dx - du_dy).reshape(ny, nx)
    div_grid = (du_dx + dv_dy).reshape(ny, nx)

    return VectorFieldResult(
        grid_x=gx,
        grid_y=gy,
        u=u_grid,
        v=v_grid,
        curl=curl_grid,
        divergence=div_grid,
        sample_xy=pts,
        sample_uv=vecs,
        centers=centers,
        weights_x=wx,
        weights_y=wy,
        kernel_const=kernel_const,
    )


def vector_field_from_trajectory(
    traj: TrajectoryData,
    frame: int,
    *,
    frame_step: int = 1,
    position_scale: float = 1.0,
    kernel_const: float = 1.0,
    n_centers: int = 30,
    k_neighbors: int = 10,
    cutoff_dist: float | None = None,
    iqr_factor: float = 1.5,
    grid_shape: tuple[int, int] = (40, 40),
) -> VectorFieldResult:
    """Extract instantaneous velocities between ``frame`` and ``frame + frame_step`` and fit RBF field."""
    f0 = int(frame)
    f1 = f0 + max(1, int(frame_step))
    if f0 < 0 or f1 >= traj.n_frames:
        raise ValueError(f"Frame pair ({f0}, {f1}) out of range for n_frames={traj.n_frames}")

    x0 = traj.x[:, f0] * position_scale
    y0 = traj.y[:, f0] * position_scale
    x1 = traj.x[:, f1] * position_scale
    y1 = traj.y[:, f1] * position_scale

    both = np.isfinite(x0) & np.isfinite(y0) & np.isfinite(x1) & np.isfinite(y1)
    xy = np.column_stack([x0[both], y0[both]])
    dt_eff = traj.dt * max(1, int(frame_step))
    uv = np.column_stack([(x1[both] - x0[both]) / dt_eff, (y1[both] - y0[both]) / dt_eff])

    return fit_rbf_vector_field(
        xy,
        uv,
        kernel_const=kernel_const,
        n_centers=n_centers,
        k_neighbors=k_neighbors,
        cutoff_dist=cutoff_dist,
        iqr_factor=iqr_factor,
        grid_shape=grid_shape,
    )

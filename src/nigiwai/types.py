"""Core trajectory data structures and Region-of-Interest (ROI) utilities."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(slots=True)
class TrajectoryData:
    """2D multi-agent trajectory dataset sampled on a uniform frame grid.

    Attributes
    ----------
    x : np.ndarray
        Float64 array of shape ``(n_agents, n_frames)`` containing x-coordinates.
        ``np.nan`` indicates that the agent is absent in that frame.
    y : np.ndarray
        Float64 array of shape ``(n_agents, n_frames)`` containing y-coordinates.
    dt : float
        Time interval ``Delta t`` between consecutive sampled frames.
    agent_ids : np.ndarray | None
        Optional 1D integer array of original pedestrian/track identifiers.
    roi_xy : np.ndarray | None
        Optional ``(n_roi, 2)`` array of stationary ROI coordinates embedded in the dataset.
    image_bbox : np.ndarray | None
        Optional ``(n_agents, n_frames, 4)`` array of pixel bounding boxes ``(X, Y, W, H)``
        for rendering video overlays.
    source_name : str
        Human-readable dataset identifier.
    """

    x: np.ndarray
    y: np.ndarray
    dt: float = 1.0
    agent_ids: np.ndarray | None = None
    roi_xy: np.ndarray | None = None
    image_bbox: np.ndarray | None = None
    source_name: str = ""

    def __post_init__(self) -> None:
        self.x = np.asarray(self.x, dtype=np.float64)
        self.y = np.asarray(self.y, dtype=np.float64)
        if self.x.ndim != 2 or self.x.shape != self.y.shape:
            raise ValueError(
                f"x and y must be 2D arrays of identical shape; got {self.x.shape} and {self.y.shape}"
            )
        if self.dt <= 0:
            raise ValueError(f"dt must be positive; got {self.dt}")

    @property
    def n_agents(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_frames(self) -> int:
        return int(self.x.shape[1])

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """Return ``(xmin, xmax, ymin, ymax)`` across all finite coordinates."""
        valid = np.isfinite(self.x) & np.isfinite(self.y)
        if not np.any(valid):
            return (0.0, 1.0, 0.0, 1.0)
        xmin = float(np.min(self.x[valid]))
        xmax = float(np.max(self.x[valid]))
        ymin = float(np.min(self.y[valid]))
        ymax = float(np.max(self.y[valid]))
        if self.roi_xy is not None and len(self.roi_xy) > 0:
            xmin = min(xmin, float(np.min(self.roi_xy[:, 0])))
            xmax = max(xmax, float(np.max(self.roi_xy[:, 0])))
            ymin = min(ymin, float(np.min(self.roi_xy[:, 1])))
            ymax = max(ymax, float(np.max(self.roi_xy[:, 1])))
        return (xmin, xmax, ymin, ymax)

    def slice_frames(self, start: int = 0, stop: int | None = None, step: int = 1) -> TrajectoryData:
        """Return a temporal slice of the trajectory dataset."""
        sl = slice(start, stop, step)
        bbox = self.image_bbox[:, sl, :].copy() if self.image_bbox is not None else None
        return TrajectoryData(
            x=self.x[:, sl].copy(),
            y=self.y[:, sl].copy(),
            dt=self.dt * step,
            agent_ids=self.agent_ids.copy() if self.agent_ids is not None else None,
            roi_xy=self.roi_xy.copy() if self.roi_xy is not None else None,
            image_bbox=bbox,
            source_name=self.source_name,
        )


def make_roi_grid(
    bounds: tuple[float, float, float, float] | tuple[float, float],
    nx: int = 48,
    ny: int = 80,
) -> np.ndarray:
    """Create a uniform 2D grid of ROI evaluation points of shape ``(nx * ny, 2)``.

    Parameters
    ----------
    bounds : tuple
        Either ``(width, height)`` starting at ``(0, 0)`` or ``(xmin, xmax, ymin, ymax)``.
    nx, ny : int
        Grid resolution along x and y axes.
    """
    if len(bounds) == 2:
        xmin, xmax, ymin, ymax = 0.0, float(bounds[0]), 0.0, float(bounds[1])
    elif len(bounds) == 4:
        xmin, xmax, ymin, ymax = map(float, bounds)
    else:
        raise ValueError("bounds must be (width, height) or (xmin, xmax, ymin, ymax)")
    rx, ry = np.meshgrid(np.linspace(xmin, xmax, nx), np.linspace(ymin, ymax, ny))
    return np.column_stack([rx.ravel(), ry.ravel()])

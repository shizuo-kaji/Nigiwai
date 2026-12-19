"""Pairwise Kinematic Nigiwai indicators (Abdelwahab, Kaji et al., IEEE Access 2021; JP 7050356 B1).

Implements:
- Moving-average pairwise distance ``d_tilde`` and absolute relative speed ``v_tilde`` (Eqs. 1-2)
- Local Nigiwai indicator ``Nig_L(i, t)`` for pedestrians and stationary ROIs (Eqs. 3-4)
- Global Pedestrian Nigiwai ``Nig^P_G(t_s, t_f)`` (Eq. 5)
- Global ROI Nigiwai ``Nig^R_G(t_s, t_f)`` (Eq. 6)
- Density-based baseline ``Den_L``, ``Den^R_G`` via ``w_v = np.inf`` (Eqs. 7-8)
- Online frame-by-frame streaming tracker without Numba jitclass fragility
- Mis-detection and ID-switch mis-tracking simulator (Section IV-C)
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np

from .types import TrajectoryData


@dataclass(frozen=True, slots=True)
class KinematicsParams:
    """Hyperparameters for Pairwise Kinematic Nigiwai."""

    w_d: float = 4.0
    w_v: float = 0.01
    alpha: float = 0.9
    beta: float = 0.9
    gamma: float = 1.0
    d_min: float = 0.0
    v_min: float = 0.0
    amplitude: float = 1.0


@dataclass(slots=True)
class KinematicsResult:
    """Computed local and global Kinematic Nigiwai time series."""

    local_ped: np.ndarray
    frame_ped_score: np.ndarray
    global_ped_score: float
    ped_count: np.ndarray
    local_roi: np.ndarray | None = None
    frame_roi_score: np.ndarray | None = None
    global_roi_score: float | None = None
    roi_time_avg: np.ndarray | None = None


def _interaction_kernel(
    dist: np.ndarray,
    vel: np.ndarray,
    params: KinematicsParams,
) -> np.ndarray:
    """Evaluate ``h(d_tilde) * g(v_tilde)`` on finite pairs, returning 0 on non-finite entries."""
    valid = np.isfinite(dist) & np.isfinite(vel)
    out = np.zeros_like(dist, dtype=np.float64)
    if not np.any(valid):
        return out

    d_eff = np.maximum(dist[valid], params.d_min)
    v_eff = np.maximum(vel[valid], params.v_min)

    if np.isinf(params.w_d):
        h_val = np.ones_like(d_eff)
    else:
        h_val = np.exp(-d_eff / params.w_d)

    if np.isinf(params.w_v):
        g_val = np.ones_like(v_eff)
    else:
        g_val = 1.0 / (v_eff / params.w_v + 1.0) ** 2

    out[valid] = h_val * g_val
    return out


def _evaluate_target_vs_pedestrians(
    tx: np.ndarray,
    ty: np.ndarray,
    px: np.ndarray,
    py: np.ndarray,
    dt: float,
    params: KinematicsParams,
    *,
    exclude_self: bool,
    ped_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute local Nigiwai ``(n_targets, n_frames)`` from target coordinates against pedestrians."""
    n_targets, n_frames = tx.shape
    n_ped = px.shape[0]
    local_scores = np.full((n_targets, n_frames), np.nan, dtype=np.float64)
    if n_targets == 0 or n_frames == 0:
        return local_scores
    if n_ped == 0:
        valid_t = np.isfinite(tx) & np.isfinite(ty)
        local_scores[valid_t] = 0.0
        return local_scores

    w_j = (
        np.ones(n_ped, dtype=np.float64)
        if ped_weights is None
        else np.asarray(ped_weights, dtype=np.float64)
    )

    prev_d = np.full((n_targets, n_ped), np.inf, dtype=np.float64)
    prev_v = np.full((n_targets, n_ped), np.inf, dtype=np.float64)
    prev_score = np.zeros(n_targets, dtype=np.float64)
    has_prev_score = np.zeros(n_targets, dtype=bool)

    for fr in range(n_frames):
        x1, y1 = tx[:, fr], ty[:, fr]
        x2, y2 = px[:, fr], py[:, fr]
        t_present = np.isfinite(x1) & np.isfinite(y1)
        p_present = np.isfinite(x2) & np.isfinite(y2)

        pair_present = t_present[:, None] & p_present[None, :]
        dx = x1[:, None] - x2[None, :]
        dy = y1[:, None] - y2[None, :]
        d_raw = np.where(pair_present, np.hypot(dx, dy), np.inf)
        if exclude_self:
            np.fill_diagonal(d_raw, np.inf)

        # Eq. (1): EMA distance d_tilde (initialized to raw distance when pair wasn't present at t-1)
        if params.alpha >= 1.0:
            cur_d = d_raw
        else:
            cur_d = np.where(
                np.isinf(prev_d) | np.isinf(d_raw),
                d_raw,
                params.alpha * d_raw + (1.0 - params.alpha) * prev_d,
            )

        # Eq. (2): relative speed requires both agents to exist at t and t-1
        both_steps = np.isfinite(cur_d) & np.isfinite(prev_d)
        with np.errstate(invalid="ignore"):
            v_raw = np.where(both_steps, np.abs(cur_d - prev_d) / dt, np.inf)

        if params.beta >= 1.0:
            cur_v = v_raw
        else:
            cur_v = np.where(
                np.isinf(prev_v) | np.isinf(v_raw),
                v_raw,
                params.beta * v_raw + (1.0 - params.beta) * prev_v,
            )

        contrib = _interaction_kernel(cur_d, cur_v, params) * w_j[None, :]
        raw_local = params.amplitude * np.sum(contrib, axis=1)

        if params.gamma < 1.0:
            smoothed = np.where(
                has_prev_score,
                params.gamma * raw_local + (1.0 - params.gamma) * prev_score,
                raw_local,
            )
        else:
            smoothed = raw_local

        local_scores[t_present, fr] = smoothed[t_present]
        prev_score = np.where(t_present, smoothed, (1.0 - params.gamma) * prev_score)
        has_prev_score |= t_present
        prev_d = cur_d
        prev_v = cur_v

    return local_scores


def compute_kinematic_nigiwai(
    traj: TrajectoryData,
    params: KinematicsParams = KinematicsParams(),
    *,
    roi_xy: np.ndarray | None = None,
    ped_weights: np.ndarray | None = None,
    eval_slice: tuple[int, int] | None = None,
) -> KinematicsResult:
    """Compute local and global Pairwise Kinematic Nigiwai for pedestrians and optional ROIs.

    Parameters
    ----------
    traj : TrajectoryData
        Input 2D trajectory dataset.
    params : KinematicsParams
        Smoothing and scale parameters ``(W_d, W_v, alpha, beta, gamma)``.
    roi_xy : np.ndarray | None
        Optional ``(n_roi, 2)`` array of stationary ROI locations. If ``None`` and ``traj.roi_xy``
        is present, ``traj.roi_xy`` is used automatically.
    ped_weights : np.ndarray | None
        Optional per-pedestrian attribute weights ``w_j`` in Eq. (3).
    eval_slice : tuple[int, int] | None
        Optional ``(t_s, t_f)`` frame interval (inclusive-exclusive Python slice) over which
        global summary indicators ``Nig^P_G`` and ``Nig^R_G`` are averaged. Defaults to frames
        ``[1, n_frames)`` (all frames where velocity is defined).
    """
    n_frames = traj.n_frames
    ped_present = np.isfinite(traj.x) & np.isfinite(traj.y)
    ped_count = np.sum(ped_present, axis=0).astype(np.int64)

    local_ped = _evaluate_target_vs_pedestrians(
        traj.x,
        traj.y,
        traj.x,
        traj.y,
        traj.dt,
        params,
        exclude_self=True,
        ped_weights=ped_weights,
    )
    ped_sum = np.nansum(local_ped, axis=0)
    frame_ped_score = np.sqrt(np.maximum(ped_sum, 0.0))

    if eval_slice is None:
        sl = slice(1, n_frames) if n_frames > 1 else slice(0, n_frames)
    else:
        sl = slice(max(0, eval_slice[0]), min(n_frames, eval_slice[1]))

    global_ped_score = float(np.mean(frame_ped_score[sl])) if len(frame_ped_score[sl]) > 0 else 0.0

    eff_roi = roi_xy if roi_xy is not None else traj.roi_xy
    local_roi = None
    frame_roi_score = None
    global_roi_score = None
    roi_time_avg = None

    if eff_roi is not None and len(eff_roi) > 0:
        roi_pts = np.asarray(eff_roi, dtype=np.float64)
        n_roi = len(roi_pts)
        rx = np.broadcast_to(roi_pts[:, 0:1], (n_roi, n_frames))
        ry = np.broadcast_to(roi_pts[:, 1:2], (n_roi, n_frames))
        local_roi = _evaluate_target_vs_pedestrians(
            rx,
            ry,
            traj.x,
            traj.y,
            traj.dt,
            params,
            exclude_self=False,
            ped_weights=ped_weights,
        )
        frame_roi_score = np.nanmean(local_roi, axis=0)
        roi_slice = local_roi[:, sl]
        roi_time_avg = (
            np.nanmean(roi_slice, axis=1)
            if roi_slice.shape[1] > 0
            else np.zeros(n_roi, dtype=np.float64)
        )
        global_roi_score = (
            float(np.mean(frame_roi_score[sl])) if len(frame_roi_score[sl]) > 0 else 0.0
        )

    return KinematicsResult(
        local_ped=local_ped,
        frame_ped_score=frame_ped_score,
        global_ped_score=global_ped_score,
        ped_count=ped_count,
        local_roi=local_roi,
        frame_roi_score=frame_roi_score,
        global_roi_score=global_roi_score,
        roi_time_avg=roi_time_avg,
    )


def compute_density_baseline(
    traj: TrajectoryData,
    params: KinematicsParams = KinematicsParams(),
    *,
    roi_xy: np.ndarray | None = None,
    eval_slice: tuple[int, int] | None = None,
) -> KinematicsResult:
    """Compute the velocity-agnostic density baseline (Eqs. 7-8, equivalent to ``W_v = inf``)."""
    den_params = replace(params, w_v=np.inf)
    return compute_kinematic_nigiwai(traj, den_params, roi_xy=roi_xy, eval_slice=eval_slice)


class OnlineKinematicTracker:
    """Streaming frame-by-frame Kinematic Nigiwai estimator for unbounded agent ID streams.

    Clean, dependency-light replacement for the legacy ``@jitclass Nigiwai_dict``.
    """

    def __init__(self, params: KinematicsParams = KinematicsParams()) -> None:
        self.params = params
        self._prev_d: dict[tuple[int, int], float] = {}
        self._prev_v: dict[tuple[int, int], float] = {}
        self.scores: dict[int, float] = {}
        self.frame_total_history: list[float] = []
        self.count_history: list[int] = []

    def update(
        self,
        target_ids: np.ndarray,
        target_xy: np.ndarray,
        source_ids: np.ndarray | None = None,
        source_xy: np.ndarray | None = None,
        *,
        dt: float = 1.0,
        exclude_self: bool | None = None,
    ) -> dict[int, float]:
        """Process one frame of active agents and return updated local scores ``{id: score}``."""
        t_ids = np.asarray(target_ids, dtype=np.int64)
        t_xy = np.asarray(target_xy, dtype=np.float64)
        if source_ids is None or source_xy is None:
            s_ids = t_ids
            s_xy = t_xy
            same_pool = True
        else:
            s_ids = np.asarray(source_ids, dtype=np.int64)
            s_xy = np.asarray(source_xy, dtype=np.float64)
            same_pool = False

        if exclude_self is None:
            exclude_self = same_pool

        p = self.params
        new_d: dict[tuple[int, int], float] = {}
        new_v: dict[tuple[int, int], float] = {}
        frame_scores: dict[int, float] = {}

        if len(t_ids) > 0 and len(s_ids) > 0:
            d_mat = np.hypot(
                t_xy[:, 0:1] - s_xy[None, :, 0],
                t_xy[:, 1:2] - s_xy[None, :, 1],
            )
            for ui, tid in enumerate(t_ids):
                tid_int = int(tid)
                acc = 0.0
                for uj, sid in enumerate(s_ids):
                    sid_int = int(sid)
                    if exclude_self and tid_int == sid_int:
                        continue
                    d_val = float(d_mat[ui, uj])
                    key = (tid_int, sid_int)
                    if key in self._prev_d:
                        prev_d_val = self._prev_d[key]
                        d_sm = p.alpha * d_val + (1.0 - p.alpha) * prev_d_val
                        v_val = abs(d_sm - prev_d_val) / dt
                        if key in self._prev_v:
                            v_sm = p.beta * v_val + (1.0 - p.beta) * self._prev_v[key]
                        else:
                            v_sm = v_val
                        new_v[key] = v_sm

                        d_eff = max(d_sm, p.d_min)
                        v_eff = max(v_sm, p.v_min)
                        h_val = 1.0 if np.isinf(p.w_d) else float(np.exp(-d_eff / p.w_d))
                        g_val = 1.0 if np.isinf(p.w_v) else 1.0 / (v_eff / p.w_v + 1.0) ** 2
                        acc += h_val * g_val
                        new_d[key] = d_sm
                    else:
                        new_d[key] = d_val
                raw_sc = p.amplitude * acc
                if p.gamma < 1.0 and tid_int in self.scores:
                    frame_scores[tid_int] = p.gamma * raw_sc + (1.0 - p.gamma) * self.scores[tid_int]
                else:
                    frame_scores[tid_int] = raw_sc
        else:
            for tid in t_ids:
                tid_int = int(tid)
                frame_scores[tid_int] = (
                    (1.0 - p.gamma) * self.scores[tid_int]
                    if (p.gamma < 1.0 and tid_int in self.scores)
                    else 0.0
                )

        self._prev_d = new_d
        self._prev_v = new_v
        self.scores = frame_scores
        self.count_history.append(len(t_ids))
        self.frame_total_history.append(float(sum(frame_scores.values())))
        return dict(frame_scores)


def simulate_tracking_errors(
    traj: TrajectoryData,
    *,
    dropout_rate: float = 0.1,
    n_id_switches: int = 1,
    rng: np.random.Generator | int | None = None,
) -> TrajectoryData:
    """Inject random frame dropouts (mis-detection) and track fragmentations (mis-tracking).

    Reproduces the robustness experiment in Section IV-C of Abdelwahab, Kaji et al. (2021):
    - Level 1 corresponds to ``dropout_rate=0.1, n_id_switches=1``.
    - Level 2 corresponds to applying Level 1 twice (or ``dropout_rate=0.19, n_id_switches=2``).
    """
    gen = np.random.default_rng(rng)
    x_work = traj.x.copy()
    y_work = traj.y.copy()

    # 1. Mis-detection: drop `dropout_rate` of each pedestrian's active frames
    if dropout_rate > 0.0:
        for i in range(x_work.shape[0]):
            active = np.where(np.isfinite(x_work[i]))[0]
            n_drop = int(round(dropout_rate * len(active)))
            if n_drop > 0:
                drop_idx = gen.choice(active, size=n_drop, replace=False)
                x_work[i, drop_idx] = np.nan
                y_work[i, drop_idx] = np.nan

    # 2. Mis-tracking: split each pedestrian trajectory into new IDs at random breakpoints
    new_x_rows: list[np.ndarray] = []
    new_y_rows: list[np.ndarray] = []
    for i in range(x_work.shape[0]):
        rx = x_work[i].copy()
        ry = y_work[i].copy()
        active = np.where(np.isfinite(rx))[0]
        if n_id_switches <= 0 or len(active) <= n_id_switches + 1:
            new_x_rows.append(rx)
            new_y_rows.append(ry)
            continue

        split_candidates = active[1:-1]
        k_splits = min(n_id_switches, len(split_candidates))
        cuts = np.sort(gen.choice(split_candidates, size=k_splits, replace=False))
        bounds = [0, *cuts.tolist(), x_work.shape[1]]
        for b0, b1 in zip(bounds[:-1], bounds[1:]):
            seg_x = np.full(x_work.shape[1], np.nan, dtype=np.float64)
            seg_y = np.full(y_work.shape[1], np.nan, dtype=np.float64)
            seg_x[b0:b1] = rx[b0:b1]
            seg_y[b0:b1] = ry[b0:b1]
            if np.any(np.isfinite(seg_x)):
                new_x_rows.append(seg_x)
                new_y_rows.append(seg_y)

    x_out = np.vstack(new_x_rows) if new_x_rows else np.empty((0, traj.n_frames))
    y_out = np.vstack(new_y_rows) if new_y_rows else np.empty((0, traj.n_frames))
    return TrajectoryData(
        x=x_out,
        y=y_out,
        dt=traj.dt,
        roi_xy=traj.roi_xy.copy() if traj.roi_xy is not None else None,
        source_name=f"{traj.source_name}_noisy",
    )

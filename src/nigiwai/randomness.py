"""Velocity-Randomness Nigiwai indicators via Circular Statistics and Speed Entropy (JP 7099771 B1).

Evaluates bustle without pairwise distances or persistent identity across long trajectories:
- Unit velocity complex representation ``T_{i,t} = (u_{i,t} + 1j * v_{i,t}) / |v_{i,t}|``
- Temporal circular moments ``R_1(i, t)`` (circular variance) and ``R_2(i, t)`` (axial/bidirectional)
- Temporal speed magnitude entropy ``R_v(i, t)`` normalized to ``[0, 1]``
- Spatial crowd circular moments ``R'_1(t)`` and ``R'_2(t)``
- Combined individual, spatial, global, and local ROI randomness indicators
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .types import TrajectoryData


@dataclass(frozen=True, slots=True)
class RandomnessParams:
    """Hyperparameters for Velocity-Randomness Nigiwai (JP 7099771 B1)."""

    window: int = 10
    weight_r1_each: float = 0.0
    weight_r1_all: float = 0.0
    weight_all: float = 0.5
    weight_entropy: float = 0.5
    min_speed: float = 1e-4
    noise_std: float = 0.0
    y_bounds: tuple[float, float] | None = None
    sampling_ratio: float = 1.0


@dataclass(slots=True)
class RandomnessResult:
    """Time series and local maps produced by Velocity-Randomness Nigiwai."""

    frames: np.ndarray
    nigiwai: np.ndarray
    spatial_randomness: np.ndarray
    individual_randomness_mean: np.ndarray
    speed_entropy_mean: np.ndarray
    r1_spatial: np.ndarray
    r2_spatial: np.ndarray
    individual_scores: np.ndarray
    roi_map: np.ndarray | None = None


def compute_velocities(
    x: np.ndarray,
    y: np.ndarray,
    *,
    dt: float = 1.0,
    min_speed: float = 1e-4,
    y_bounds: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute velocity vectors ``(u, v)`` and speed ``norm`` along the frame axis without wrap-around.

    When an agent pauses (speed ``<= min_speed``) while remaining in the scene, its previous
    heading direction is carried forward for directional unit-vector stability (JP 7099771 [0055]),
    while preserving the true speed magnitude in ``speed`` for entropy calculation.
    """
    xw = np.array(x, dtype=np.float64, copy=True)
    yw = np.array(y, dtype=np.float64, copy=True)

    if y_bounds is not None:
        ylo, yhi = y_bounds
        invalid = (yw < ylo) | (yw > yhi)
        xw[invalid] = np.nan
        yw[invalid] = np.nan

    n_ped, n_frames = xw.shape
    u = np.full((n_ped, n_frames), np.nan, dtype=np.float64)
    v = np.full((n_ped, n_frames), np.nan, dtype=np.float64)
    if n_frames >= 2:
        u[:, 1:] = (xw[:, 1:] - xw[:, :-1]) / dt
        v[:, 1:] = (yw[:, 1:] - yw[:, :-1]) / dt

    true_speed = np.hypot(u, v)

    # Carry forward previous non-degenerate direction when stationary, keeping NaN when absent
    u_dir = u.copy()
    v_dir = v.copy()
    for t in range(1, n_frames):
        paused = np.isfinite(true_speed[:, t]) & (true_speed[:, t] <= min_speed)
        if np.any(paused):
            has_prev = paused & np.isfinite(u_dir[:, t - 1]) & (
                np.hypot(u_dir[:, t - 1], v_dir[:, t - 1]) > min_speed
            )
            u_dir[has_prev, t] = u_dir[has_prev, t - 1]
            v_dir[has_prev, t] = v_dir[has_prev, t - 1]
            still_zero = paused & ~has_prev
            u_dir[still_zero, t] = 1.0
            v_dir[still_zero, t] = 0.0

    return u_dir, v_dir, true_speed


def circular_moment(u: np.ndarray, v: np.ndarray, order: int = 1, axis: int = -1) -> np.ndarray:
    """Compute the ``order``-th trigonometric circular moment magnitude ``|E[exp(i * order * theta)]|``."""
    norm = np.hypot(u, v)
    valid = np.isfinite(norm) & (norm > 0.0)
    z = np.zeros(u.shape, dtype=np.complex128)
    z[valid] = ((u[valid] + 1j * v[valid]) / norm[valid]) ** order
    counts = np.sum(valid, axis=axis)
    sums = np.sum(z, axis=axis)
    out = np.full(counts.shape, np.nan, dtype=np.float64)
    nonzero = counts > 0
    out[nonzero] = np.abs(sums[nonzero]) / counts[nonzero]
    return out


def normalized_speed_entropy(speed_window: np.ndarray) -> np.ndarray:
    """Compute ``R_v(i, t) = 1 + (1 / log S) * sum_k p_{i,k} log p_{i,k}`` in ``[0, 1]`` (Eqs. 5-6).

    Notice that in JP 7099771 Eq. (5), uniform speed gives entropy ``log(S)`` -> ``R_v = 0`` ( Wait:
    let's check the sign! In ``nigiwai_random.py`` line 72: ``1 - ent / log(S)``, where uniform
    speed ``p_k = 1/S`` has ``ent = log(S)`` so ``1 - 1 = 0``, whereas a shopper who stops and
    walks has concentrated/variable ``p_k`` with ``ent < log(S)`` so ``1 - ent / log(S) > 0``!).
    Both ``1 - H(p)/log(S)`` and ``1 + sum(p log p)/log(S)`` are algebraically identical!
    """
    n_ped, s_len = speed_window.shape
    if n_ped == 0 or s_len <= 1:
        return np.zeros(n_ped, dtype=np.float64)

    sp = np.maximum(speed_window, 0.0)
    totals = np.sum(sp, axis=1, keepdims=True)
    out = np.zeros(n_ped, dtype=np.float64)
    pos = (totals[:, 0] > 1e-12) & np.all(np.isfinite(sp), axis=1)
    if not np.any(pos):
        return out

    p = sp[pos] / totals[pos]
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0.0, p * np.log(p), 0.0)
    ent = -np.sum(plogp, axis=1)
    out[pos] = np.clip(1.0 - ent / np.log(float(s_len)), 0.0, 1.0)
    return out


def compute_randomness_nigiwai(
    traj: TrajectoryData,
    params: RandomnessParams = RandomnessParams(),
    *,
    roi_xy: np.ndarray | None = None,
    roi_cutoff: float = 2.0,
    rng: np.random.Generator | int | None = None,
) -> RandomnessResult:
    """Compute Velocity-Randomness Nigiwai time series and optional local ROI map."""
    gen = np.random.default_rng(rng)
    xw = traj.x.copy()
    yw = traj.y.copy()
    if params.noise_std > 0.0:
        xw += gen.normal(0.0, params.noise_std, size=xw.shape)
        yw += gen.normal(0.0, params.noise_std, size=yw.shape)

    u_dir, v_dir, true_speed = compute_velocities(
        xw,
        yw,
        dt=traj.dt,
        min_speed=max(params.min_speed, params.noise_std),
        y_bounds=params.y_bounds,
    )

    n_ped, n_frames = xw.shape
    S = max(2, int(params.window))
    if n_frames <= S:
        empty = np.empty(0, dtype=np.float64)
        return RandomnessResult(
            frames=np.empty(0, dtype=np.int64),
            nigiwai=empty,
            spatial_randomness=empty,
            individual_randomness_mean=empty,
            speed_entropy_mean=empty,
            r1_spatial=empty,
            r2_spatial=empty,
            individual_scores=np.full((n_ped, n_frames), np.nan, dtype=np.float64),
            roi_map=None,
        )

    frames = np.arange(S, n_frames, dtype=np.int64)
    n_eval = len(frames)

    nig_series = np.zeros(n_eval, dtype=np.float64)
    spatial_series = np.zeros(n_eval, dtype=np.float64)
    indiv_mean_series = np.zeros(n_eval, dtype=np.float64)
    ent_mean_series = np.zeros(n_eval, dtype=np.float64)
    r1_sp_series = np.zeros(n_eval, dtype=np.float64)
    r2_sp_series = np.zeros(n_eval, dtype=np.float64)
    indiv_full = np.full((n_ped, n_frames), np.nan, dtype=np.float64)

    eff_roi = np.asarray(roi_xy, dtype=np.float64) if roi_xy is not None else None
    roi_accum = np.zeros((len(eff_roi), n_eval), dtype=np.float64) if eff_roi is not None else None

    q = float(np.clip(params.weight_r1_each, 0.0, 1.0))
    qp = float(np.clip(params.weight_r1_all, 0.0, 1.0))
    p_all = float(np.clip(params.weight_all, 0.0, 1.0))
    w_ent = float(np.clip(params.weight_entropy, 0.0, 1.0))
    samp_ratio = float(np.clip(params.sampling_ratio, 0.01, 1.0))

    for out_idx, fr in enumerate(frames):
        u_win = u_dir[:, fr - S + 1 : fr + 1]
        v_win = v_dir[:, fr - S + 1 : fr + 1]
        sp_win = true_speed[:, fr - S + 1 : fr + 1]

        valid_ped = np.all(np.isfinite(u_win) & np.isfinite(v_win), axis=1)
        valid_indices = np.where(valid_ped)[0]
        if samp_ratio < 1.0 and len(valid_indices) > 1:
            k_keep = max(1, int(round(samp_ratio * len(valid_indices))))
            valid_indices = np.sort(gen.choice(valid_indices, size=k_keep, replace=False))

        if len(valid_indices) > 0:
            r1_i = circular_moment(u_win[valid_indices], v_win[valid_indices], order=1, axis=1)
            r2_i = circular_moment(u_win[valid_indices], v_win[valid_indices], order=2, axis=1)
            dir_rand_i = np.clip(1.0 - (q * r1_i + (1.0 - q) * r2_i), 0.0, 1.0)
            rv_i = normalized_speed_entropy(sp_win[valid_indices])

            if w_ent <= 0.0:
                nig_i = dir_rand_i
            elif w_ent >= 1.0:
                nig_i = rv_i
            else:
                nig_i = (dir_rand_i ** (1.0 - w_ent)) * (rv_i**w_ent)

            indiv_full[valid_indices, fr] = nig_i
            indiv_mean = float(np.mean(nig_i))
            ent_mean = float(np.mean(rv_i))
        else:
            indiv_mean = 0.0
            ent_mean = 0.0

        # Spatial crowd directional randomness at frame `fr`
        now_valid = np.where(np.isfinite(u_dir[:, fr]) & np.isfinite(v_dir[:, fr]))[0]
        if samp_ratio < 1.0 and len(now_valid) > 1:
            k_keep = max(1, int(round(samp_ratio * len(now_valid))))
            now_valid = np.sort(gen.choice(now_valid, size=k_keep, replace=False))

        if len(now_valid) > 0:
            u_now = u_dir[now_valid, fr : fr + 1].T
            v_now = v_dir[now_valid, fr : fr + 1].T
            r1_all = float(circular_moment(u_now, v_now, order=1, axis=1)[0])
            r2_all = float(circular_moment(u_now, v_now, order=2, axis=1)[0])
            nig_spatial = float(np.clip(1.0 - (qp * r1_all + (1.0 - qp) * r2_all), 0.0, 1.0))
        else:
            r1_all = 0.0
            r2_all = 0.0
            nig_spatial = 0.0

        if p_all <= 0.0:
            nig_combined = indiv_mean
        elif p_all >= 1.0:
            nig_combined = nig_spatial
        else:
            nig_combined = (nig_spatial**p_all) * (indiv_mean ** (1.0 - p_all))

        nig_series[out_idx] = nig_combined
        spatial_series[out_idx] = nig_spatial
        indiv_mean_series[out_idx] = indiv_mean
        ent_mean_series[out_idx] = ent_mean
        r1_sp_series[out_idx] = r1_all
        r2_sp_series[out_idx] = r2_all

        if roi_accum is not None and eff_roi is not None and len(valid_indices) > 0:
            px = xw[valid_indices, fr]
            py = yw[valid_indices, fr]
            sc = indiv_full[valid_indices, fr]
            dists = np.hypot(eff_roi[:, 0:1] - px[None, :], eff_roi[:, 1:2] - py[None, :])
            mask = dists < roi_cutoff
            counts = np.sum(mask, axis=1)
            has_nb = counts > 0
            if np.any(has_nb):
                roi_accum[has_nb, out_idx] = (mask[has_nb] @ sc) / counts[has_nb]

    return RandomnessResult(
        frames=frames,
        nigiwai=nig_series,
        spatial_randomness=spatial_series,
        individual_randomness_mean=indiv_mean_series,
        speed_entropy_mean=ent_mean_series,
        r1_spatial=r1_sp_series,
        r2_spatial=r2_sp_series,
        individual_scores=indiv_full,
        roi_map=roi_accum,
    )

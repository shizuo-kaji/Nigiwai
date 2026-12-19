"""Input/output loaders and homography preprocessing for pedestrian trajectories."""
from __future__ import annotations

from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd

from .types import TrajectoryData


def load_vadere(
    path: str | Path,
    *,
    scale: float = 1.0,
    start_frame: int = 0,
    end_frame: int | None = None,
    frame_step: float = 1.0,
) -> TrajectoryData:
    """Load and linearly interpolate a Vadere ``postvis.traj`` / ``.txt`` (or ``.txt.gz``) file.

    Stationary ROI rows marked with ``pedestrianId < 0`` or ``targetId-PID2 < 0`` (legacy convention)
    are automatically extracted into ``TrajectoryData.roi_xy``.
    """
    p = Path(path)
    df = pd.read_csv(p, header=0, sep=r"\s+", dtype=np.float64)
    required = {
        "pedestrianId",
        "simTime",
        "endTime-PID1",
        "startX-PID1",
        "startY-PID1",
        "endX-PID1",
        "endY-PID1",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Vadere file {p.name} missing columns: {sorted(missing)}")

    has_target = "targetId-PID2" in df.columns
    if has_target:
        roi_mask = (df["pedestrianId"] < 0) | (df["targetId-PID2"] < 0)
    else:
        roi_mask = df["pedestrianId"] < 0

    roi_xy: np.ndarray | None = None
    if np.any(roi_mask):
        roi_df = df.loc[roi_mask, ["startX-PID1", "startY-PID1"]].drop_duplicates()
        roi_xy = roi_df.to_numpy(dtype=np.float64) * scale
        df = df.loc[~roi_mask].copy()

    if df.empty:
        return TrajectoryData(
            x=np.empty((0, 0), dtype=np.float64),
            y=np.empty((0, 0), dtype=np.float64),
            dt=frame_step,
            roi_xy=roi_xy,
            source_name=p.stem,
        )

    max_possible = int(round(float(df["endTime-PID1"].max()) / frame_step)) + 1
    if end_frame is None or end_frame < 0:
        total_frames = max_possible
    else:
        total_frames = min(int(end_frame), max_possible)

    raw_pids = df["pedestrianId"].astype(np.int64)
    unique_pids, inv_idx = np.unique(raw_pids.to_numpy(), return_inverse=True)
    n_ped = len(unique_pids)

    x_arr = np.full((n_ped, total_frames), np.nan, dtype=np.float64)
    y_arr = np.full((n_ped, total_frames), np.nan, dtype=np.float64)

    sim_t = df["simTime"].to_numpy()
    end_t = df["endTime-PID1"].to_numpy()
    sx_all = df["startX-PID1"].to_numpy() * scale
    ex_all = df["endX-PID1"].to_numpy() * scale
    sy_all = df["startY-PID1"].to_numpy() * scale
    ey_all = df["endY-PID1"].to_numpy() * scale

    s_frames = np.maximum(np.rint(sim_t / frame_step).astype(np.int64), start_frame)
    e_frames = np.minimum(np.rint(end_t / frame_step).astype(np.int64) + 1, total_frames)

    for idx in range(len(df)):
        sf = int(s_frames[idx])
        ef = int(e_frames[idx])
        count = ef - sf
        if count > 0:
            pid = int(inv_idx[idx])
            x_arr[pid, sf:ef] = np.linspace(sx_all[idx], ex_all[idx], count)
            y_arr[pid, sf:ef] = np.linspace(sy_all[idx], ey_all[idx], count)

    if start_frame > 0:
        x_arr = x_arr[:, start_frame:]
        y_arr = y_arr[:, start_frame:]

    return TrajectoryData(
        x=x_arr,
        y=y_arr,
        dt=float(frame_step),
        agent_ids=unique_pids,
        roi_xy=roi_xy,
        source_name=p.stem,
    )


def load_tracking_csv(
    path: str | Path,
    *,
    scale: float = 1.0 / 80.0,
    start_frame: int = 0,
    end_frame: int | None = None,
    frame_skip: int = 4,
    fps: float = 24.0,
    min_length: int = 20,
    max_bbox_area: float | None = 25000.0,
    frame_col: str = "frame_id",
    id_col: str = "pedestrianId",
    x_col: str = "Xt",
    y_col: str = "Yt",
) -> TrajectoryData:
    """Load pedestrian trajectories from a tracking CSV (such as YOLOv4 / MOT16-04).

    Supports ground-plane coordinates ``(Xt, Yt)`` as well as generic ``(x, y)`` CSVs,
    filters out short-lived noise tracks, linearly interpolates frame gaps, and optionally
    retains image-space bounding boxes ``(X, Y, W, H)``.
    """
    p = Path(path)
    df = pd.read_csv(p)

    # Auto-detect common column aliases if defaults are absent
    col_map = {c.lower(): c for c in df.columns}
    if frame_col not in df.columns and "frame" in col_map:
        frame_col = col_map["frame"]
    if id_col not in df.columns:
        for cand in ("track_id", "id", "pid", "agent_id"):
            if cand in col_map:
                id_col = col_map[cand]
                break
    if x_col not in df.columns:
        for cand in ("tx", "x"):
            if cand in col_map:
                x_col = col_map[cand]
                break
    if y_col not in df.columns:
        for cand in ("ty", "y"):
            if cand in col_map:
                y_col = col_map[cand]
                break

    if min_length > 1:
        counts = df[id_col].value_counts()
        keep_ids = counts[counts >= min_length].index
        df = df[df[id_col].isin(keep_ids)].copy()

    if df.empty:
        return TrajectoryData(
            x=np.empty((0, 0), dtype=np.float64),
            y=np.empty((0, 0), dtype=np.float64),
            dt=frame_skip / fps,
            source_name=p.stem,
        )

    df = df.sort_values([id_col, frame_col], ascending=[True, True]).reset_index(drop=True)
    min_fr = int(df[frame_col].min())
    offset = 1 if min_fr == 1 else min_fr
    frames_zero = df[frame_col].astype(np.int64) - offset

    max_fr = int(frames_zero.max()) + 1
    total_frames = max_fr if (end_frame is None or end_frame < 0) else min(int(end_frame), max_fr)

    unique_ids, group_idx = np.unique(df[id_col].to_numpy(), return_inverse=True)
    n_ped = len(unique_ids)

    xt_arr = np.full((n_ped, total_frames), np.nan, dtype=np.float64)
    yt_arr = np.full((n_ped, total_frames), np.nan, dtype=np.float64)

    has_bbox = all(c in df.columns for c in ("X", "Y", "W", "H"))
    bbox_arr = (
        np.full((n_ped, total_frames, 4), np.nan, dtype=np.float64) if has_bbox else None
    )

    fr_np = frames_zero.to_numpy()
    xt_np = df[x_col].to_numpy(dtype=np.float64) * scale
    yt_np = df[y_col].to_numpy(dtype=np.float64) * scale
    if has_bbox:
        bx_np = df[["X", "Y", "W", "H"]].to_numpy(dtype=np.float64)

    for pid in range(n_ped):
        rows = np.where(group_idx == pid)[0]
        if len(rows) == 1:
            f0 = int(fr_np[rows[0]])
            if 0 <= f0 < total_frames:
                xt_arr[pid, f0] = xt_np[rows[0]]
                yt_arr[pid, f0] = yt_np[rows[0]]
                if bbox_arr is not None:
                    bbox_arr[pid, f0] = bx_np[rows[0]]
            continue

        for k in range(len(rows) - 1):
            r0, r1 = rows[k], rows[k + 1]
            f0, f1 = int(fr_np[r0]), int(fr_np[r1])
            if f0 >= total_frames or f1 <= f0:
                continue
            if has_bbox and max_bbox_area is not None:
                if bx_np[r0, 2] * bx_np[r0, 3] >= max_bbox_area:
                    continue
            f1_clip = min(f1, total_frames)
            span = f1 - f0
            n_pts = f1_clip - f0
            t_weights = np.linspace(0.0, (n_pts - 1) / span if span > 0 else 0.0, n_pts)
            # Endpoint-inclusive when f1 == total_frames is clipped, matching linspace(v0, v1, f1 - f0)
            xt_full = np.linspace(xt_np[r0], xt_np[r1], span, endpoint=False)
            yt_full = np.linspace(yt_np[r0], yt_np[r1], span, endpoint=False)
            xt_arr[pid, f0:f1_clip] = xt_full[:n_pts]
            yt_arr[pid, f0:f1_clip] = yt_full[:n_pts]
            if bbox_arr is not None:
                for c_idx in range(4):
                    b_full = np.linspace(bx_np[r0, c_idx], bx_np[r1, c_idx], span, endpoint=False)
                    bbox_arr[pid, f0:f1_clip, c_idx] = b_full[:n_pts]
            # Also record the final observation of the track
            if k == len(rows) - 2 and f1 < total_frames:
                xt_arr[pid, f1] = xt_np[r1]
                yt_arr[pid, f1] = yt_np[r1]
                if bbox_arr is not None:
                    bbox_arr[pid, f1] = bx_np[r1]

    sample_idx = np.arange(start_frame, total_frames, frame_skip)
    return TrajectoryData(
        x=xt_arr[:, sample_idx],
        y=yt_arr[:, sample_idx],
        dt=float(frame_skip) / float(fps),
        agent_ids=unique_ids,
        image_bbox=bbox_arr[:, sample_idx, :] if bbox_arr is not None else None,
        source_name=p.stem,
    )


def compute_homography(src_quad: np.ndarray, dst_quad: np.ndarray) -> np.ndarray:
    """Compute a 3x3 projective transformation matrix mapping 4 source points to 4 destination points.

    Pure-NumPy Direct Linear Transform (DLT) solver so OpenCV is not required.
    """
    src = np.asarray(src_quad, dtype=np.float64)
    dst = np.asarray(dst_quad, dtype=np.float64)
    if src.shape != (4, 2) or dst.shape != (4, 2):
        raise ValueError("src_quad and dst_quad must both have shape (4, 2)")

    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        x, y = src[i]
        u, v = dst[i]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b[2 * i] = u
        b[2 * i + 1] = v

    h8 = np.linalg.solve(A, b)
    return np.array(
        [[h8[0], h8[1], h8[2]], [h8[3], h8[4], h8[5]], [h8[6], h8[7], 1.0]],
        dtype=np.float64,
    )


def apply_homography(points_xy: np.ndarray, homography: np.ndarray) -> np.ndarray:
    """Project 2D image points ``(N, 2)`` onto the ground plane using a 3x3 homography."""
    pts = np.asarray(points_xy, dtype=np.float64)
    H = np.asarray(homography, dtype=np.float64)
    ones = np.ones((len(pts), 1), dtype=np.float64)
    hom = np.hstack([pts, ones]) @ H.T
    denom = np.where(np.abs(hom[:, 2:3]) < 1e-12, 1e-12, hom[:, 2:3])
    return hom[:, :2] / denom


def project_camera_detections(
    df: pd.DataFrame,
    src_quad: np.ndarray,
    dst_size: tuple[float, float] = (1000.0, 1600.0),
    *,
    clip_bounds: bool = True,
    utc_date: str | None = None,
    tz_offset_hours: float = 9.0,
) -> pd.DataFrame:
    """Deduplicate raw camera bounding-box detections and project footpoints to ground coordinates.

    Modernized replacement for ``gen_tracking.py`` supporting arbitrary camera calibration quads.
    """
    out = df.copy()
    frame_col = "frame_id" if "frame_id" in out.columns else "frame"
    track_col = "track_id" if "track_id" in out.columns else "pedestrianId"
    out = out.drop_duplicates(subset=[frame_col, track_col]).reset_index(drop=True)

    x_c = "x" if "x" in out.columns else "X"
    y_c = "y" if "y" in out.columns else "Y"
    w_c = "w" if "w" in out.columns else "W"
    h_c = "h" if "h" in out.columns else "H"

    out["cx"] = out[x_c].astype(np.float64) + 0.5 * out[w_c].astype(np.float64)
    out["cy"] = out[y_c].astype(np.float64) + out[h_c].astype(np.float64)

    w_dst, h_dst = float(dst_size[0]), float(dst_size[1])
    dst_quad = np.array([[0.0, 0.0], [w_dst, 0.0], [0.0, h_dst], [w_dst, h_dst]], dtype=np.float64)
    H = compute_homography(np.asarray(src_quad, dtype=np.float64), dst_quad)
    projected = apply_homography(out[["cx", "cy"]].to_numpy(), H)
    out["Xt"] = projected[:, 0]
    out["Yt"] = projected[:, 1]

    if clip_bounds:
        mask = (out["Xt"] >= 0.0) & (out["Xt"] < w_dst) & (out["Yt"] >= 0.0) & (out["Yt"] < h_dst)
        out = out.loc[mask].reset_index(drop=True)

    if utc_date is not None and "Datetime" in out.columns:
        ts = pd.to_datetime(f"{utc_date} " + out["Datetime"].astype(str)) + timedelta(
            hours=tz_offset_hours
        )
        out["Datetime"] = ts

    return out

"""Publication-ready Matplotlib visualizations and optional OpenCV video overlay rendering."""
from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from .kinematics import KinematicsResult
from .randomness import RandomnessResult
from .types import TrajectoryData
from .vectorfield import VectorFieldResult


def plot_kinematic_summary(
    result: KinematicsResult,
    *,
    dt: float = 1.0,
    title: str = "Kinematic Nigiwai Summary",
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot Pedestrian Count, Global Pedestrian Nigiwai, and optional Global ROI Nigiwai."""
    n_fr = len(result.frame_ped_score)
    t = np.arange(n_fr) * dt
    fig, ax1 = plt.subplots(figsize=(9, 4.5), dpi=140)

    ax1.plot(t, result.ped_count, color="#64748b", linestyle="--", lw=1.4, label="Pedestrians |N_t|")
    ax1.set_xlabel("Time" if dt != 1.0 else "Frame")
    ax1.set_ylabel("Number of Pedestrians", color="#475569")
    ax1.grid(True, alpha=0.25)

    ax2 = ax1.twinx()
    ax2.plot(
        t,
        result.frame_ped_score,
        color="#2563eb",
        lw=1.8,
        label=f"Pedestrian Nigiwai (mean={result.global_ped_score:.2f})",
    )
    if result.frame_roi_score is not None and result.global_roi_score is not None:
        ax2.plot(
            t,
            result.frame_roi_score,
            color="#dc2626",
            lw=1.8,
            label=f"ROI Nigiwai (mean={result.global_roi_score:.3f})",
        )
    ax2.set_ylabel("Nigiwai Indicator", color="#1e293b")

    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_randomness_summary(
    result: RandomnessResult,
    *,
    title: str = "Velocity-Randomness Nigiwai (Circular Statistics & Speed Entropy)",
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot combined Randomness Nigiwai alongside spatial and individual components."""
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)
    ax.plot(result.frames, result.nigiwai, color="#dc2626", lw=2.0, label="Combined Nig(t)")
    ax.plot(
        result.frames,
        result.spatial_randomness,
        color="#2563eb",
        lw=1.4,
        alpha=0.85,
        label="Spatial Directional Randomness nig'(t)",
    )
    ax.plot(
        result.frames,
        result.individual_randomness_mean,
        color="#059669",
        lw=1.4,
        alpha=0.85,
        label="Mean Individual Randomness",
    )
    ax.plot(
        result.frames,
        result.speed_entropy_mean,
        color="#d97706",
        lw=1.2,
        linestyle=":",
        label="Mean Speed Entropy R_v",
    )
    ax.set_xlabel("Frame")
    ax.set_ylabel("Score [0, 1]")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", frameon=True)
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def plot_vector_field(
    vf: VectorFieldResult,
    *,
    title: str = "Gaussian RBF Pedestrian Velocity Field (Curl & Divergence)",
    out_path: str | Path | None = None,
) -> plt.Figure:
    """Plot side-by-side ``|curl|`` and ``divergence`` contour maps with velocity quivers."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), dpi=140)

    abs_curl = np.abs(vf.curl)
    c0 = axes[0].contourf(vf.grid_x, vf.grid_y, abs_curl, levels=32, cmap="Reds")
    fig.colorbar(c0, ax=axes[0], shrink=0.85)
    axes[0].quiver(vf.grid_x, vf.grid_y, vf.u, vf.v, color="#334155", alpha=0.55)
    axes[0].scatter(vf.sample_xy[:, 0], vf.sample_xy[:, 1], s=14, color="#0f172a")
    axes[0].set_title("|Curl u| (Rotational Activity)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")

    vlim = max(float(np.max(np.abs(vf.divergence))), 1e-6)
    c1 = axes[1].contourf(
        vf.grid_x,
        vf.grid_y,
        vf.divergence,
        levels=np.linspace(-vlim, vlim, 33),
        cmap="coolwarm",
    )
    fig.colorbar(c1, ax=axes[1], shrink=0.85)
    axes[1].quiver(vf.grid_x, vf.grid_y, vf.u, vf.v, color="#1e293b", alpha=0.55)
    axes[1].scatter(vf.sample_xy[:, 0], vf.sample_xy[:, 1], s=14, color="#0f172a")
    axes[1].set_title("Div u (Convergence / Divergence)")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("y")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    if out_path is not None:
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def render_video_overlay(
    video_path: str | Path,
    traj: TrajectoryData,
    result: KinematicsResult,
    out_video_path: str | Path,
    *,
    frame_skip: int = 4,
    score_scale: float = 255.0,
    fps_out: float = 15.0,
) -> Path:
    """Render local Pedestrian Nigiwai colored bounding boxes onto a video (e.g., MOT16-04.mp4)."""
    import cv2

    if traj.image_bbox is None:
        raise ValueError("traj.image_bbox is required to render bounding-box video overlays.")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError(f"Video contains no readable frames: {video_path}")

    height, width = first_frame.shape[:2]
    out_p = Path(out_video_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_p),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps_out,
        (width, height),
    )

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    max_score = float(np.nanpercentile(result.local_ped, 98)) if np.any(np.isfinite(result.local_ped)) else 1.0
    max_score = max(max_score, 1e-6)

    for fr_idx in range(traj.n_frames):
        raw_frame = None
        for _ in range(frame_skip):
            ok, img = cap.read()
            if not ok:
                break
            raw_frame = img
        if raw_frame is None:
            break

        overlay = raw_frame.copy()
        canvas = raw_frame.copy()
        for pid in range(traj.n_agents):
            sc = result.local_ped[pid, fr_idx]
            bx = traj.image_bbox[pid, fr_idx]
            if not (np.isfinite(sc) and np.all(np.isfinite(bx))):
                continue
            x, y, w, h = map(int, bx)
            red = int(np.clip((sc / max_score) * score_scale, 0, 255))
            color = (255 - red, 40, red)
            cv2.rectangle(overlay, (x, y), (x + w, y + h), color, -1)
            cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 2)
            cv2.putText(
                canvas,
                f"{sc:.1f}",
                (x, max(14, y - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )

        blended = cv2.addWeighted(canvas, 0.58, overlay, 0.42, 0.0)
        cv2.putText(
            blended,
            f"Frame {fr_idx * frame_skip + 1} | Nig^P={result.frame_ped_score[fr_idx]:.2f}",
            (16, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        writer.write(blended)

    writer.release()
    cap.release()
    return out_p

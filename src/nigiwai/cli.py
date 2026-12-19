"""Unified command-line interface for Nigiwai crowd dynamics and time-series analysis."""
from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import webbrowser
import numpy as np
import pandas as pd

from .io import load_tracking_csv, load_vadere, project_camera_detections
from .kinematics import KinematicsParams, compute_kinematic_nigiwai
from .randomness import RandomnessParams, compute_randomness_nigiwai
from .timeseries import (
    embed_and_detect_anomalies,
    forecast_daily_curves,
    generate_synthetic_macro_flow,
    var_granger_causality,
)
from .types import make_roi_grid
from .vectorfield import vector_field_from_trajectory
from .viz import (
    plot_kinematic_summary,
    plot_randomness_summary,
    plot_vector_field,
    render_video_overlay,
)


def _load_auto(path: Path, scale: float, frame_skip: float, fps: float):
    name_low = path.name.lower()
    if name_low.endswith(".csv") or name_low.endswith(".csv.gz"):
        return load_tracking_csv(path, scale=scale, frame_skip=max(1, int(round(frame_skip))), fps=fps)
    return load_vadere(path, scale=scale, frame_step=frame_skip)


def _cmd_kinematics(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_csv = in_path.name.lower().endswith((".csv", ".csv.gz"))
    scale = args.scale if args.scale is not None else (1.0 / 80.0 if is_csv else 1.0)
    f_step = args.frame_step if args.frame_step is not None else (4.0 if is_csv else 1.0)

    traj = _load_auto(in_path, scale=scale, frame_skip=f_step, fps=args.fps)
    roi_xy = None
    if args.roi_grid:
        nx, ny = args.roi_grid
        roi_xy = make_roi_grid(traj.bounds, nx=nx, ny=ny)
    elif traj.roi_xy is not None:
        roi_xy = traj.roi_xy

    params = KinematicsParams(
        w_d=np.inf if args.w_d < 0 else args.w_d,
        w_v=np.inf if args.w_v < 0 else args.w_v,
        alpha=args.alpha,
        beta=args.beta,
        gamma=args.gamma,
        amplitude=args.amplitude,
    )
    res = compute_kinematic_nigiwai(traj, params, roi_xy=roi_xy)

    stem = in_path.name.split(".")[0]
    summary_df = pd.DataFrame(
        {
            "frame": np.arange(traj.n_frames),
            "ped_count": res.ped_count,
            "ped_nigiwai": res.frame_ped_score,
            **(
                {"roi_nigiwai": res.frame_roi_score}
                if res.frame_roi_score is not None
                else {}
            ),
        }
    )
    csv_out = out_dir / f"{stem}_kinematics.csv"
    summary_df.to_csv(csv_out, index=False)

    fig_out = out_dir / f"{stem}_kinematics.png"
    fig = plot_kinematic_summary(res, dt=traj.dt, title=f"Kinematic Nigiwai: {stem}", out_path=fig_out)
    import matplotlib.pyplot as plt

    plt.close(fig)

    meta = {
        "input": str(in_path),
        "n_agents": traj.n_agents,
        "n_frames": traj.n_frames,
        "global_ped_nigiwai": res.global_ped_score,
        "global_roi_nigiwai": res.global_roi_score,
    }
    (out_dir / f"{stem}_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))

    if args.video:
        vid_out = out_dir / f"{stem}_overlay.mp4"
        render_video_overlay(
            args.video,
            traj,
            res,
            vid_out,
            frame_skip=max(1, int(round(f_step))),
        )
        print(f"Saved video overlay -> {vid_out}")

    return 0


def _cmd_randomness(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    traj = _load_auto(in_path, scale=args.scale, frame_skip=args.frame_step, fps=args.fps)
    params = RandomnessParams(
        window=args.window,
        weight_r1_each=args.weight_r1_each,
        weight_r1_all=args.weight_r1_all,
        weight_all=args.weight_all,
        weight_entropy=args.weight_entropy,
        sampling_ratio=args.sampling_ratio,
    )
    res = compute_randomness_nigiwai(traj, params, rng=args.seed)

    stem = in_path.name.split(".")[0]
    df_out = pd.DataFrame(
        {
            "frame": res.frames,
            "nigiwai": res.nigiwai,
            "spatial_randomness": res.spatial_randomness,
            "individual_randomness": res.individual_randomness_mean,
            "speed_entropy": res.speed_entropy_mean,
        }
    )
    df_out.to_csv(out_dir / f"{stem}_randomness.csv", index=False)

    fig = plot_randomness_summary(
        res,
        title=f"Velocity-Randomness Nigiwai: {stem}",
        out_path=out_dir / f"{stem}_randomness.png",
    )
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(f"Mean Randomness Nigiwai ({stem}): {float(np.mean(res.nigiwai)):.4f}")
    return 0


def _cmd_vectorfield(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    is_csv = in_path.name.lower().endswith((".csv", ".csv.gz"))
    scale = args.scale if args.scale is not None else (0.01 if is_csv else 0.7)
    traj = _load_auto(in_path, scale=scale, frame_skip=1.0, fps=args.fps)
    vf = vector_field_from_trajectory(
        traj,
        frame=args.frame,
        kernel_const=args.kernel_const,
        n_centers=args.n_centers,
        k_neighbors=args.k_neighbors,
        iqr_factor=args.iqr_factor,
    )
    stem = in_path.name.split(".")[0]
    fig = plot_vector_field(
        vf,
        title=f"RBF Velocity Field ({stem}, frame {args.frame})",
        out_path=out_dir / f"{stem}_rbf_f{args.frame}.png",
    )
    import matplotlib.pyplot as plt

    plt.close(fig)
    print(
        f"Fitted RBF field on {len(vf.sample_xy)} pedestrians | "
        f"max |curl|={float(np.max(np.abs(vf.curl))):.4f}, "
        f"max |div|={float(np.max(np.abs(vf.divergence))):.4f}"
    )
    return 0


def _cmd_timeseries(args: argparse.Namespace) -> int:
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)

    daily_df, intraday = generate_synthetic_macro_flow(n_days=args.days, seed=args.seed)
    daily_df.to_csv(out_dir / "synthetic_daily_summary.csv", index=False)

    split = int(0.75 * len(intraday))
    fc = forecast_daily_curves(intraday[:split], intraday[split:], obs_steps=args.obs_steps)
    emb = embed_and_detect_anomalies(intraday, metric=args.metric)
    caus = var_granger_causality(
        daily_df["exogenous_index"].to_numpy(),
        daily_df["flow_in"].to_numpy(),
        max_lag=6,
    )

    report = {
        "n_days": len(daily_df),
        "forecast_r2_val": round(fc.r2_val, 4),
        "forecast_mse_val": round(fc.mse_val, 4),
        "detected_outlier_days": daily_df.iloc[emb.outlier_indices]["date"].tolist(),
        "var_selected_lag_aic": caus.selected_lag_aic,
        "granger_p_exogenous_to_flow_lag2": round(caus.lag_tests[1].p_x_to_y, 6),
        "granger_p_flow_to_exogenous_lag2": round(caus.lag_tests[1].p_y_to_x, 6),
    }
    (out_dir / "timeseries_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


def _cmd_project(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.input)
    quad = np.array(args.src_quad, dtype=np.float64).reshape(4, 2)
    out = project_camera_detections(df, quad, dst_size=(args.width, args.height))
    out.to_csv(args.output, index=False)
    print(f"Projected {len(out)} detections -> {args.output}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    docs_dir = repo_root / "docs"
    if not docs_dir.exists():
        raise FileNotFoundError(f"Interactive web app directory not found at {docs_dir}")

    handler = partial(SimpleHTTPRequestHandler, directory=str(docs_dir))
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"Serving Nigiwai web demo at {url} (Ctrl+C to stop)")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="nigiwai",
        description="Nigiwai: Measuring bustle and crowd dynamics from pedestrian movement",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_kin = sub.add_parser("kinematics", help="Pairwise Kinematic Nigiwai (IEEE Access 2021)")
    p_kin.add_argument("-i", "--input", required=True, help="Vadere .txt/.traj or MOT/YOLO .csv")
    p_kin.add_argument("-o", "--outdir", default="output", help="Output directory")
    p_kin.add_argument("-v", "--video", default=None, help="Optional video file for overlay MP4")
    p_kin.add_argument("--w-d", type=float, default=4.0, help="Distance scale W_d (<0 for inf)")
    p_kin.add_argument("--w-v", type=float, default=0.01, help="Velocity scale W_v (<0 for inf / density)")
    p_kin.add_argument("--alpha", type=float, default=0.9, help="Distance EMA smoothing")
    p_kin.add_argument("--beta", type=float, default=0.9, help="Velocity EMA smoothing")
    p_kin.add_argument("--gamma", type=float, default=1.0, help="Score EMA smoothing")
    p_kin.add_argument("--amplitude", type=float, default=1.0, help="Score multiplier")
    p_kin.add_argument("--scale", type=float, default=None, help="Coordinate scaling factor")
    p_kin.add_argument("--frame-step", type=float, default=None, help="Sampling step")
    p_kin.add_argument("--fps", type=float, default=24.0, help="Video FPS (for CSV inputs)")
    p_kin.add_argument("--roi-grid", type=int, nargs=2, metavar=("NX", "NY"), help="Uniform ROI grid")
    p_kin.set_defaults(func=_cmd_kinematics)

    p_rnd = sub.add_parser("randomness", help="Velocity-Randomness Nigiwai (JP 7099771)")
    p_rnd.add_argument("-i", "--input", required=True, help="Trajectory input file")
    p_rnd.add_argument("-o", "--outdir", default="output", help="Output directory")
    p_rnd.add_argument("--window", type=int, default=10, help="Temporal sliding window S")
    p_rnd.add_argument("--weight-r1-each", type=float, default=0.0)
    p_rnd.add_argument("--weight-r1-all", type=float, default=0.0)
    p_rnd.add_argument("--weight-all", type=float, default=0.5)
    p_rnd.add_argument("--weight-entropy", type=float, default=0.5)
    p_rnd.add_argument("--sampling-ratio", type=float, default=1.0)
    p_rnd.add_argument("--scale", type=float, default=1.0)
    p_rnd.add_argument("--frame-step", type=float, default=1.0)
    p_rnd.add_argument("--fps", type=float, default=24.0)
    p_rnd.add_argument("--seed", type=int, default=42)
    p_rnd.set_defaults(func=_cmd_randomness)

    p_vf = sub.add_parser("vectorfield", help="Gaussian RBF velocity field (curl & divergence)")
    p_vf.add_argument("-i", "--input", required=True, help="Trajectory input file")
    p_vf.add_argument("-o", "--outdir", default="output", help="Output directory")
    p_vf.add_argument("--frame", type=int, default=100, help="Frame index to interpolate")
    p_vf.add_argument("--kernel-const", type=float, default=1.0)
    p_vf.add_argument("--n-centers", type=int, default=30)
    p_vf.add_argument("--k-neighbors", type=int, default=10)
    p_vf.add_argument("--iqr-factor", type=float, default=1.5)
    p_vf.add_argument("--scale", type=float, default=None)
    p_vf.add_argument("--fps", type=float, default=24.0)
    p_vf.set_defaults(func=_cmd_vectorfield)

    p_ts = sub.add_parser("timeseries", help="Macro people-flow synthetic benchmark & causality")
    p_ts.add_argument("-o", "--outdir", default="output", help="Output directory")
    p_ts.add_argument("--days", type=int, default=120)
    p_ts.add_argument("--obs-steps", type=int, default=18)
    p_ts.add_argument("--metric", choices=["euclidean", "kl"], default="euclidean")
    p_ts.add_argument("--seed", type=int, default=42)
    p_ts.set_defaults(func=_cmd_timeseries)

    p_prj = sub.add_parser("project", help="Project camera detections to ground coordinates")
    p_prj.add_argument("-i", "--input", required=True, help="Raw bbox detection CSV")
    p_prj.add_argument("-o", "--output", required=True, help="Projected output CSV")
    p_prj.add_argument(
        "--src-quad",
        type=float,
        nargs=8,
        required=True,
        metavar=("X1", "Y1", "X2", "Y2", "X3", "Y3", "X4", "Y4"),
        help="4 calibration corners in image coordinates",
    )
    p_prj.add_argument("--width", type=float, default=1000.0)
    p_prj.add_argument("--height", type=float, default=1600.0)
    p_prj.set_defaults(func=_cmd_project)

    p_srv = sub.add_parser("serve", help="Serve the interactive GitHub Pages web demo locally")
    p_srv.add_argument("-p", "--port", type=int, default=8000)
    p_srv.add_argument("--no-browser", action="store_true")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

"""Comprehensive test suite for the unified `nigiwai` package and data privacy policy."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

import nigiwai as ng

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data"


def test_data_privacy_no_private_files() -> None:
    """Verify that NO private Kawabata/Hiyoshi/ReID real data or images exist in the public repo."""
    forbidden_tokens = (
        "kawabata",
        "hiyoshi",
        "reid22may",
        "all_upto2021mar",
        "alldata.csv",
        "covid_cases_upto2021mar",
        "nov03.png",
        "nov04.png",
        "kde_n10_euc",
    )
    for p in REPO_ROOT.rglob("*"):
        if ".git" in p.parts:
            continue
        low = p.name.lower()
        for tok in forbidden_tokens:
            assert tok not in low, f"Forbidden non-public file detected in repo: {p}"


def test_kinematics_distinguishes_shopping_from_passing() -> None:
    """IEEE Access 2021 Table 1 / Fig. 9: shopping_100 must beat passing_700 under Nigiwai,
    whereas density baseline (W_v = inf) ranks passing_700 higher due to crowd count."""
    shop = ng.load_vadere(DATA_DIR / "vadere" / "shopping_100.txt", scale=10.0, frame_step=0.5)
    pas = ng.load_vadere(DATA_DIR / "vadere" / "passing_700.txt", scale=10.0, frame_step=0.5)
    roi = ng.make_roi_grid((300.0, 500.0), nx=24, ny=40)

    params = ng.KinematicsParams(w_d=4.0, w_v=0.01, alpha=0.9, beta=0.9)
    res_shop = ng.compute_kinematic_nigiwai(shop, params, roi_xy=roi, eval_slice=(200, 300))
    res_pas = ng.compute_kinematic_nigiwai(pas, params, roi_xy=roi, eval_slice=(200, 300))

    assert res_shop.global_ped_score > res_pas.global_ped_score
    assert res_shop.global_roi_score is not None and res_pas.global_roi_score is not None
    assert res_shop.global_roi_score > res_pas.global_roi_score

    # Density baseline (W_v = inf) scales with pedestrian count instead of activity
    den_shop = ng.compute_density_baseline(shop, params, roi_xy=roi, eval_slice=(200, 300))
    den_pas = ng.compute_density_baseline(pas, params, roi_xy=roi, eval_slice=(200, 300))
    assert den_pas.global_ped_score > den_shop.global_ped_score


def test_online_tracker_matches_batch_kinematics() -> None:
    """OnlineKinematicTracker must produce identical frame totals to batch compute_kinematic_nigiwai."""
    traj = ng.load_vadere(DATA_DIR / "vadere" / "2Ped.txt", scale=1.0, frame_step=1.0)
    params = ng.KinematicsParams(w_d=4.0, w_v=0.05, alpha=0.8, beta=0.8, gamma=0.9)
    batch = ng.compute_kinematic_nigiwai(traj, params)

    tracker = ng.OnlineKinematicTracker(params)
    online_ped_scores = []
    for fr in range(traj.n_frames):
        present = np.where(np.isfinite(traj.x[:, fr]) & np.isfinite(traj.y[:, fr]))[0]
        xy = np.column_stack([traj.x[present, fr], traj.y[present, fr]])
        tracker.update(present, xy, dt=traj.dt)
        online_ped_scores.append(np.sqrt(max(0.0, tracker.frame_total_history[-1])))

    np.testing.assert_allclose(online_ped_scores, batch.frame_ped_score, rtol=1e-10, atol=1e-10)


def test_embedded_roi_and_tracking_error_robustness() -> None:
    """Legacy -1 ROI rows are extracted cleanly and mis-tracking keeps scores bounded."""
    traj = ng.load_vadere(DATA_DIR / "vadere" / "twoShops_btw_ROI.txt", scale=1.0)
    assert traj.roi_xy is not None and len(traj.roi_xy) == 3

    noisy = ng.simulate_tracking_errors(traj, dropout_rate=0.1, n_id_switches=1, rng=123)
    assert noisy.n_agents >= traj.n_agents
    res_clean = ng.compute_kinematic_nigiwai(traj)
    res_noisy = ng.compute_kinematic_nigiwai(noisy)
    assert res_clean.global_roi_score is not None and res_noisy.global_roi_score is not None
    assert res_noisy.global_roi_score > 0.0


def test_mot16_csv_loader_and_vector_field() -> None:
    """MOT16-04 public CSV loads cleanly on pandas 3.0 and fits sparse Gaussian RBF curl/div."""
    traj = ng.load_tracking_csv(DATA_DIR / "mot16" / "MOT16-04.csv", scale=0.01, frame_skip=4)
    assert traj.n_agents > 20
    assert traj.image_bbox is not None

    vf = ng.vector_field_from_trajectory(
        traj,
        frame=50,
        kernel_const=1.0,
        n_centers=20,
        k_neighbors=8,
        grid_shape=(25, 25),
    )
    assert vf.curl.shape == (25, 25)
    assert vf.divergence.shape == (25, 25)
    assert np.all(np.isfinite(vf.curl))
    assert np.all(np.isfinite(vf.divergence))


def test_randomness_increases_with_shopper_ratio() -> None:
    """JP 7099771 Fig. 4: Velocity-Randomness Nigiwai increases monotonically from 0% to 100% shoppers."""
    ratio_dir = DATA_DIR / "vadere" / "ratio_twoway"
    t0 = ng.load_vadere(ratio_dir / "ratio_000.txt.gz", end_frame=250, frame_step=2.0)
    t50 = ng.load_vadere(ratio_dir / "ratio_050.txt.gz", end_frame=250, frame_step=2.0)
    t100 = ng.load_vadere(ratio_dir / "ratio_100.txt.gz", end_frame=250, frame_step=2.0)

    p = ng.RandomnessParams(
        window=8,
        weight_r1_each=0.0,
        weight_r1_all=0.0,
        weight_all=0.5,
        weight_entropy=0.4,
        y_bounds=(5.0, 45.0),
    )
    s0 = float(np.mean(ng.compute_randomness_nigiwai(t0, p).nigiwai[10:]))
    s50 = float(np.mean(ng.compute_randomness_nigiwai(t50, p).nigiwai[10:]))
    s100 = float(np.mean(ng.compute_randomness_nigiwai(t100, p).nigiwai[10:]))
    assert s0 < s50 < s100


def test_homography_projection_accuracy() -> None:
    """Pure-NumPy homography exactly maps the 4 calibration corners and projects footpoints."""
    src_quad = np.array([[198.0, 675.0], [754.0, 379.0], [405.0, 1550.0], [1470.0, 523.0]])
    df = pd.DataFrame(
        {
            "frame_id": [1, 1, 2],
            "track_id": [10, 10, 10],  # duplicate (1, 10) should be dropped
            "x": [188.0, 188.0, 744.0],
            "y": [625.0, 625.0, 329.0],
            "w": [20.0, 20.0, 20.0],
            "h": [50.0, 50.0, 50.0],
        }
    )
    proj = ng.project_camera_detections(df, src_quad, dst_size=(1000.0, 1600.0), clip_bounds=False)
    assert len(proj) == 2
    np.testing.assert_allclose(proj.loc[0, ["Xt", "Yt"]].to_numpy(dtype=float), [0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(proj.loc[1, ["Xt", "Yt"]].to_numpy(dtype=float), [1000.0, 0.0], atol=1e-6)


def test_timeseries_smoothing_forecast_anomaly_and_causality() -> None:
    """Macro people-flow synthetic benchmark runs smoothing, forecasting, LOF anomaly, and Granger causality."""
    daily_df, intraday = ng.generate_synthetic_macro_flow(n_days=90, seed=7)

    # Smoothing methods
    for method in ("kde", "savgol", "fft", "hanning", "gmm_curvefit", "gmm_mle"):
        sm = ng.smooth_daily_curve(intraday[0], method=method, bandwidth=5.0, n_components=2)
        assert len(sm) == 144 and np.all(np.isfinite(sm))

    # Forecasting on normal (non-anomaly) days from morning window 07:00-10:00 (18 bins)
    normal_curves = intraday[~daily_df["is_injected_anomaly"].to_numpy()]
    fc = ng.forecast_daily_curves(normal_curves[:60], normal_curves[60:], obs_steps=18, regressor="forest")
    assert fc.r2_val > 0.60

    # Anomaly embedding (both PCA and symmetric-KL MDS)
    emb_pca = ng.embed_and_detect_anomalies(intraday, metric="euclidean")
    emb_kl = ng.embed_and_detect_anomalies(intraday[:30], metric="kl")
    assert emb_pca.coordinates.shape == (90, 3)
    assert emb_kl.coordinates.shape == (30, 3)
    injected = set(np.where(daily_df["is_injected_anomaly"])[0])
    assert len(injected & set(emb_pca.outlier_indices.tolist())) >= 2

    # Bidirectional Granger causality: exogenous_index leads flow_in at lag 2, not vice versa
    caus = ng.var_granger_causality(
        daily_df["exogenous_index"].to_numpy(),
        daily_df["flow_in"].to_numpy(),
        max_lag=4,
    )
    lag2 = caus.lag_tests[1]
    assert lag2.p_x_to_y < 0.01
    assert lag2.p_y_to_x > lag2.p_x_to_y

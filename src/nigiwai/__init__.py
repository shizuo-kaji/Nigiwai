"""Nigiwai: Measuring Bustle and Crowd Dynamics from Pedestrian Movement.

Unified research package combining:
1. Pairwise Kinematic Nigiwai (Abdelwahab, Kaji et al., IEEE Access 2021; JP 7050356 B1)
2. Velocity-Randomness Nigiwai via Circular Statistics & Speed Entropy (JP 7099771 B1)
3. Sparse Gaussian RBF Velocity Vector Field Interpolation (Curl & Divergence)
4. Macro People-Flow Time-Series Smoothing, Forecasting, Anomaly Detection & Granger Causality
"""
from __future__ import annotations

from .io import (
    apply_homography,
    compute_homography,
    load_tracking_csv,
    load_vadere,
    project_camera_detections,
)
from .kinematics import (
    KinematicsParams,
    KinematicsResult,
    OnlineKinematicTracker,
    compute_density_baseline,
    compute_kinematic_nigiwai,
    simulate_tracking_errors,
)
from .randomness import (
    RandomnessParams,
    RandomnessResult,
    circular_moment,
    compute_randomness_nigiwai,
    compute_velocities,
    normalized_speed_entropy,
)
from .timeseries import (
    CausalityLagTest,
    CausalityResult,
    EmbeddingResult,
    ForecastResult,
    adf_stationarity_test,
    embed_and_detect_anomalies,
    forecast_daily_curves,
    generate_synthetic_macro_flow,
    gmm_curve,
    smooth_daily_curve,
    var_granger_causality,
)
from .types import TrajectoryData, make_roi_grid
from .vectorfield import (
    VectorFieldResult,
    fit_rbf_vector_field,
    iqr_inlier_mask,
    vector_field_from_trajectory,
)

__version__ = "2.0.0"

__all__ = [
    "__version__",
    "TrajectoryData",
    "make_roi_grid",
    "load_vadere",
    "load_tracking_csv",
    "compute_homography",
    "apply_homography",
    "project_camera_detections",
    "KinematicsParams",
    "KinematicsResult",
    "OnlineKinematicTracker",
    "compute_kinematic_nigiwai",
    "compute_density_baseline",
    "simulate_tracking_errors",
    "RandomnessParams",
    "RandomnessResult",
    "circular_moment",
    "compute_velocities",
    "normalized_speed_entropy",
    "compute_randomness_nigiwai",
    "VectorFieldResult",
    "iqr_inlier_mask",
    "fit_rbf_vector_field",
    "vector_field_from_trajectory",
    "ForecastResult",
    "EmbeddingResult",
    "CausalityLagTest",
    "CausalityResult",
    "gmm_curve",
    "smooth_daily_curve",
    "forecast_daily_curves",
    "embed_and_detect_anomalies",
    "adf_stationarity_test",
    "var_granger_causality",
    "generate_synthetic_macro_flow",
]

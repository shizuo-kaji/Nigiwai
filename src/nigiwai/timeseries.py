"""Macro People-Flow Time-Series Analysis (smoothing, forecasting, anomaly clustering, causality).

Consolidates and modernizes the algorithms from ``PeopleFlow`` while strictly excluding any
private real-world datasets and providing a realistic synthetic benchmark generator:
- Daily count curve smoothing & decomposition: KDE, GMM (EM & curve-fit), Savitzky-Golay, FFT, Kernels
- Early-day full-day curve forecasting: Lasso, Random Forest, Gaussian Process (+ GMM reconstruction)
- Multi-day profile embedding & outlier detection: PCA / Symmetric-KL MDS + Local Outlier Factor
- Stationarity & Granger causality: Pure-NumPy/SciPy Augmented Dickey-Fuller & VAR(p) F-tests
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.signal import savgol_filter
from scipy.stats import entropy as kl_entropy, f as f_dist, norm as norm_dist


@dataclass(slots=True)
class ForecastResult:
    """Predictions and evaluation metrics for early-day curve forecasting."""

    train_pred: np.ndarray
    val_pred: np.ndarray
    train_smooth: np.ndarray
    val_smooth: np.ndarray
    mse_train: float
    mse_val: float
    r2_train: float
    r2_val: float


@dataclass(slots=True)
class EmbeddingResult:
    """2D/kD day-profile embedding and Local Outlier Factor anomaly flags."""

    coordinates: np.ndarray
    anomaly_labels: np.ndarray
    outlier_indices: np.ndarray


@dataclass(slots=True)
class CausalityLagTest:
    """Bidirectional Granger causality F-test at a given VAR lag."""

    lag: int
    f_x_to_y: float
    p_x_to_y: float
    f_y_to_x: float
    p_y_to_x: float


@dataclass(slots=True)
class CausalityResult:
    """Stationarity, VAR order selection, and bidirectional Granger causality summary."""

    adf_stat_x: float
    adf_pvalue_x: float
    adf_stat_y: float
    adf_pvalue_y: float
    selected_lag_aic: int
    selected_lag_bic: int
    lag_tests: list[CausalityLagTest]


def gmm_curve(x: np.ndarray, *params: float) -> np.ndarray:
    """Unnormalized Gaussian mixture curve ``sum_k amp_k * exp(-((x - mu_k)/sigma_k)^2)``."""
    p = np.asarray(params, dtype=np.float64)
    amps = p[0::3]
    means = p[1::3]
    stds = np.maximum(np.abs(p[2::3]), 1e-6)
    return np.sum(amps[None, :] * np.exp(-(((x[:, None] - means[None, :]) / stds[None, :]) ** 2)), axis=1)


def _gaussian_kde_1d(counts: np.ndarray, n_out: int, bandwidth: float = 3.0) -> np.ndarray:
    """Exact weighted 1D Gaussian KDE evaluation without expanding count histograms into huge lists."""
    y = np.maximum(np.asarray(counts, dtype=np.float64), 0.0)
    total = float(np.sum(y))
    if total <= 0.0:
        return np.zeros(n_out, dtype=np.float64)
    grid_src = np.arange(len(y), dtype=np.float64)
    grid_eval = np.linspace(0.0, float(len(y) - 1), n_out)
    bw = max(float(bandwidth), 1e-3)
    diff = (grid_eval[:, None] - grid_src[None, :]) / bw
    kern = np.exp(-0.5 * diff**2) / (np.sqrt(2.0 * np.pi) * bw)
    return kern @ y


def smooth_daily_curve(
    counts: np.ndarray,
    *,
    method: str = "kde",
    n_out: int | None = None,
    n_components: int = 2,
    bandwidth: float = 3.0,
) -> np.ndarray:
    """Smooth or fit a 1D daily pedestrian count profile.

    Supported methods: ``"kde"``, ``"gmm_mle"``, ``"gmm_curvefit"``, ``"savgol"``, ``"fft"``,
    ``"flat"``, ``"hanning"``, ``"hamming"``, ``"bartlett"``, ``"blackman"``.
    """
    y = np.asarray(counts, dtype=np.float64)
    n = len(y)
    m_out = n if n_out is None else int(n_out)

    if method == "kde":
        return _gaussian_kde_1d(y, m_out, bandwidth=bandwidth)

    if method == "savgol":
        win = max(5, int(round(bandwidth)) | 1)
        win = min(win, n if n % 2 == 1 else n - 1)
        poly = min(3, win - 1)
        sm = savgol_filter(y, window_length=win, polyorder=poly)
        if m_out != n:
            sm = np.interp(np.linspace(0, n - 1, m_out), np.arange(n), sm)
        return sm

    if method == "fft":
        spec = np.fft.rfft(y)
        k_keep = max(1, int(n_components))
        spec[k_keep + 1 :] = 0.0
        sm = np.fft.irfft(spec, n=n)
        if m_out != n:
            sm = np.interp(np.linspace(0, n - 1, m_out), np.arange(n), sm)
        return sm

    if method == "gmm_curvefit":
        x = np.arange(n, dtype=np.float64)
        ymax = max(float(np.max(y)), 1.0)
        k = max(1, int(n_components))
        p0 = []
        lo_b = []
        hi_b = []
        for idx in range(k):
            p0.extend([0.5 * ymax, (idx + 1) * n / (k + 1), max(2.0, n / (3.0 * k))])
            lo_b.extend([0.0, 0.0, 1.0])
            hi_b.extend([2.0 * ymax, float(n), float(n)])
        popt, _ = curve_fit(gmm_curve, x, y, p0=p0, bounds=(lo_b, hi_b), maxfev=50000)
        x_eval = np.linspace(0.0, float(n - 1), m_out)
        return gmm_curve(x_eval, *popt)

    if method == "gmm_mle":
        from sklearn.mixture import GaussianMixture

        y_int = np.maximum(np.rint(y).astype(np.int64), 0)
        if int(np.sum(y_int)) < max(2, n_components):
            return _gaussian_kde_1d(y, m_out, bandwidth=bandwidth)
        samples = np.repeat(np.arange(n, dtype=np.float64), y_int).reshape(-1, 1)
        gm = GaussianMixture(n_components=max(1, int(n_components)), random_state=0).fit(samples)
        x_eval = np.linspace(0.0, float(n - 1), m_out).reshape(-1, 1)
        return float(np.sum(y)) * np.exp(gm.score_samples(x_eval))

    if method in {"flat", "hanning", "hamming", "bartlett", "blackman"}:
        b = max(3, int(round(bandwidth)))
        b = min(b, n)
        w = np.ones(b, dtype=np.float64) if method == "flat" else getattr(np, method)(b)
        w = w / np.sum(w)
        padded = np.r_[y[b - 1 : 0 : -1], y, y[-2 : -b - 1 : -1]]
        conv = np.convolve(w, padded, mode="valid")
        x_src = np.linspace(0.0, float(n - 1), len(conv))
        x_eval = np.linspace(0.0, float(n - 1), m_out)
        return np.interp(x_eval, x_src, conv)

    raise ValueError(f"Unknown smoothing method: {method!r}")


def forecast_daily_curves(
    train_curves: np.ndarray,
    val_curves: np.ndarray,
    *,
    time_window: tuple[int, int] | None = (42, 144),
    obs_steps: int = 18,
    regressor: str = "forest",
    bandwidth: float = 3.0,
    random_state: int = 0,
) -> ForecastResult:
    """Predict full-day smoothed people-flow profiles from early-day observations ``[:obs_steps]``.

    By default ``time_window=(42, 144)`` selects active daytime 10-minute bins (07:00–24:00),
    matching the original ``gmm_predict.py`` formulation so ``obs_steps=18`` observes 07:00–10:00.
    """
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor, kernels
    from sklearn.linear_model import Lasso
    from sklearn.metrics import mean_squared_error, r2_score

    tr = np.asarray(train_curves, dtype=np.float64)
    va = np.asarray(val_curves, dtype=np.float64)
    if time_window is not None:
        w0, w1 = max(0, int(time_window[0])), min(tr.shape[1], int(time_window[1]))
        if w1 - w0 > 4:
            tr = tr[:, w0:w1]
            va = va[:, w0:w1]
    n_len = tr.shape[1]
    k_obs = min(max(3, int(obs_steps)), n_len - 1)

    x_tr = np.array([_gaussian_kde_1d(row[:k_obs], k_obs, bandwidth=bandwidth) for row in tr])
    y_tr = np.array([_gaussian_kde_1d(row, n_len, bandwidth=bandwidth) for row in tr])
    x_va = np.array([_gaussian_kde_1d(row[:k_obs], k_obs, bandwidth=bandwidth) for row in va])
    y_va = np.array([_gaussian_kde_1d(row, n_len, bandwidth=bandwidth) for row in va])

    if regressor == "lasso":
        model = Lasso(alpha=1.0, max_iter=10000, random_state=random_state)
    elif regressor == "forest":
        model = RandomForestRegressor(n_estimators=200, random_state=random_state)
    elif regressor == "gp":
        kern = kernels.RBF() + kernels.ConstantKernel() + kernels.WhiteKernel()
        model = GaussianProcessRegressor(
            kernel=kern,
            n_restarts_optimizer=5,
            normalize_y=True,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown regressor: {regressor!r}")

    model.fit(x_tr, y_tr)
    pred_tr = np.maximum(model.predict(x_tr), 0.0)
    pred_va = np.maximum(model.predict(x_va), 0.0)

    return ForecastResult(
        train_pred=pred_tr,
        val_pred=pred_va,
        train_smooth=y_tr,
        val_smooth=y_va,
        mse_train=float(mean_squared_error(y_tr, pred_tr)),
        mse_val=float(mean_squared_error(y_va, pred_va)),
        r2_train=float(r2_score(y_tr, pred_tr)),
        r2_val=float(r2_score(y_va, pred_va)),
    )


def embed_and_detect_anomalies(
    daily_curves: np.ndarray,
    *,
    metric: str = "euclidean",
    n_components: int = 2,
    lof_neighbors: int = 15,
    include_total_axis: bool = True,
    random_state: int = 0,
) -> EmbeddingResult:
    """Embed daily normalized shape profiles via PCA or Symmetric-KL MDS and detect LOF outliers."""
    from sklearn.decomposition import PCA
    from sklearn.manifold import MDS
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.preprocessing import StandardScaler

    curves = np.maximum(np.asarray(daily_curves, dtype=np.float64), 0.0)
    totals = np.sum(curves, axis=1)
    safe_totals = np.where(totals > 0, totals, 1.0)[:, None]
    normed = curves / safe_totals + 1e-9
    normed /= np.sum(normed, axis=1, keepdims=True)

    if metric == "euclidean":
        shape_emb = PCA(n_components=n_components, random_state=random_state).fit_transform(normed)
    elif metric.lower() == "kl":
        n_days = len(normed)
        dist_mat = np.zeros((n_days, n_days), dtype=np.float64)
        for i in range(n_days):
            for j in range(i + 1, n_days):
                sym_kl = float(kl_entropy(normed[i], normed[j]) + kl_entropy(normed[j], normed[i]))
                dist_mat[i, j] = sym_kl
                dist_mat[j, i] = sym_kl
        # Handle scikit-learn 1.3..1.8+ parameter naming for precomputed MDS
        try:
            mds = MDS(
                n_components=n_components,
                metric="precomputed",
                random_state=random_state,
                normalized_stress="auto",
            )
            # Test whether this sklearn version uses `metric="precomputed"` or `dissimilarity="precomputed"`
            shape_emb = mds.fit_transform(dist_mat)
        except (TypeError, ValueError):
            mds = MDS(
                n_components=n_components,
                dissimilarity="precomputed",
                random_state=random_state,
            )
            shape_emb = mds.fit_transform(dist_mat)
    else:
        raise ValueError(f"Unknown metric {metric!r}; expected 'euclidean' or 'kl'")

    if include_total_axis:
        coords = np.column_stack([totals, shape_emb])
    else:
        coords = shape_emb

    scaled_for_lof = StandardScaler().fit_transform(coords)
    k_nb = min(max(3, int(lof_neighbors)), max(3, len(coords) - 1))
    lof = LocalOutlierFactor(n_neighbors=k_nb)
    labels = lof.fit_predict(scaled_for_lof)
    outliers = np.where(labels == -1)[0]

    return EmbeddingResult(
        coordinates=coords,
        anomaly_labels=labels,
        outlier_indices=outliers,
    )


def adf_stationarity_test(series: np.ndarray, max_lag: int | None = None) -> tuple[float, float]:
    """Augmented Dickey-Fuller unit-root test ``(adf_t_stat, approx_p_value)`` with constant drift.

    Pure-NumPy/SciPy OLS implementation using MacKinnon (1994, 2010) response-surface quantiles
    for the constant-only specification so ``statsmodels`` is not required.
    """
    y = np.asarray(series, dtype=np.float64)
    y = y[np.isfinite(y)]
    n = len(y)
    if n < 12:
        raise ValueError("Series must have at least 12 observations for ADF testing.")

    dy = np.diff(y)
    if max_lag is None:
        p = max(1, int(np.floor(12.0 * ((n / 100.0) ** 0.25))))
        p = min(p, (n - 4) // 3)
    else:
        p = max(0, int(max_lag))

    # Regression: dy_t = alpha + gamma * y_{t-1} + sum_{i=1}^p beta_i * dy_{t-i} + e_t
    t_eff = len(dy) - p
    target = dy[p:]
    cols = [np.ones(t_eff, dtype=np.float64), y[p : p + t_eff]]
    for lag in range(1, p + 1):
        cols.append(dy[p - lag : p - lag + t_eff])
    X = np.column_stack(cols)

    beta, _, _, _ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    dof = max(1, t_eff - X.shape[1])
    s2 = float(resid @ resid) / dof
    cov = s2 * np.linalg.pinv(X.T @ X)
    se_gamma = float(np.sqrt(max(cov[1, 1], 1e-18)))
    t_stat = float(beta[1] / se_gamma)

    # MacKinnon approximate p-value interpolation for constant-only ADF distribution
    # Asymptotic critical values: 1%: -3.43, 5%: -2.86, 10%: -2.57, 50%: -1.57, 90%: -0.44, 99%: 0.60
    tau_grid = np.array([-4.5, -3.43, -2.86, -2.57, -1.95, -1.57, -0.44, 0.60, 2.0])
    p_grid = np.array([0.0002, 0.01, 0.05, 0.10, 0.31, 0.50, 0.90, 0.99, 0.999])
    if t_stat <= tau_grid[0]:
        pval = float(norm_dist.cdf(t_stat + 1.2))
    elif t_stat >= tau_grid[-1]:
        pval = 0.999
    else:
        pval = float(np.interp(t_stat, tau_grid, p_grid))
    return t_stat, float(np.clip(pval, 1e-6, 0.9999))


def var_granger_causality(
    series_x: np.ndarray,
    series_y: np.ndarray,
    *,
    max_lag: int = 10,
    first_difference: bool = True,
) -> CausalityResult:
    """Test bidirectional Granger causality between ``series_x`` and ``series_y`` via VAR(p) OLS F-tests.

    Exact SSR F-test matching ``statsmodels.tsa.stattools.grangercausalitytests(..., ['ssr_ftest'])``
    plus multivariate VAR(p) AIC/BIC lag order selection.
    """
    sx = np.asarray(series_x, dtype=np.float64)
    sy = np.asarray(series_y, dtype=np.float64)
    valid = np.isfinite(sx) & np.isfinite(sy)
    sx, sy = sx[valid], sy[valid]

    if first_difference:
        sx = np.diff(sx)
        sy = np.diff(sy)

    # Standardize scale for numerical conditioning (invariant for F-statistics)
    sx = (sx - np.mean(sx)) / max(float(np.std(sx)), 1e-12)
    sy = (sy - np.mean(sy)) / max(float(np.std(sy)), 1e-12)

    adf_x, p_adf_x = adf_stationarity_test(sx, max_lag=min(4, max_lag))
    adf_y, p_adf_y = adf_stationarity_test(sy, max_lag=min(4, max_lag))

    n = len(sx)
    p_max = min(max(1, int(max_lag)), (n - 5) // 3)
    Y_all = np.column_stack([sx, sy])

    best_aic = (np.inf, 1)
    best_bic = (np.inf, 1)
    lag_tests: list[CausalityLagTest] = []

    for p in range(1, p_max + 1):
        t_eff = n - p
        yx_target = Y_all[p:]  # (t_eff, 2)

        # Build restricted and unrestricted design matrices
        x_lags = np.column_stack([sx[p - k : n - k] for k in range(1, p + 1)])
        y_lags = np.column_stack([sy[p - k : n - k] for k in range(1, p + 1)])
        ones = np.ones((t_eff, 1), dtype=np.float64)

        Z_full = np.hstack([ones, x_lags, y_lags])  # (t_eff, 2p + 1)
        Z_x_only = np.hstack([ones, x_lags])
        Z_y_only = np.hstack([ones, y_lags])

        # Unrestricted VAR(p) fit
        B_full, _, _, _ = np.linalg.lstsq(Z_full, yx_target, rcond=None)
        E_full = yx_target - Z_full @ B_full
        sigma_u = (E_full.T @ E_full) / t_eff
        det_sigma = max(float(np.linalg.det(sigma_u)), 1e-24)
        k_vars = 2
        aic = float(np.log(det_sigma) + (2.0 * p * (k_vars**2)) / t_eff)
        bic = float(np.log(det_sigma) + (np.log(t_eff) * p * (k_vars**2)) / t_eff)
        if aic < best_aic[0]:
            best_aic = (aic, p)
        if bic < best_bic[0]:
            best_bic = (bic, p)

        dof_u = max(1, t_eff - (2 * p + 1))

        # Test x -> y (does x_lags improve prediction of sy over y_lags?)
        b_yr, _, _, _ = np.linalg.lstsq(Z_y_only, sy[p:], rcond=None)
        rss_y_rest = float(np.sum((sy[p:] - Z_y_only @ b_yr) ** 2))
        rss_y_unrest = float(np.sum(E_full[:, 1] ** 2))
        f_xy = max(0.0, ((rss_y_rest - rss_y_unrest) / p) / max(rss_y_unrest / dof_u, 1e-18))
        p_xy = float(f_dist.sf(f_xy, p, dof_u))

        # Test y -> x (does y_lags improve prediction of sx over x_lags?)
        b_xr, _, _, _ = np.linalg.lstsq(Z_x_only, sx[p:], rcond=None)
        rss_x_rest = float(np.sum((sx[p:] - Z_x_only @ b_xr) ** 2))
        rss_x_unrest = float(np.sum(E_full[:, 0] ** 2))
        f_yx = max(0.0, ((rss_x_rest - rss_x_unrest) / p) / max(rss_x_unrest / dof_u, 1e-18))
        p_yx = float(f_dist.sf(f_yx, p, dof_u))

        lag_tests.append(
            CausalityLagTest(
                lag=p,
                f_x_to_y=float(f_xy),
                p_x_to_y=p_xy,
                f_y_to_x=float(f_yx),
                p_y_to_x=p_yx,
            )
        )

    return CausalityResult(
        adf_stat_x=adf_x,
        adf_pvalue_x=p_adf_x,
        adf_stat_y=adf_y,
        adf_pvalue_y=p_adf_y,
        selected_lag_aic=best_aic[1],
        selected_lag_bic=best_bic[1],
        lag_tests=lag_tests,
    )


def generate_synthetic_macro_flow(
    n_days: int = 120,
    start_date: str = "2024-04-01",
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate a 100% synthetic multi-month pedestrian flow benchmark (zero real/private data).

    Features:
    - 144 ten-minute bins per day (00:00 to 23:50)
    - Realistic weekday bimodal commuter + evening shopping curves
    - Saturday & Sunday/holiday broad midday shopping curves
    - 4 injected festival / storm anomaly days detectable by LOF
    - Synthetic exogenous advisory wave ``exogenous_index`` leading daily footfall by 2 days
      so bidirectional Granger causality recovery can be verified quantitatively.

    Returns
    -------
    daily_df : pd.DataFrame
        Columns: ``date, day_type, is_injected_anomaly, exogenous_index, flow_in, flow_out, flow_stay``
    intraday_matrix : np.ndarray
        Integer count matrix of shape ``(n_days, 144)`` for ``flow_in``.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start_date, periods=n_days, freq="D")
    t_bins = np.arange(144, dtype=np.float64)  # 10-min intervals: 54=09:00, 75=12:30, 108=18:00

    # Smooth exogenous wave (e.g., synthetic weather/advisory index) with AR(2) dynamics
    exo = np.zeros(n_days + 5, dtype=np.float64)
    shocks = rng.normal(0.0, 0.8, size=n_days + 5)
    for d in range(2, n_days + 5):
        exo[d] = 0.72 * exo[d - 1] - 0.15 * exo[d - 2] + shocks[d]
    exo_series = 50.0 + 15.0 * np.sin(np.linspace(0, 2.5 * np.pi, n_days)) + 8.0 * exo[2 : n_days + 2]
    exo_series = np.maximum(exo_series, 5.0)

    # Anomaly days: 2 street festivals (late-night spike), 2 severe weather closures
    festival_days = {24, 73}
    storm_days = {48, 96}

    intraday = np.zeros((n_days, 144), dtype=np.int64)
    day_types: list[str] = []
    anom_flags: list[bool] = []
    totals_in: list[int] = []
    totals_out: list[int] = []
    totals_stay: list[int] = []

    for idx, dt_val in enumerate(dates):
        wd = dt_val.weekday()
        if wd == 6:
            dtype = "sunday"
        elif wd == 5:
            dtype = "saturday"
        else:
            dtype = "weekday"

        # Lagged causal effect from exogenous_index 2 days prior (clear macro footfall response)
        lag_exo = exo_series[max(0, idx - 2)]
        causal_mult = float(np.clip(1.85 - 0.017 * lag_exo, 0.45, 1.75))

        if dtype == "weekday":
            # Morning commute (08:30 -> bin 51), lunch (12:30 -> bin 75), evening shopping (18:10 -> bin 109)
            base_curve = (
                28.0 * np.exp(-0.5 * ((t_bins - 51.0) / 5.5) ** 2)
                + 42.0 * np.exp(-0.5 * ((t_bins - 75.0) / 7.5) ** 2)
                + 64.0 * np.exp(-0.5 * ((t_bins - 109.0) / 9.5) ** 2)
                + 4.0
            )
        elif dtype == "saturday":
            base_curve = (
                82.0 * np.exp(-0.5 * ((t_bins - 86.0) / 16.0) ** 2)
                + 35.0 * np.exp(-0.5 * ((t_bins - 114.0) / 10.0) ** 2)
                + 5.0
            )
        else:
            base_curve = (
                78.0 * np.exp(-0.5 * ((t_bins - 82.0) / 15.0) ** 2)
                + 20.0 * np.exp(-0.5 * ((t_bins - 106.0) / 9.0) ** 2)
                + 4.0
            )

        # Quiet overnight hours (00:00 - 06:00)
        overnight_taper = 1.0 / (1.0 + np.exp(-(t_bins - 38.0) / 3.5))
        lam = base_curve * overnight_taper * causal_mult

        is_anom = False
        if idx in festival_days:
            # Unusual night-market surge around 20:30 (bin 123)
            lam = lam * 1.15 + 135.0 * np.exp(-0.5 * ((t_bins - 123.0) / 6.0) ** 2)
            is_anom = True
        elif idx in storm_days:
            # Afternoon shutdown after 13:00 (bin 78)
            shutdown = 1.0 - 0.85 / (1.0 + np.exp(-(t_bins - 78.0) / 3.0))
            lam = lam * 0.45 * shutdown
            is_anom = True

        counts = rng.poisson(np.maximum(lam, 0.2))
        intraday[idx] = counts
        c_in = int(np.sum(counts))
        c_out = int(round(c_in * rng.normal(0.98, 0.03)))
        c_stay = int(round(c_in * (0.42 if dtype != "weekday" else 0.28) * rng.normal(1.0, 0.05)))

        day_types.append(dtype)
        anom_flags.append(is_anom)
        totals_in.append(c_in)
        totals_out.append(max(0, c_out))
        totals_stay.append(max(0, c_stay))

    daily_df = pd.DataFrame(
        {
            "date": dates.strftime("%Y-%m-%d"),
            "day_type": day_types,
            "is_injected_anomaly": anom_flags,
            "exogenous_index": np.round(exo_series, 3),
            "flow_in": totals_in,
            "flow_out": totals_out,
            "flow_stay": totals_stay,
        }
    )
    return daily_df, intraday

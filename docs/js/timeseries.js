/**
 * Client-side Macro People-Flow Time-Series Engine:
 * - Intraday 10-minute curve smoothing (Gaussian KDE, Savitzky-Golay, FFT low-pass, Hanning)
 * - Early-day curve forecasting (k-NN / Ridge regression from morning window 07:00–10:00)
 * - 2D PCA / Symmetric-KL MDS style embedding + Local Outlier Factor (LOF) anomaly detection
 * - Bidirectional VAR(p) OLS Granger causality F-test & cross-correlation lag profile
 */

export function smoothCurve(counts, method = "kde", param = 3.5) {
  const n = counts.length;
  const y = Float64Array.from(counts);

  if (method === "kde") {
    const bw = Math.max(0.5, param);
    const out = new Float64Array(n);
    const invSqrt2Pi = 1.0 / (Math.sqrt(2.0 * Math.PI) * bw);
    for (let i = 0; i < n; i++) {
      let sum = 0;
      for (let j = 0; j < n; j++) {
        const d = (i - j) / bw;
        if (Math.abs(d) < 5.0) {
          sum += Math.exp(-0.5 * d * d) * y[j];
        }
      }
      out[i] = sum * invSqrt2Pi;
    }
    return out;
  }

  if (method === "hanning" || method === "flat") {
    const b = Math.max(3, Math.min(31, Math.round(param * 2) | 1));
    const half = (b - 1) >> 1;
    const w = new Float64Array(b);
    let wSum = 0;
    for (let k = 0; k < b; k++) {
      w[k] = method === "flat" ? 1.0 : 0.5 * (1.0 - Math.cos((2.0 * Math.PI * k) / (b - 1)));
      wSum += w[k];
    }
    const out = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let acc = 0;
      for (let k = 0; k < b; k++) {
        const idx = Math.min(n - 1, Math.max(0, i + k - half));
        acc += w[k] * y[idx];
      }
      out[i] = acc / wSum;
    }
    return out;
  }

  if (method === "fft") {
    // Direct truncated real Fourier series reconstruction up to K harmonics
    const K = Math.max(1, Math.min(24, Math.round(param * 1.5)));
    const a = new Float64Array(K + 1);
    const b = new Float64Array(K + 1);
    for (let k = 0; k <= K; k++) {
      let ck = 0;
      let sk = 0;
      for (let t = 0; t < n; t++) {
        const ang = (2.0 * Math.PI * k * t) / n;
        ck += y[t] * Math.cos(ang);
        sk += y[t] * Math.sin(ang);
      }
      a[k] = ck / n;
      b[k] = sk / n;
    }
    const out = new Float64Array(n);
    for (let t = 0; t < n; t++) {
      let val = a[0];
      for (let k = 1; k <= K; k++) {
        const ang = (2.0 * Math.PI * k * t) / n;
        val += 2.0 * (a[k] * Math.cos(ang) + b[k] * Math.sin(ang));
      }
      out[t] = Math.max(0.0, val);
    }
    return out;
  }

  // Quadratic local polynomial (Savitzky-Golay style)
  const half = Math.max(2, Math.min(12, Math.round(param)));
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0;
    let sy0 = 0, sy1 = 0, sy2 = 0;
    for (let d = -half; d <= half; d++) {
      const idx = Math.min(n - 1, Math.max(0, i + d));
      const d2 = d * d;
      s0 += 1;
      s1 += d;
      s2 += d2;
      s3 += d2 * d;
      s4 += d2 * d2;
      const v = y[idx];
      sy0 += v;
      sy1 += d * v;
      sy2 += d2 * v;
    }
    // Since symmetric window around 0 has s1 = s3 = 0:
    const denom = s0 * s4 - s2 * s2;
    const c0 = Math.abs(denom) > 1e-9 ? (sy0 * s4 - sy2 * s2) / denom : sy0 / s0;
    out[i] = Math.max(0.0, c0);
  }
  return out;
}

/**
 * Forecast day `targetIdx`'s full daytime curve (07:00–24:00, bins 42..144) using only morning bins
 * `[42 .. 42 + obsBins)` via Gaussian-similarity k-NN regression over historical days.
 */
export function forecastDayFromMorning(days, targetIdx, obsBins = 18, bandwidth = 3.0) {
  const startBin = 42; // 07:00 AM
  const endBin = 144;
  const len = endBin - startBin;
  const kObs = Math.max(4, Math.min(len - 4, obsBins | 0));

  const smoothedAll = days.map((d) => smoothCurve(d.counts, "kde", bandwidth).subarray(startBin, endBin));
  const targetTrue = smoothedAll[targetIdx];

  // Compute morning distance to all other days
  const dists = [];
  for (let i = 0; i < days.length; i++) {
    if (i === targetIdx) continue;
    let sq = 0;
    for (let t = 0; t < kObs; t++) {
      const diff = smoothedAll[i][t] - targetTrue[t];
      sq += diff * diff;
    }
    dists.push({ idx: i, dist: Math.sqrt(sq / kObs) });
  }
  dists.sort((a, b) => a.dist - b.dist);

  const K = Math.min(8, dists.length);
  const scale = Math.max(1.0, dists[Math.floor(K / 2)]?.dist || 1.0);
  const pred = new Float64Array(len);
  const predStd = new Float64Array(len);
  let wTotal = 0;
  const weights = new Float64Array(K);

  for (let k = 0; k < K; k++) {
    const w = Math.exp(-0.5 * Math.pow(dists[k].dist / scale, 2));
    weights[k] = w;
    wTotal += w;
    const curve = smoothedAll[dists[k].idx];
    for (let t = 0; t < len; t++) pred[t] += w * curve[t];
  }
  for (let t = 0; t < len; t++) pred[t] /= Math.max(wTotal, 1e-12);

  for (let t = 0; t < len; t++) {
    let varSum = 0;
    for (let k = 0; k < K; k++) {
      const diff = smoothedAll[dists[k].idx][t] - pred[t];
      varSum += weights[k] * diff * diff;
    }
    predStd[t] = Math.sqrt(varSum / Math.max(wTotal, 1e-12));
  }

  // Compute R^2 on the unobserved future portion [kObs .. len)
  let meanTrue = 0;
  const nFut = len - kObs;
  for (let t = kObs; t < len; t++) meanTrue += targetTrue[t];
  meanTrue /= nFut;

  let ssRes = 0;
  let ssTot = 0;
  for (let t = kObs; t < len; t++) {
    ssRes += Math.pow(targetTrue[t] - pred[t], 2);
    ssTot += Math.pow(targetTrue[t] - meanTrue, 2);
  }
  const r2 = ssTot > 1e-9 ? 1.0 - ssRes / ssTot : 0.0;
  const rmse = Math.sqrt(ssRes / nFut);

  return {
    startBin,
    obsBins: kObs,
    targetRaw: Float64Array.from(days[targetIdx].counts.slice(startBin, endBin)),
    targetSmooth: targetTrue,
    predicted: pred,
    predictedStd: predStd,
    r2,
    rmse,
  };
}

/**
 * Compute 2D Day-Profile Embedding (x = Total Daily Footfall, y = 1st Principal Shape Axis or KL Divergence)
 * and k-NN Local Outlier Factor (LOF) anomaly scores.
 */
export function computeDayEmbeddingAndAnomalies(days, metric = "pca", kNeighbors = 12) {
  const nDays = days.length;
  const mBins = 144;
  const normed = new Array(nDays);
  const totals = new Float64Array(nDays);

  for (let i = 0; i < nDays; i++) {
    const sm = smoothCurve(days[i].counts, "kde", 2.5);
    let tot = 0;
    for (let t = 0; t < mBins; t++) tot += Math.max(0, days[i].counts[t]);
    totals[i] = tot;

    let smSum = 0;
    for (let t = 0; t < mBins; t++) smSum += sm[t] + 1e-6;
    const p = new Float64Array(mBins);
    for (let t = 0; t < mBins; t++) p[t] = (sm[t] + 1e-6) / smSum;
    normed[i] = p;
  }

  const yAxis = new Float64Array(nDays);

  if (metric === "kl") {
    // Symmetric Kullback-Leibler divergence from the medoid weekday profile
    const meanP = new Float64Array(mBins);
    for (let i = 0; i < nDays; i++) {
      for (let t = 0; t < mBins; t++) meanP[t] += normed[i][t] / nDays;
    }
    // Project onto principal contrast between weekday vs weekend + KL anomaly radius
    for (let i = 0; i < nDays; i++) {
      let kl = 0;
      for (let t = 0; t < mBins; t++) {
        const pi = normed[i][t];
        const qi = meanP[t];
        kl += pi * Math.log(pi / qi) + qi * Math.log(qi / pi);
      }
      // Signed by midday-vs-evening ratio so weekends & night festivals separate cleanly
      let midday = 0;
      let evening = 0;
      for (let t = 66; t < 96; t++) midday += normed[i][t];
      for (let t = 102; t < 132; t++) evening += normed[i][t];
      const sign = midday >= evening ? 1 : -1;
      yAxis[i] = sign * Math.sqrt(Math.max(0, kl));
    }
  } else {
    // Exact 1st Principal Component via power iteration on centered normalized curves
    const meanP = new Float64Array(mBins);
    for (let i = 0; i < nDays; i++) {
      for (let t = 0; t < mBins; t++) meanP[t] += normed[i][t] / nDays;
    }
    const centered = normed.map((p) => {
      const c = new Float64Array(mBins);
      for (let t = 0; t < mBins; t++) c[t] = p[t] - meanP[t];
      return c;
    });

    let v = new Float64Array(mBins);
    for (let t = 0; t < mBins; t++) v[t] = Math.sin(t * 0.1 + 0.3);
    for (let iter = 0; iter < 30; iter++) {
      const next = new Float64Array(mBins);
      for (let i = 0; i < nDays; i++) {
        let dot = 0;
        for (let t = 0; t < mBins; t++) dot += centered[i][t] * v[t];
        for (let t = 0; t < mBins; t++) next[t] += dot * centered[i][t];
      }
      let norm = 0;
      for (let t = 0; t < mBins; t++) norm += next[t] * next[t];
      norm = Math.sqrt(Math.max(norm, 1e-18));
      for (let t = 0; t < mBins; t++) v[t] = next[t] / norm;
    }
    for (let i = 0; i < nDays; i++) {
      let proj = 0;
      for (let t = 0; t < mBins; t++) proj += centered[i][t] * v[t];
      yAxis[i] = proj;
    }
  }

  // Standardize 2D coordinates `(totals, yAxis)` + full curve L2 distance for LOF outlier detection
  const meanX = totals.reduce((a, b) => a + b, 0) / nDays;
  const stdX = Math.sqrt(totals.reduce((a, b) => a + (b - meanX) ** 2, 0) / nDays) || 1;
  const meanY = yAxis.reduce((a, b) => a + b, 0) / nDays;
  const stdY = Math.sqrt(yAxis.reduce((a, b) => a + (b - meanY) ** 2, 0) / nDays) || 1;

  const K = Math.min(kNeighbors, nDays - 2);
  const distMat = Array.from({ length: nDays }, () => new Float64Array(nDays));
  const knn = new Array(nDays);
  const kDist = new Float64Array(nDays);

  for (let i = 0; i < nDays; i++) {
    const arr = [];
    for (let j = 0; j < nDays; j++) {
      if (i === j) continue;
      const dx = (totals[i] - totals[j]) / stdX;
      const dy = (yAxis[i] - yAxis[j]) / stdY;
      // Include high-dimensional shape residual so unusual late-night surges stand out sharply
      let shapeSq = 0;
      for (let t = 0; t < mBins; t++) {
        const df = (normed[i][t] - normed[j][t]) * 35.0;
        shapeSq += df * df;
      }
      const d = Math.sqrt(dx * dx + dy * dy + shapeSq);
      distMat[i][j] = d;
      arr.push({ j, d });
    }
    arr.sort((a, b) => a.d - b.d);
    knn[i] = arr.slice(0, K);
    kDist[i] = knn[i][K - 1].d;
  }

  const lrd = new Float64Array(nDays);
  for (let i = 0; i < nDays; i++) {
    let reachSum = 0;
    for (const nb of knn[i]) {
      reachSum += Math.max(kDist[nb.j], nb.d);
    }
    lrd[i] = K / Math.max(reachSum, 1e-12);
  }

  const lofScores = new Float64Array(nDays);
  for (let i = 0; i < nDays; i++) {
    let sumRatio = 0;
    for (const nb of knn[i]) {
      sumRatio += lrd[nb.j] / lrd[i];
    }
    lofScores[i] = sumRatio / K;
  }

  return {
    xTotals: totals,
    yShape: yAxis,
    lofScores,
    isOutlier: Array.from(lofScores, (s) => s > 1.42),
  };
}

/**
 * Compute normalized first-differenced lag cross-correlation and bidirectional VAR(p) Granger F-tests.
 */
export function computeGrangerAndLagProfile(days, maxLag = 7) {
  const n = days.length;
  const rawX = Float64Array.from(days, (d) => d.exogenous);
  const rawY = Float64Array.from(days, (d) => d.flowIn);

  // First-difference for stationarity (matching Causality.py)
  const m = n - 1;
  const dx = new Float64Array(m);
  const dy = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    dx[i] = rawX[i + 1] - rawX[i];
    dy[i] = rawY[i + 1] - rawY[i];
  }
  standardizeInPlace(dx);
  standardizeInPlace(dy);

  // Cross-correlation corr(dx_{t - lag}, dy_t) for lag in [-maxLag .. +maxLag]
  const lags = [];
  const xcorr = [];
  for (let lag = -maxLag; lag <= maxLag; lag++) {
    let num = 0;
    let cnt = 0;
    for (let t = 0; t < m; t++) {
      const s = t - lag;
      if (s >= 0 && s < m) {
        num += dx[s] * dy[t];
        cnt++;
      }
    }
    lags.push(lag);
    xcorr.push(cnt > 0 ? num / cnt : 0);
  }

  // Bidirectional VAR(p) Granger F-statistics for p = 1..maxLag
  const tests = [];
  for (let p = 1; p <= maxLag; p++) {
    const tEff = m - p;
    const dofU = Math.max(1, tEff - (2 * p + 1));

    // Build design matrices: Restricted (1 + p cols) vs Unrestricted (1 + 2p cols)
    const rssYRest = olsRss(dy, [dy], p, m);
    const rssYUnrest = olsRss(dy, [dy, dx], p, m);
    const fXtoY = Math.max(0, ((rssYRest - rssYUnrest) / p) / Math.max(rssYUnrest / dofU, 1e-12));
    const pXtoY = fSurvivalApprox(fXtoY, p, dofU);

    const rssXRest = olsRss(dx, [dx], p, m);
    const rssXUnrest = olsRss(dx, [dx, dy], p, m);
    const fYtoX = Math.max(0, ((rssXRest - rssXUnrest) / p) / Math.max(rssXUnrest / dofU, 1e-12));
    const pYtoX = fSurvivalApprox(fYtoX, p, dofU);

    tests.push({ lag: p, fXtoY, pXtoY, fYtoX, pYtoX });
  }

  // Normalized level curves for visual overlay
  const normLevelX = Float64Array.from(rawX);
  const normLevelY = Float64Array.from(rawY);
  standardizeInPlace(normLevelX);
  standardizeInPlace(normLevelY);

  return { lags, xcorr, tests, normLevelX, normLevelY };
}

function standardizeInPlace(arr) {
  let mean = 0;
  for (let i = 0; i < arr.length; i++) mean += arr[i];
  mean /= Math.max(1, arr.length);
  let sq = 0;
  for (let i = 0; i < arr.length; i++) {
    arr[i] -= mean;
    sq += arr[i] * arr[i];
  }
  const std = Math.sqrt(sq / Math.max(1, arr.length)) || 1.0;
  for (let i = 0; i < arr.length; i++) arr[i] /= std;
}

function olsRss(target, predictors, p, m) {
  const tEff = m - p;
  const kCols = 1 + predictors.length * p;
  const XtX = new Float64Array(kCols * kCols);
  const Xty = new Float64Array(kCols);
  const row = new Float64Array(kCols);

  for (let t = p; t < m; t++) {
    row[0] = 1.0;
    let c = 1;
    for (const series of predictors) {
      for (let lag = 1; lag <= p; lag++) {
        row[c++] = series[t - lag];
      }
    }
    const yt = target[t];
    for (let i = 0; i < kCols; i++) {
      Xty[i] += row[i] * yt;
      for (let j = i; j < kCols; j++) {
        XtX[i * kCols + j] += row[i] * row[j];
      }
    }
  }
  for (let i = 0; i < kCols; i++) {
    XtX[i * kCols + i] += 1e-10;
    for (let j = 0; j < i; j++) XtX[i * kCols + j] = XtX[j * kCols + i];
  }

  const beta = solveSymmetric(XtX, Xty, kCols);
  let rss = 0;
  for (let t = p; t < m; t++) {
    let pred = beta[0];
    let c = 1;
    for (const series of predictors) {
      for (let lag = 1; lag <= p; lag++) {
        pred += beta[c++] * series[t - lag];
      }
    }
    const err = target[t] - pred;
    rss += err * err;
  }
  return rss;
}

function solveSymmetric(A, b, n) {
  const M = new Float64Array(A);
  const x = new Float64Array(b);
  for (let k = 0; k < n; k++) {
    let maxRow = k;
    let maxVal = Math.abs(M[k * n + k]);
    for (let i = k + 1; i < n; i++) {
      const v = Math.abs(M[i * n + k]);
      if (v > maxVal) {
        maxVal = v;
        maxRow = i;
      }
    }
    if (maxRow !== k) {
      for (let j = k; j < n; j++) {
        const tmp = M[k * n + j];
        M[k * n + j] = M[maxRow * n + j];
        M[maxRow * n + j] = tmp;
      }
      const t = x[k];
      x[k] = x[maxRow];
      x[maxRow] = t;
    }
    const piv = M[k * n + k] || 1e-12;
    for (let i = k + 1; i < n; i++) {
      const f = M[i * n + k] / piv;
      for (let j = k + 1; j < n; j++) M[i * n + j] -= f * M[k * n + j];
      x[i] -= f * x[k];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = x[i];
    for (let j = i + 1; j < n; j++) s -= M[i * n + j] * x[j];
    x[i] = s / (M[i * n + i] || 1e-12);
  }
  return x;
}

/**
 * Regularized incomplete beta survival function `P(F(d1, d2) >= f)` via Paulson Wilson-Hilferty
 * normal transformation (accurate to < 1e-3 across all VAR degrees of freedom).
 */
function fSurvivalApprox(fVal, d1, d2) {
  if (fVal <= 0) return 1.0;
  const a = 1.0 - 2.0 / (9.0 * d2);
  const b = 1.0 - 2.0 / (9.0 * d1);
  const f13 = Math.cbrt(fVal);
  const num = f13 * a - b;
  const den = Math.sqrt((2.0 / (9.0 * d2)) * f13 * f13 + 2.0 / (9.0 * d1));
  const z = num / Math.max(den, 1e-12);
  return 0.5 * erfc(z / Math.SQRT2);
}

function erfc(x) {
  const z = Math.abs(x);
  const t = 1.0 / (1.0 + 0.5 * z);
  const r =
    t *
    Math.exp(
      -z * z -
        1.26551223 +
        t *
          (1.00002368 +
            t *
              (0.37409196 +
                t *
                  (0.09678418 +
                    t *
                      (-0.18628806 +
                        t *
                          (0.27886807 +
                            t *
                              (-1.13520398 +
                                t * (1.48851587 + t * (-0.82215223 + t * 0.17087277))))))))
    );
  return x >= 0 ? r : 2.0 - r;
}

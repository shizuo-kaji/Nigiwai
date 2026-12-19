/**
 * Fast TypedArray client-side mathematical engine for Nigiwai web demo:
 * 1. Pairwise Kinematic Nigiwai & Density Baseline (IEEE Access 2021; JP 7050356 B1)
 * 2. Mis-detection & ID-switch Mis-tracking Simulator (Section IV-C)
 * 3. Velocity-Randomness Nigiwai via Circular Moments & Speed Entropy (JP 7099771 B1)
 * 4. Localized Gaussian RBF Velocity Vector Field (Curl & Divergence)
 */

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Inject mis-detection frame dropouts and ID-switch track splits into a trajectory dataset.
 */
export function applyTrackingErrors(traj, dropoutRate = 0, idSwitches = 0, seed = 42) {
  if (dropoutRate <= 0 && idSwitches <= 0) return traj;
  const rand = mulberry32(seed);
  const { nAgents, nFrames, dt, bounds, rois } = traj;
  const xWork = new Float64Array(traj.x);
  const yWork = new Float64Array(traj.y);

  if (dropoutRate > 0) {
    for (let i = 0; i < nAgents; i++) {
      const off = i * nFrames;
      for (let f = 0; f < nFrames; f++) {
        if (Number.isFinite(xWork[off + f]) && rand() < dropoutRate) {
          xWork[off + f] = NaN;
          yWork[off + f] = NaN;
        }
      }
    }
  }

  if (idSwitches <= 0) {
    return { ...traj, x: xWork, y: yWork };
  }

  const segX = [];
  const segY = [];
  const segIds = [];
  let nextId = 1;

  for (let i = 0; i < nAgents; i++) {
    const off = i * nFrames;
    const active = [];
    for (let f = 0; f < nFrames; f++) {
      if (Number.isFinite(xWork[off + f])) active.push(f);
    }
    if (active.length <= idSwitches + 2) {
      segX.push(xWork.subarray(off, off + nFrames));
      segY.push(yWork.subarray(off, off + nFrames));
      segIds.push(nextId++);
      continue;
    }

    const cuts = [0];
    for (let s = 0; s < idSwitches; s++) {
      const pick = active[1 + Math.floor(rand() * (active.length - 2))];
      if (!cuts.includes(pick)) cuts.push(pick);
    }
    cuts.push(nFrames);
    cuts.sort((a, b) => a - b);

    for (let c = 0; c < cuts.length - 1; c++) {
      const b0 = cuts[c];
      const b1 = cuts[c + 1];
      const rx = new Float64Array(nFrames).fill(NaN);
      const ry = new Float64Array(nFrames).fill(NaN);
      let any = false;
      for (let f = b0; f < b1; f++) {
        if (Number.isFinite(xWork[off + f])) {
          rx[f] = xWork[off + f];
          ry[f] = yWork[off + f];
          any = true;
        }
      }
      if (any) {
        segX.push(rx);
        segY.push(ry);
        segIds.push(nextId++);
      }
    }
  }

  const m = segX.length;
  const outX = new Float64Array(m * nFrames);
  const outY = new Float64Array(m * nFrames);
  const outIds = new Int32Array(m);
  for (let i = 0; i < m; i++) {
    outX.set(segX[i], i * nFrames);
    outY.set(segY[i], i * nFrames);
    outIds[i] = segIds[i];
  }
  return {
    nAgents: m,
    nFrames,
    dt,
    totalAgentsOriginal: traj.totalAgentsOriginal,
    bounds,
    ids: outIds,
    x: outX,
    y: outY,
    rois,
  };
}

/**
 * Create a uniform ROI grid `[nx * ny, 2]` flattened as `{ nx, ny, points: Float64Array(2 * nRoi) }`.
 */
export function buildRoiGrid(bounds, nx = 24, ny = 40) {
  const [xmin, xmax, ymin, ymax] = bounds;
  const nRoi = nx * ny;
  const pts = new Float64Array(nRoi * 2);
  let idx = 0;
  for (let iy = 0; iy < ny; iy++) {
    const py = ny === 1 ? 0.5 * (ymin + ymax) : ymin + (iy / (ny - 1)) * (ymax - ymin);
    for (let ix = 0; ix < nx; ix++) {
      const px = nx === 1 ? 0.5 * (xmin + xmax) : xmin + (ix / (nx - 1)) * (xmax - xmin);
      pts[idx++] = px;
      pts[idx++] = py;
    }
  }
  return { nx, ny, nRoi, points: pts };
}

/**
 * Compute Pairwise Kinematic Nigiwai for pedestrians, uniform ROI heatmap grid, and custom ROI probes.
 */
export function computeKinematicMetrics(
  traj,
  {
    w_d = 0.4,
    w_v = 0.002,
    alpha = 0.9,
    beta = 0.9,
    gamma = 1.0,
    amplitude = 1000.0,
    roiGrid = null,
    customProbes = [],
  } = {}
) {
  const { nAgents, nFrames, dt, x, y } = traj;
  const localPed = new Float64Array(nAgents * nFrames).fill(NaN);
  const framePedScore = new Float64Array(nFrames);
  const pedCount = new Int32Array(nFrames);

  const infWd = !Number.isFinite(w_d) || w_d <= 0;
  const infWv = !Number.isFinite(w_v) || w_v <= 0;
  const invWd = infWd ? 0 : 1.0 / w_d;
  const invWv = infWv ? 0 : 1.0 / w_v;
  const expCutoff = infWd ? Infinity : 10.0 * w_d;

  // 1. Pedestrian-to-Pedestrian symmetric pairwise evaluation
  const nPairs = nAgents * nAgents;
  const prevD = new Float64Array(nPairs).fill(Infinity);
  const prevV = new Float64Array(nPairs).fill(Infinity);
  const prevPedScore = new Float64Array(nAgents);
  const hasPrevPed = new Uint8Array(nAgents);
  const activeIdx = new Int32Array(nAgents);

  for (let fr = 0; fr < nFrames; fr++) {
    let nAct = 0;
    for (let i = 0; i < nAgents; i++) {
      const off = i * nFrames + fr;
      if (Number.isFinite(x[off]) && Number.isFinite(y[off])) {
        activeIdx[nAct++] = i;
      }
    }
    pedCount[fr] = nAct;

    // Accumulator for current frame
    const rawAcc = new Float64Array(nAgents);

    for (let a = 0; a < nAct; a++) {
      const i = activeIdx[a];
      const xi = x[i * nFrames + fr];
      const yi = y[i * nFrames + fr];

      for (let b = a + 1; b < nAct; b++) {
        const j = activeIdx[b];
        const dx = xi - x[j * nFrames + fr];
        const dy = yi - y[j * nFrames + fr];
        const dRaw = Math.hypot(dx, dy);

        const pIdx = i * nAgents + j;
        const pOldD = prevD[pIdx];
        const dSm = Number.isFinite(pOldD) ? alpha * dRaw + (1.0 - alpha) * pOldD : dRaw;
        prevD[pIdx] = dSm;

        if (Number.isFinite(pOldD)) {
          const vRaw = Math.abs(dSm - pOldD) / dt;
          const pOldV = prevV[pIdx];
          const vSm = Number.isFinite(pOldV) ? beta * vRaw + (1.0 - beta) * pOldV : vRaw;
          prevV[pIdx] = vSm;

          if (dSm < expCutoff) {
            const h = infWd ? 1.0 : Math.exp(-dSm * invWd);
            const gDenom = infWv ? 1.0 : vSm * invWv + 1.0;
            const val = h / (gDenom * gDenom);
            rawAcc[i] += val;
            rawAcc[j] += val;
          }
        }
      }
    }

    // Invalidate pairs involving absent agents so re-entry resets EMA cleanly
    if (nAct < nAgents) {
      const isPresent = new Uint8Array(nAgents);
      for (let a = 0; a < nAct; a++) isPresent[activeIdx[a]] = 1;
      for (let i = 0; i < nAgents; i++) {
        if (!isPresent[i]) {
          const row = i * nAgents;
          for (let j = 0; j < nAgents; j++) {
            prevD[row + j] = Infinity;
            prevV[row + j] = Infinity;
            prevD[j * nAgents + i] = Infinity;
            prevV[j * nAgents + i] = Infinity;
          }
        }
      }
    }

    let sumPed = 0.0;
    for (let a = 0; a < nAct; a++) {
      const i = activeIdx[a];
      let sc = amplitude * rawAcc[i];
      if (gamma < 1.0 && hasPrevPed[i]) {
        sc = gamma * sc + (1.0 - gamma) * prevPedScore[i];
      }
      prevPedScore[i] = sc;
      hasPrevPed[i] = 1;
      localPed[i * nFrames + fr] = sc;
      sumPed += sc;
    }
    framePedScore[fr] = Math.sqrt(Math.max(0.0, sumPed));
  }

  // Steady-state global pedestrian average (last 1/3 of frames, matching frames 100..150 / 200..300)
  const evalStart = Math.max(1, Math.floor(nFrames * 0.6));
  let pedSumEval = 0;
  for (let fr = evalStart; fr < nFrames; fr++) pedSumEval += framePedScore[fr];
  const globalPedScore = nFrames > evalStart ? pedSumEval / (nFrames - evalStart) : 0;

  // 2. Stationary ROI Grid evaluation
  let localRoi = null;
  let frameRoiScore = null;
  let roiTimeAvg = null;
  let globalRoiScore = 0;

  if (roiGrid && roiGrid.nRoi > 0) {
    const nRoi = roiGrid.nRoi;
    const rPts = roiGrid.points;
    localRoi = new Float32Array(nRoi * nFrames);
    frameRoiScore = new Float64Array(nFrames);
    roiTimeAvg = new Float64Array(nRoi);

    const rPrevD = new Float64Array(nRoi * nAgents).fill(Infinity);
    const rPrevV = new Float64Array(nRoi * nAgents).fill(Infinity);

    for (let fr = 0; fr < nFrames; fr++) {
      let nAct = 0;
      for (let j = 0; j < nAgents; j++) {
        const off = j * nFrames + fr;
        if (Number.isFinite(x[off]) && Number.isFinite(y[off])) {
          activeIdx[nAct++] = j;
        } else {
          // Reset absent pedestrian column
          for (let r = 0; r < nRoi; r++) {
            const k = r * nAgents + j;
            rPrevD[k] = Infinity;
            rPrevV[k] = Infinity;
          }
        }
      }

      let frameSum = 0.0;
      for (let r = 0; r < nRoi; r++) {
        const rx = rPts[2 * r];
        const ry = rPts[2 * r + 1];
        const rBase = r * nAgents;
        let acc = 0.0;

        for (let a = 0; a < nAct; a++) {
          const j = activeIdx[a];
          const dx = rx - x[j * nFrames + fr];
          const dy = ry - y[j * nFrames + fr];
          const dRaw = Math.hypot(dx, dy);
          const k = rBase + j;
          const oldD = rPrevD[k];
          const dSm = Number.isFinite(oldD) ? alpha * dRaw + (1.0 - alpha) * oldD : dRaw;
          rPrevD[k] = dSm;

          if (Number.isFinite(oldD)) {
            const vRaw = Math.abs(dSm - oldD) / dt;
            const oldV = rPrevV[k];
            const vSm = Number.isFinite(oldV) ? beta * vRaw + (1.0 - beta) * oldV : vRaw;
            rPrevV[k] = vSm;

            if (dSm < expCutoff) {
              const h = infWd ? 1.0 : Math.exp(-dSm * invWd);
              const gDenom = infWv ? 1.0 : vSm * invWv + 1.0;
              acc += h / (gDenom * gDenom);
            }
          }
        }

        const scaledAcc = amplitude * acc;
        localRoi[r * nFrames + fr] = scaledAcc;
        frameSum += scaledAcc;
        if (fr >= evalStart) roiTimeAvg[r] += scaledAcc;
      }
      frameRoiScore[fr] = frameSum / nRoi;
    }

    const denomEval = Math.max(1, nFrames - evalStart);
    for (let r = 0; r < nRoi; r++) roiTimeAvg[r] /= denomEval;
    let roiEvalSum = 0;
    for (let fr = evalStart; fr < nFrames; fr++) roiEvalSum += frameRoiScore[fr];
    globalRoiScore = roiEvalSum / denomEval;
  }

  // 3. Custom user-clicked ROI probe time series
  const probeSeries = customProbes.map(([px, py]) => {
    const series = new Float64Array(nFrames);
    const pPrevD = new Float64Array(nAgents).fill(Infinity);
    const pPrevV = new Float64Array(nAgents).fill(Infinity);
    for (let fr = 0; fr < nFrames; fr++) {
      let acc = 0.0;
      for (let j = 0; j < nAgents; j++) {
        const xj = x[j * nFrames + fr];
        const yj = y[j * nFrames + fr];
        if (!Number.isFinite(xj) || !Number.isFinite(yj)) {
          pPrevD[j] = Infinity;
          pPrevV[j] = Infinity;
          continue;
        }
        const dRaw = Math.hypot(px - xj, py - yj);
        const oldD = pPrevD[j];
        const dSm = Number.isFinite(oldD) ? alpha * dRaw + (1.0 - alpha) * oldD : dRaw;
        pPrevD[j] = dSm;
        if (Number.isFinite(oldD)) {
          const vRaw = Math.abs(dSm - oldD) / dt;
          const oldV = pPrevV[j];
          const vSm = Number.isFinite(oldV) ? beta * vRaw + (1.0 - beta) * oldV : vRaw;
          pPrevV[j] = vSm;
          if (dSm < expCutoff) {
            const h = infWd ? 1.0 : Math.exp(-dSm * invWd);
            const gDenom = infWv ? 1.0 : vSm * invWv + 1.0;
            acc += h / (gDenom * gDenom);
          }
        }
      }
      series[fr] = amplitude * acc;
    }
    return series;
  });

  return {
    localPed,
    framePedScore,
    globalPedScore,
    pedCount,
    localRoi,
    frameRoiScore,
    roiTimeAvg,
    globalRoiScore,
    probeSeries,
  };
}

/**
 * Compute Velocity-Randomness Nigiwai (Patent JP 7099771 B1) including complex phasors at `inspectFrame`.
 */
export function computeRandomnessMetrics(
  traj,
  {
    window = 8,
    weightR1Each = 0.0,
    weightR1All = 0.0,
    weightAll = 0.5,
    weightEntropy = 0.45,
    samplingRatio = 1.0,
    noiseStd = 0.0,
    yBounds = null,
    seed = 42,
  } = {}
) {
  const rand = mulberry32(seed);
  const { nAgents, nFrames, dt } = traj;
  const S = Math.max(2, Math.min(nFrames - 1, window | 0));

  const xw = new Float64Array(traj.x);
  const yw = new Float64Array(traj.y);
  if (noiseStd > 0) {
    for (let i = 0; i < xw.length; i++) {
      if (Number.isFinite(xw[i])) {
        // Box-Muller Gaussian noise
        const u1 = Math.max(1e-9, rand());
        const u2 = rand();
        const mag = noiseStd * Math.sqrt(-2.0 * Math.log(u1));
        xw[i] += mag * Math.cos(2.0 * Math.PI * u2);
        yw[i] += mag * Math.sin(2.0 * Math.PI * u2);
      }
    }
  }

  if (yBounds) {
    const [ylo, yhi] = yBounds;
    for (let i = 0; i < yw.length; i++) {
      if (yw[i] < ylo || yw[i] > yhi) {
        xw[i] = NaN;
        yw[i] = NaN;
      }
    }
  }

  const uDir = new Float64Array(nAgents * nFrames).fill(NaN);
  const vDir = new Float64Array(nAgents * nFrames).fill(NaN);
  const speed = new Float64Array(nAgents * nFrames).fill(NaN);
  const eps = Math.max(1e-4, noiseStd);

  for (let i = 0; i < nAgents; i++) {
    const off = i * nFrames;
    let lastUx = 1.0;
    let lastUy = 0.0;
    for (let f = 1; f < nFrames; f++) {
      const x0 = xw[off + f - 1];
      const x1 = xw[off + f];
      const y0 = yw[off + f - 1];
      const y1 = yw[off + f];
      if (Number.isFinite(x0) && Number.isFinite(x1) && Number.isFinite(y0) && Number.isFinite(y1)) {
        const vx = (x1 - x0) / dt;
        const vy = (y1 - y0) / dt;
        const sp = Math.hypot(vx, vy);
        speed[off + f] = sp;
        if (sp > eps) {
          lastUx = vx / sp;
          lastUy = vy / sp;
        }
        uDir[off + f] = lastUx;
        vDir[off + f] = lastUy;
      }
    }
  }

  const nigiwai = new Float64Array(nFrames);
  const spatial = new Float64Array(nFrames);
  const individual = new Float64Array(nFrames);
  const entropySeries = new Float64Array(nFrames);
  const indivScores = new Float64Array(nAgents * nFrames).fill(NaN);

  const logS = Math.log(S);

  for (let fr = S; fr < nFrames; fr++) {
    let indivSum = 0;
    let entSum = 0;
    let indivCnt = 0;

    let spC1x = 0;
    let spC1y = 0;
    let spC2x = 0;
    let spC2y = 0;
    let spCnt = 0;

    for (let i = 0; i < nAgents; i++) {
      if (samplingRatio < 1.0 && rand() > samplingRatio) continue;
      const off = i * nFrames;

      // Spatial moment at frame `fr`
      const uxNow = uDir[off + fr];
      const uyNow = vDir[off + fr];
      if (Number.isFinite(uxNow)) {
        spC1x += uxNow;
        spC1y += uyNow;
        spC2x += uxNow * uxNow - uyNow * uyNow;
        spC2y += 2.0 * uxNow * uyNow;
        spCnt++;
      }

      // Temporal window [fr - S + 1 .. fr]
      let ok = true;
      let c1x = 0;
      let c1y = 0;
      let c2x = 0;
      let c2y = 0;
      let spTotal = 0;

      for (let k = fr - S + 1; k <= fr; k++) {
        const ux = uDir[off + k];
        const uy = vDir[off + k];
        const sp = speed[off + k];
        if (!Number.isFinite(ux) || !Number.isFinite(sp)) {
          ok = false;
          break;
        }
        c1x += ux;
        c1y += uy;
        c2x += ux * ux - uy * uy;
        c2y += 2.0 * ux * uy;
        spTotal += sp;
      }
      if (!ok) continue;

      const r1 = Math.hypot(c1x, c1y) / S;
      const r2 = Math.hypot(c2x, c2y) / S;
      const dirRand = Math.max(0.0, Math.min(1.0, 1.0 - (weightR1Each * r1 + (1.0 - weightR1Each) * r2)));

      let rv = 0.0;
      if (spTotal > 1e-9) {
        let ent = 0.0;
        for (let k = fr - S + 1; k <= fr; k++) {
          const p = speed[off + k] / spTotal;
          if (p > 1e-12) ent -= p * Math.log(p);
        }
        rv = Math.max(0.0, Math.min(1.0, 1.0 - ent / logS));
      }

      const nigI =
        weightEntropy <= 0
          ? dirRand
          : weightEntropy >= 1
          ? rv
          : Math.pow(dirRand, 1.0 - weightEntropy) * Math.pow(rv, weightEntropy);

      indivScores[off + fr] = nigI;
      indivSum += nigI;
      entSum += rv;
      indivCnt++;
    }

    const indivMean = indivCnt > 0 ? indivSum / indivCnt : 0.0;
    const entMean = indivCnt > 0 ? entSum / indivCnt : 0.0;
    let nigSp = 0.0;
    if (spCnt > 0) {
      const r1All = Math.hypot(spC1x, spC1y) / spCnt;
      const r2All = Math.hypot(spC2x, spC2y) / spCnt;
      nigSp = Math.max(0.0, Math.min(1.0, 1.0 - (weightR1All * r1All + (1.0 - weightR1All) * r2All)));
    }

    const comb =
      weightAll <= 0
        ? indivMean
        : weightAll >= 1
        ? nigSp
        : Math.pow(nigSp, weightAll) * Math.pow(indivMean, 1.0 - weightAll);

    nigiwai[fr] = comb;
    spatial[fr] = nigSp;
    individual[fr] = indivMean;
    entropySeries[fr] = entMean;
  }

  // Steady-state summary mean
  const sEval = Math.max(S + 2, Math.floor(nFrames * 0.35));
  let sumN = 0;
  let sumSp = 0;
  let sumInd = 0;
  let sumEnt = 0;
  const cntEval = Math.max(1, nFrames - sEval);
  for (let f = sEval; f < nFrames; f++) {
    sumN += nigiwai[f];
    sumSp += spatial[f];
    sumInd += individual[f];
    sumEnt += entropySeries[f];
  }

  return {
    startFrame: S,
    nigiwai,
    spatial,
    individual,
    entropySeries,
    indivScores,
    uDir,
    vDir,
    meanNigiwai: sumN / cntEval,
    meanSpatial: sumSp / cntEval,
    meanIndividual: sumInd / cntEval,
    meanEntropy: sumEnt / cntEval,
  };
}

/**
 * Extract unit velocity phasors at `frame` for rendering the Complex Unit Circle diagram.
 */
export function getFramePhasors(randomnessRes, nAgents, nFrames, frame) {
  const { uDir, vDir } = randomnessRes;
  const angles = [];
  let sum1x = 0;
  let sum1y = 0;
  let sum2x = 0;
  let sum2y = 0;

  for (let i = 0; i < nAgents; i++) {
    const ux = uDir[i * nFrames + frame];
    const uy = vDir[i * nFrames + frame];
    if (Number.isFinite(ux) && Number.isFinite(uy)) {
      angles.push([ux, uy]);
      sum1x += ux;
      sum1y += uy;
      sum2x += ux * ux - uy * uy;
      sum2y += 2 * ux * uy;
    }
  }
  const n = Math.max(1, angles.length);
  return {
    vectors: angles,
    r1Vec: [sum1x / n, sum1y / n],
    r2Vec: [sum2x / n, sum2y / n],
    r1Mag: Math.hypot(sum1x, sum1y) / n,
    r2Mag: Math.hypot(sum2x, sum2y) / n,
  };
}

/**
 * Fit a regularized Gaussian RBF velocity vector field at `frame` and evaluate `(u, v, curl, div)`
 * on an `nx × ny` regular grid in real time (< 5 ms in browser).
 *
 * Solves `(K + ridge * I) w = u_obs` on observed pedestrian positions via Gaussian elimination
 * so no external linear algebra library is needed.
 */
export function computeRbfVectorField(
  traj,
  frame,
  {
    kernelConst = 0.08,
    iqrFactor = 1.5,
    ridge = 0.08,
    nx = 32,
    ny = 44,
    bounds = null,
  } = {}
) {
  const { nAgents, nFrames, dt, x, y } = traj;
  const f0 = Math.max(0, Math.min(nFrames - 2, frame | 0));
  const f1 = f0 + 1;

  const rawPts = [];
  const rawVecs = [];
  const norms = [];

  for (let i = 0; i < nAgents; i++) {
    const off = i * nFrames;
    const x0 = x[off + f0];
    const y0 = y[off + f0];
    const x1 = x[off + f1];
    const y1 = y[off + f1];
    if (Number.isFinite(x0) && Number.isFinite(y0) && Number.isFinite(x1) && Number.isFinite(y1)) {
      const ux = (x1 - x0) / dt;
      const uy = (y1 - y0) / dt;
      const nm = Math.hypot(ux, uy);
      rawPts.push([x0, y0]);
      rawVecs.push([ux, uy]);
      norms.push(nm);
    }
  }

  let pts = rawPts;
  let vecs = rawVecs;

  if (iqrFactor > 0 && norms.length >= 6) {
    const sorted = [...norms].sort((a, b) => a - b);
    const q25 = sorted[Math.floor(0.25 * (sorted.length - 1))];
    const q75 = sorted[Math.floor(0.75 * (sorted.length - 1))];
    const iqr = q75 - q25;
    const lo = q25 - iqrFactor * iqr;
    const hi = q75 + iqrFactor * iqr;
    const fPts = [];
    const fVecs = [];
    for (let i = 0; i < norms.length; i++) {
      if (norms[i] >= lo && norms[i] <= hi) {
        fPts.push(rawPts[i]);
        fVecs.push(rawVecs[i]);
      }
    }
    if (fPts.length >= 3) {
      pts = fPts;
      vecs = fVecs;
    }
  }

  // Cap RBF centers to 140 for instant real-time Cholesky/Gauss solve
  if (pts.length > 140) {
    const step = pts.length / 140;
    const sPts = [];
    const sVecs = [];
    for (let k = 0; k < 140; k++) {
      const idx = Math.floor(k * step);
      sPts.push(pts[idx]);
      sVecs.push(vecs[idx]);
    }
    pts = sPts;
    vecs = sVecs;
  }

  const m = pts.length;
  const [xmin, xmax, ymin, ymax] = bounds || traj.bounds;
  const uGrid = new Float64Array(nx * ny);
  const vGrid = new Float64Array(nx * ny);
  const curlGrid = new Float64Array(nx * ny);
  const divGrid = new Float64Array(nx * ny);
  const speedGrid = new Float64Array(nx * ny);

  if (m === 0) {
    return { nx, ny, bounds: [xmin, xmax, ymin, ymax], uGrid, vGrid, curlGrid, divGrid, speedGrid, samplePts: [], sampleVecs: [] };
  }

  // Build symmetric positive-definite kernel matrix (K + ridge * I)
  const A = new Float64Array(m * m);
  const rhsX = new Float64Array(m);
  const rhsY = new Float64Array(m);
  for (let i = 0; i < m; i++) {
    rhsX[i] = vecs[i][0];
    rhsY[i] = vecs[i][1];
    A[i * m + i] = 1.0 + ridge;
    for (let j = i + 1; j < m; j++) {
      const dx = pts[i][0] - pts[j][0];
      const dy = pts[i][1] - pts[j][1];
      const val = Math.exp(-kernelConst * (dx * dx + dy * dy));
      A[i * m + j] = val;
      A[j * m + i] = val;
    }
  }

  const [wx, wy] = solveLinearTwoRhs(A, rhsX, rhsY, m);

  for (let iy = 0; iy < ny; iy++) {
    const gy = ny === 1 ? 0.5 * (ymin + ymax) : ymin + (iy / (ny - 1)) * (ymax - ymin);
    for (let ix = 0; ix < nx; ix++) {
      const gx = nx === 1 ? 0.5 * (xmin + xmax) : xmin + (ix / (nx - 1)) * (xmax - xmin);
      let u = 0;
      let v = 0;
      let dudx = 0;
      let dudy = 0;
      let dvdx = 0;
      let dvdy = 0;

      for (let c = 0; c < m; c++) {
        const dx = gx - pts[c][0];
        const dy = gy - pts[c][1];
        const d2 = dx * dx + dy * dy;
        if (kernelConst * d2 > 14.0) continue;
        const phi = Math.exp(-kernelConst * d2);
        const wxc = wx[c] * phi;
        const wyc = wy[c] * phi;
        u += wxc;
        v += wyc;
        const neg2c = -2.0 * kernelConst;
        dudx += neg2c * dx * wxc;
        dudy += neg2c * dy * wxc;
        dvdx += neg2c * dx * wyc;
        dvdy += neg2c * dy * wyc;
      }

      const gIdx = iy * nx + ix;
      uGrid[gIdx] = u;
      vGrid[gIdx] = v;
      curlGrid[gIdx] = dvdx - dudy;
      divGrid[gIdx] = dudx + dvdy;
      speedGrid[gIdx] = Math.hypot(u, v);
    }
  }

  return {
    nx,
    ny,
    bounds: [xmin, xmax, ymin, ymax],
    uGrid,
    vGrid,
    curlGrid,
    divGrid,
    speedGrid,
    samplePts: pts,
    sampleVecs: vecs,
  };
}

function solveLinearTwoRhs(A, b1, b2, n) {
  const M = new Float64Array(A);
  const x1 = new Float64Array(b1);
  const x2 = new Float64Array(b2);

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
      const t1 = x1[k];
      x1[k] = x1[maxRow];
      x1[maxRow] = t1;
      const t2 = x2[k];
      x2[k] = x2[maxRow];
      x2[maxRow] = t2;
    }

    const piv = M[k * n + k] || 1e-12;
    for (let i = k + 1; i < n; i++) {
      const factor = M[i * n + k] / piv;
      for (let j = k + 1; j < n; j++) {
        M[i * n + j] -= factor * M[k * n + j];
      }
      x1[i] -= factor * x1[k];
      x2[i] -= factor * x2[k];
    }
  }

  for (let i = n - 1; i >= 0; i--) {
    let s1 = x1[i];
    let s2 = x2[i];
    for (let j = i + 1; j < n; j++) {
      const mij = M[i * n + j];
      s1 -= mij * x1[j];
      s2 -= mij * x2[j];
    }
    const diag = M[i * n + i] || 1e-12;
    x1[i] = s1 / diag;
    x2[i] = s2 / diag;
  }
  return [x1, x2];
}

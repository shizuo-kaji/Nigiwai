/**
 * High-DPI HTML5 Canvas Renderers for Nigiwai web demo.
 */

export function prepareCanvas(canvas) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(120, Math.round(rect.width));
  const h = Math.max(100, Math.round(rect.height));
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

/**
 * Compute aspect-preserving world -> canvas viewport transform.
 * Note: Vadere y-axis points upward (0 at bottom, 50 at top), so we invert y cleanly.
 */
export function makeViewport(w, h, bounds, pad = 22) {
  const [xmin, xmax, ymin, ymax] = bounds;
  const spanX = Math.max(1e-3, xmax - xmin);
  const spanY = Math.max(1e-3, ymax - ymin);
  const availW = Math.max(20, w - 2 * pad);
  const availH = Math.max(20, h - 2 * pad);
  const scale = Math.min(availW / spanX, availH / spanY);
  const drawW = spanX * scale;
  const drawH = spanY * scale;
  const ox = (w - drawW) * 0.5;
  const oy = (h - drawH) * 0.5;

  return {
    scale,
    ox,
    oy,
    drawW,
    drawH,
    toX: (wx) => ox + (wx - xmin) * scale,
    toY: (wy) => oy + (ymax - wy) * scale,
    fromCanvas: (cx, cy) => [
      xmin + (cx - ox) / scale,
      ymax - (cy - oy) / scale,
    ],
  };
}

function heatColor(t, alpha = 1.0) {
  const c = Math.max(0, Math.min(1, t));
  // Cool royal blue -> violet -> crimson -> warm gold
  let r, g, b;
  if (c < 0.35) {
    const u = c / 0.35;
    r = Math.round(45 + u * 115);
    g = Math.round(115 - u * 45);
    b = Math.round(235 - u * 40);
  } else if (c < 0.75) {
    const u = (c - 0.35) / 0.4;
    r = Math.round(160 + u * 82);
    g = Math.round(70 - u * 22);
    b = Math.round(195 - u * 145);
  } else {
    const u = (c - 0.75) / 0.25;
    r = Math.round(242 + u * 13);
    g = Math.round(48 + u * 142);
    b = Math.round(50 - u * 20);
  }
  return `rgba(${r},${g},${b},${alpha})`;
}

/**
 * Render 2D pedestrian arena with floorplan, ROI heatmap, trails, local scores, and custom ROI pins.
 */
export function renderSpatialArena(canvas, {
  traj,
  metrics,
  frame,
  floorplan,
  bgImage = null,
  roiGrid = null,
  heatmapMode = "instant", // "instant" | "accum" | "off"
  pedScaleMax = null,
  roiScaleMax = null,
  customProbes = [],
  monitoredIndices = [],
  titleBadge = "",
}) {
  const { ctx, w, h } = prepareCanvas(canvas);
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, w, h);

  const bounds = floorplan?.bounds || traj.bounds;
  const vp = makeViewport(w, h, bounds, 20);

  // Arena floor background
  ctx.fillStyle = "#111827";
  ctx.strokeStyle = "#1e293b";
  ctx.lineWidth = 1;
  ctx.fillRect(vp.ox, vp.oy, vp.drawW, vp.drawH);

  if (bgImage && bgImage.complete && bgImage.naturalWidth > 0) {
    ctx.save();
    ctx.globalAlpha = 0.28;
    ctx.drawImage(bgImage, vp.ox, vp.oy, vp.drawW, vp.drawH);
    ctx.restore();
  }

  // Subtle coordinate grid
  const [xmin, xmax, ymin, ymax] = bounds;
  const gridStep = xmax - xmin > 25 ? 5 : 2;
  ctx.strokeStyle = "rgba(148, 163, 184, 0.08)";
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let gx = Math.ceil(xmin / gridStep) * gridStep; gx <= xmax; gx += gridStep) {
    const cx = vp.toX(gx);
    ctx.moveTo(cx, vp.oy);
    ctx.lineTo(cx, vp.oy + vp.drawH);
  }
  for (let gy = Math.ceil(ymin / gridStep) * gridStep; gy <= ymax; gy += gridStep) {
    const cy = vp.toY(gy);
    ctx.moveTo(vp.ox, cy);
    ctx.lineTo(vp.ox + vp.drawW, cy);
  }
  ctx.stroke();

  // Floorplan elements: sources, exits, shops, obstacles
  if (floorplan) {
    for (const src of floorplan.sources || []) {
      drawShape(ctx, vp, src, "rgba(16, 185, 129, 0.12)", "rgba(16, 185, 129, 0.45)", true);
    }
    for (const ex of floorplan.exits || []) {
      drawShape(ctx, vp, ex, "rgba(56, 189, 248, 0.12)", "rgba(56, 189, 248, 0.45)", true);
    }
    for (const sh of floorplan.shops || []) {
      drawShape(ctx, vp, sh, "rgba(245, 158, 11, 0.16)", "rgba(245, 158, 11, 0.65)", false);
      if (sh.type === "rect" && sh.waitingTime > 0) {
        const sx = vp.toX(sh.x + sh.w * 0.5);
        const sy = vp.toY(sh.y + sh.h * 0.5);
        ctx.fillStyle = "rgba(253, 230, 138, 0.88)";
        ctx.font = "600 9px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(`${Number(sh.waitingTime.toFixed(1))}s`, sx, sy);
      }
    }
    for (const ob of floorplan.obstacles || []) {
      drawShape(ctx, vp, ob, "#1f2937", "#475569", false);
    }
  }

  // ROI Heatmap Layer
  if (heatmapMode !== "off" && roiGrid && metrics.localRoi) {
    const { nx, ny, nRoi, points } = roiGrid;
    const cellW = vp.drawW / Math.max(1, nx - 1);
    const cellH = vp.drawH / Math.max(1, ny - 1);

    let maxR = roiScaleMax;
    if (!maxR || maxR <= 0) {
      maxR = 1e-6;
      if (heatmapMode === "accum" && metrics.roiTimeAvg) {
        for (let r = 0; r < nRoi; r++) if (metrics.roiTimeAvg[r] > maxR) maxR = metrics.roiTimeAvg[r];
      } else {
        // 99th-ish peak across frames
        for (let r = 0; r < nRoi; r++) {
          const val = metrics.localRoi[r * traj.nFrames + frame];
          if (val > maxR) maxR = val;
        }
        maxR = Math.max(maxR, (metrics.globalRoiScore || 0.05) * 6.0);
      }
    }

    for (let r = 0; r < nRoi; r++) {
      const val =
        heatmapMode === "accum"
          ? metrics.roiTimeAvg[r]
          : metrics.localRoi[r * traj.nFrames + frame];
      const ratio = Math.min(1.0, val / maxR);
      if (ratio < 0.025) continue;
      const cx = vp.toX(points[2 * r]);
      const cy = vp.toY(points[2 * r + 1]);
      const alpha = Math.min(0.76, 0.12 + 0.68 * Math.pow(ratio, 0.75));
      ctx.fillStyle = `rgba(239, ${Math.round(38 + (1 - ratio) * 90)}, 38, ${alpha.toFixed(3)})`;
      ctx.fillRect(cx - cellW * 0.52, cy - cellH * 0.52, cellW * 1.04, cellH * 1.04);
    }
  }

  // Determine pedestrian color normalization scale
  let pMax = pedScaleMax;
  if (!pMax || pMax <= 0) {
    pMax = 1e-4;
    const sampleStep = Math.max(1, Math.floor((traj.nAgents * traj.nFrames) / 2500));
    const vals = [];
    for (let k = 0; k < metrics.localPed.length; k += sampleStep) {
      const v = metrics.localPed[k];
      if (Number.isFinite(v) && v > 0) vals.push(v);
    }
    if (vals.length > 0) {
      vals.sort((a, b) => a - b);
      pMax = Math.max(1e-3, vals[Math.floor(0.95 * (vals.length - 1))]);
    }
  }

  // Motion trails & Pedestrians
  const { nAgents, nFrames, x, y } = traj;
  const fr = Math.max(0, Math.min(nFrames - 1, frame | 0));
  const pedRadius = Math.max(3.2, Math.min(6.0, vp.drawW / 75));

  for (let i = 0; i < nAgents; i++) {
    const base = i * nFrames;
    const px = x[base + fr];
    const py = y[base + fr];
    if (!Number.isFinite(px) || !Number.isFinite(py)) continue;

    const sc = metrics.localPed[base + fr];
    const norm = Number.isFinite(sc) ? Math.min(1.0, Math.pow(sc / pMax, 0.65)) : 0;

    // Short trajectory tail (last 5 frames)
    ctx.strokeStyle = heatColor(norm, 0.38);
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    let started = false;
    for (let t = Math.max(0, fr - 5); t <= fr; t++) {
      const tx = x[base + t];
      const ty = y[base + t];
      if (Number.isFinite(tx) && Number.isFinite(ty)) {
        const cx = vp.toX(tx);
        const cy = vp.toY(ty);
        if (!started) {
          ctx.moveTo(cx, cy);
          started = true;
        } else {
          ctx.lineTo(cx, cy);
        }
      }
    }
    ctx.stroke();

    const cx = vp.toX(px);
    const cy = vp.toY(py);

    // Glow halo for active high-Nigiwai pedestrians
    if (norm > 0.45) {
      ctx.fillStyle = heatColor(norm, 0.25);
      ctx.beginPath();
      ctx.arc(cx, cy, pedRadius * 2.1, 0, Math.PI * 2);
      ctx.fill();
    }

    ctx.fillStyle = heatColor(norm, 0.96);
    ctx.strokeStyle = "rgba(255,255,255,0.65)";
    ctx.lineWidth = 0.9;
    ctx.beginPath();
    ctx.arc(cx, cy, pedRadius, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
  }

  // Highlight monitored case-study pedestrians (e.g., P1, P2, P3 on MOT16-04)
  const monColors = ["#38bdf8", "#fbbf24", "#34d399"];
  monitoredIndices.forEach((aIdx, mSlot) => {
    if (aIdx < 0 || aIdx >= nAgents) return;
    const base = aIdx * nFrames;
    const px = x[base + fr];
    const py = y[base + fr];
    if (!Number.isFinite(px) || !Number.isFinite(py)) return;
    const cx = vp.toX(px);
    const cy = vp.toY(py);
    const col = monColors[mSlot % monColors.length];
    ctx.strokeStyle = col;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    ctx.arc(cx, cy, pedRadius + 5, 0, Math.PI * 2);
    ctx.stroke();
    ctx.fillStyle = col;
    ctx.font = "700 11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`P${mSlot + 1}`, cx + pedRadius + 6, cy - 3);
  });

  // Custom user-clicked ROI probe pins
  const probeColors = ["#22d3ee", "#a855f7", "#f97316", "#4ade80"];
  customProbes.forEach(([rx, ry], idx) => {
    const cx = vp.toX(rx);
    const cy = vp.toY(ry);
    const col = probeColors[idx % probeColors.length];
    ctx.strokeStyle = col;
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 8, 0, Math.PI * 2);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(cx - 11, cy);
    ctx.lineTo(cx + 11, cy);
    ctx.moveTo(cx, cy - 11);
    ctx.lineTo(cx, cy + 11);
    ctx.stroke();
    ctx.fillStyle = col;
    ctx.font = "700 11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(`ROI#${idx + 1}`, cx + 10, cy - 6);
  });

  ctx.strokeStyle = "#334155";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(vp.ox, vp.oy, vp.drawW, vp.drawH);

  // Top-left live HUD pill
  const countNow = metrics.pedCount[fr] || 0;
  const pedNow = metrics.framePedScore[fr] || 0;
  const roiNow = metrics.frameRoiScore ? metrics.frameRoiScore[fr] : 0;

  ctx.fillStyle = "rgba(15, 23, 42, 0.84)";
  ctx.fillRect(10, 10, Math.min(w - 20, 265), titleBadge ? 56 : 40);
  ctx.strokeStyle = "rgba(148, 163, 184, 0.25)";
  ctx.strokeRect(10, 10, Math.min(w - 20, 265), titleBadge ? 56 : 40);

  let textY = 24;
  if (titleBadge) {
    ctx.fillStyle = "#f8fafc";
    ctx.font = "700 11px system-ui, sans-serif";
    ctx.textAlign = "left";
    ctx.fillText(titleBadge, 18, textY);
    textY += 16;
  }
  ctx.fillStyle = "#cbd5e1";
  ctx.font = "500 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.textAlign = "left";
  ctx.fillText(
    `t=${fr} | N=${countNow} | Ped=${pedNow.toFixed(2)} | ROI=${roiNow.toFixed(3)}`,
    18,
    textY
  );

  return vp;
}

function drawShape(ctx, vp, sh, fill, stroke, dashed = false) {
  ctx.save();
  ctx.fillStyle = fill;
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.2;
  if (dashed) ctx.setLineDash([4, 3]);

  if (sh.type === "rect") {
    const x0 = vp.toX(sh.x);
    const y0 = vp.toY(sh.y + sh.h);
    const rw = sh.w * vp.scale;
    const rh = sh.h * vp.scale;
    ctx.fillRect(x0, y0, rw, rh);
    ctx.strokeRect(x0, y0, rw, rh);
  } else if (sh.type === "poly" && sh.points?.length > 2) {
    ctx.beginPath();
    sh.points.forEach(([px, py], idx) => {
      const cx = vp.toX(px);
      const cy = vp.toY(py);
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }
  ctx.restore();
}

/**
 * Render an interactive multi-series scientific line chart with optional playhead & shaded band.
 */
export function renderLineChart(canvas, {
  series = [], // [{ label, data, color, width, dash, bandStd }]
  xLabels = null,
  cursorIndex = null,
  vLineIndex = null,
  vLineLabel = "",
  yMinFixed = null,
  yMaxFixed = null,
  xAxisLabel = "Frame",
  yAxisLabel = "Score",
}) {
  const { ctx, w, h } = prepareCanvas(canvas);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const padL = 52;
  const padR = 18;
  const padT = 26;
  const padB = 32;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(30, h - padT - padB);

  let nPts = 0;
  let ymin = yMinFixed !== null ? yMinFixed : Infinity;
  let ymax = yMaxFixed !== null ? yMaxFixed : -Infinity;

  for (const s of series) {
    if (!s.data) continue;
    nPts = Math.max(nPts, s.data.length);
    if (yMinFixed === null || yMaxFixed === null) {
      for (let i = 0; i < s.data.length; i++) {
        const v = s.data[i];
        const b = s.bandStd ? s.bandStd[i] : 0;
        if (Number.isFinite(v)) {
          if (yMinFixed === null && v - b < ymin) ymin = v - b;
          if (yMaxFixed === null && v + b > ymax) ymax = v + b;
        }
      }
    }
  }
  if (!Number.isFinite(ymin)) ymin = 0;
  if (!Number.isFinite(ymax) || ymax <= ymin) ymax = ymin + 1;
  if (yMinFixed === null && ymin >= 0 && ymin < 0.15 * ymax) ymin = 0;
  const ySpan = ymax - ymin || 1;
  if (yMaxFixed === null) ymax += 0.08 * ySpan;

  const toX = (idx) => padL + (nPts <= 1 ? 0 : (idx / (nPts - 1)) * plotW);
  const toY = (val) => padT + plotH - ((val - ymin) / (ymax - ymin)) * plotH;

  // Horizontal grid & Y ticks
  ctx.strokeStyle = "#e2e8f0";
  ctx.fillStyle = "#64748b";
  ctx.font = "500 10.5px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  const nYTicks = 4;
  for (let k = 0; k <= nYTicks; k++) {
    const val = ymin + (k / nYTicks) * (ymax - ymin);
    const cy = toY(val);
    ctx.beginPath();
    ctx.moveTo(padL, cy);
    ctx.lineTo(padL + plotW, cy);
    ctx.stroke();
    const span = Math.abs(ymax - ymin);
    const txt =
      span >= 100
        ? val.toFixed(0)
        : span >= 2
        ? val.toFixed(1)
        : span >= 0.08
        ? val.toFixed(2)
        : span >= 0.008
        ? val.toFixed(3)
        : val === 0
        ? "0"
        : val.toExponential(1);
    ctx.fillText(txt, padL - 6, cy);
  }

  // X ticks
  ctx.textAlign = "center";
  ctx.textBaseline = "top";
  const nXTicks = Math.min(6, Math.max(2, nPts - 1));
  for (let k = 0; k <= nXTicks; k++) {
    const idx = Math.round((k / nXTicks) * Math.max(0, nPts - 1));
    const cx = toX(idx);
    const lbl = xLabels && xLabels[idx] !== undefined ? String(xLabels[idx]) : String(idx);
    ctx.fillText(lbl, cx, padT + plotH + 6);
  }

  // Optional forecast observation cutoff line
  if (vLineIndex !== null && vLineIndex >= 0 && vLineIndex < nPts) {
    const vx = toX(vLineIndex);
    ctx.save();
    ctx.fillStyle = "rgba(37, 99, 235, 0.06)";
    ctx.fillRect(padL, padT, vx - padL, plotH);
    ctx.strokeStyle = "#2563eb";
    ctx.setLineDash([4, 3]);
    ctx.lineWidth = 1.3;
    ctx.beginPath();
    ctx.moveTo(vx, padT);
    ctx.lineTo(vx, padT + plotH);
    ctx.stroke();
    if (vLineLabel) {
      ctx.fillStyle = "#1d4ed8";
      ctx.font = "600 10px system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.fillText(vLineLabel, vx + 5, padT + 4);
    }
    ctx.restore();
  }

  // Draw series & optional confidence bands
  for (const s of series) {
    if (!s.data || s.data.length === 0) continue;

    if (s.bandStd) {
      ctx.save();
      ctx.fillStyle = s.bandColor || "rgba(220, 38, 38, 0.14)";
      ctx.beginPath();
      for (let i = 0; i < s.data.length; i++) {
        const cx = toX(i);
        const cy = toY(s.data[i] + s.bandStd[i]);
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      }
      for (let i = s.data.length - 1; i >= 0; i--) {
        ctx.lineTo(toX(i), toY(Math.max(ymin, s.data[i] - s.bandStd[i])));
      }
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    ctx.save();
    ctx.strokeStyle = s.color || "#2563eb";
    ctx.lineWidth = s.width || 1.9;
    if (s.dash) ctx.setLineDash(s.dash);
    ctx.beginPath();
    let penDown = false;
    for (let i = 0; i < s.data.length; i++) {
      const v = s.data[i];
      if (!Number.isFinite(v)) {
        penDown = false;
        continue;
      }
      const cx = toX(i);
      const cy = toY(v);
      if (!penDown) {
        ctx.moveTo(cx, cy);
        penDown = true;
      } else {
        ctx.lineTo(cx, cy);
      }
    }
    ctx.stroke();
    ctx.restore();
  }

  // Playhead cursor
  if (cursorIndex !== null && cursorIndex >= 0 && cursorIndex < nPts) {
    const cx = toX(cursorIndex);
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(cx, padT);
    ctx.lineTo(cx, padT + plotH);
    ctx.stroke();

    for (const s of series) {
      const v = s.data?.[cursorIndex];
      if (Number.isFinite(v)) {
        ctx.fillStyle = s.color || "#2563eb";
        ctx.beginPath();
        ctx.arc(cx, toY(v), 3.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  }

  // Legend row at top
  let lx = padL;
  ctx.font = "600 11px system-ui, sans-serif";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  for (const s of series) {
    if (!s.label) continue;
    ctx.strokeStyle = s.color || "#2563eb";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    if (s.dash) ctx.setLineDash(s.dash);
    else ctx.setLineDash([]);
    ctx.moveTo(lx, 12);
    ctx.lineTo(lx + 16, 12);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#1e293b";
    ctx.fillText(s.label, lx + 20, 12);
    lx += ctx.measureText(s.label).width + 36;
  }

  // Axis labels
  ctx.fillStyle = "#64748b";
  ctx.font = "500 10.5px system-ui, sans-serif";
  ctx.textAlign = "right";
  ctx.fillText(xAxisLabel, padL + plotW, h - 8);

  return { padL, plotW, nPts };
}

export function chartClientXToIndex(canvas, clientX, nPts) {
  const rect = canvas.getBoundingClientRect();
  const padL = 52;
  const padR = 18;
  const plotW = Math.max(40, rect.width - padL - padR);
  const rel = (clientX - rect.left - padL) / plotW;
  return Math.max(0, Math.min(nPts - 1, Math.round(rel * (nPts - 1))));
}

/**
 * Render Complex Unit Circle Phasor Diagram comparing `T = exp(i*theta)` vs `T^2 = exp(2i*theta)`.
 */
export function renderUnitCirclePhasors(canvas, phasors) {
  const { ctx, w, h } = prepareCanvas(canvas);
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, w, h);

  const circles = [
    {
      cx: w * 0.26,
      cy: h * 0.54,
      title: "1st Moment T = exp(iθ)",
      sub: `|R₁'| = ${phasors.r1Mag.toFixed(3)}  (1−|R₁'| = ${(1 - phasors.r1Mag).toFixed(3)})`,
      meanVec: phasors.r1Vec,
      doubleAngle: false,
      color: "#38bdf8",
    },
    {
      cx: w * 0.74,
      cy: h * 0.54,
      title: "2nd Axial Moment T² = exp(2iθ)",
      sub: `|R₂'| = ${phasors.r2Mag.toFixed(3)}  (1−|R₂'| = ${(1 - phasors.r2Mag).toFixed(3)})`,
      meanVec: phasors.r2Vec,
      doubleAngle: true,
      color: "#f43f5e",
    },
  ];

  const radius = Math.max(36, Math.min(w * 0.19, h * 0.34));

  for (const c of circles) {
    ctx.fillStyle = "#f8fafc";
    ctx.font = "700 11.5px system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(c.title, c.cx, 20);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "500 10.5px ui-monospace, SFMono-Regular, Consolas, monospace";
    ctx.fillText(c.sub, c.cx, 36);

    // Axes & unit circle
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(c.cx - radius - 10, c.cy);
    ctx.lineTo(c.cx + radius + 10, c.cy);
    ctx.moveTo(c.cx, c.cy - radius - 10);
    ctx.lineTo(c.cx, c.cy + radius + 10);
    ctx.stroke();

    ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
    ctx.beginPath();
    ctx.arc(c.cx, c.cy, radius, 0, Math.PI * 2);
    ctx.stroke();

    // Individual unit velocity dots on the circle
    ctx.fillStyle = "rgba(226, 232, 240, 0.55)";
    for (const [ux, uy] of phasors.vectors) {
      const vx = c.doubleAngle ? ux * ux - uy * uy : ux;
      const vy = c.doubleAngle ? 2 * ux * uy : uy;
      const px = c.cx + vx * radius;
      const py = c.cy - vy * radius;
      ctx.beginPath();
      ctx.arc(px, py, 2.6, 0, Math.PI * 2);
      ctx.fill();
    }

    // Resultant mean vector arrow from center
    const ex = c.cx + c.meanVec[0] * radius;
    const ey = c.cy - c.meanVec[1] * radius;
    drawArrow(ctx, c.cx, c.cy, ex, ey, c.color, 2.8);
  }
}

/**
 * Render 2D Gaussian RBF Interpolated Vector Field with |curl|, div, or speed contour heatmap.
 */
export function renderVectorFieldCanvas(canvas, vf, fieldMode = "curl", floorplan = null) {
  const { ctx, w, h } = prepareCanvas(canvas);
  ctx.fillStyle = "#0b1120";
  ctx.fillRect(0, 0, w, h);

  const vp = makeViewport(w, h, vf.bounds, 24);
  const { nx, ny, uGrid, vGrid, curlGrid, divGrid, speedGrid } = vf;

  const values =
    fieldMode === "div"
      ? divGrid
      : fieldMode === "speed"
      ? speedGrid
      : Float64Array.from(curlGrid, (v) => Math.abs(v));

  let maxAbs = 1e-6;
  for (let i = 0; i < values.length; i++) {
    const a = Math.abs(values[i]);
    if (a > maxAbs) maxAbs = a;
  }

  const cellW = vp.drawW / Math.max(1, nx - 1);
  const cellH = vp.drawH / Math.max(1, ny - 1);
  const [xmin, xmax, ymin, ymax] = vf.bounds;

  for (let iy = 0; iy < ny; iy++) {
    const wy = ny === 1 ? ymin : ymin + (iy / (ny - 1)) * (ymax - ymin);
    const cy = vp.toY(wy);
    for (let ix = 0; ix < nx; ix++) {
      const wx = nx === 1 ? xmin : xmin + (ix / (nx - 1)) * (xmax - xmin);
      const cx = vp.toX(wx);
      const val = values[iy * nx + ix];
      if (fieldMode === "div") {
        const t = Math.max(-1, Math.min(1, val / maxAbs));
        if (t >= 0) {
          ctx.fillStyle = `rgba(239, 68, 68, ${(0.08 + 0.72 * t).toFixed(3)})`;
        } else {
          ctx.fillStyle = `rgba(59, 130, 246, ${(0.08 + 0.72 * -t).toFixed(3)})`;
        }
      } else {
        const t = Math.max(0, Math.min(1, val / maxAbs));
        ctx.fillStyle = heatColor(t, 0.12 + 0.72 * t);
      }
      ctx.fillRect(cx - cellW * 0.52, cy - cellH * 0.52, cellW * 1.05, cellH * 1.05);
    }
  }

  if (floorplan) {
    for (const ob of floorplan.obstacles || []) {
      drawShape(ctx, vp, ob, "rgba(15, 23, 42, 0.85)", "#475569", false);
    }
    for (const sh of floorplan.shops || []) {
      drawShape(ctx, vp, sh, "rgba(245, 158, 11, 0.12)", "rgba(245, 158, 11, 0.55)", false);
    }
  }

  // Interpolated quiver grid (subsampled to keep arrows crisp)
  let maxSpeed = 1e-4;
  for (let i = 0; i < speedGrid.length; i++) if (speedGrid[i] > maxSpeed) maxSpeed = speedGrid[i];
  const arrowLen = Math.min(cellW, cellH) * 1.55;
  const stride = nx > 28 ? 2 : 1;

  for (let iy = 0; iy < ny; iy += stride) {
    const wy = ymin + (iy / (ny - 1)) * (ymax - ymin);
    const cy = vp.toY(wy);
    for (let ix = 0; ix < nx; ix += stride) {
      const wx = xmin + (ix / (nx - 1)) * (xmax - xmin);
      const cx = vp.toX(wx);
      const k = iy * nx + ix;
      const u = uGrid[k];
      const v = vGrid[k];
      const sp = Math.hypot(u, v);
      if (sp < 0.04 * maxSpeed) continue;
      const len = arrowLen * Math.min(1.0, sp / maxSpeed);
      const ex = cx + (u / sp) * len;
      const ey = cy - (v / sp) * len;
      drawArrow(ctx, cx, cy, ex, ey, "rgba(248, 250, 252, 0.62)", 1.2);
    }
  }

  // Observed pedestrian sample vectors
  for (let i = 0; i < vf.samplePts.length; i++) {
    const [px, py] = vf.samplePts[i];
    const [ux, uy] = vf.sampleVecs[i];
    const cx = vp.toX(px);
    const cy = vp.toY(py);
    ctx.fillStyle = "#38bdf8";
    ctx.beginPath();
    ctx.arc(cx, cy, 3.0, 0, Math.PI * 2);
    ctx.fill();
    const sp = Math.hypot(ux, uy);
    if (sp > 1e-4) {
      const len = Math.min(20, (sp / maxSpeed) * 16 + 4);
      drawArrow(ctx, cx, cy, cx + (ux / sp) * len, cy - (uy / sp) * len, "#38bdf8", 1.5);
    }
  }

  // HUD badge
  const modeTitle =
    fieldMode === "div"
      ? `Divergence (div u) | range ±${maxAbs.toFixed(3)}`
      : fieldMode === "speed"
      ? `Interpolated Speed |u| | max ${maxAbs.toFixed(3)}`
      : `Rotational Bustle |curl u| | max ${maxAbs.toFixed(3)}`;
  ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
  ctx.fillRect(10, 10, 285, 30);
  ctx.fillStyle = "#f8fafc";
  ctx.font = "600 11px ui-monospace, SFMono-Regular, Consolas, monospace";
  ctx.textAlign = "left";
  ctx.fillText(modeTitle, 18, 29);
}

function drawArrow(ctx, x0, y0, x1, y1, color, width = 1.5) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const len = Math.hypot(dx, dy);
  if (len < 1.5) return;
  const head = Math.min(7, Math.max(3.5, len * 0.32));
  const ang = Math.atan2(dy, dx);
  ctx.strokeStyle = color;
  ctx.fillStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x0, y0);
  ctx.lineTo(x1, y1);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x1 - head * Math.cos(ang - 0.48), y1 - head * Math.sin(ang - 0.48));
  ctx.lineTo(x1 - head * Math.cos(ang + 0.48), y1 - head * Math.sin(ang + 0.48));
  ctx.closePath();
  ctx.fill();
}

/**
 * Render Interactive 2D Day-Profile Embedding & LOF Anomaly Scatter Plot.
 * Returns pixel coordinates of all points so clicking selects a day.
 */
export function renderDayScatter(canvas, emb, days, selectedIdx = 0) {
  const { ctx, w, h } = prepareCanvas(canvas);
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, w, h);

  const padL = 52;
  const padR = 22;
  const padT = 28;
  const padB = 34;
  const plotW = Math.max(40, w - padL - padR);
  const plotH = Math.max(30, h - padT - padB);

  const xs = emb.xTotals;
  const ys = emb.yShape;
  let xmin = Math.min(...xs);
  let xmax = Math.max(...xs);
  let ymin = Math.min(...ys);
  let ymax = Math.max(...ys);
  const px = 0.08 * (xmax - xmin || 1);
  const py = 0.12 * (ymax - ymin || 1);
  xmin -= px;
  xmax += px;
  ymin -= py;
  ymax += py;

  const toX = (v) => padL + ((v - xmin) / (xmax - xmin)) * plotW;
  const toY = (v) => padT + plotH - ((v - ymin) / (ymax - ymin)) * plotH;

  // Grid
  ctx.strokeStyle = "#e2e8f0";
  ctx.lineWidth = 1;
  for (let k = 0; k <= 4; k++) {
    const gy = padT + (k / 4) * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, gy);
    ctx.lineTo(padL + plotW, gy);
    ctx.stroke();
  }

  const screenPts = [];
  for (let i = 0; i < days.length; i++) {
    const cx = toX(xs[i]);
    const cy = toY(ys[i]);
    screenPts.push([cx, cy]);
    const dt = days[i].dayType;
    const isOut = emb.isOutlier[i];

    let col = "#3b82f6";
    if (dt === "saturday") col = "#0d9488";
    else if (dt === "sunday") col = "#d97706";

    if (isOut) {
      ctx.strokeStyle = "#dc2626";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      ctx.arc(cx, cy, 8.5, 0, Math.PI * 2);
      ctx.stroke();
      ctx.fillStyle = "#b91c1c";
      ctx.font = "600 9.5px ui-monospace, SFMono-Regular, Consolas, monospace";
      ctx.textAlign = "left";
      ctx.fillText(days[i].date.slice(5), cx + 10, cy - 2);
    }

    ctx.fillStyle = col;
    ctx.beginPath();
    if (dt === "saturday") {
      ctx.moveTo(cx, cy - 5);
      ctx.lineTo(cx + 4.8, cy + 4);
      ctx.lineTo(cx - 4.8, cy + 4);
      ctx.closePath();
    } else if (dt === "sunday") {
      ctx.moveTo(cx, cy - 5.2);
      ctx.lineTo(cx + 5.2, cy);
      ctx.lineTo(cx, cy + 5.2);
      ctx.lineTo(cx - 5.2, cy);
      ctx.closePath();
    } else {
      ctx.arc(cx, cy, 4.0, 0, Math.PI * 2);
    }
    ctx.fill();
  }

  // Highlight currently selected day
  if (selectedIdx >= 0 && selectedIdx < screenPts.length) {
    const [sx, sy] = screenPts[selectedIdx];
    ctx.strokeStyle = "#0f172a";
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.arc(sx, sy, 10.5, 0, Math.PI * 2);
    ctx.stroke();
  }

  // Legend
  const items = [
    ["Weekday", "#3b82f6"],
    ["Saturday", "#0d9488"],
    ["Sunday", "#d97706"],
    ["LOF Anomaly", "#dc2626"],
  ];
  let lx = padL;
  ctx.font = "600 10.5px system-ui, sans-serif";
  ctx.textAlign = "left";
  for (const [lbl, c] of items) {
    ctx.fillStyle = c;
    ctx.beginPath();
    ctx.arc(lx + 4, 13, 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#1e293b";
    ctx.fillText(lbl, lx + 12, 16);
    lx += ctx.measureText(lbl).width + 26;
  }

  ctx.fillStyle = "#64748b";
  ctx.font = "500 10.5px system-ui, sans-serif";
  ctx.textAlign = "center";
  ctx.fillText("Total Daily Footfall →", padL + plotW * 0.5, h - 8);

  return screenPts;
}

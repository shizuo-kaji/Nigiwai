/**
 * Unpack compact web JSON trajectory datasets and parse user-uploaded
 * Vadere (.txt / .traj) or CSV trajectory / daily time-series files in the browser.
 */

/**
 * Unpack serialized `{ nFrames, dt, bounds, rois, tracks: [{id, s, x, y}] }`
 * into dense Float64Arrays `x[nAgents * nFrames]`, `y[nAgents * nFrames]`.
 */
export function unpackTrajectory(packed) {
  const nFrames = packed.nFrames | 0;
  const tracks = packed.tracks || [];
  const nAgents = tracks.length;
  const x = new Float64Array(nAgents * nFrames);
  const y = new Float64Array(nAgents * nFrames);
  x.fill(NaN);
  y.fill(NaN);

  const ids = new Int32Array(nAgents);
  for (let i = 0; i < nAgents; i++) {
    const tr = tracks[i];
    ids[i] = tr.id ?? i;
    const s = tr.s | 0;
    const xs = tr.x;
    const ys = tr.y;
    const len = Math.min(xs.length, nFrames - s);
    const rowOff = i * nFrames;
    for (let k = 0; k < len; k++) {
      const vx = xs[k];
      const vy = ys[k];
      if (vx !== null && vy !== null && Number.isFinite(vx) && Number.isFinite(vy)) {
        x[rowOff + s + k] = vx;
        y[rowOff + s + k] = vy;
      }
    }
  }

  return {
    nAgents,
    nFrames,
    dt: packed.dt || 1.0,
    totalAgentsOriginal: packed.totalAgentsOriginal || nAgents,
    bounds: packed.bounds || computeBounds(x, y, nAgents, nFrames),
    ids,
    x,
    y,
    rois: (packed.rois || []).map((r) => [Number(r[0]), Number(r[1])]),
  };
}

export function computeBounds(x, y, nAgents, nFrames) {
  let xmin = Infinity;
  let xmax = -Infinity;
  let ymin = Infinity;
  let ymax = -Infinity;
  const total = nAgents * nFrames;
  for (let i = 0; i < total; i++) {
    const vx = x[i];
    const vy = y[i];
    if (Number.isFinite(vx) && Number.isFinite(vy)) {
      if (vx < xmin) xmin = vx;
      if (vx > xmax) xmax = vx;
      if (vy < ymin) ymin = vy;
      if (vy > ymax) ymax = vy;
    }
  }
  if (!Number.isFinite(xmin)) return [0, 30, 0, 50];
  const px = Math.max(0.5, 0.04 * (xmax - xmin));
  const py = Math.max(0.5, 0.04 * (ymax - ymin));
  return [xmin - px, xmax + px, ymin - py, ymax + py];
}

/**
 * Parse a user-dropped Vadere `postvis.traj` / `.txt` or tracking `.csv` file.
 */
export function parseUploadedTrajectoryText(text, filename = "custom") {
  const lines = text
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith("#"));
  if (lines.length < 2) {
    throw new Error("Uploaded file contains fewer than 2 non-empty lines.");
  }

  const headerLine = lines[0];
  const isComma = headerLine.includes(",");
  const splitRe = isComma ? /,/ : /\s+/;
  const headers = headerLine.split(splitRe).map((h) => h.trim());
  const lower = headers.map((h) => h.toLowerCase());

  // Case 1: Vadere postvis.traj whitespace table
  if (lower.includes("simtime") && lower.includes("startx-pid1")) {
    return parseVadereLines(lines, headers, splitRe, filename);
  }

  // Case 2: Tracking CSV (frame_id, pedestrianId, Xt/x, Yt/y)
  return parseTrackingCsvLines(lines, headers, lower, splitRe, filename);
}

function parseVadereLines(lines, headers, splitRe, filename) {
  const idxPid = headers.indexOf("pedestrianId");
  const idxSt = headers.indexOf("simTime");
  const idxEt = headers.indexOf("endTime-PID1");
  const idxSx = headers.indexOf("startX-PID1");
  const idxSy = headers.indexOf("startY-PID1");
  const idxEx = headers.indexOf("endX-PID1");
  const idxEy = headers.indexOf("endY-PID1");
  const idxTid = headers.indexOf("targetId-PID2");

  const rois = [];
  const rows = [];
  let maxTime = 0;

  for (let l = 1; l < lines.length; l++) {
    const parts = lines[l].split(splitRe);
    if (parts.length < 7) continue;
    const pid = Number(parts[idxPid]);
    const tid = idxTid >= 0 ? Number(parts[idxTid]) : 0;
    const st = Number(parts[idxSt]);
    const et = Number(parts[idxEt]);
    const sx = Number(parts[idxSx]);
    const sy = Number(parts[idxSy]);
    const ex = Number(parts[idxEx]);
    const ey = Number(parts[idxEy]);
    if (!Number.isFinite(pid) || !Number.isFinite(sx) || !Number.isFinite(sy)) continue;
    if (pid < 0 || tid < 0) {
      rois.push([sx, sy]);
      continue;
    }
    if (et > maxTime) maxTime = et;
    rows.push({ pid, st, et, sx, sy, ex, ey });
  }

  // Choose frameStep to keep interactive playback around 150-240 frames
  const frameStep = maxTime > 240 ? Math.ceil(maxTime / 200) : 1.0;
  const nFrames = Math.max(2, Math.round(maxTime / frameStep) + 1);

  const pidMap = new Map();
  for (const r of rows) {
    if (!pidMap.has(r.pid)) pidMap.set(r.pid, pidMap.size);
  }
  const nAgents = pidMap.size;
  const x = new Float64Array(nAgents * nFrames).fill(NaN);
  const y = new Float64Array(nAgents * nFrames).fill(NaN);
  const ids = new Int32Array(nAgents);
  for (const [rawId, idx] of pidMap.entries()) ids[idx] = rawId;

  for (const r of rows) {
    const aIdx = pidMap.get(r.pid);
    const sf = Math.max(0, Math.round(r.st / frameStep));
    const ef = Math.min(nFrames, Math.round(r.et / frameStep) + 1);
    const count = ef - sf;
    if (count <= 0) continue;
    const base = aIdx * nFrames;
    for (let k = 0; k < count; k++) {
      const frac = count === 1 ? 0 : k / (count - 1);
      x[base + sf + k] = r.sx + frac * (r.ex - r.sx);
      y[base + sf + k] = r.sy + frac * (r.ey - r.sy);
    }
  }

  const bounds = computeBounds(x, y, nAgents, nFrames);
  return {
    nAgents,
    nFrames,
    dt: frameStep,
    totalAgentsOriginal: nAgents,
    bounds,
    ids,
    x,
    y,
    rois,
    sourceName: filename,
  };
}

function parseTrackingCsvLines(lines, headers, lower, splitRe, filename) {
  const findCol = (cands) => {
    for (const c of cands) {
      const idx = lower.indexOf(c);
      if (idx >= 0) return idx;
    }
    return -1;
  };

  const idxFr = findCol(["frame_id", "frame", "t", "step"]);
  const idxId = findCol(["pedestrianid", "track_id", "id", "pid", "agent_id"]);
  const idxX = findCol(["xt", "tx", "x"]);
  const idxY = findCol(["yt", "ty", "y"]);

  if (idxFr < 0 || idxId < 0 || idxX < 0 || idxY < 0) {
    throw new Error(
      `CSV must contain frame, id, x, y columns (found: ${headers.join(", ")})`
    );
  }

  const byAgent = new Map();
  let minFr = Infinity;
  let maxFr = -Infinity;
  let maxCoord = 0;

  for (let l = 1; l < lines.length; l++) {
    const parts = lines[l].split(splitRe);
    if (parts.length <= Math.max(idxFr, idxId, idxX, idxY)) continue;
    const fr = Math.round(Number(parts[idxFr]));
    const pid = Math.round(Number(parts[idxId]));
    const vx = Number(parts[idxX]);
    const vy = Number(parts[idxY]);
    if (!Number.isFinite(fr) || !Number.isFinite(pid) || !Number.isFinite(vx) || !Number.isFinite(vy)) {
      continue;
    }
    if (fr < minFr) minFr = fr;
    if (fr > maxFr) maxFr = fr;
    maxCoord = Math.max(maxCoord, Math.abs(vx), Math.abs(vy));
    if (!byAgent.has(pid)) byAgent.set(pid, []);
    byAgent.get(pid).push({ fr, vx, vy });
  }

  const scale = maxCoord > 300 ? 1 / 80 : 1.0;
  const spanFrames = Math.max(2, maxFr - minFr + 1);
  const frameSkip = spanFrames > 260 ? Math.ceil(spanFrames / 200) : 1;
  const nFrames = Math.ceil(spanFrames / frameSkip);

  const kept = [];
  for (const [pid, obs] of byAgent.entries()) {
    if (obs.length < 3) continue;
    obs.sort((a, b) => a.fr - b.fr);
    kept.push([pid, obs]);
  }

  const nAgents = kept.length;
  const x = new Float64Array(nAgents * nFrames).fill(NaN);
  const y = new Float64Array(nAgents * nFrames).fill(NaN);
  const ids = new Int32Array(nAgents);

  for (let i = 0; i < nAgents; i++) {
    const [pid, obs] = kept[i];
    ids[i] = pid;
    const rowOff = i * nFrames;
    for (let k = 0; k < obs.length - 1; k++) {
      const a = obs[k];
      const b = obs[k + 1];
      const f0 = a.fr - minFr;
      const f1 = b.fr - minFr;
      if (f1 <= f0) continue;
      for (let f = f0; f <= f1; f++) {
        if (f % frameSkip !== 0) continue;
        const outIdx = (f / frameSkip) | 0;
        if (outIdx >= 0 && outIdx < nFrames) {
          const w = (f - f0) / (f1 - f0);
          x[rowOff + outIdx] = (a.vx + w * (b.vx - a.vx)) * scale;
          y[rowOff + outIdx] = (a.vy + w * (b.vy - a.vy)) * scale;
        }
      }
    }
  }

  return {
    nAgents,
    nFrames,
    dt: frameSkip / 24.0,
    totalAgentsOriginal: nAgents,
    bounds: computeBounds(x, y, nAgents, nFrames),
    ids,
    x,
    y,
    rois: [],
    sourceName: filename,
  };
}

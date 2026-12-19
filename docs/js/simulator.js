/**
 * Interactive In-Browser Pedestrian Shopping Street Simulator.
 *
 * Generates live 2D shopping vs. passing trajectories with configurable:
 * - Number of shoppers (visit 2-4 shops and browse/dwell near storefronts)
 * - Number of passersby (walk briskly along the thoroughfare, optionally in social pairs)
 * - Group ratio (fraction of agents walking together in coordinated pairs/trios)
 * - Shop dwell duration and coordinate tracking noise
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

export function generateSimulatedStreet({
  nShoppers = 36,
  nPassers = 64,
  dwellFrames = 18,
  groupRatio = 0.25,
  speed = 0.65,
  nFrames = 160,
  seed = 2026,
} = {}) {
  const rand = mulberry32(seed);
  const width = 30.0;
  const height = 50.0;

  // 8 shops lining the left (x=3.2) and right (x=26.8) sides of a 30x50 shopping arcade
  const shops = [
    { id: 1, type: "rect", x: 1.4, y: 8.0, w: 3.0, h: 5.0, waitingTime: Math.round(dwellFrames), cx: 5.2, cy: 10.5 },
    { id: 2, type: "rect", x: 1.4, y: 18.0, w: 3.0, h: 5.0, waitingTime: Math.round(dwellFrames * 1.3), cx: 5.2, cy: 20.5 },
    { id: 3, type: "rect", x: 1.4, y: 28.0, w: 3.0, h: 5.0, waitingTime: Math.round(dwellFrames * 0.8), cx: 5.2, cy: 30.5 },
    { id: 4, type: "rect", x: 1.4, y: 38.0, w: 3.0, h: 5.0, waitingTime: Math.round(dwellFrames), cx: 5.2, cy: 40.5 },
    { id: 5, type: "rect", x: 25.6, y: 8.0, w: 3.0, h: 5.0, waitingTime: Math.round(dwellFrames * 1.2), cx: 24.8, cy: 10.5 },
    { id: 6, type: "rect", x: 25.6, y: 18.0, w: 3.0, h: 5.0, waitingTime: Math.round(dwellFrames * 0.7), cx: 24.8, cy: 20.5 },
    { id: 7, type: "rect", x: 25.6, y: 28.0, w: 3.0, h: 5.0, waitingTime: Math.round(dwellFrames * 1.4), cx: 24.8, cy: 30.5 },
    { id: 8, type: "rect", x: 25.6, y: 38.0, w: 3.0, h: 5.0, waitingTime: Math.round(dwellFrames), cx: 24.8, cy: 40.5 },
  ];

  const obstacles = [
    { type: "rect", x: 0.2, y: 0.5, w: 1.1, h: 49.0 },
    { type: "rect", x: 28.7, y: 0.5, w: 1.1, h: 49.0 },
  ];

  const nTotal = Math.max(2, (nShoppers | 0) + (nPassers | 0));
  const x = new Float64Array(nTotal * nFrames).fill(NaN);
  const y = new Float64Array(nTotal * nFrames).fill(NaN);
  const ids = new Int32Array(nTotal);

  let cursor = 0;

  // Helper to simulate one agent (or coordinated pair) along waypoints
  function spawnAgent(isShopper, leaderTrack, pairOffset) {
    const idx = cursor++;
    ids[idx] = idx + 1;
    const row = idx * nFrames;

    if (leaderTrack) {
      for (let f = 0; f < nFrames; f++) {
        const lx = leaderTrack.x[f];
        const ly = leaderTrack.y[f];
        if (Number.isFinite(lx) && Number.isFinite(ly)) {
          x[row + f] = Math.min(27.8, Math.max(2.2, lx + pairOffset[0] + (rand() - 0.5) * 0.05));
          y[row + f] = Math.min(49.2, Math.max(0.8, ly + pairOffset[1] + (rand() - 0.5) * 0.05));
        }
      }
      return null;
    }

    const dirDown = rand() < 0.5;
    let px = 8.0 + rand() * 14.0;
    let py = dirDown ? 1.5 + rand() * 12.0 : 48.5 - rand() * 12.0;
    const startFrame = Math.floor(rand() * Math.min(35, Math.floor(nFrames * 0.25)));
    const agentSpeed = speed * (0.82 + 0.36 * rand());

    const waypoints = [];
    if (isShopper) {
      const nVisits = 2 + Math.floor(rand() * 3);
      const chosen = [];
      for (let v = 0; v < nVisits; v++) {
        chosen.push(shops[Math.floor(rand() * shops.length)]);
      }
      chosen.sort((a, b) => (dirDown ? a.cy - b.cy : b.cy - a.cy));
      for (const sh of chosen) {
        waypoints.push({
          tx: sh.cx + (rand() - 0.5) * 1.4,
          ty: sh.cy + (rand() - 0.5) * 2.2,
          wait: Math.max(4, Math.round(sh.waitingTime * (0.7 + 0.6 * rand()))),
        });
      }
    }
    waypoints.push({
      tx: 8.5 + rand() * 13.0,
      ty: dirDown ? 49.0 : 1.0,
      wait: 0,
    });

    let wpIdx = 0;
    let waitLeft = 0;
    const lxArr = new Float64Array(nFrames).fill(NaN);
    const lyArr = new Float64Array(nFrames).fill(NaN);

    for (let f = startFrame; f < nFrames; f++) {
      if (wpIdx >= waypoints.length) {
        // Re-circulate from opposite entrance so steady-state crowd remains active
        const nextDown = rand() < 0.5;
        px = 8.0 + rand() * 14.0;
        py = nextDown ? 1.5 : 48.5;
        waypoints.length = 0;
        if (isShopper) {
          const sh1 = shops[Math.floor(rand() * shops.length)];
          const sh2 = shops[Math.floor(rand() * shops.length)];
          waypoints.push({
            tx: sh1.cx + (rand() - 0.5) * 1.3,
            ty: sh1.cy + (rand() - 0.5) * 2.0,
            wait: Math.max(4, Math.round(sh1.waitingTime)),
          });
          waypoints.push({
            tx: sh2.cx + (rand() - 0.5) * 1.3,
            ty: sh2.cy + (rand() - 0.5) * 2.0,
            wait: Math.max(4, Math.round(sh2.waitingTime)),
          });
        }
        waypoints.push({ tx: 8.5 + rand() * 13.0, ty: nextDown ? 49.0 : 1.0, wait: 0 });
        wpIdx = 0;
      }

      const wp = waypoints[wpIdx];
      if (waitLeft > 0) {
        // Micro-browsing motion in front of shop display
        px += (rand() - 0.5) * 0.08;
        py += (rand() - 0.5) * 0.08;
        waitLeft--;
        if (waitLeft === 0) wpIdx++;
      } else {
        const dx = wp.tx - px;
        const dy = wp.ty - py;
        const dist = Math.hypot(dx, dy);
        if (dist <= agentSpeed) {
          px = wp.tx;
          py = wp.ty;
          if (wp.wait > 0) {
            waitLeft = wp.wait;
          } else {
            wpIdx++;
          }
        } else {
          // Slight natural lateral sway for strangers walking along street
          const sway = isShopper ? 0.06 : 0.14;
          px += (dx / dist) * agentSpeed + (rand() - 0.5) * sway;
          py += (dy / dist) * agentSpeed + (rand() - 0.5) * (sway * 0.8);
        }
      }

      px = Math.min(27.8, Math.max(2.2, px));
      py = Math.min(49.5, Math.max(0.5, py));
      x[row + f] = px;
      y[row + f] = py;
      lxArr[f] = px;
      lyArr[f] = py;
    }

    return { x: lxArr, y: lyArr };
  }

  let sLeft = nShoppers | 0;
  while (sLeft > 0) {
    const makePair = sLeft >= 2 && rand() < groupRatio;
    const leader = spawnAgent(true, null, null);
    sLeft--;
    if (makePair && leader) {
      spawnAgent(true, leader, [0.55 * (rand() < 0.5 ? 1 : -1), (rand() - 0.5) * 0.35]);
      sLeft--;
    }
  }

  let pLeft = nPassers | 0;
  while (pLeft > 0) {
    const makePair = pLeft >= 2 && rand() < groupRatio * 0.5;
    const leader = spawnAgent(false, null, null);
    pLeft--;
    if (makePair && leader) {
      spawnAgent(false, leader, [0.6 * (rand() < 0.5 ? 1 : -1), (rand() - 0.5) * 0.25]);
      pLeft--;
    }
  }

  return {
    floorplan: {
      bounds: [0, width, 0, height],
      obstacles,
      sources: [
        { type: "rect", x: 9.0, y: 0.6, w: 12.0, h: 1.5 },
        { type: "rect", x: 9.0, y: 47.9, w: 12.0, h: 1.5 },
      ],
      shops,
      exits: [],
    },
    traj: {
      nAgents: nTotal,
      nFrames,
      dt: 1.0,
      totalAgentsOriginal: nTotal,
      bounds: [0, width, 0, height],
      ids,
      x,
      y,
      rois: shops.map((s) => [s.cx, s.cy]),
    },
  };
}

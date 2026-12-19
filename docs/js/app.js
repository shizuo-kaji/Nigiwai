/**
 * Main UI Controller for Nigiwai Interactive Web Demo (GitHub Pages).
 */
import { unpackTrajectory, parseUploadedTrajectoryText } from "./parsers.js";
import { generateSimulatedStreet } from "./simulator.js";
import {
  applyTrackingErrors,
  buildRoiGrid,
  computeKinematicMetrics,
  computeRandomnessMetrics,
  getFramePhasors,
  computeRbfVectorField,
} from "./metrics.js";
import {
  smoothCurve,
  forecastDayFromMorning,
  computeDayEmbeddingAndAnomalies,
  computeGrangerAndLagProfile,
} from "./timeseries.js";
import {
  renderSpatialArena,
  renderLineChart,
  chartClientXToIndex,
  renderUnitCirclePhasors,
  renderVectorFieldCanvas,
  renderDayScatter,
} from "./renderer.js";

/* ===================== Bilingual Dictionary (EN / JA) ===================== */
const I18N = {
  en: {
    hero_sub:
      "Quantifying urban & commercial bustle (“Nigiwai”) from pedestrian trajectories, velocity randomness, Gaussian RBF vector fields, and macro people-flow time series — distinguishing active engagement from mere crowd congestion.",
    tab1: "1. Kinematic Nigiwai (IEEE Access)",
    tab2: "2. Velocity Randomness (Circular Stats)",
    tab3: "3. RBF Vector Field (Curl & Div)",
    tab4: "4. Macro People-Flow Time Series",
    tab5: "5. Math, Data & Python API",
    kin_dataset_title: "Scenario & Input Trajectory",
    preset_benchmark: "Preset Benchmark",
    sim_params: "Live Agent Crowd Generator",
    upload_prompt: "Drop your Vadere .traj/.txt or Tracking .csv",
    kin_params_title: "Kinematic Hyperparameters",
    heatmap_layer: "ROI Heatmap Overlay",
    compare_pane: "Right Viewport Comparison",
    robustness_title: "Tracking Error Stress-Test (Sec. IV-C)",
    arena_heading: "Spatial Trajectory & ROI Heatmap (Click canvas to place custom ROI probe)",
    kin_chart_title: "Global Nigiwai Time Series (Click or drag chart to scrub frames)",
    rnd_title: "Circular Statistics & Speed Entropy",
    rnd_desc:
      "Patent JP 7099771 B1: Measures bustle purely from velocity unit vectors on the complex circle and speed entropy — requiring zero pairwise distance O(N²) computation and preserving pedestrian privacy even under sparse sub-sampling.",
    vf_title: "Gaussian RBF Velocity Field",
    vf_desc:
      "Interpolates sparse pedestrian velocity observations into a smooth 2D field u(x, y) via Gaussian radial basis functions, analytically evaluating rotational bustle |curl u| and gathering sinks (div u).",
    ts_title: "Macro People-Flow Time Series",
    ts_desc:
      "100% synthetic 120-day 10-minute footfall benchmark demonstrating curve smoothing, morning-to-full-day forecasting, weekday/weekend/anomaly embedding, and VAR Granger causality.",
  },
  ja: {
    hero_sub:
      "歩行者軌跡・移動速度ベクトルのランダム性・ガウスRBFベクトル場・マクロ人流時系列から街や商業空間の「賑わい（Nigiwai）」を定量化し、単なる通行混雑と本質的な滞留・回遊アクティビティを識別します。",
    tab1: "1. 相対運動学 Nigiwai (IEEE Access)",
    tab2: "2. 速度ランダム性指標 (方向統計・エントロピー)",
    tab3: "3. RBF 速度ベクトル場 (Curl & Div)",
    tab4: "4. マクロ人流・時系列解析",
    tab5: "5. 数理定義・データ形式・Python API",
    kin_dataset_title: "シナリオ選択・軌跡データ入力",
    preset_benchmark: "プリセット・ベンチマーク",
    sim_params: "ブラウザ内リアルタイム群衆シミュレータ",
    upload_prompt: "手元の Vadere (.traj/.txt) や追跡 CSV をドロップ",
    kin_params_title: "ハイパーパラメータ設定",
    heatmap_layer: "ROI ヒートマップ表示モード",
    compare_pane: "右ビューポートの比較対象",
    robustness_title: "追跡欠損・ID入替ロバスト性検証 (Sec. IV-C)",
    arena_heading: "歩行者軌跡・ROI ヒートマップ（キャンバスをクリックして任意のROI点を追加）",
    kin_chart_title: "大域 Nigiwai 時系列グラフ（グラフのクリック／ドラッグでフレーム移動）",
    rnd_title: "方向統計モーメント & 速さエントロピー",
    rnd_desc:
      "特許第7099771号：速度単位ベクトルの複素円モーメントと速さエントロピーのみで賑わいを評価。O(N²) のペア距離計算や長期追跡IDが不要で、疎なサンプリングでもプライバシーを保護しつつ計測可能です。",
    vf_title: "ガウス RBF 速度ベクトル場補間",
    vf_desc:
      "離散的な歩行者速度ベクトルから滑らかな2次元速度場 u(x, y) をガウスRBFで補間し、解析的な回転 |curl u|（滞留・渦）および発散 div u（集散スポット）を可視化します。",
    ts_title: "マクロ人流・時系列解析",
    ts_desc:
      "100%合成の120日間・10分刻み人流ベンチマーク（非公開実データ不使用）：曲線平滑化、午前データからの終日予測、平日/休日/異常日の低次元埋め込み・LOF異常検知、VARグレンジャー因果検定。",
  },
};

/* ===================== Application State ===================== */
const state = {
  lang: "en",
  activeTab: "tab-kinematics",
  cache: new Map(),
  bgImages: new Map(),

  // Tab 1: Kinematics
  kinScenarioId: "density_challenge",
  kinDataset: null, // { floorplan, primary, primaryLabel, comparison, comparisonLabel, monitoredIndices }
  kinPrimaryNoisy: null,
  kinCompNoisy: null,
  kinRoiGrid: null,
  kinMetricsLeft: null,
  kinMetricsRight: null,
  kinDensityMode: false,
  kinCustomProbes: [],
  kinLastViewport: null,
  kinPlaying: true,
  kinFrame: 35,
  kinSpeed: 1.0,

  // Tab 2: Randomness
  rndSweepData: null,
  rndResults: [],
  rndFrame: 40,

  // Tab 3: Vector Field
  vfDataset: null,
  vfResult: null,
  vfFrame: 35,

  // Tab 4: Macro Time-Series
  tsData: null,
  tsSelectedDay: 14,
  tsEmbedding: null,
  tsScatterPts: [],
  tsGranger: null,
};

/* ===================== Dataset Loader ===================== */
async function loadJsonPreset(name) {
  if (state.cache.has(name)) return state.cache.get(name);
  const resp = await fetch(`data/${name}.json`);
  if (!resp.ok) throw new Error(`Failed to fetch data/${name}.json (${resp.status})`);
  const raw = await resp.json();
  state.cache.set(name, raw);
  return raw;
}

function getFloorplanImage(url) {
  if (!url) return null;
  if (state.bgImages.has(url)) return state.bgImages.get(url);
  const img = new Image();
  img.onload = () => renderCurrentTab();
  img.src = url;
  state.bgImages.set(url, img);
  return img;
}

/* ===================== Tab 1: Kinematic Nigiwai ===================== */
async function loadKinematicScenario(id) {
  state.kinScenarioId = id;
  state.kinCustomProbes = [];
  const simPanel = document.getElementById("liveSimControls");

  if (id === "live_sim") {
    simPanel.classList.remove("hidden");
    rebuildLiveSimulation();
    return;
  }
  simPanel.classList.add("hidden");

  const raw = await loadJsonPreset(id);
  const primary = unpackTrajectory(raw.primary);
  const comparison = raw.comparison ? unpackTrajectory(raw.comparison) : null;

  state.kinDataset = {
    title: raw.title,
    description: raw.description || "",
    defaults: raw.defaults || { w_d: 0.4, w_v: 0.001, alpha: 0.9, beta: 0.9, roiNx: 24, roiNy: 40 },
    floorplan: raw.floorplan,
    primaryLabel: raw.primaryLabel || "Primary",
    primary,
    comparisonLabel: raw.comparisonLabel || null,
    comparison,
    monitoredIndices: raw.monitoredIndices || [],
  };

  // Apply preset defaults to sliders
  const d = state.kinDataset.defaults;
  state.kinDensityMode = false;
  document.getElementById("densityModeBtn").classList.remove("active");

  const logWv = Math.max(-3.3, Math.min(1.0, Math.log10(d.w_v || 0.001)));
  document.getElementById("kinWvSlider").value = logWv.toFixed(2);
  document.getElementById("kinWdSlider").value = String(d.w_d || 0.4);
  document.getElementById("kinAlphaSlider").value = String(d.alpha ?? 0.9);
  document.getElementById("kinBetaSlider").value = String(d.beta ?? 0.9);

  // Switch right-pane mode automatically when preset has no paired scenario
  const rightSel = document.getElementById("kinRightMode");
  if (!comparison && rightSel.value === "scenario") {
    rightSel.value = "density";
  } else if (comparison && id !== "mot16_04" && id !== "supermarket") {
    rightSel.value = "scenario";
  }

  document.getElementById("kinScenarioDesc").textContent = state.kinDataset.description;
  state.kinFrame = Math.min(35, primary.nFrames - 1);
  recomputeKinematics(true);
}

function rebuildLiveSimulation() {
  const nShoppers = Number(document.getElementById("simShoppers").value);
  const nPassers = Number(document.getElementById("simPassers").value);
  const dwellFrames = Number(document.getElementById("simDwell").value);
  const groupRatio = Number(document.getElementById("simGroup").value);

  document.getElementById("simShoppersVal").textContent = String(nShoppers);
  document.getElementById("simPassersVal").textContent = String(nPassers);
  document.getElementById("simDwellVal").textContent = String(dwellFrames);
  document.getElementById("simGroupVal").textContent = groupRatio.toFixed(2);

  const simShop = generateSimulatedStreet({
    nShoppers,
    nPassers,
    dwellFrames,
    groupRatio,
    nFrames: 160,
    seed: (Date.now() & 0xffff) || 2026,
  });
  const simPassOnly = generateSimulatedStreet({
    nShoppers: 0,
    nPassers: Math.max(20, Math.round((nShoppers + nPassers) * 1.4)),
    dwellFrames: 0,
    groupRatio: 0.05,
    nFrames: 160,
    seed: 777,
  });

  state.kinDataset = {
    title: "Live Browser Shopping Arcade Simulator",
    description:
      "Real-time synthetic shopping street generated in your browser: left panel mixes active shoppers and social pairs; right panel shows 1.4× more pure passersby.",
    defaults: { w_d: 0.9, w_v: 0.04, alpha: 0.85, beta: 0.85, roiNx: 22, roiNy: 36 },
    floorplan: simShop.floorplan,
    primaryLabel: `Live Mix (${nShoppers} Shoppers + ${nPassers} Passers)`,
    primary: simShop.traj,
    comparisonLabel: `Pure Passersby (${simPassOnly.traj.nAgents} Passers)`,
    comparison: simPassOnly.traj,
    monitoredIndices: [],
  };

  document.getElementById("kinWvSlider").value = Math.log10(0.04).toFixed(2);
  document.getElementById("kinWdSlider").value = "0.90";
  document.getElementById("kinScenarioDesc").textContent = state.kinDataset.description;
  state.kinFrame = 30;
  recomputeKinematics(true);
}

function readKinematicSliderParams() {
  const logWv = Number(document.getElementById("kinWvSlider").value);
  const w_v = state.kinDensityMode ? Infinity : Math.pow(10, logWv);
  const w_d = Number(document.getElementById("kinWdSlider").value);
  const alpha = Number(document.getElementById("kinAlphaSlider").value);
  const beta = Number(document.getElementById("kinBetaSlider").value);
  const dropout = Number(document.getElementById("kinDropSlider").value);
  const splits = Number(document.getElementById("kinSplitSlider").value);

  document.getElementById("kinWvVal").textContent = state.kinDensityMode
    ? "∞ (Density)"
    : w_v < 0.01
    ? w_v.toFixed(4)
    : w_v.toFixed(3);
  document.getElementById("kinWdVal").textContent = w_d.toFixed(2);
  document.getElementById("kinAlphaVal").textContent = `${alpha.toFixed(2)} / ${beta.toFixed(2)}`;
  document.getElementById("kinDropVal").textContent = `${Math.round(dropout * 100)}%`;
  document.getElementById("kinSplitVal").textContent = String(splits);

  return { w_v, w_d, alpha, beta, dropout, splits };
}

function recomputeKinematics(rebuildNoise = false) {
  const ds = state.kinDataset;
  if (!ds) return;
  const { w_v, w_d, alpha, beta, dropout, splits } = readKinematicSliderParams();

  if (rebuildNoise || !state.kinPrimaryNoisy) {
    state.kinPrimaryNoisy = applyTrackingErrors(ds.primary, dropout, splits, 101);
    state.kinCompNoisy = ds.comparison
      ? applyTrackingErrors(ds.comparison, dropout, splits, 202)
      : null;
  }

  const bounds = ds.floorplan?.bounds || ds.primary.bounds;
  const nx = ds.defaults?.roiNx || 24;
  const ny = ds.defaults?.roiNy || 38;
  state.kinRoiGrid = buildRoiGrid(bounds, nx, ny);

  const heatMode = document.getElementById("kinHeatmapMode").value;
  const gridArg = heatMode === "off" ? null : state.kinRoiGrid;

  state.kinMetricsLeft = computeKinematicMetrics(state.kinPrimaryNoisy, {
    w_d,
    w_v,
    alpha,
    beta,
    roiGrid: gridArg,
    customProbes: state.kinCustomProbes,
  });

  const rightMode = document.getElementById("kinRightMode").value;
  if (rightMode === "scenario" && state.kinCompNoisy) {
    state.kinMetricsRight = computeKinematicMetrics(state.kinCompNoisy, {
      w_d,
      w_v,
      alpha,
      beta,
      roiGrid: gridArg,
      customProbes: state.kinCustomProbes,
    });
  } else if (rightMode === "density" || (rightMode === "scenario" && !state.kinCompNoisy)) {
    state.kinMetricsRight = computeKinematicMetrics(state.kinPrimaryNoisy, {
      w_d,
      w_v: Infinity,
      alpha,
      beta,
      roiGrid: gridArg,
      customProbes: state.kinCustomProbes,
    });
  } else {
    state.kinMetricsRight = null;
  }

  const maxFrames = state.kinPrimaryNoisy.nFrames;
  const fSlider = document.getElementById("kinFrameSlider");
  fSlider.max = String(Math.max(1, maxFrames - 1));
  if (state.kinFrame >= maxFrames) state.kinFrame = maxFrames - 1;

  updateKinematicKpis();
  renderKinematicsView();
}

function updateKinematicKpis() {
  const ds = state.kinDataset;
  const mL = state.kinMetricsLeft;
  const mR = state.kinMetricsRight;
  if (!ds || !mL) return;

  const rightMode = document.getElementById("kinRightMode").value;
  const usePairedScenario = rightMode === "scenario" && state.kinCompNoisy;

  document.getElementById("kpiLeftTitle").textContent = ds.primaryLabel;
  document.getElementById("kpiLeftPed").textContent = `Ped: ${mL.globalPedScore.toFixed(2)}`;
  document.getElementById("kpiLeftRoi").textContent = `Global ROI: ${mL.globalRoiScore.toFixed(4)}`;

  if (mR) {
    const rTitle = usePairedScenario
      ? ds.comparisonLabel
      : `${ds.primaryLabel} (Density Wᵥ=∞)`;
    document.getElementById("kpiRightTitle").textContent = rTitle;
    document.getElementById("kpiRightPed").textContent = `Ped: ${mR.globalPedScore.toFixed(2)}`;
    document.getElementById("kpiRightRoi").textContent = `Global ROI: ${mR.globalRoiScore.toFixed(4)}`;

    const denom = mR.globalRoiScore > 1e-6 ? mR.globalRoiScore : mR.globalPedScore;
    const numer = mR.globalRoiScore > 1e-6 ? mL.globalRoiScore : mL.globalPedScore;
    const ratio = denom > 1e-9 ? numer / denom : 0;
    const sepEl = document.getElementById("kpiSeparation");
    sepEl.textContent = ratio >= 100 ? `${ratio.toFixed(0)}×` : `${ratio.toFixed(2)}×`;
    sepEl.style.color = usePairedScenario
      ? ratio > 1.15
        ? "#059669"
        : "#dc2626"
      : "#1d4ed8";
    document.getElementById("kpiSepNote").textContent = usePairedScenario
      ? ratio > 1.15
        ? "✓ Shopping clearly beats Passing"
        : "⚠ Indistinguishable (increase velocity sensitivity)"
      : "Proposed Nigiwai vs. Pure Density";
  } else {
    document.getElementById("kpiRightTitle").textContent = "Comparison Off";
    document.getElementById("kpiRightPed").textContent = "—";
    document.getElementById("kpiRightRoi").textContent = "Single viewport mode";
    document.getElementById("kpiSeparation").textContent = "—";
  }
}

function renderKinematicsView() {
  const ds = state.kinDataset;
  const mL = state.kinMetricsLeft;
  if (!ds || !mL) return;

  const rightMode = document.getElementById("kinRightMode").value;
  const heatMode = document.getElementById("kinHeatmapMode").value;
  const arenaGrid = document.getElementById("kinArenaGrid");
  const rightWrap = document.getElementById("kinRightWrap");

  if (rightMode === "single" || !state.kinMetricsRight) {
    arenaGrid.classList.add("single");
    rightWrap.classList.add("hidden");
  } else {
    arenaGrid.classList.remove("single");
    rightWrap.classList.remove("hidden");
  }

  const bgImg = getFloorplanImage(ds.floorplan?.backgroundImage);
  const usePaired = rightMode === "scenario" && state.kinCompNoisy;

  // Shared color scale when comparing two scenarios with identical parameters
  let sharedRoiMax = null;
  if (usePaired && state.kinMetricsRight && mL.localRoi && state.kinMetricsRight.localRoi) {
    sharedRoiMax = Math.max(
      1e-5,
      (mL.globalRoiScore || 0.01) * 6.0,
      (state.kinMetricsRight.globalRoiScore || 0.01) * 6.0
    );
  }

  state.kinLastViewport = renderSpatialArena(document.getElementById("kinCanvasLeft"), {
    traj: state.kinPrimaryNoisy,
    metrics: mL,
    frame: state.kinFrame,
    floorplan: ds.floorplan,
    bgImage: bgImg,
    roiGrid: state.kinRoiGrid,
    heatmapMode: heatMode,
    roiScaleMax: sharedRoiMax,
    customProbes: state.kinCustomProbes,
    monitoredIndices: ds.monitoredIndices || [],
    titleBadge: state.kinDensityMode ? `${ds.primaryLabel} [Wᵥ=∞]` : ds.primaryLabel,
  });

  if (rightMode !== "single" && state.kinMetricsRight) {
    const rightTraj = usePaired ? state.kinCompNoisy : state.kinPrimaryNoisy;
    const rightBadge = usePaired ? ds.comparisonLabel : "Density Baseline (Wᵥ = ∞)";
    renderSpatialArena(document.getElementById("kinCanvasRight"), {
      traj: rightTraj,
      metrics: state.kinMetricsRight,
      frame: Math.min(state.kinFrame, rightTraj.nFrames - 1),
      floorplan: ds.floorplan,
      bgImage: bgImg,
      roiGrid: state.kinRoiGrid,
      heatmapMode: heatMode,
      roiScaleMax: usePaired ? sharedRoiMax : null,
      customProbes: state.kinCustomProbes,
      monitoredIndices: usePaired ? [] : ds.monitoredIndices || [],
      titleBadge: rightBadge,
    });
  }

  // Time-series chart
  const useRoiSeries = heatMode !== "off" && mL.frameRoiScore;
  const chartSeries = [
    {
      label: useRoiSeries ? `${ds.primaryLabel} (ROI)` : `${ds.primaryLabel} (Ped)`,
      data: useRoiSeries ? mL.frameRoiScore : mL.framePedScore,
      color: "#dc2626",
      width: 2.2,
    },
  ];

  if (usePaired && state.kinMetricsRight) {
    chartSeries.push({
      label: useRoiSeries
        ? `${ds.comparisonLabel} (ROI)`
        : `${ds.comparisonLabel} (Ped)`,
      data: useRoiSeries
        ? state.kinMetricsRight.frameRoiScore
        : state.kinMetricsRight.framePedScore,
      color: "#2563eb",
      width: 2.0,
    });
  }

  const probeColors = ["#0891b2", "#9333ea", "#ea580c", "#16a34a"];
  mL.probeSeries.forEach((pSer, idx) => {
    chartSeries.push({
      label: `Custom ROI#${idx + 1}`,
      data: pSer,
      color: probeColors[idx % probeColors.length],
      width: 1.6,
      dash: [5, 3],
    });
  });

  renderLineChart(document.getElementById("kinChartCanvas"), {
    series: chartSeries,
    cursorIndex: state.kinFrame,
    xAxisLabel: "Frame t",
  });

  document.getElementById("kinFrameSlider").value = String(state.kinFrame);
  document.getElementById("kinFrameReadout").textContent = `Frame ${state.kinFrame}/${
    state.kinPrimaryNoisy.nFrames - 1
  }`;
}

/* ===================== Tab 2: Velocity-Randomness Nigiwai ===================== */
async function ensureRandomnessLoaded() {
  if (!state.rndSweepData) {
    const raw = await loadJsonPreset("ratio_sweep");
    state.rndSweepData = {
      ...raw,
      unpacked: raw.series.map((item) => ({
        ratioPct: item.ratioPct,
        label: item.label,
        traj: unpackTrajectory(item.traj),
      })),
    };
  }
  recomputeRandomness();
}

function recomputeRandomness() {
  if (!state.rndSweepData) return;
  const window = Number(document.getElementById("rndWinSlider").value);
  const weightAll = Number(document.getElementById("rndWallSlider").value);
  const weightEntropy = Number(document.getElementById("rndWentSlider").value);
  const weightR1All = Number(document.getElementById("rndQrSlider").value);
  const samplingRatio = Number(document.getElementById("rndSampSlider").value);
  const noiseStd = Number(document.getElementById("rndNoiseSlider").value);

  document.getElementById("rndWinVal").textContent = String(window);
  document.getElementById("rndWallVal").textContent = weightAll.toFixed(2);
  document.getElementById("rndWentVal").textContent = weightEntropy.toFixed(2);
  document.getElementById("rndQrVal").textContent = weightR1All.toFixed(2);
  document.getElementById("rndSampVal").textContent = `${Math.round(samplingRatio * 100)}%`;
  document.getElementById("rndNoiseVal").textContent = noiseStd.toFixed(2);

  const yBounds = state.rndSweepData.yBounds || [5, 45];
  state.rndResults = state.rndSweepData.unpacked.map((item, idx) =>
    computeRandomnessMetrics(item.traj, {
      window,
      weightR1Each: 0.0,
      weightR1All,
      weightAll,
      weightEntropy,
      samplingRatio,
      noiseStd,
      yBounds,
      seed: 500 + idx,
    })
  );

  const maxFr = state.rndSweepData.unpacked[0].traj.nFrames - 1;
  const fSlider = document.getElementById("rndFrameSlider");
  fSlider.min = String(window + 1);
  fSlider.max = String(maxFr);
  state.rndFrame = Math.max(window + 1, Math.min(maxFr, Number(fSlider.value)));
  renderRandomnessView();
}

function renderRandomnessView() {
  if (!state.rndSweepData || state.rndResults.length === 0) return;
  const selIdx = Number(document.getElementById("rndRatioSelect").value) || 0;
  const item = state.rndSweepData.unpacked[selIdx];
  const res = state.rndResults[selIdx];

  document.getElementById("rndFrameLabel").textContent = `${item.label} — Frame ${state.rndFrame}`;
  const phasors = getFramePhasors(res, item.traj.nAgents, item.traj.nFrames, state.rndFrame);
  renderUnitCirclePhasors(document.getElementById("rndPhasorCanvas"), phasors);

  // 5-ratio time series
  const palette = ["#64748b", "#0ea5e9", "#10b981", "#f59e0b", "#dc2626"];
  const s0 = res.startFrame;
  renderLineChart(document.getElementById("rndSeriesCanvas"), {
    series: state.rndSweepData.unpacked.map((u, idx) => ({
      label: `${u.ratioPct}%`,
      data: state.rndResults[idx].nigiwai.subarray(s0),
      color: palette[idx],
      width: idx === selIdx ? 2.6 : 1.5,
    })),
    cursorIndex: Math.max(0, state.rndFrame - s0),
    yMinFixed: 0,
    yMaxFixed: 1.0,
    xAxisLabel: "Windowed Frame",
  });

  // Ratio response curve (0%, 20%, 50%, 80%, 100%) reproducing JP 7099771 Fig. 4
  const xLabels = state.rndSweepData.unpacked.map((u) => `${u.ratioPct}%`);
  renderLineChart(document.getElementById("rndCurveCanvas"), {
    series: [
      {
        label: "Combined Nig",
        data: state.rndResults.map((r) => r.meanNigiwai),
        color: "#dc2626",
        width: 2.5,
      },
      {
        label: "Spatial (1−R')",
        data: state.rndResults.map((r) => r.meanSpatial),
        color: "#2563eb",
        width: 1.8,
        dash: [5, 3],
      },
      {
        label: "Indiv. Mean",
        data: state.rndResults.map((r) => r.meanIndividual),
        color: "#059669",
        width: 1.8,
      },
      {
        label: "Speed Entropy Rv",
        data: state.rndResults.map((r) => r.meanEntropy),
        color: "#d97706",
        width: 1.6,
        dash: [2, 3],
      },
    ],
    xLabels,
    cursorIndex: selIdx,
    yMinFixed: 0,
    yMaxFixed: 1.0,
    xAxisLabel: "Shopper Ratio (%)",
  });
}

/* ===================== Tab 3: Gaussian RBF Vector Field ===================== */
async function loadVectorFieldDataset() {
  const id = document.getElementById("vfDatasetSelect").value;
  if (id === "live_sim") {
    const sim = generateSimulatedStreet({ nShoppers: 45, nPassers: 55, nFrames: 120, seed: 303 });
    state.vfDataset = { traj: sim.traj, floorplan: sim.floorplan, defaultConst: 0.12 };
  } else {
    const raw = await loadJsonPreset(id);
    state.vfDataset = {
      traj: unpackTrajectory(raw.primary),
      floorplan: raw.floorplan,
      defaultConst: id === "mot16_04" ? 0.35 : 0.12,
    };
  }
  document.getElementById("vfConstSlider").value = String(state.vfDataset.defaultConst);
  const maxF = Math.max(1, state.vfDataset.traj.nFrames - 2);
  const sl = document.getElementById("vfFrameSlider");
  sl.max = String(maxF);
  state.vfFrame = Math.min(40, maxF);
  sl.value = String(state.vfFrame);
  renderVectorFieldTab();
}

function renderVectorFieldTab() {
  if (!state.vfDataset) return;
  const kernelConst = Number(document.getElementById("vfConstSlider").value);
  const iqrFactor = Number(document.getElementById("vfIqrSlider").value);
  const ridge = Number(document.getElementById("vfRidgeSlider").value);
  const mode = document.getElementById("vfModeSelect").value;
  state.vfFrame = Number(document.getElementById("vfFrameSlider").value);

  document.getElementById("vfConstVal").textContent = kernelConst.toFixed(2);
  document.getElementById("vfIqrVal").textContent = iqrFactor.toFixed(2);
  document.getElementById("vfRidgeVal").textContent = ridge.toFixed(2);
  document.getElementById("vfFrameReadout").textContent = `Frame ${state.vfFrame}/${
    state.vfDataset.traj.nFrames - 2
  }`;

  const vf = computeRbfVectorField(state.vfDataset.traj, state.vfFrame, {
    kernelConst,
    iqrFactor,
    ridge,
    nx: 30,
    ny: 42,
    bounds: state.vfDataset.floorplan?.bounds || state.vfDataset.traj.bounds,
  });
  renderVectorFieldCanvas(
    document.getElementById("vfCanvas"),
    vf,
    mode,
    state.vfDataset.floorplan
  );
}

/* ===================== Tab 4: Macro People-Flow Time Series ===================== */
async function ensureTimeSeriesLoaded() {
  if (!state.tsData) {
    state.tsData = await loadJsonPreset("macro_flow_synthetic");
    const sel = document.getElementById("tsDaySelect");
    sel.innerHTML = "";
    state.tsData.days.forEach((d, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      const tag = d.injectedAnomaly ? " ★Anomaly" : "";
      opt.textContent = `${d.date} (${d.dayType}${tag}) — N=${d.flowIn}`;
      sel.appendChild(opt);
    });
    state.tsSelectedDay = 15; // Start on a typical weekday (click red LOF rings on scatter to inspect anomalies)
    sel.value = String(state.tsSelectedDay);
    state.tsGranger = computeGrangerAndLagProfile(state.tsData.days, 6);
    renderGrangerTable();
  }
  recomputeTimeSeriesEmbedding();
  renderTimeSeriesDayView();
}

function recomputeTimeSeriesEmbedding() {
  if (!state.tsData) return;
  const metric = document.getElementById("tsEmbedMetric").value;
  state.tsEmbedding = computeDayEmbeddingAndAnomalies(state.tsData.days, metric, 12);
}

function renderGrangerTable() {
  if (!state.tsGranger) return;
  const tbody = document.getElementById("tsGrangerBody");
  tbody.innerHTML = "";
  for (const row of state.tsGranger.tests) {
    const tr = document.createElement("tr");
    const sig1 = row.pXtoY < 0.01;
    const sig2 = row.pYtoX < 0.01;
    tr.innerHTML = `
      <td><strong>Lag ${row.lag}d</strong></td>
      <td class="num">${row.fXtoY.toFixed(2)}</td>
      <td class="num"><span class="sig-badge ${sig1 ? "sig-yes" : "sig-no"}">${
      row.pXtoY < 0.0001 ? "<0.0001" : row.pXtoY.toFixed(4)
    }</span></td>
      <td class="num">${row.fYtoX.toFixed(2)}</td>
      <td class="num"><span class="sig-badge ${sig2 ? "sig-yes" : "sig-no"}">${row.pYtoX.toFixed(
      4
    )}</span></td>
    `;
    tbody.appendChild(tr);
  }
  const lag2 = state.tsGranger.tests[1];
  if (lag2) {
    document.getElementById("tsKpiGranger").textContent = `F=${lag2.fXtoY.toFixed(1)} (p=${
      lag2.pXtoY < 0.0001 ? "<1e-4" : lag2.pXtoY.toFixed(4)
    })`;
  }
}

function renderTimeSeriesDayView() {
  if (!state.tsData || !state.tsEmbedding) return;
  const days = state.tsData.days;
  const idx = state.tsSelectedDay;
  const day = days[idx];

  const method = document.getElementById("tsSmoothMethod").value;
  const bw = Number(document.getElementById("tsBwSlider").value);
  const obsBins = Number(document.getElementById("tsObsSlider").value);

  document.getElementById("tsBwVal").textContent = bw.toFixed(1);
  const cutoffMin = 7 * 60 + obsBins * 10;
  const hh = String(Math.floor(cutoffMin / 60)).padStart(2, "0");
  const mm = String(cutoffMin % 60).padStart(2, "0");
  document.getElementById("tsObsVal").textContent = `${hh}:${mm} (${obsBins} bins)`;

  const smoothSelected = smoothCurve(day.counts, method, bw).subarray(42, 144);
  const fc = forecastDayFromMorning(days, idx, obsBins, 2.8);

  const lof = state.tsEmbedding.lofScores[idx];
  const isOut = state.tsEmbedding.isOutlier[idx];
  document.getElementById("tsKpiTotal").textContent = `${day.flowIn.toLocaleString()} ped`;
  document.getElementById("tsKpiType").textContent = `${day.date} · ${day.dayType.toUpperCase()} · LOF=${lof.toFixed(
    2
  )}${isOut ? " (ANOMALY)" : ""}`;
  document.getElementById("tsKpiR2").textContent = fc.r2.toFixed(3);
  document.getElementById("tsKpiRmse").textContent = `Future RMSE: ${fc.rmse.toFixed(1)} ped/10m`;

  const timeLabels = [];
  for (let b = 42; b < 144; b++) {
    const m = b * 10;
    timeLabels.push(`${String(Math.floor(m / 60)).padStart(2, "0")}:${String(m % 60).padStart(2, "0")}`);
  }

  renderLineChart(document.getElementById("tsForecastCanvas"), {
    series: [
      {
        label: "Raw 10-min Counts",
        data: fc.targetRaw,
        color: "#94a3b8",
        width: 1.2,
      },
      {
        label: `Smoothed (${method.toUpperCase()})`,
        data: smoothSelected,
        color: "#1d4ed8",
        width: 2.3,
      },
      {
        label: "Early-Day Forecast (±1σ)",
        data: fc.predicted,
        bandStd: fc.predictedStd,
        color: "#dc2626",
        width: 2.1,
        dash: [5, 3],
      },
    ],
    xLabels: timeLabels,
    vLineIndex: obsBins,
    vLineLabel: `Observed until ${hh}:${mm}`,
    xAxisLabel: "Time of Day (07:00 – 24:00)",
  });

  state.tsScatterPts = renderDayScatter(
    document.getElementById("tsScatterCanvas"),
    state.tsEmbedding,
    days,
    idx
  );
}

/* ===================== Animation Loop & Event Wiring ===================== */
let lastTick = 0;
function animationLoop(ts) {
  if (state.activeTab === "tab-kinematics" && state.kinPlaying && state.kinPrimaryNoisy) {
    const interval = 75 / state.kinSpeed;
    if (ts - lastTick >= interval) {
      lastTick = ts;
      state.kinFrame = (state.kinFrame + 1) % state.kinPrimaryNoisy.nFrames;
      renderKinematicsView();
    }
  }
  requestAnimationFrame(animationLoop);
}

function applyLanguage(lang) {
  state.lang = lang;
  const dict = I18N[lang] || I18N.en;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    const key = el.getAttribute("data-i18n");
    if (dict[key]) el.textContent = dict[key];
  });
}

function renderCurrentTab() {
  if (state.activeTab === "tab-kinematics") renderKinematicsView();
  else if (state.activeTab === "tab-randomness") renderRandomnessView();
  else if (state.activeTab === "tab-vectorfield") renderVectorFieldTab();
  else if (state.activeTab === "tab-timeseries") renderTimeSeriesDayView();
}

function exportCurrentKinematicsCsv() {
  if (!state.kinMetricsLeft || !state.kinPrimaryNoisy) return;
  const m = state.kinMetricsLeft;
  const rows = ["frame,ped_count,ped_nigiwai,roi_nigiwai"];
  for (let f = 0; f < state.kinPrimaryNoisy.nFrames; f++) {
    const r = m.frameRoiScore ? m.frameRoiScore[f].toFixed(6) : "";
    rows.push(`${f},${m.pedCount[f]},${m.framePedScore[f].toFixed(6)},${r}`);
  }
  const blob = new Blob([rows.join("\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `nigiwai_${state.kinScenarioId}.csv`;
  a.click();
  URL.revokeObjectURL(a.href);
}

function handleUploadedTrajectoryFile(file) {
  const reader = new FileReader();
  reader.onload = () => {
    try {
      const traj = parseUploadedTrajectoryText(String(reader.result), file.name);
      state.kinDataset = {
        title: `Custom Upload: ${file.name}`,
        description: `Loaded ${traj.nAgents} pedestrian trajectories across ${traj.nFrames} sampled frames directly in your browser.`,
        defaults: { w_d: 0.6, w_v: 0.02, alpha: 0.9, beta: 0.9, roiNx: 24, roiNy: 32 },
        floorplan: { bounds: traj.bounds, obstacles: [], sources: [], shops: [], exits: [] },
        primaryLabel: file.name,
        primary: traj,
        comparisonLabel: null,
        comparison: null,
        monitoredIndices: [],
      };
      document.getElementById("kinScenarioDesc").textContent = state.kinDataset.description;
      document.getElementById("kinRightMode").value = "density";
      state.kinCustomProbes = (traj.rois || []).slice(0, 4);
      state.kinFrame = 1;
      recomputeKinematics(true);
    } catch (err) {
      alert(`Could not parse trajectory file: ${err.message}`);
    }
  };
  reader.readAsText(file);
}

function initEvents() {
  // Language switch
  document.getElementById("langToggleBtn").addEventListener("click", () => {
    applyLanguage(state.lang === "en" ? "ja" : "en");
  });

  // Tab navigation
  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = btn.getAttribute("data-tab");
      state.activeTab = target;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === target));

      if (target === "tab-randomness") await ensureRandomnessLoaded();
      else if (target === "tab-vectorfield") {
        if (!state.vfDataset) await loadVectorFieldDataset();
        else renderVectorFieldTab();
      } else if (target === "tab-timeseries") await ensureTimeSeriesLoaded();
      else if (target === "tab-docs" && window.renderMathInElement) {
        window.renderMathInElement(document.getElementById("tab-docs"));
      } else {
        renderCurrentTab();
      }
    });
  });

  // Tab 1 controls
  document.getElementById("kinScenarioSelect").addEventListener("change", (e) => {
    loadKinematicScenario(e.target.value);
  });

  ["simShoppers", "simPassers", "simDwell", "simGroup"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => rebuildLiveSimulation());
  });
  document.getElementById("simRegenBtn").addEventListener("click", () => rebuildLiveSimulation());

  const dz = document.getElementById("kinDropzone");
  const fi = document.getElementById("kinFileInput");
  dz.addEventListener("click", () => fi.click());
  fi.addEventListener("change", () => {
    if (fi.files?.[0]) handleUploadedTrajectoryFile(fi.files[0]);
  });
  dz.addEventListener("dragover", (e) => {
    e.preventDefault();
    dz.classList.add("dragover");
  });
  dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
  dz.addEventListener("drop", (e) => {
    e.preventDefault();
    dz.classList.remove("dragover");
    if (e.dataTransfer?.files?.[0]) handleUploadedTrajectoryFile(e.dataTransfer.files[0]);
  });

  document.getElementById("densityModeBtn").addEventListener("click", (e) => {
    state.kinDensityMode = !state.kinDensityMode;
    e.currentTarget.classList.toggle("active", state.kinDensityMode);
    recomputeKinematics(false);
  });

  ["kinWvSlider", "kinWdSlider", "kinAlphaSlider", "kinBetaSlider", "kinHeatmapMode", "kinRightMode"].forEach(
    (id) => {
      document.getElementById(id).addEventListener("input", () => {
        if (id === "kinWvSlider" && state.kinDensityMode) {
          state.kinDensityMode = false;
          document.getElementById("densityModeBtn").classList.remove("active");
        }
        recomputeKinematics(false);
      });
    }
  );

  ["kinDropSlider", "kinSplitSlider"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => recomputeKinematics(true));
  });

  document.getElementById("clearProbesBtn").addEventListener("click", () => {
    state.kinCustomProbes = [];
    recomputeKinematics(false);
  });
  document.getElementById("exportKinCsvBtn").addEventListener("click", exportCurrentKinematicsCsv);

  // Click arena to add custom Shop/ROI probe
  document.getElementById("kinCanvasLeft").addEventListener("click", (e) => {
    if (!state.kinLastViewport) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const [wx, wy] = state.kinLastViewport.fromCanvas(e.clientX - rect.left, e.clientY - rect.top);
    if (state.kinCustomProbes.length >= 4) state.kinCustomProbes.shift();
    state.kinCustomProbes.push([wx, wy]);
    recomputeKinematics(false);
  });

  // Playback & chart scrubbing
  const playBtn = document.getElementById("kinPlayBtn");
  playBtn.addEventListener("click", () => {
    state.kinPlaying = !state.kinPlaying;
    playBtn.textContent = state.kinPlaying ? "⏸ Pause" : "▶ Play";
  });
  document.getElementById("kinFrameSlider").addEventListener("input", (e) => {
    state.kinFrame = Number(e.target.value);
    renderKinematicsView();
  });
  document.getElementById("kinSpeedSelect").addEventListener("change", (e) => {
    state.kinSpeed = Number(e.target.value);
  });

  const kinChart = document.getElementById("kinChartCanvas");
  let chartDragging = false;
  const scrubFromEvent = (e) => {
    if (!state.kinPrimaryNoisy) return;
    state.kinFrame = chartClientXToIndex(kinChart, e.clientX, state.kinPrimaryNoisy.nFrames);
    renderKinematicsView();
  };
  kinChart.addEventListener("mousedown", (e) => {
    chartDragging = true;
    state.kinPlaying = false;
    playBtn.textContent = "▶ Play";
    scrubFromEvent(e);
  });
  window.addEventListener("mousemove", (e) => {
    if (chartDragging) scrubFromEvent(e);
  });
  window.addEventListener("mouseup", () => {
    chartDragging = false;
  });

  // Tab 2 controls
  ["rndWinSlider", "rndWallSlider", "rndWentSlider", "rndQrSlider", "rndSampSlider", "rndNoiseSlider"].forEach(
    (id) => document.getElementById(id).addEventListener("input", () => recomputeRandomness())
  );
  document.getElementById("rndRatioSelect").addEventListener("change", () => renderRandomnessView());
  document.getElementById("rndFrameSlider").addEventListener("input", (e) => {
    state.rndFrame = Number(e.target.value);
    renderRandomnessView();
  });

  // Tab 3 controls
  document.getElementById("vfDatasetSelect").addEventListener("change", () => loadVectorFieldDataset());
  ["vfModeSelect", "vfConstSlider", "vfIqrSlider", "vfRidgeSlider", "vfFrameSlider"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => renderVectorFieldTab());
  });

  // Tab 4 controls
  document.getElementById("tsDaySelect").addEventListener("change", (e) => {
    state.tsSelectedDay = Number(e.target.value);
    renderTimeSeriesDayView();
  });
  ["tsSmoothMethod", "tsBwSlider", "tsObsSlider"].forEach((id) => {
    document.getElementById(id).addEventListener("input", () => renderTimeSeriesDayView());
  });
  document.getElementById("tsEmbedMetric").addEventListener("change", () => {
    recomputeTimeSeriesEmbedding();
    renderTimeSeriesDayView();
  });
  document.getElementById("tsScatterCanvas").addEventListener("click", (e) => {
    if (!state.tsScatterPts.length) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best = -1;
    let bestDist = 25;
    for (let i = 0; i < state.tsScatterPts.length; i++) {
      const d = Math.hypot(state.tsScatterPts[i][0] - mx, state.tsScatterPts[i][1] - my);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    if (best >= 0) {
      state.tsSelectedDay = best;
      document.getElementById("tsDaySelect").value = String(best);
      renderTimeSeriesDayView();
    }
  });

  window.addEventListener("resize", () => renderCurrentTab());
}

/* ===================== Bootstrap ===================== */
window.addEventListener("DOMContentLoaded", async () => {
  initEvents();
  if (window.renderMathInElement) {
    window.renderMathInElement(document.body);
  }
  await loadKinematicScenario("density_challenge");
  requestAnimationFrame(animationLoop);
});
